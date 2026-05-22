"""V2: Hybrid generation + post-processing composite.

Step 1: Sora 2 generates a clean walking-sneakers scene with PLAIN red shoes
        (no Nike mention in the prompt → no logo distortion to fight).
Step 2: Per frame, detect UP TO TWO red-shoe bboxes via HSV color seg +
        morphological separation. Two shoes that touch in the raw mask are
        split by aggressive erosion before connected-component analysis,
        then each bbox is dilated back to original size.
Step 3: Per detected shoe, composite the real Nike swoosh PNG with EMA
        smoothing tracked separately for the left and right shoe slot
        (sorted by x-center).
Step 4: Reassemble frames into an MP4.

Brand-critical pixels never pass through the diffusion model — they're
placed deterministically from the source PNG. Logo fidelity is guaranteed
by construction; geometric placement is the engineering work.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.config import NIKE_LOGO_PNG, OUT_V2, PROMPT_V2, V2_DETECTION_BACKEND
from src.openai_client import generate_video
from src.shoe_detect_gpt4o import detect_shoes_for_video as detect_shoes_gpt4o

# Tunables ------------------------------------------------------------------
LOGO_REL_WIDTH = 0.55       # logo width as fraction of shoe bbox width
LOGO_REL_VOFFSET = 0.50     # vertical offset inside shoe bbox (0 = top)
EMA_ALPHA = 0.40            # bbox smoothing strength (lower = smoother, more lag)
MAX_SHOES = 2               # composite at most one logo per shoe
MIN_SHOE_AREA_PX = 1500     # post-erosion minimum area (smaller than pre-erosion)
SHOE_ASPECT_MIN = 0.8       # w/h ratio: shoes are wider than tall (side profile)
SHOE_ASPECT_MAX = 4.5
DETECT_TOP_FRAC = 0.40      # crop detection to BOTTOM (1 - this) of frame
SEPARATION_ERODE_PX = 13    # aggressive erosion to split touching shoe blobs
WHITE_SWOOSH = True         # recolor black swoosh to white for red shoe contrast

# Backend-agnostic validity gate (applied to detections from either backend)
MIN_SHOE_W_FRAC = 0.06        # reject bboxes narrower than 6% of frame width
MIN_SHOE_AREA_FRAC = 0.004    # reject bboxes smaller than 0.4% of frame area
EDGE_MARGIN_FRAC = 0.04       # reject bboxes whose center hugs the L/R edge
MAX_MISS_FRAMES = 3           # drop a slot after this many consecutive misses

Bbox = tuple[int, int, int, int]


def _is_valid_shoe_bbox(bbox: Bbox, frame_w: int, frame_h: int) -> bool:
    x, y, w, h = bbox
    if w < MIN_SHOE_W_FRAC * frame_w:
        return False
    if (w * h) < MIN_SHOE_AREA_FRAC * (frame_w * frame_h):
        return False
    cx = x + w // 2
    margin = EDGE_MARGIN_FRAC * frame_w
    if cx < margin or cx > (frame_w - margin):
        return False
    return True


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def _detect_red_shoes(frame_bgr: np.ndarray) -> list[Bbox]:
    """Find up to MAX_SHOES shoe bboxes in the lower frame.

    The earlier single-bbox version merged two close-together shoes into one
    contour whose center lands on the sidewalk between them. To split touching
    shoes we erode the mask hard before contour-finding (each shoe shrinks
    independently), then dilate the resulting bbox back out by the erosion
    radius so the logo is sized correctly.

    Returned bboxes are in full-frame coordinates and pass the area + aspect
    filters that reject background props (awnings, pants, doors).
    """
    h, w = frame_bgr.shape[:2]
    y_start = int(h * DETECT_TOP_FRAC)
    crop = frame_bgr[y_start:, :]
    crop_h, crop_w = crop.shape[:2]

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255)) | cv2.inRange(
        hsv, (170, 80, 50), (180, 255, 255)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    eroded = cv2.erode(
        mask, np.ones((SEPARATION_ERODE_PX, SEPARATION_ERODE_PX), np.uint8)
    )
    contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # Erosion killed everything; fall back to the un-eroded mask.
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dilate_back = 0
    else:
        dilate_back = SEPARATION_ERODE_PX

    out: list[Bbox] = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < MIN_SHOE_AREA_PX:
            break
        x, y, cw, ch = cv2.boundingRect(c)
        # Restore original (pre-erosion) size
        x = max(0, x - dilate_back)
        y = max(0, y - dilate_back)
        cw = min(crop_w - x, cw + 2 * dilate_back)
        ch = min(crop_h - y, ch + 2 * dilate_back)
        if ch <= 0 or cw <= 0:
            continue
        aspect = cw / ch
        if aspect < SHOE_ASPECT_MIN or aspect > SHOE_ASPECT_MAX:
            continue
        out.append((int(x), int(y + y_start), int(cw), int(ch)))
        if len(out) >= MAX_SHOES:
            break
    return out


# ---------------------------------------------------------------------------
# Per-slot tracking (sort detections by x-center, smooth each slot)
# ---------------------------------------------------------------------------

def _ema_bbox(prev: Bbox | None, cur: Bbox, alpha: float = EMA_ALPHA) -> Bbox:
    if prev is None:
        return cur
    return tuple(int(alpha * c + (1 - alpha) * p) for p, c in zip(prev, cur))  # type: ignore[return-value]


def _x_center(b: Bbox) -> int:
    return b[0] + b[2] // 2


def _update_slots(
    slots: list[Bbox | None],
    cur: list[Bbox],
    last_seen: list[Bbox | None],
    miss_counts: list[int],
) -> tuple[list[Bbox | None], list[Bbox | None], list[int]]:
    """Match current detections to slots (left, right) by x position.

    Strategy: sort current detections by x-center, then assign to slots
    left-to-right. EMA-smooth each slot against its previous value. For slots
    with no current detection, fall back to last_seen for up to MAX_MISS_FRAMES
    consecutive misses, then drop the slot to None so the logo doesn't ghost
    forever at a departed shoe's last position.
    """
    cur_sorted = sorted(cur, key=_x_center)
    new_slots: list[Bbox | None] = [None] * MAX_SHOES
    new_last: list[Bbox | None] = list(last_seen)
    new_miss: list[int] = list(miss_counts)

    for i in range(MAX_SHOES):
        if i < len(cur_sorted):
            sm = _ema_bbox(slots[i], cur_sorted[i])
            new_slots[i] = sm
            new_last[i] = sm
            new_miss[i] = 0
        else:
            new_miss[i] = miss_counts[i] + 1
            new_slots[i] = (
                last_seen[i]
                if (new_miss[i] <= MAX_MISS_FRAMES and last_seen[i] is not None)
                else None
            )
    return new_slots, new_last, new_miss


# ---------------------------------------------------------------------------
# Compositing
# ---------------------------------------------------------------------------

def _prepare_logo(white: bool = WHITE_SWOOSH) -> np.ndarray:
    logo = cv2.imread(str(NIKE_LOGO_PNG), cv2.IMREAD_UNCHANGED)
    if logo is None or logo.shape[2] != 4:
        raise RuntimeError(f"Could not load BGRA logo at {NIKE_LOGO_PNG}")
    if white:
        logo = logo.copy()
        logo[:, :, 0:3] = 255
    return logo


def _composite(frame: np.ndarray, logo_bgra: np.ndarray, bbox: Bbox) -> np.ndarray:
    x, y, w, h = bbox
    target_w = max(8, int(w * LOGO_REL_WIDTH))
    aspect = logo_bgra.shape[1] / logo_bgra.shape[0]
    target_h = max(4, int(target_w / aspect))

    logo = cv2.resize(logo_bgra, (target_w, target_h), interpolation=cv2.INTER_AREA)

    paste_x = x + (w - target_w) // 2
    paste_y = y + int(h * LOGO_REL_VOFFSET) - target_h // 2

    H, W = frame.shape[:2]
    paste_x = max(0, min(paste_x, W - target_w))
    paste_y = max(0, min(paste_y, H - target_h))

    roi = frame[paste_y : paste_y + target_h, paste_x : paste_x + target_w]
    alpha = logo[:, :, 3:4].astype(np.float32) / 255.0
    rgb = logo[:, :, :3].astype(np.float32)
    blended = (rgb * alpha + roi.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
    frame[paste_y : paste_y + target_h, paste_x : paste_x + target_w] = blended
    return frame


# ---------------------------------------------------------------------------
# Main per-video loop
# ---------------------------------------------------------------------------

def _process_video(input_mp4: Path, output_mp4: Path) -> Path:
    # If GPT-4o backend is enabled, get the per-frame detections up-front
    # (one pass over sampled frames + interpolation).
    if V2_DETECTION_BACKEND == "gpt4o":
        per_frame_bboxes: list[list[Bbox]] | None = detect_shoes_gpt4o(input_mp4)
    else:
        per_frame_bboxes = None  # use HSV per-frame inline

    cap = cv2.VideoCapture(str(input_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {input_mp4}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_mp4), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open writer for {output_mp4}")

    logo = _prepare_logo()
    slots: list[Bbox | None] = [None] * MAX_SHOES
    last_seen: list[Bbox | None] = [None] * MAX_SHOES
    miss_counts: list[int] = [0] * MAX_SHOES
    n_total = 0
    n_one_shoe = 0
    n_two_shoes = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if per_frame_bboxes is not None:
            cur = per_frame_bboxes[n_total] if n_total < len(per_frame_bboxes) else []
        else:
            cur = _detect_red_shoes(frame)

        # Backend-agnostic validity gate: drop bboxes that are too small or
        # whose center hugs the L/R edge (off-frame shoe sliver -> floating logo).
        cur = [b for b in cur if _is_valid_shoe_bbox(b, width, height)]

        n_total += 1
        if len(cur) >= 2:
            n_two_shoes += 1
        elif len(cur) == 1:
            n_one_shoe += 1
        slots, last_seen, miss_counts = _update_slots(slots, cur, last_seen, miss_counts)

        for b in slots:
            if b is not None:
                frame = _composite(frame, logo, b)

        writer.write(frame)

    cap.release()
    writer.release()
    print(
        f"      composite: {n_total} frames | both-shoes: {n_two_shoes} "
        f"({100*n_two_shoes/n_total:.0f}%) | one-shoe: {n_one_shoe} "
        f"({100*n_one_shoe/n_total:.0f}%)"
    )
    return output_mp4


def run(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_mp4 = output_path.parent / f"{output_path.stem}_raw_no_logo.mp4"

    # Step 1: clean scene from Sora (NO logo in prompt)
    generate_video(prompt=PROMPT_V2, output_path=raw_mp4)

    # Steps 2-4: detect + composite + reassemble
    _process_video(raw_mp4, output_path)
    return output_path


if __name__ == "__main__":
    OUT_V2.mkdir(parents=True, exist_ok=True)
    out = run(OUT_V2 / "manual_test.mp4")
    print(f"V2 wrote: {out}")
