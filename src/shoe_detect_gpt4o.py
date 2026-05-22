"""GPT-4o-as-detector: per-frame shoe bounding boxes for V2 compositing.

The HSV color-segmentation backend has two known failure modes:
  - off-frame shoes (bbox of the visible portion is centered in air),
  - large red background objects (brick walls, awnings) that pass the
    aspect-ratio gate.

This module replaces it with a GPT-4o vision call returning normalized
shoe bboxes. We sample every Nth frame to keep cost down (~$0.13/clip at
sample_every=5, 4-second 30fps clip), then linearly interpolate the
in-between frames per shoe slot.
"""
from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.config import GPT4O_DETECT_SAMPLE_EVERY, JUDGE_MODEL, JUDGE_TEMPERATURE
from src.openai_client import get_client

Bbox = tuple[int, int, int, int]  # x, y, w, h in pixel coords
MAX_SHOES = 2

DETECTION_PROMPT = """The image is a frame from a video of someone walking in red sneakers.

Detect each visible SHOE. Return UP TO 2 shoes (the most clearly visible ones).

For each shoe, give a bounding box in NORMALIZED coordinates (0.0 to 1.0 of
frame width/height). The box should tightly enclose the shoe's side panel
(where a logo would go), not the whole leg.

- x: left edge (0.0 = left edge of frame)
- y: top edge  (0.0 = top edge of frame)
- w: width
- h: height

Only include shoes that are at least 50% inside the frame. EXCLUDE:
- shoes that are mostly off-frame at the edges,
- shadows or reflections (those aren't shoes),
- red background objects (walls, awnings, cars, clothing, other people's shoes).

Return ONLY this JSON object, no markdown, no commentary:
{"shoes": [{"x": float, "y": float, "w": float, "h": float}, ...]}

If no shoes are clearly visible, return {"shoes": []}."""


def _bgr_to_b64_jpeg(frame_bgr: np.ndarray, max_dim: int = 640) -> str:
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        frame_bgr = cv2.resize(
            frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _detect_one_frame(client, frame_bgr: np.ndarray) -> list[Bbox]:
    """Single GPT-4o vision call. Returns shoe bboxes in pixel coords."""
    H, W = frame_bgr.shape[:2]
    b64 = _bgr_to_b64_jpeg(frame_bgr)
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=JUDGE_TEMPERATURE,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": DETECTION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64}",
                            "detail": "low",
                        },
                    },
                ],
            },
        ],
    )
    try:
        data = json.loads(resp.choices[0].message.content)
        shoes = data.get("shoes", [])[:MAX_SHOES]
    except (json.JSONDecodeError, AttributeError):
        return []

    out: list[Bbox] = []
    for s in shoes:
        try:
            x = max(0, min(W - 1, int(float(s["x"]) * W)))
            y = max(0, min(H - 1, int(float(s["y"]) * H)))
            w = max(1, min(W - x, int(float(s["w"]) * W)))
            h = max(1, min(H - y, int(float(s["h"]) * H)))
            out.append((x, y, w, h))
        except (KeyError, ValueError, TypeError):
            continue
    # Sort left-to-right for consistent slot assignment downstream
    out.sort(key=lambda b: b[0] + b[2] // 2)
    return out


def _interp_bbox(a: Bbox, b: Bbox, t: float) -> Bbox:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (
        int(ax + t * (bx - ax)),
        int(ay + t * (by - ay)),
        int(aw + t * (bw - aw)),
        int(ah + t * (bh - ah)),
    )


def detect_shoes_for_video(mp4_path: Path, sample_every: int = GPT4O_DETECT_SAMPLE_EVERY) -> list[list[Bbox]]:
    """Detect shoes per sampled frame, interpolate to every frame.

    Returns a list of length n_frames where each element is the list of
    (up to MAX_SHOES) bboxes for that frame.
    """
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {mp4_path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    sample_idxs: list[int] = list(range(0, n, sample_every))
    if n > 0 and (n - 1) not in sample_idxs:
        sample_idxs.append(n - 1)

    client = get_client()
    samples: dict[int, list[Bbox]] = {}
    for idx in sample_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        samples[idx] = _detect_one_frame(client, frame)
    cap.release()

    print(
        f"      gpt4o-detect: {len(samples)} samples, "
        f"avg shoes/sample = {np.mean([len(v) for v in samples.values()]):.2f}"
    )

    # Interpolate between samples, per slot index.
    keys = sorted(samples.keys())
    if not keys:
        return [[] for _ in range(n)]

    per_frame: list[list[Bbox]] = []
    for i in range(n):
        # Find surrounding samples
        before = max((k for k in keys if k <= i), default=None)
        after = min((k for k in keys if k >= i), default=None)

        if before is None and after is None:
            per_frame.append([])
            continue
        if before is None:
            per_frame.append(list(samples[after]))
            continue
        if after is None or before == after:
            per_frame.append(list(samples[before]))
            continue

        a = samples[before]
        b = samples[after]
        t = (i - before) / (after - before)

        # Interpolate per slot. Match by index after both lists are x-sorted.
        n_slots = min(len(a), len(b))
        interp = [_interp_bbox(a[j], b[j], t) for j in range(n_slots)]
        # If one side has an extra detection, just include it as-is (no interp)
        if len(a) > n_slots:
            interp.extend(a[n_slots:])
        elif len(b) > n_slots:
            interp.extend(b[n_slots:])
        per_frame.append(interp[:MAX_SHOES])

    return per_frame
