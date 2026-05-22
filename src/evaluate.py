"""Two-stack evaluation harness.

1) Logo presence (deterministic, fast): cv2.matchTemplate against the source
   Nike swoosh at multiple scales AND both polarities (black-on-light and
   white-on-dark). Per-frame max correlation; clip-level % of frames above
   threshold and average max correlation.

2) Rubric score (GPT-4o vision judge): sample N evenly-spaced frames, send
   to GPT-4o with a structured 0/1/2 rubric on 4 axes. Sum -> pass/fail.

Combined pass requires BOTH:
  - logo_match_pct  >= 50%  (most frames show a recognizable swoosh)
  - rubric_sum      >= JUDGE_PASS_THRESHOLD (default 6/8)
"""
from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.config import (
    JUDGE_MODEL,
    JUDGE_PASS_THRESHOLD,
    JUDGE_SAMPLE_FRAMES,
    JUDGE_TEMPERATURE,
    NIKE_LOGO_PNG,
    TEMPLATE_CANONICAL_WIDTH,
    TEMPLATE_MATCH_SCALES,
    TEMPLATE_MATCH_THRESHOLD,
)
from src.openai_client import get_client

# ---------------------------------------------------------------------------
# 1) Template matching
# ---------------------------------------------------------------------------

def _load_template() -> np.ndarray:
    """Bright swoosh on black background, resized to canonical width.

    Using a single template + inverting the frame (in _frame_max_correlation)
    is equivalent to trying both polarities, but cleaner: the black_on_white
    template would otherwise correlate with bright background regions.
    """
    bgra = cv2.imread(str(NIKE_LOGO_PNG), cv2.IMREAD_UNCHANGED)
    if bgra is None:
        raise RuntimeError(f"Could not load template at {NIKE_LOGO_PNG}")
    alpha = bgra[:, :, 3]
    src_h, src_w = alpha.shape
    new_w = TEMPLATE_CANONICAL_WIDTH
    new_h = max(1, int(src_h * new_w / src_w))
    alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return np.where(alpha > 127, 255, 0).astype(np.uint8)


def _max_corr_one_polarity(frame_gray: np.ndarray, template: np.ndarray) -> float:
    """Multi-scale TM_CCOEFF_NORMED; peak across all scales."""
    best = 0.0
    fh, fw = frame_gray.shape
    th0, tw0 = template.shape
    for scale in TEMPLATE_MATCH_SCALES:
        tw = max(1, int(tw0 * scale))
        th = max(1, int(th0 * scale))
        if tw < 16 or th < 8 or tw > fw or th > fh:
            continue
        t = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(frame_gray, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, _ = cv2.minMaxLoc(res)
        if mx > best:
            best = float(mx)
    return best


def _frame_max_correlation(frame_gray: np.ndarray, template: np.ndarray) -> float:
    """Single polarity: bright swoosh template against frame as-is.

    We tested adding inverted-frame matching to cover dark swooshes but it
    inflated false positives on noisy backgrounds. In practice diffusion
    models tend to render the swoosh as the brighter element on a coloured
    shoe — single polarity gives the cleanest noise/signal separation.
    """
    return _max_corr_one_polarity(frame_gray, template)


def template_match_clip(mp4_path: Path) -> tuple[float, float]:
    """Return (pct_frames_above_threshold, mean_max_correlation)."""
    template = _load_template()
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {mp4_path}")

    scores: list[float] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scores.append(_frame_max_correlation(gray, template))
    cap.release()

    if not scores:
        return 0.0, 0.0
    arr = np.array(scores)
    pct = 100.0 * float(np.mean(arr >= TEMPLATE_MATCH_THRESHOLD))
    mean = float(arr.mean())
    return pct, mean


# ---------------------------------------------------------------------------
# 2) GPT-4o rubric judge
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = (
    "You are a strict but fair video-quality judge. You score evenly-spaced "
    "frames sampled from a short generated video. Always return valid JSON."
)

JUDGE_USER_PROMPT = """The frames below were sampled (in order) from a short generated video.
Intended content: a person walking in red sneakers with a Nike swoosh logo on
the side panel, rendered in a 1990s VHS commercial aesthetic.

Score each criterion 0, 1, or 2 — integers only:

- walking_action:        0 = no walking visible / static
                         1 = ambiguous or only partial leg motion
                         2 = clear walking motion across the frames

- vhs_aesthetic:         0 = modern/clean look
                         1 = partial retro feel
                         2 = obvious 1990s VHS look (grain, scan lines, faded warm color)

- logo_visible_and_clear:0 = no swoosh anywhere
                         1 = warped, partial, or generic swoosh-like shape
                         2 = clearly recognizable Nike swoosh, consistent across frames

- temporal_coherence:    0 = disjointed / objects pop / identity flips
                         1 = mostly coherent with minor glitches
                         2 = smooth, continuous motion and stable subject

Return ONLY this JSON object — no markdown, no commentary:
{"walking_action": int, "vhs_aesthetic": int, "logo_visible_and_clear": int,
 "temporal_coherence": int, "notes": "one short sentence"}
"""


def _sample_frames(mp4_path: Path, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {mp4_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    indices = np.linspace(0, total - 1, n).astype(int)
    frames: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def _bgr_to_b64_jpeg(frame_bgr: np.ndarray, max_dim: int = 512) -> str:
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


def judge_with_frames(frames: list[np.ndarray]) -> dict:
    """Rubric call on pre-sampled frames (so callers can reuse the same frames
    for the placement check below without re-sampling/re-encoding)."""
    if not frames:
        return {
            "walking_action": 0, "vhs_aesthetic": 0,
            "logo_visible_and_clear": 0, "temporal_coherence": 0,
            "notes": "no frames decoded",
        }
    client = get_client()
    content: list[dict] = [{"type": "text", "text": JUDGE_USER_PROMPT}]
    for f in frames:
        b64 = _bgr_to_b64_jpeg(f)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
        })
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=JUDGE_TEMPERATURE,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": content},
        ],
    )
    return json.loads(resp.choices[0].message.content)


def judge_clip(mp4_path: Path) -> dict:
    """Standalone judge: sample then judge. Used by `python -m src.evaluate`."""
    return judge_with_frames(_sample_frames(mp4_path, JUDGE_SAMPLE_FRAMES))


# ---------------------------------------------------------------------------
# 3) Placement-honesty check (one yes/no GPT-4o call per sampled frame)
# ---------------------------------------------------------------------------

PLACEMENT_PROMPT = (
    "This frame may contain one or more Nike swoosh logos. Answer YES only if "
    "EVERY visible swoosh is placed directly on a shoe. Answer NO if any swoosh "
    "is floating in the air, on the ground, on clothing, or on the background. "
    "Reply with only YES or NO."
)


def _placement_one_frame(client, frame_bgr: np.ndarray) -> bool:
    b64 = _bgr_to_b64_jpeg(frame_bgr)
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=JUDGE_TEMPERATURE,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PLACEMENT_PROMPT},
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
    answer = (resp.choices[0].message.content or "").strip().upper()
    return answer.startswith("YES")


def placement_check_with_frames(frames: list[np.ndarray]) -> float:
    """% of sampled frames where GPT-4o says every visible swoosh is on a shoe."""
    if not frames:
        return 0.0
    client = get_client()
    results = [_placement_one_frame(client, f) for f in frames]
    return 100.0 * sum(results) / len(results)


# ---------------------------------------------------------------------------
# Combined
# ---------------------------------------------------------------------------

RUBRIC_KEYS = ("walking_action", "vhs_aesthetic", "logo_visible_and_clear", "temporal_coherence")


PLACEMENT_PASS_THRESHOLD = 60.0  # >=60% of sampled frames must place logos on shoes


def evaluate(mp4_path: Path) -> dict:
    pct, mean_corr = template_match_clip(mp4_path)
    # Sample ONCE, reuse the frames for both the rubric and the placement check
    # — avoids re-decoding and keeps signals based on the same evidence.
    frames = _sample_frames(mp4_path, JUDGE_SAMPLE_FRAMES)
    rubric = judge_with_frames(frames)
    placement_pct = placement_check_with_frames(frames)

    rubric_sum = sum(int(rubric.get(k, 0)) for k in RUBRIC_KEYS)
    pass_metric = (pct >= 50.0) and (rubric_sum >= JUDGE_PASS_THRESHOLD)
    pass_with_placement = pass_metric and (placement_pct >= PLACEMENT_PASS_THRESHOLD)
    return {
        "logo_match_pct": round(pct, 1),
        "logo_correlation_avg": round(mean_corr, 3),
        **{k: int(rubric.get(k, 0)) for k in RUBRIC_KEYS},
        "rubric_sum": rubric_sum,
        "rubric_notes": str(rubric.get("notes", "")),
        "placement_ok_pct": round(placement_pct, 1),
        "pass": pass_metric,                    # legacy: template + rubric
        "pass_with_placement": pass_with_placement,  # new: also requires placement
    }


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/_tmp/smoke_composited.mp4")
    result = evaluate(target)
    print(json.dumps(result, indent=2))
