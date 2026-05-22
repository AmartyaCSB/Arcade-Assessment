"""V1: Conditioned generation.

Step 1: gpt-image-1.edits with the Nike swoosh PNG as reference image and
        `input_fidelity="high"` to inject the actual logo pixels into the
        generated first frame.
Step 2: Center-crop + resize the 1536x1024 result to Sora 2's required
        1280x720 (Sora requires exact size match for input_reference).
Step 3: Sora 2 image-to-video: animate the conditioned first frame.

The intermediate first frame is saved alongside the MP4 to make the
conditioning step inspectable.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.config import (
    NIKE_LOGO_PNG,
    OUT_V1,
    PROMPT_V1_ANIMATE,
    PROMPT_V1_FIRST_FRAME,
    SORA_SIZE,
)
from src.openai_client import generate_first_frame, generate_video


def _resize_for_sora(src: Path, dst: Path, sora_size: str = SORA_SIZE) -> Path:
    """Center-crop then resize an image to exactly sora_size (e.g. '1280x720').

    gpt-image-1 returns 1536x1024 (3:2); Sora 2 wants 1280x720 (16:9).
    We crop height to match 16:9, then downscale.
    """
    target_w, target_h = (int(x) for x in sora_size.split("x"))
    target_aspect = target_w / target_h

    img = Image.open(src)
    src_w, src_h = img.size
    src_aspect = src_w / src_h

    if src_aspect > target_aspect:
        # source too wide → crop width
        new_w = int(src_h * target_aspect)
        left = (src_w - new_w) // 2
        img = img.crop((left, 0, left + new_w, src_h))
    elif src_aspect < target_aspect:
        # source too tall → crop height
        new_h = int(src_w / target_aspect)
        top = (src_h - new_h) // 2
        img = img.crop((0, top, src_w, top + new_h))

    img = img.resize((target_w, target_h), Image.LANCZOS)
    img.save(dst)
    return dst


def run(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stem = output_path.stem

    raw_frame = output_path.parent / f"{stem}_first_frame_raw.png"
    sora_frame = output_path.parent / f"{stem}_first_frame.png"

    # Step 1: gpt-image-1 with Nike logo as reference
    generate_first_frame(
        prompt=PROMPT_V1_FIRST_FRAME,
        output_path=raw_frame,
        reference_image=NIKE_LOGO_PNG,
    )

    # Step 2: crop + resize to Sora's required dimensions
    _resize_for_sora(raw_frame, sora_frame)

    # Step 3: Sora 2 image-to-video using the conditioned frame
    generate_video(
        prompt=PROMPT_V1_ANIMATE,
        output_path=output_path,
        input_reference=sora_frame,
    )

    return output_path


if __name__ == "__main__":
    OUT_V1.mkdir(parents=True, exist_ok=True)
    out = run(OUT_V1 / "manual_test.mp4")
    print(f"V1 wrote: {out}")
