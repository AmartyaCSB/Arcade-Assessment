"""V0: Naive baseline. One Sora 2 call with the Nike logo described in prose.

Expected failure mode: the swoosh will distort, warp, mutate into a generic
swoosh-like shape, or vanish across frames. This baseline exists to make the
V1/V2 improvements measurable.
"""
from __future__ import annotations

from pathlib import Path

from src.config import OUT_V0, PROMPT_V0
from src.openai_client import generate_video


def run(output_path: Path) -> Path:
    return generate_video(prompt=PROMPT_V0, output_path=output_path)


if __name__ == "__main__":
    OUT_V0.mkdir(parents=True, exist_ok=True)
    out = run(OUT_V0 / "manual_test.mp4")
    print(f"V0 wrote: {out}")
