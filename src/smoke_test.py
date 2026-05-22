"""Smoke test: verify OPENAI_API_KEY works and confirm Sora 2 access.

Two stages:
  1) Cheap check: list models. Confirms key validity and account access.
  2) Real check (opt-in via --sora): submit one 4s Sora 2 job (~$0.40)
     and download the MP4 to outputs/_tmp/smoke.mp4.

Run with:
  uv run python -m src.smoke_test          # cheap check only
  uv run python -m src.smoke_test --sora   # also submits a Sora job
"""
from __future__ import annotations

import sys
import time

from src.config import SORA_MODEL, SORA_SECONDS, SORA_SIZE, TMP_DIR
from src.openai_client import generate_video, get_client


def stage1_list_models() -> None:
    client = get_client()
    print("[1/2] Listing models to verify API key...")
    models = list(client.models.list())
    ids = {m.id for m in models}
    print(f"      OK: {len(models)} models available")

    interesting = ["sora-2", "sora-2-pro", "gpt-image-1", "gpt-4o", "gpt-4o-2024-08-06"]
    for name in interesting:
        mark = "[yes]" if name in ids else "[NO ]"
        print(f"      {mark} {name}")


def stage2_sora_smoke() -> None:
    print(f"\n[2/2] Submitting a 4s Sora 2 job at {SORA_SIZE} (~$0.40)...")
    t0 = time.time()
    out = TMP_DIR / "smoke.mp4"
    generate_video(
        prompt=(
            "A pair of plain red sneakers on a sunlit sidewalk, side profile, "
            "shoe-level camera. 1990s VHS aesthetic with grain and warm faded color."
        ),
        output_path=out,
        model=SORA_MODEL,
        size=SORA_SIZE,
        seconds=SORA_SECONDS,
    )
    dt = time.time() - t0
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"      OK: wrote {out} ({size_mb:.1f} MB) in {dt:.1f}s")


def main() -> int:
    do_sora = "--sora" in sys.argv
    try:
        stage1_list_models()
        if do_sora:
            stage2_sora_smoke()
        else:
            print("\nSkipping Sora job (pass --sora to actually submit one).")
        print("\nSmoke test PASSED.")
        return 0
    except Exception as e:
        print(f"\nSmoke test FAILED: {e!r}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
