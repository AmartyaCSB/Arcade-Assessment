"""One-off: re-run the V2 composite step against existing raw_no_logo.mp4 files.

Used after tweaking detection logic in v2_composite.py so we don't have to
spend another $2 of Sora calls just to validate the fix.
"""
from __future__ import annotations

from pathlib import Path

from src.config import OUT_V2
from src.v2_composite import _process_video


def main() -> int:
    raws = sorted(OUT_V2.glob("run_*_raw_no_logo.mp4"))
    if not raws:
        print(f"No raw_no_logo.mp4 files found in {OUT_V2}")
        return 1
    for raw in raws:
        out = OUT_V2 / raw.name.replace("_raw_no_logo", "")
        print(f"recomposite: {raw.name} -> {out.name}")
        _process_video(raw, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
