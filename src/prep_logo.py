"""Convert the source Nike swoosh JPG (black-on-white) into a tight,
transparent-background PNG. Used as:
  - reference image for gpt-image-1 (V1)
  - composite asset for OpenCV overlay (V2)
  - template for cv2.matchTemplate in the evaluator

Run with: uv run python -m src.prep_logo
"""
from __future__ import annotations

import cv2
import numpy as np

from src.config import ASSETS_DIR, NIKE_LOGO_PNG, NIKE_LOGO_SRC


def prep_logo() -> None:
    if not NIKE_LOGO_SRC.exists():
        raise FileNotFoundError(f"Source logo not found: {NIKE_LOGO_SRC}")

    img = cv2.imread(str(NIKE_LOGO_SRC), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"OpenCV failed to read {NIKE_LOGO_SRC}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, alpha = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    bgra = np.dstack([img, alpha])

    ys, xs = np.where(alpha > 0)
    if len(xs) == 0:
        raise RuntimeError("No non-white pixels found — threshold may be off.")
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    pad = 20
    h, w = bgra.shape[:2]
    y0, y1 = max(0, y0 - pad), min(h, y1 + pad + 1)
    x0, x1 = max(0, x0 - pad), min(w, x1 + pad + 1)
    cropped = bgra[y0:y1, x0:x1]

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(NIKE_LOGO_PNG), cropped)
    if not ok:
        raise RuntimeError(f"Failed to write {NIKE_LOGO_PNG}")

    print(f"Wrote {NIKE_LOGO_PNG} ({cropped.shape[1]}x{cropped.shape[0]})")


if __name__ == "__main__":
    prep_logo()
