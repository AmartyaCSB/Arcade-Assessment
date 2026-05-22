"""Locked prompts and API params for V0."""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
OUTPUTS_DIR = ROOT / "outputs"
TMP_DIR = OUTPUTS_DIR / "_tmp"

# Source logo (provided with the brief).
NIKE_LOGO_SRC = ROOT / "Nike Logos" / "004_001-nike-logos-swoosh-black.jpg"

OUT_V0 = OUTPUTS_DIR / "v0"

# ---------------------------------------------------------------------------
# Sora 2 API params (locked across runs for comparability)
# ---------------------------------------------------------------------------
SORA_MODEL = "sora-2"
SORA_SIZE = "1280x720"  # 16:9 landscape, both edges multiple of 16
SORA_SECONDS = "4"      # cheapest duration; ~$0.40/run

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
STYLE_DESCRIPTOR = (
    "1990s VHS commercial aesthetic: visible film grain, soft scan lines, "
    "slight chromatic aberration on edges, warm faded colors, mild motion blur, "
    "low-contrast retro television look"
)

# V0: Naive — logo described in text, single Sora 2 call.
PROMPT_V0 = (
    "A fashion model walks confidently down a sunlit city sidewalk, wearing "
    "red sneakers with a clearly visible white Nike swoosh logo on the side panel. "
    "Side-profile medium shot tracking the legs and feet at shoe-level. "
    "Slow cinematic pace, steady tracking motion. "
    f"{STYLE_DESCRIPTOR}."
)
