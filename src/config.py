"""Locked prompts and API params for V0 + V1."""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
OUTPUTS_DIR = ROOT / "outputs"
TMP_DIR = OUTPUTS_DIR / "_tmp"

# Source logo (provided with the brief) and its prepped transparent version.
NIKE_LOGO_SRC = ROOT / "Nike Logos" / "004_001-nike-logos-swoosh-black.jpg"
NIKE_LOGO_PNG = ASSETS_DIR / "nike_swoosh_transparent.png"

OUT_V0 = OUTPUTS_DIR / "v0"
OUT_V1 = OUTPUTS_DIR / "v1"

# ---------------------------------------------------------------------------
# API params (locked across runs for comparability)
# ---------------------------------------------------------------------------
SORA_MODEL = "sora-2"
SORA_SIZE = "1280x720"  # 16:9 landscape, both edges multiple of 16
SORA_SECONDS = "4"      # cheapest duration; ~$0.40/run

GPT_IMAGE_MODEL = "gpt-image-1"
GPT_IMAGE_SIZE = "1536x1024"  # closest 3:2; V1 center-crops to 16:9 before Sora
GPT_IMAGE_FIDELITY = "high"   # critical: preserves logo detail from reference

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

# V1a: gpt-image-1 first-frame prompt (logo injected via reference image, not prose).
PROMPT_V1_FIRST_FRAME = (
    "A close-up side-profile photograph of a person's lower legs and red sneakers "
    "walking on a sunlit city sidewalk. The right shoe is in the foreground, "
    "side panel of the shoe facing the camera. The Nike swoosh from the reference "
    "image appears prominently on the side of the shoe, white against red. "
    "Shoe-level medium-close shot. "
    f"{STYLE_DESCRIPTOR}."
)

# V1b: Sora 2 prompt when input_reference is the gpt-image-1 frame.
PROMPT_V1_ANIMATE = (
    "The person continues walking forward with smooth rhythmic steps. "
    "Camera tracks alongside at shoe level, matching the walking pace. "
    "Sneakers stay in clear view throughout. Steady cinematic motion. "
    f"{STYLE_DESCRIPTOR}, preserved consistently across all frames."
)
