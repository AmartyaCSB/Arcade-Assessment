"""Central config for prompts, API params, paths, and eval thresholds.

Locked once and reused across all runs so V0/V1/V2 results are comparable.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
OUTPUTS_DIR = ROOT / "outputs"
TMP_DIR = OUTPUTS_DIR / "_tmp"

# Source logo and its prepped (transparent-background) version.
NIKE_LOGO_SRC = ROOT / "Nike Logos" / "004_001-nike-logos-swoosh-black.jpg"
NIKE_LOGO_PNG = ASSETS_DIR / "nike_swoosh_transparent.png"

# Per-version output dirs.
OUT_V0 = OUTPUTS_DIR / "v0"
OUT_V1 = OUTPUTS_DIR / "v1"
OUT_V2 = OUTPUTS_DIR / "v2"

RESULTS_CSV = OUTPUTS_DIR / "results.csv"

# ---------------------------------------------------------------------------
# API params (locked across all runs for comparability)
# ---------------------------------------------------------------------------
SORA_MODEL = "sora-2"
SORA_SIZE = "1280x720"  # 16:9 landscape, both edges multiple of 16
SORA_SECONDS = "4"      # cheapest duration; ~$0.40/run

GPT_IMAGE_MODEL = "gpt-image-1"
GPT_IMAGE_SIZE = "1536x1024"  # closest 3:2; V1 center-crops to 16:9 before Sora
GPT_IMAGE_FIDELITY = "high"   # critical: preserves logo detail from reference

JUDGE_MODEL = "gpt-4o-2024-08-06"
JUDGE_TEMPERATURE = 0.0  # determinism within OpenAI's "best effort"

# ---------------------------------------------------------------------------
# Prompts (locked)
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

# V2: Clean-scene generation — NO logo mention. Logo composited in post.
PROMPT_V2 = (
    "A fashion model walks confidently down a sunlit city sidewalk, wearing "
    "plain solid-red sneakers with no markings. Side-profile medium shot "
    "tracking the legs and feet at shoe-level. The side panel of the shoe is "
    "clearly visible throughout. Slow cinematic pace, steady tracking motion. "
    f"{STYLE_DESCRIPTOR}."
)

# ---------------------------------------------------------------------------
# Evaluation thresholds
# ---------------------------------------------------------------------------
# Template matching: resize source to TEMPLATE_CANONICAL_WIDTH, then scales
# below map directly to in-frame logo widths in pixels.
TEMPLATE_CANONICAL_WIDTH = 120         # px (source is 2980 px wide)
TEMPLATE_MATCH_THRESHOLD = 0.65        # noise ~0.55, real swoosh ~0.80
# Mid-to-large scales only. Tiny templates find spurious matches in random
# shoelace/highlight curves; we limit to plausible in-frame logo widths.
TEMPLATE_MATCH_SCALES = [1.2, 1.7, 2.4, 3.2]  # ~145-385 px logo width

# Judge rubric: 4 dimensions x [0,1,2] -> sum in [0,8].
JUDGE_PASS_THRESHOLD = 6
JUDGE_SAMPLE_FRAMES = 5

# Reliability runs per version.
RUNS_PER_VERSION = 5

# ---------------------------------------------------------------------------
# V2 detection backend
# ---------------------------------------------------------------------------
# 'hsv'    - color-segmentation (free, fast, fails on red bg + off-frame shoes)
# 'gpt4o'  - GPT-4o vision bbox detection on sampled frames + interpolation
#            (~$0.13/clip; robust to bg colors and partial-frame shoes)
V2_DETECTION_BACKEND = "gpt4o"

GPT4O_DETECT_SAMPLE_EVERY = 5  # detect every Nth frame, interpolate between
