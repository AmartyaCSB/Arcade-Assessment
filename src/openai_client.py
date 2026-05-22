"""Reusable OpenAI helpers for Sora 2 video gen and gpt-image-1 image edit.

All API params come from src.config so V0/V1/V2 stay comparable.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from src.config import (
    GPT_IMAGE_FIDELITY,
    GPT_IMAGE_MODEL,
    GPT_IMAGE_SIZE,
    SORA_MODEL,
    SORA_SECONDS,
    SORA_SIZE,
)

_client: OpenAI | None = None


def get_client() -> OpenAI:
    """Lazy-init a singleton OpenAI client from OPENAI_API_KEY in .env."""
    global _client
    if _client is None:
        load_dotenv()
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY not set. Copy .env.example to .env and add your key."
            )
        _client = OpenAI(api_key=key)
    return _client


def generate_video(
    prompt: str,
    *,
    output_path: Path,
    input_reference: Path | None = None,
    model: str = SORA_MODEL,
    size: str = SORA_SIZE,
    seconds: str = SORA_SECONDS,
) -> Path:
    """Submit a Sora 2 job, poll until done, write the MP4 to output_path.

    If input_reference is provided, its image dimensions MUST match `size`.
    """
    client = get_client()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    kwargs: dict = {
        "prompt": prompt,
        "model": model,
        "size": size,
        "seconds": seconds,
        "poll_interval_ms": 5000,
    }

    ref_file = None
    try:
        if input_reference is not None:
            if not input_reference.exists():
                raise FileNotFoundError(f"input_reference not found: {input_reference}")
            ref_file = open(input_reference, "rb")
            kwargs["input_reference"] = ref_file

        video = client.videos.create_and_poll(**kwargs)
    finally:
        if ref_file is not None:
            ref_file.close()

    if video.status != "completed":
        err = getattr(video, "error", None)
        raise RuntimeError(f"Sora job {video.id} failed: status={video.status} error={err}")

    content = client.videos.download_content(video.id)
    content.write_to_file(str(output_path))
    return output_path


def generate_first_frame(
    prompt: str,
    *,
    output_path: Path,
    reference_image: Path,
    size: str = GPT_IMAGE_SIZE,
    fidelity: str = GPT_IMAGE_FIDELITY,
    model: str = GPT_IMAGE_MODEL,
) -> Path:
    """gpt-image-1 image edit using a reference image (the Nike logo)."""
    client = get_client()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not reference_image.exists():
        raise FileNotFoundError(f"reference_image not found: {reference_image}")

    with open(reference_image, "rb") as f:
        resp = client.images.edit(
            model=model,
            image=f,
            prompt=prompt,
            size=size,
            input_fidelity=fidelity,
        )

    b64 = resp.data[0].b64_json
    if b64 is None:
        raise RuntimeError("gpt-image-1 returned no b64_json payload.")
    output_path.write_bytes(base64.b64decode(b64))
    return output_path
