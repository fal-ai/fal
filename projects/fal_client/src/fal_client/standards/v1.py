"""Version 1 of the fal task standards.

The ``*Input`` TypedDicts document the standard fields. Model-specific fields go
in the same mapping next to them; the call checks every field against the
target's own schema before sending.
"""

from __future__ import annotations

from typing import Any, Literal, Mapping, Sequence, TypedDict

from fal_client.client import AsyncClient, SyncClient
from fal_client.standards import (
    ModelSpec,
    Standard,
    StandardResult,
    call,
    call_async,
)

TEXT_TO_IMAGE = Standard("text-to-image", 1, image_sizing=True)
EDIT_IMAGE = Standard("edit-image", 1, image_sizing=True)
TEXT_TO_VIDEO = Standard("text-to-video", 1, image_sizing=False)
REFERENCE_TO_VIDEO = Standard("reference-to-video", 1, image_sizing=False)

ImageSizePreset = Literal[
    "square_hd",
    "square",
    "portrait_4_3",
    "portrait_16_9",
    "landscape_4_3",
    "landscape_16_9",
]


class ImageSize(TypedDict):
    width: int
    height: int


class _Prompted(TypedDict):
    prompt: str


class TextToImageInput(_Prompted, total=False):
    num_images: int
    seed: int | None
    # One sizing profile. The call converts to the target's profile.
    image_size: ImageSize | ImageSizePreset
    aspect_ratio: str  # "W:H" or "auto"
    resolution: str  # "0.5K", "1K", "2K", "4K"


class EditImageInput(TextToImageInput, total=False):
    # One reference profile, whichever the target declares.
    image_url: str
    image_urls: list[str]


class TextToVideoInput(_Prompted, total=False):
    duration: int  # whole seconds; converted to the target's spelling, e.g. "8s"
    aspect_ratio: str
    resolution: Literal["480p", "720p", "1080p", "4k"]
    seed: int | None


class ReferenceToVideoInput(TextToVideoInput, total=False):
    reference_image_urls: list[str]
    reference_video_urls: list[str]
    reference_audio_urls: list[str]


def text_to_image(
    model: ModelSpec | Sequence[ModelSpec],
    input: Mapping[str, Any],
    *,
    client: SyncClient | None = None,
    **options: Any,
) -> StandardResult:
    return call(TEXT_TO_IMAGE, model, input, client=client, **options)


async def text_to_image_async(
    model: ModelSpec | Sequence[ModelSpec],
    input: Mapping[str, Any],
    *,
    client: AsyncClient | None = None,
    **options: Any,
) -> StandardResult:
    return await call_async(TEXT_TO_IMAGE, model, input, client=client, **options)


def edit_image(
    model: ModelSpec | Sequence[ModelSpec],
    input: Mapping[str, Any],
    *,
    client: SyncClient | None = None,
    **options: Any,
) -> StandardResult:
    return call(EDIT_IMAGE, model, input, client=client, **options)


async def edit_image_async(
    model: ModelSpec | Sequence[ModelSpec],
    input: Mapping[str, Any],
    *,
    client: AsyncClient | None = None,
    **options: Any,
) -> StandardResult:
    return await call_async(EDIT_IMAGE, model, input, client=client, **options)


def text_to_video(
    model: ModelSpec | Sequence[ModelSpec],
    input: Mapping[str, Any],
    *,
    client: SyncClient | None = None,
    **options: Any,
) -> StandardResult:
    return call(TEXT_TO_VIDEO, model, input, client=client, **options)


async def text_to_video_async(
    model: ModelSpec | Sequence[ModelSpec],
    input: Mapping[str, Any],
    *,
    client: AsyncClient | None = None,
    **options: Any,
) -> StandardResult:
    return await call_async(TEXT_TO_VIDEO, model, input, client=client, **options)


def reference_to_video(
    model: ModelSpec | Sequence[ModelSpec],
    input: Mapping[str, Any],
    *,
    client: SyncClient | None = None,
    **options: Any,
) -> StandardResult:
    return call(REFERENCE_TO_VIDEO, model, input, client=client, **options)


async def reference_to_video_async(
    model: ModelSpec | Sequence[ModelSpec],
    input: Mapping[str, Any],
    *,
    client: AsyncClient | None = None,
    **options: Any,
) -> StandardResult:
    return await call_async(
        REFERENCE_TO_VIDEO, model, input, client=client, **options
    )
