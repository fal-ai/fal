"""Typed generation results built from existing File fields and explicit metadata.

Upload through File.from_bytes() or File.from_path() first. Inherited upload
constructors cannot supply required media fields. Revisit those constructors if
media upload helpers become part of this API.
"""

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from fal.toolkit.image.image import ImageSizeInput

ASPECT_RATIO_PATTERN = r"^(\d+(\.\d+)?:\d+(\.\d+)?|auto)$"
IMAGE_RESOLUTION_PATTERN = r"^\d+(\.\d+)?K$"


class TextToImageInput(BaseModel):
    """text-to-image@1. Declare exactly one sizing profile on the subclass:
    `FalImageSizing` or `AspectRatioSizing`."""

    prompt: str
    num_images: int = Field(1, ge=1)
    seed: int | None = None


class FalImageSizing(BaseModel):
    image_size: ImageSizeInput = "square_hd"


class AspectRatioSizing(BaseModel):
    """`aspect_ratio` is `W:H` or `auto`. `resolution` is `<n>K`.
    Subclasses narrow both with a `Literal`; `1:1`, `16:9` and `9:16` must stay."""

    aspect_ratio: str = Field("1:1", pattern=ASPECT_RATIO_PATTERN)
    resolution: str | None = Field(None, pattern=IMAGE_RESOLUTION_PATTERN)


class EditImageInput(TextToImageInput):
    """edit-image@1. Declare exactly one reference profile on the subclass:
    `SingleImageReference` or `MultiImageReference`."""


class SingleImageReference(BaseModel):
    image_url: str


class MultiImageReference(BaseModel):
    image_urls: list[str]


class TextToVideoInput(BaseModel):
    """text-to-video@1. `duration` is whole seconds; subclasses narrow it with a
    `Literal` or `ge`/`le`. Sizing comes from `VideoSizing`."""

    prompt: str
    duration: int = Field(ge=1)
    seed: int | None = None


class VideoSizing(AspectRatioSizing):
    resolution: Literal["480p", "720p", "1080p", "4k"] | None = None


class ReferenceToVideoInput(TextToVideoInput):
    """reference-to-video@1. Prompts refer to items as @Image1, @Video1, @Audio1."""

    reference_image_urls: list[str] = []
    reference_video_urls: list[str] = []
    reference_audio_urls: list[str] = []

    @model_validator(mode="after")
    def _require_a_reference(self):
        if not (
            self.reference_image_urls
            or self.reference_video_urls
            or self.reference_audio_urls
        ):
            raise ValueError("set at least one reference list")
        return self


class ImageMedia(BaseModel):
    type: Literal["image"] = "image"
    width: int
    height: int


class VideoMedia(BaseModel):
    type: Literal["video"] = "video"
    width: int
    height: int
    duration: float
    fps: float


class AudioMedia(BaseModel):
    type: Literal["audio"] = "audio"
    duration: float
    sample_rate: int


Media = Annotated[ImageMedia | VideoMedia | AudioMedia, Field(discriminator="type")]


class GenerationOutput(BaseModel):
    media: list[Media]


@dataclass(frozen=True)
class Standard:
    name: str
    version: int
    input: type[BaseModel]
    output: type[BaseModel]

    @property
    def id(self) -> str:
        return f"{self.name}@{self.version}"


TEXT_TO_IMAGE_V1 = Standard("text-to-image", 1, TextToImageInput, GenerationOutput)
EDIT_IMAGE_V1 = Standard("edit-image", 1, EditImageInput, GenerationOutput)
TEXT_TO_VIDEO_V1 = Standard("text-to-video", 1, TextToVideoInput, GenerationOutput)
REFERENCE_TO_VIDEO_V1 = Standard(
    "reference-to-video", 1, ReferenceToVideoInput, GenerationOutput
)

STANDARDS: dict[str, Standard] = {
    standard.id: standard
    for standard in (
        TEXT_TO_IMAGE_V1,
        EDIT_IMAGE_V1,
        TEXT_TO_VIDEO_V1,
        REFERENCE_TO_VIDEO_V1,
    )
}
