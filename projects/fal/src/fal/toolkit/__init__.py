from __future__ import annotations

from fal.toolkit.audio.audio import Audio, AudioField
from fal.toolkit.compilation import (
    get_gpu_type,
    load_inductor_cache,
    sync_inductor_cache,
    synchronized_inductor_cache,
)
from fal.toolkit.constraints import (
    ImageSizeConstraints,
    ImageValidationConfig,
    ImageValidationOptions,
    VideoNormalizationConfig,
    VideoValidationConfig,
    VideoValidationOptions,
    to_xfal,
)
from fal.toolkit.exceptions import (
    FalTookitException,
    FileUploadException,
    KVStoreException,
)
from fal.toolkit.file import CompressedFile, File, FileField
from fal.toolkit.image.image import (
    Image,
    ImageField,
    ImageSizeField,
    ImageSizeInput,
    get_image_size,
)
from fal.toolkit.kv import KVStore
from fal.toolkit.pydantic import FalBaseModel, Field, Hidden
from fal.toolkit.schemas import (
    EDIT_IMAGE_V1,
    REFERENCE_TO_VIDEO_V1,
    STANDARDS,
    TEXT_TO_IMAGE_V1,
    TEXT_TO_VIDEO_V1,
    AspectRatioSizing,
    AudioMedia,
    EditImageInput,
    FalImageSizing,
    GenerationOutput,
    ImageMedia,
    Media,
    MultiImageReference,
    ReferenceToVideoInput,
    SingleImageReference,
    Standard,
    TextToImageInput,
    TextToVideoInput,
    VideoMedia,
    VideoSizing,
)
from fal.toolkit.utils import (
    FAL_MODEL_WEIGHTS_DIR,
    FAL_PERSISTENT_DIR,
    FAL_REPOSITORY_DIR,
    clone_repository,
    download_file,
    download_model_weights,
)
from fal.toolkit.utils.download_utils import DownloadError
from fal.toolkit.video.video import Video, VideoField

__all__ = [
    # Classes
    "AspectRatioSizing",
    "Audio",
    "AudioField",
    "AudioMedia",
    "CompressedFile",
    "EditImageInput",
    "FalBaseModel",
    "FalImageSizing",
    "File",
    "FileField",
    "GenerationOutput",
    "Image",
    "ImageField",
    "ImageMedia",
    "ImageSizeConstraints",
    "ImageSizeField",
    "ImageSizeInput",
    "ImageValidationConfig",
    "ImageValidationOptions",
    "to_xfal",
    "KVStore",
    "Media",
    "MultiImageReference",
    "ReferenceToVideoInput",
    "SingleImageReference",
    "Standard",
    "TextToImageInput",
    "TextToVideoInput",
    "Video",
    "VideoField",
    "VideoMedia",
    "VideoNormalizationConfig",
    "VideoSizing",
    "VideoValidationConfig",
    "VideoValidationOptions",
    # Pydantic utilities
    "Field",
    "Hidden",
    # Functions
    "get_image_size",
    "clone_repository",
    "download_file",
    "download_model_weights",
    "get_gpu_type",
    "load_inductor_cache",
    "sync_inductor_cache",
    "synchronized_inductor_cache",
    # Constants
    "FAL_MODEL_WEIGHTS_DIR",
    "FAL_PERSISTENT_DIR",
    "FAL_REPOSITORY_DIR",
    "EDIT_IMAGE_V1",
    "REFERENCE_TO_VIDEO_V1",
    "STANDARDS",
    "TEXT_TO_IMAGE_V1",
    "TEXT_TO_VIDEO_V1",
    # Exceptions
    "FalTookitException",
    "FileUploadException",
    "KVStoreException",
    "DownloadError",
]
