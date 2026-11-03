"""Typed calls against the fal task standards (text-to-image@1 and friends).

Import a version explicitly, for example ``from fal_client.standards import v1``.
Each call takes one model id or an ordered list of candidates, translates the
standard body into the target's own schema, checks it against the target's
OpenAPI document before sending, and falls through the list on server-side
failures. The wire format stays the endpoint's flat JSON body.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence, Union

import httpx

import fal_client
from fal_client.client import (
    AnyJSON,
    AsyncClient,
    FalClientError,
    FalClientHTTPError,
    FalClientTimeoutError,
    SyncClient,
)

OPENAPI_URL = "https://fal.ai/api/openapi/queue/openapi.json?endpoint_id={endpoint_id}"
STANDARD_HEADER = "X-Fal-Standard"

ModelSpec = Union[str, Mapping[str, Any]]
"""A model id, or ``{"id": model_id, "input": {...}}`` with fields for that model only."""


class StandardError(FalClientError):
    pass


@dataclass(frozen=True)
class Standard:
    name: str
    version: int
    image_sizing: bool
    """Whether the body may carry image sizing that needs profile translation
    (``image_size`` on fal-hosted apps, ``aspect_ratio`` + ``resolution`` on partners)."""

    @property
    def id(self) -> str:
        return f"{self.name}@{self.version}"


@dataclass
class Attempt:
    model: str
    error: Exception


@dataclass
class StandardResult:
    model: str
    data: AnyJSON
    attempts: list[Attempt] = field(default_factory=list)
    """Candidates that failed before ``model`` answered."""

    @property
    def media(self) -> list[AnyJSON]:
        return self.data.get("media", [])


@dataclass(frozen=True)
class EndpointSchema:
    properties: Mapping[str, Any]
    required: frozenset[str]
    components: Mapping[str, Any]

    def enum_values(self, name: str) -> set[str] | None:
        values = _collect_enum(self.properties[name], self.components)
        return values or None


_schema_cache: dict[str, EndpointSchema] = {}


def _parse_openapi(model: str, spec: Mapping[str, Any]) -> EndpointSchema:
    try:
        body = spec["paths"][f"/{model}"]["post"]["requestBody"]
        schema = body["content"]["application/json"]["schema"]
    except KeyError:
        raise StandardError(f"{model}: OpenAPI document has no JSON request body")
    components = spec.get("components", {}).get("schemas", {})
    schema = _resolve_ref(schema, components)
    return EndpointSchema(
        properties=schema.get("properties", {}),
        required=frozenset(schema.get("required", ())),
        components=components,
    )


def _resolve_ref(schema: Mapping[str, Any], components: Mapping[str, Any]) -> Any:
    while "$ref" in schema:
        schema = components[schema["$ref"].rsplit("/", 1)[1]]
    return schema


def _collect_enum(schema: Mapping[str, Any], components: Mapping[str, Any]) -> set:
    schema = _resolve_ref(schema, components)
    values: set = set(schema.get("enum", ()))
    if "const" in schema:
        values.add(schema["const"])
    for option in [*schema.get("anyOf", ()), *schema.get("oneOf", ())]:
        values |= _collect_enum(option, components)
    return values


def _accepts_object(schema: Mapping[str, Any], components: Mapping[str, Any]) -> bool:
    schema = _resolve_ref(schema, components)
    if schema.get("type") == "object" or "properties" in schema:
        return True
    return any(
        _accepts_object(option, components)
        for option in [*schema.get("anyOf", ()), *schema.get("oneOf", ())]
    )


def fetch_schema(model: str) -> EndpointSchema:
    if model not in _schema_cache:
        response = httpx.get(OPENAPI_URL.format(endpoint_id=model))
        _schema_cache[model] = _schema_from_response(model, response)
    return _schema_cache[model]


async def fetch_schema_async(model: str) -> EndpointSchema:
    if model not in _schema_cache:
        async with httpx.AsyncClient() as http:
            response = await http.get(OPENAPI_URL.format(endpoint_id=model))
        _schema_cache[model] = _schema_from_response(model, response)
    return _schema_cache[model]


def _schema_from_response(model: str, response: httpx.Response) -> EndpointSchema:
    if response.status_code == 404:
        raise StandardError(f"{model}: no such endpoint")
    response.raise_for_status()
    return _parse_openapi(model, response.json())


# Presets fal-hosted apps accept for ``image_size``; used when the ratio matches
# exactly and no resolution was requested.
_RATIO_TO_PRESET = {
    "1:1": "square_hd",
    "4:3": "landscape_4_3",
    "3:4": "portrait_4_3",
    "16:9": "landscape_16_9",
    "9:16": "portrait_16_9",
}
_PRESET_TO_RATIO = {preset: ratio for ratio, preset in _RATIO_TO_PRESET.items()}
_PRESET_TO_RATIO["square"] = "1:1"
_RESOLUTION_LONG_SIDE = {"0.5K": 512, "1K": 1024, "2K": 2048, "4K": 4096}


def _ratio_to_size(aspect_ratio: str, resolution: str | None) -> dict[str, int]:
    if aspect_ratio == "auto":
        raise StandardError("aspect_ratio 'auto' has no image_size equivalent")
    long_side = 1024
    if resolution is not None:
        if resolution.upper() not in _RESOLUTION_LONG_SIDE:
            raise StandardError(
                f"resolution {resolution!r} has no image_size equivalent. "
                f"Accepted: {sorted(_RESOLUTION_LONG_SIDE)}"
            )
        long_side = _RESOLUTION_LONG_SIDE[resolution.upper()]
    w, h = (float(part) for part in aspect_ratio.split(":"))
    scale = long_side / max(w, h)
    return {
        "width": int(round(w * scale / 16)) * 16,
        "height": int(round(h * scale / 16)) * 16,
    }


def _size_to_ratio(image_size: Any) -> str:
    if isinstance(image_size, str):
        if image_size not in _PRESET_TO_RATIO:
            raise StandardError(
                f"unknown image_size preset {image_size!r}. "
                f"Accepted: {sorted(_PRESET_TO_RATIO)}"
            )
        return _PRESET_TO_RATIO[image_size]
    width, height = int(image_size["width"]), int(image_size["height"])
    divisor = math.gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def translate_image_sizing(body: dict[str, Any], schema: EndpointSchema) -> None:
    """Move the body's sizing onto the profile the target declares."""
    if "aspect_ratio" in body and "aspect_ratio" not in schema.properties:
        if "image_size" not in schema.properties:
            return
        aspect_ratio = body.pop("aspect_ratio")
        resolution = body.pop("resolution", None)
        preset = _RATIO_TO_PRESET.get(aspect_ratio)
        if preset is not None and resolution in (None, "1K"):
            body["image_size"] = preset
        elif _accepts_object(schema.properties["image_size"], schema.components):
            body["image_size"] = _ratio_to_size(aspect_ratio, resolution)
        else:
            raise StandardError(
                f"aspect_ratio {aspect_ratio!r} has no image_size preset and the "
                "target only accepts presets"
            )
    elif "image_size" in body and "image_size" not in schema.properties:
        if "aspect_ratio" in schema.properties:
            body["aspect_ratio"] = _size_to_ratio(body.pop("image_size"))


def translate_duration(body: dict[str, Any], schema: EndpointSchema) -> None:
    """Partner video endpoints often type `duration` as a string enum such as
    "5" or "8s". Pick the spelling the target declares for the requested seconds."""
    seconds = body.get("duration")
    if not isinstance(seconds, int) or "duration" not in schema.properties:
        return
    allowed = schema.enum_values("duration")
    if allowed is None or seconds in allowed:
        return
    for spelling in (str(seconds), f"{seconds}s"):
        if spelling in allowed:
            body["duration"] = spelling
            return


def build_body(
    standard: Standard, model: str, schema: EndpointSchema, body: dict[str, Any]
) -> dict[str, Any]:
    if standard.image_sizing:
        translate_image_sizing(body, schema)
    else:
        translate_duration(body, schema)

    unknown = sorted(set(body) - set(schema.properties))
    if unknown:
        raise StandardError(
            f"{model} does not accept {unknown}. "
            f"Accepted fields: {sorted(schema.properties)}"
        )
    missing = sorted(schema.required - set(body))
    if missing:
        raise StandardError(f"{model} requires {missing}")
    for name, value in body.items():
        if not isinstance(value, (str, int, float)):
            continue
        allowed = schema.enum_values(name)
        if allowed is not None and value not in allowed:
            raise StandardError(
                f"{model} does not accept {name}={value!r}. Accepted: {sorted(allowed)}"
            )
    return body


def _candidates(
    model: ModelSpec | Sequence[ModelSpec], shared: Mapping[str, Any]
) -> list[tuple[str, dict[str, Any]]]:
    specs = [model] if isinstance(model, (str, Mapping)) else list(model)
    if not specs:
        raise StandardError("model list is empty")
    out = []
    for spec in specs:
        if isinstance(spec, str):
            out.append((spec, dict(shared)))
        else:
            out.append((spec["id"], {**shared, **spec.get("input", {})}))
    return out


def _is_fallback_error(error: Exception) -> bool:
    if isinstance(error, FalClientHTTPError):
        return error.status_code >= 500
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code >= 500
    return isinstance(error, (FalClientTimeoutError, httpx.TransportError))


def _exhausted(attempts: list[Attempt]) -> StandardError:
    summary = "; ".join(f"{a.model}: {a.error}" for a in attempts)
    return StandardError(f"all candidates failed: {summary}")


def call(
    standard: Standard,
    model: ModelSpec | Sequence[ModelSpec],
    input: Mapping[str, Any],
    *,
    client: SyncClient | None = None,
    **options: Any,
) -> StandardResult:
    client = client or fal_client.sync_client
    headers = {**options.pop("headers", {}), STANDARD_HEADER: standard.id}
    attempts: list[Attempt] = []
    for model_id, body in _candidates(model, input):
        try:
            body = build_body(standard, model_id, fetch_schema(model_id), body)
            data = client.subscribe(model_id, body, headers=headers, **options)
        except Exception as error:
            if not _is_fallback_error(error):
                raise
            attempts.append(Attempt(model_id, error))
            continue
        return StandardResult(model_id, data, attempts)
    raise _exhausted(attempts) from attempts[-1].error


async def call_async(
    standard: Standard,
    model: ModelSpec | Sequence[ModelSpec],
    input: Mapping[str, Any],
    *,
    client: AsyncClient | None = None,
    **options: Any,
) -> StandardResult:
    client = client or fal_client.async_client
    headers = {**options.pop("headers", {}), STANDARD_HEADER: standard.id}
    attempts: list[Attempt] = []
    for model_id, body in _candidates(model, input):
        try:
            schema = await fetch_schema_async(model_id)
            body = build_body(standard, model_id, schema, body)
            data = await client.subscribe(model_id, body, headers=headers, **options)
        except Exception as error:
            if not _is_fallback_error(error):
                raise
            attempts.append(Attempt(model_id, error))
            continue
        return StandardResult(model_id, data, attempts)
    raise _exhausted(attempts) from attempts[-1].error
