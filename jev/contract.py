"""The Jev wire contract: request schema, request rules and error bodies.

Sources, in order of authority:
  1. TypeSafe's OpenAPI document (api.typesafe.ai/openapi.json, "TypeSafe" 0.2.0) and docs.
  2. What the live API answers to unauthenticated requests (error bodies, check order,
     the request-id header).
  3. For the few error bodies only an authenticated caller sees (unknown model, unknown
     question type), what an independent clone recorded from the live API.
Anything not covered by those is marked "our choice" below.
"""
from __future__ import annotations

import gzip
import io
import json
import math
import zlib
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

# ---- models (docs: Models)
MODELS = {
    "jev-1.14.0": {"release_date": "2026-10-14"},
    "jev-1.13.0": {"release_date": "2026-09-15"},
}
ALIASES = {"jev-latest": "jev-1.14.0", "jev-preview": "jev-1.14.0"}
LISTED = [   # GET /v1/models "currently lists the aliases"; description wording is our choice
    {"name": "jev-latest", "description": "General-purpose system one model.", "release_date": "2026-10-14"},
    {"name": "jev-preview", "description": "General-purpose system one model, most recent release.", "release_date": "2026-10-14"},
]

# ---- limits (docs: Request rules, Models)
MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_NESTING = 64
MAX_ZSTD_WINDOW = 8 * 1024 * 1024
PER_REQUEST_CONTEXT, PER_QUESTION_CONTEXT, LONG_CONTEXT = 64_000, 32_000, 262_000
PREVIEW_CHARS = 200          # "Text preview of the rejected input. May be shortened with …" — the length is our choice

# ---- schema (mirrors the OpenAPI components)
Content = Union[str, dict[str, Any], list[Any]]


class NoulCriteria(BaseModel):
    true: Content | None = None
    false: Content | None = None


class NoulQuestion(BaseModel):
    type: Literal["noul"]
    instructions: Content | None = None
    criteria: NoulCriteria | None = None


class ChoiceQuestion(BaseModel):
    type: Literal["choice"]
    instructions: Content | None = None
    criteria: dict[str, Content | None] = Field(min_length=1, max_length=255)


class ScoreQuestion(BaseModel):
    type: Literal["score"]
    instructions: Content | None = None
    criteria: list[Content] = Field(min_length=1, max_length=10)


class BoxQuestion(BaseModel):
    type: Literal["box"]
    instructions: Content | None = None


class Asset(BaseModel):
    type: Literal["image"] = "image"
    format: Literal["png", "jpg", "jpeg"] | None = None
    data_base64: str | None = None
    part: str | None = None


Question = Annotated[Union[NoulQuestion, ChoiceQuestion, ScoreQuestion, BoxQuestion], Field(discriminator="type")]


class SystemOneRequest(BaseModel):
    model: str
    state: Content
    questions: dict[str, Question] = Field(min_length=1)
    assets: dict[str, Asset] | None = Field(default=None, min_length=1)


_REQUEST = TypeAdapter(SystemOneRequest)


# ---- errors
class ApiError(Exception):
    def __init__(self, status: int, body: Any, headers: dict | None = None):
        self.status, self.body, self.headers = status, body, headers or {}


def typed_error(status: int, error_type: str, message: str) -> ApiError:
    """{"detail": {"error_type", "message"}} — the shape of Jev's auth and usage errors."""
    return ApiError(status, {"detail": {"error_type": error_type, "message": message}})


NO_KEY = (403, "authentication_error", "Must supply an API key! Check your request and try again.")
BAD_KEY = (401, "authentication_error", "Cannot authenticate with the server. Please check your API key and try again.")


def preview(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "…"


# ---- body decoding (request rules)
def decode_body(raw: bytes, content_encoding: str | None) -> bytes:
    """Undo at most one compression layer; enforce the 32 MiB limit on both forms."""
    if len(raw) > MAX_BODY_BYTES:
        raise ApiError(413, {"detail": "Request body is too large."})
    enc = (content_encoding or "").strip().lower()
    if enc in ("", "identity"):
        return raw
    if "," in enc or enc not in ("gzip", "x-gzip", "zstd"):
        raise ApiError(415, {"detail": "Unsupported Content-Encoding."})
    try:
        if enc == "zstd":
            import zstandard

            reader = zstandard.ZstdDecompressor(max_window_size=MAX_ZSTD_WINDOW).stream_reader(io.BytesIO(raw))
            out = reader.read(MAX_BODY_BYTES + 1)
        else:
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            out = d.decompress(raw, MAX_BODY_BYTES + 1)
            if not d.eof and len(out) <= MAX_BODY_BYTES:
                raise ValueError("truncated gzip stream")
    except ApiError:
        raise
    except Exception:
        raise ApiError(400, {"detail": "Malformed compressed request body."}) from None
    if len(out) > MAX_BODY_BYTES:
        raise ApiError(413, {"detail": "Request body is too large."})
    return out


class _NotFinite(ValueError):
    pass


def _reject_constant(name):
    raise _NotFinite(name)


def _finite_float(text):
    v = float(text)
    if not math.isfinite(v):
        raise _NotFinite(text)
    return v


def parse_json(body: bytes) -> Any:
    """UTF-8 JSON without a BOM, finite numbers only.  Malformed JSON is a 422 in FastAPI's
    own shape (observed live); the request rules are 400s (docs)."""
    if body.startswith(b"\xef\xbb\xbf"):
        raise ApiError(400, {"detail": "Request body must be UTF-8 JSON without a byte order mark."})
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        raise ApiError(400, {"detail": "Request body must be valid UTF-8."}) from None
    try:
        return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)
    except _NotFinite:
        raise ApiError(400, {"detail": "Numbers must be finite."}) from None
    except RecursionError:
        raise ApiError(400, {"detail": f"Content is nested deeper than {MAX_NESTING} levels."}) from None
    except json.JSONDecodeError as e:
        raise ApiError(422, {"detail": [{"type": "json_invalid", "loc": ["body", e.pos], "msg": "JSON decode error",
                                         "input": "{}", "ctx": {"error": e.msg}}]}) from None


def depth(v: Any) -> int:
    """Nested levels of objects and arrays (a scalar is 0), without recursion."""
    best, stack = 0, [(v, 0)]
    while stack:
        x, d = stack.pop()
        if isinstance(x, dict):
            best = max(best, d + 1)
            stack.extend((y, d + 1) for y in x.values())
        elif isinstance(x, list):
            best = max(best, d + 1)
            stack.extend((y, d + 1) for y in x)
    return best


def check_nesting(body: Any) -> None:
    """At most 64 nested levels in each of state, instructions and criteria."""
    if not isinstance(body, dict):
        return
    parts = [body.get("state")]
    qs = body.get("questions")
    if isinstance(qs, dict):
        for q in qs.values():
            if isinstance(q, dict):
                parts += [q.get("instructions"), q.get("criteria")]
    if any(depth(p) > MAX_NESTING for p in parts):
        raise ApiError(400, {"detail": f"Content is nested deeper than {MAX_NESTING} levels."})


def validate(body: Any) -> SystemOneRequest:
    """Schema validation in FastAPI's 422 shape, with `input` as a text preview."""
    try:
        return _REQUEST.validate_python(body)
    except ValidationError as e:
        errors = e.errors(include_url=False)
        if any(err["type"] == "union_tag_invalid" for err in errors):
            raise typed_error(400, "api_usage_error", "Invalid request.") from None   # unknown question type
        out = []
        for err in errors:
            item = {"type": err["type"], "loc": ["body", *err["loc"]], "msg": err["msg"], "input": preview(err.get("input"))}
            if "ctx" in err:
                item["ctx"] = {k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v)) for k, v in err["ctx"].items()}
            out.append(item)
        raise ApiError(422, {"detail": out}) from None


def resolve_model(name: str) -> str:
    """Alias or versioned ID -> the versioned ID reported in the response."""
    if name in MODELS:
        return name
    if name in ALIASES:
        return ALIASES[name]
    raise typed_error(400, "api_usage_error", f"Unknown model: {name}")


def truthy(header: str | None) -> bool:
    return (header or "").strip().lower() == "true"
