"""HTTP server speaking Jev's API (POST /v1/systemone, GET /v1/models).

    python -m jev.server --port 8000        # serves checkpoints/jev-repro-0.8b

Check order, as observed on the live API: the body is read and parsed as JSON first
(malformed JSON is a 422 even without a key), then the key is checked (403 without one,
401 with a wrong one), then the request is validated.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import secrets
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import contract, readout, usage
from .contract import ApiError, typed_error
from .engine import Engine, Overloaded, TooLong
from .model import render


def _question_text(q: dict) -> str:
    parts = [render(q.get("instructions"))]
    c = q.get("criteria")
    if isinstance(c, dict):
        parts += [f"{k}: {render(v)}" for k, v in c.items()]
    elif isinstance(c, list):
        parts += [render(v) for v in c]
    return "\n".join(parts)


def create_app(engine: Engine, api_keys: set[str] | None = None) -> FastAPI:
    """api_keys: the accepted keys; None accepts any non-empty key (local use)."""
    app = FastAPI(title="TypeSafe", version="0.2.0", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        response = await call_next(request)
        response.headers["x-typesafe-request-id"] = "req_" + secrets.token_hex(16)
        return response

    @app.exception_handler(ApiError)
    async def api_error(_: Request, e: ApiError):
        return JSONResponse(e.body, status_code=e.status, headers=e.headers)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, e: StarletteHTTPException):
        return JSONResponse({"detail": e.detail}, status_code=e.status_code)

    def authenticate(request: Request) -> None:
        scheme, _, key = (request.headers.get("authorization") or "").partition(" ")
        if scheme.lower() != "bearer" or not key.strip():
            raise typed_error(*contract.NO_KEY)
        if api_keys is not None and not any(secrets.compare_digest(key.strip(), k) for k in api_keys):
            raise typed_error(*contract.BAD_KEY)

    @app.get("/v1/models")
    async def models(request: Request):
        authenticate(request)
        return {"models": contract.LISTED}

    @app.post("/v1/systemone")
    async def systemone(request: Request):
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > contract.MAX_BODY_BYTES:
            raise ApiError(413, {"detail": "Request body is too large."})
        raw = bytearray()
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > contract.MAX_BODY_BYTES:
                raise ApiError(413, {"detail": "Request body is too large."})
        body = contract.parse_json(contract.decode_body(bytes(raw), request.headers.get("content-encoding")))
        authenticate(request)
        contract.check_nesting(body)
        req = contract.validate(body)
        model = contract.resolve_model(req.model)

        questions: dict[str, dict] = body["questions"]            # as sent: ids and option order preserved
        if req.assets or any(q.type == "box" for q in req.questions.values()):
            if not contract.truthy(request.headers.get("typesafe-danger-zone-images")):
                raise typed_error(400, "api_usage_error", "Requests with images must send the header TypeSafe-Danger-Zone-Images: true.")
            # Images and Box need a vision model; this reproduction is text-only and says so instead of guessing.
            raise typed_error(400, "api_usage_error", "Images and box questions are not supported by this server.")

        # context limits (docs: Models): state + all questions, and state + any one question
        long = contract.truthy(request.headers.get("typesafe-danger-zone-long-context"))
        per_request, per_question = (contract.LONG_CONTEXT,) * 2 if long else (contract.PER_REQUEST_CONTEXT, contract.PER_QUESTION_CONTEXT)
        state_tokens = engine.count(render(body["state"]))
        q_tokens = [engine.count(_question_text(q)) for q in questions.values()]
        if state_tokens + sum(q_tokens) > per_request or state_tokens + max(q_tokens) > per_question:
            raise typed_error(400, "max_tokens_exceeded", "The request is longer than the model's context length.")
        try:
            raw_answers = await asyncio.to_thread(engine.answer, body["state"], questions)
        except TooLong:
            raise typed_error(400, "max_tokens_exceeded", "The request is longer than the model's context length.") from None
        except Overloaded:   # 529: "temporarily overloaded, retry after a short delay"; the body's wording is our choice
            raise typed_error(529, "overloaded_error", "Overloaded. Please retry after a short delay.") from None
        answers = {qid: readout.answer_for(q, raw_answers[qid]) for qid, q in questions.items()}
        return {"model": model, "answers": answers,
                "usage": usage.estimate(model, body["state"], questions, answers, engine.count)}

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("JEV_BASE", "models/Qwen3.5-0.8B-Base"))
    ap.add_argument("--checkpoint", default=os.environ.get("JEV_CHECKPOINT", "checkpoints/jev-repro-0.8b"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-fraction", type=float, default=0.38, help="hard cap on this process's share of GPU memory")
    args = ap.parse_args()
    import uvicorn

    from .engine import TorchEngine

    keys = {k for k in os.environ.get("JEV_API_KEYS", "").split(",") if k} or None
    uvicorn.run(create_app(TorchEngine(args.base, args.checkpoint, device=args.device, gpu_fraction=args.gpu_fraction), keys), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
