"""Minimal HTTP boundary. Run with uvicorn src.pretrade.api:create_app --factory."""
from __future__ import annotations

import logging
import os
import uuid

import psycopg
from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .auth import JWTVerifier
from .domain import CheckError
from .repository import PostgresRepository
from .service import CheckService

logger = logging.getLogger(__name__)


def create_app(*, repository=None, verifier=None):
    repository = repository or PostgresRepository(os.environ["THESISBOARD_PRIVATE_DATABASE_URL"])
    verifier = verifier or JWTVerifier(os.environ["THESISBOARD_OIDC_ISSUER"], os.environ["THESISBOARD_OIDC_AUDIENCE"], os.environ["THESISBOARD_OIDC_JWKS_URL"])
    service = CheckService(repository)
    app = FastAPI(title="ThesisBoard private checks", version="2")

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex
        # Limit the actual bytes, including requests without Content-Length.
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > 131072:
                return JSONResponse({"error": {"code": "payload_too_large", "request_id": request.state.request_id}}, status_code=413)
        request._body = bytes(body)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["Cache-Control"] = "no-store"
        logger.info("request_completed", extra={"request_id": request.state.request_id, "status": response.status_code})
        return response

    @app.exception_handler(CheckError)
    async def check_error(request, exc):
        return JSONResponse({"error": {"code": exc.code, "message": str(exc), "fields": exc.fields,
                                       "request_id": request.state.request_id}}, status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Do not echo rejected private input or bearer tokens into diagnostics.
        return JSONResponse({"error": {"code": "invalid_request", "request_id": request.state.request_id,
                                       "fields": [{"field": ".".join(str(x) for x in item["loc"]), "message": item["msg"]} for item in exc.errors()]}}, status_code=422)

    @app.exception_handler(psycopg.Error)
    async def database_error(request, exc):
        logger.error("database_unavailable", extra={"request_id": request.state.request_id, "error_type": type(exc).__name__})
        return JSONResponse({"error": {"code": "storage_unavailable", "request_id": request.state.request_id}}, status_code=503)

    def principal(authorization: str | None = Header(default=None)):
        if not authorization or not authorization.startswith("Bearer "):
            raise CheckError("unauthorized", "Bearer token required", status=401)
        return verifier.verify(authorization[7:])

    @app.post("/checks")
    def submit(payload: dict, user=Depends(principal), idempotency_key: str = Header()):
        row, created = service.submit(user, idempotency_key, payload)
        return JSONResponse(row, status_code=201 if created else 200)

    @app.get("/checks")
    def history(limit: int = 25, cursor: str | None = None, user=Depends(principal)):
        return service.history(user, limit=limit, cursor=cursor)

    @app.get("/checks/{check_id}")
    def get(check_id: str, user=Depends(principal)):
        return service.get(user, check_id)

    @app.get("/checks/{check_id}/export")
    def export(check_id: str, user=Depends(principal)):
        return service.get(user, check_id)

    @app.post("/checks/{check_id}/events")
    def event(check_id: str, payload: dict, user=Depends(principal), idempotency_key: str = Header()):
        return service.append_event(user, check_id, idempotency_key, payload)

    @app.get("/legacy-records")
    def legacy(limit: int = 25, offset: int = 0, user=Depends(principal)):
        if not 1 <= limit <= 100 or offset < 0:
            raise CheckError("invalid_request", "Invalid page bounds")
        return repository.legacy(service.owner(user), limit, offset)

    return app
