from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from devquery_ai.api.routes import router
from devquery_ai.config.logging import configure_logging
from devquery_ai.config.settings import get_settings
from devquery_ai.exceptions import ConfigurationError, ProviderError, VectorStoreError
from devquery_ai.observability import configure_langsmith

settings = get_settings()
configure_logging(settings.log_level)
configure_langsmith(settings)

app = FastAPI(
    title=settings.app_name,
    description="Source-grounded technical documentation assistant",
    version="0.1.0",
)

app.include_router(router)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content=jsonable_encoder({"error": "validation_error", "message": "Invalid request", "details": exc.errors()}),
    )


@app.exception_handler(ProviderError)
async def provider_exception_handler(request: Request, exc: ProviderError):
    return JSONResponse(
        status_code=502,
        content=jsonable_encoder({"error": "provider_error", "message": str(exc)}),
    )


@app.exception_handler(VectorStoreError)
async def retrieval_exception_handler(request: Request, exc: VectorStoreError):
    return JSONResponse(
        status_code=503,
        content=jsonable_encoder({"error": "retrieval_error", "message": str(exc)}),
    )


@app.exception_handler(ConfigurationError)
async def configuration_exception_handler(request: Request, exc: ConfigurationError):
    return JSONResponse(
        status_code=503,
        content=jsonable_encoder({"error": "configuration_error", "message": str(exc)}),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    del request
    if isinstance(exc.detail, dict):
        detail = exc.detail
    else:
        detail = {"message": str(exc.detail)}
    content = {
        "error": detail.get("error", "http_error"),
        "message": detail.get("message", str(exc.detail)),
    }
    if "details" in detail:
        content["details"] = detail["details"]
    return JSONResponse(status_code=exc.status_code, content=jsonable_encoder(content))
