from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, HTTPException, Request, status, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
import structlog
from structlog.contextvars import bind_contextvars
import uvicorn

from src.database import ping
from src.config import get_settings
from src.migrations import run_migrations
from src.model_service import ModelNotReadyError, ModelService
from src.schemas import (
    ApiKeyRecord,
    ErrorResponse,
    GenerationRequest,
    GenerationResponse,
    HealthResponse,
)
from src.security import require_api_key
from src.logs import configure_log, context_middleware, key_fingerprint

LIMIT = "5/minute"

# Create the logger and configure app settings
configure_log()
logger = structlog.get_logger("main")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Bring database schema up to date
    applied = run_migrations()
    logger.info(f"Migrations applied in startup: {applied}")

    # Load the model and keep it in memory for app lifetime
    service = ModelService(settings)
    service.load()
    app.state.model_service = service

    yield

    app.state.model_service = None


limiter = Limiter(key_func=get_remote_address, headers_enabled=True)
app = FastAPI(title="ZooStream Serving API", version="1.0.0", lifespan=lifespan)
app.state.limiter = limiter


# Create a friendly rate limit exception
@app.exception_handler(RateLimitExceeded)
async def too_many_requests(request: Request, exc: RateLimitExceeded):
    response = JSONResponse(
        status_code=429,
        content={
            "error": "slow_down",
            "message": "The model is served via CPU inference. Slow down, and try again soon",
            "limit": str(exc.detail),
        },
    )

    # attached the Retry-After and X-RateLimit-* headers
    return request.app.state.limiter._inject_headers(
        response, request.state.view_rate_limit
    )


@app.middleware("http")
async def logging_context_middleware(request: Request, call_next):
    response = await context_middleware(request, call_next)

    return response


origins = settings.cors_origin_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials="*" not in origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health(request: Request) -> HealthResponse:
    service: ModelService | None = getattr(request.app.state, "model_service", None)
    return HealthResponse(
        status="ok",
        model_loaded=bool(service and service.is_loaded),
        database_ok=await run_in_threadpool(ping),
    )


@app.post(
    "/v1/logs/generate",
    response_model=GenerationResponse,
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["inference"],
)
@limiter.limit(LIMIT)
async def generate(
    payload: GenerationRequest,
    request: Request,
    response: Response,
    api_key: ApiKeyRecord = Depends(require_api_key),
) -> GenerationResponse:
    """
    Generate a window of synthetic ZooKeeper log lines
    """
    bind_contextvars(key_fingerprint=key_fingerprint(api_key))
    logger.info("request_payload", payload=payload.model_dump())

    service: ModelService = request.app.state.model_service

    try:
        async with service.semaphore:
            return await run_in_threadpool(service.generate, payload)
    except ModelNotReadyError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)) from e


if __name__ == "__main__":
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
