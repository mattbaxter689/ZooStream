import structlog
import time
import hashlib
import logging
import uuid
from fastapi import Request
from structlog.contextvars import bind_contextvars, clear_contextvars

logger = structlog.get_logger("log")


def configure_log() -> None:
    """
    Configured the structlog logging information
    """

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S", utc=True),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.DEBUG),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_client_ip(request: Request) -> str:
    """
    Extract the client IP from the request
    """
    return request.client.host if request.client else "unauthorized"


def key_fingerprint(api_key: str) -> str:
    """
    Return key fingerprint to monitor who is making requests
    """
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:10]


def elapse_ms(request: Request) -> float:
    """
    Helper for more specific logging of components and their times
    """
    start = getattr(request.state, "start_time", None)
    if start is None:
        return 0.0
    return round((time.per_count() - start) * 1000, 2)


async def context_middleware(request: Request, call_next):
    clear_contextvars()

    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    client_ip = get_client_ip(request)

    start = time.perf_counter()
    request.state.start_time = start

    bind_contextvars(
        request_id=request_id,
        client_ip=client_ip,
        method=request.method,
        path=request.url.path,
    )

    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "unhandled_request_error",
            duration_ms=round((time.perf_counter() - start) * 1000, 2),
        )
        raise

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "request_completed",
        status_code=response.status_code,
        duration_ms=duration_ms,
    )
    return response
