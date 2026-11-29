"""FastAPI application entrypoint for the AI-Powered Multi-Platform Prospect Discovery API."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.schemas import ErrorResponse, ProspectRequest, ProspectResponse
from app.services.llm_service import LLMServiceError
from app.services.prospect_service import (
    InvalidQueryError,
    ProspectDiscoveryService,
    create_prospect_service,
)


def _configure_logging(level_name: str) -> None:
    """Configure root application logging format and level."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def create_app(
    settings: Settings | None = None,
    prospect_service: ProspectDiscoveryService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    _configure_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        service = prospect_service or create_prospect_service(resolved_settings)
        application.state.prospect_service = service
        application.state.owns_service = prospect_service is None
        try:
            yield
        finally:
            if application.state.owns_service:
                await service.close()

    application = FastAPI(
        title="AI-Powered Multi-Platform Prospect Discovery API",
        description=(
            "Discovers, enriches, consolidates, and verifies relevant public prospects "
            "across Google, LinkedIn, X, YouTube, Instagram, Facebook, Threads, WhatsApp, and Email."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        detail = "; ".join(err.get("msg", "Invalid input") for err in errors) if errors else "Invalid request payload."
        payload = ErrorResponse(
            success=False,
            error="validation_error",
            detail=detail,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=payload.model_dump(),
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logging.getLogger(__name__).exception("Unhandled exception: %s", exc)
        payload = ErrorResponse(
            success=False,
            error="internal_error",
            detail="An unexpected server error occurred.",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    @application.get("/", tags=["Health"])
    async def root() -> dict[str, str]:
        """Return API overview and documentation links for the live demo root URL."""
        return {
            "service": "AI-Powered Multi-Platform Prospect Discovery API",
            "status": "ok",
            "docs": "/docs",
            "health": "/health",
            "endpoint": "POST /prospect-discovery",
        }

    @application.get("/health", tags=["Health"])
    async def health_check(request: Request) -> dict[str, object]:
        """Return service health and active configuration status."""
        service: ProspectDiscoveryService = request.app.state.prospect_service
        provider = resolved_settings.llm_provider.strip().lower()
        if provider == "openai":
            primary_model = resolved_settings.openai_primary_model
            fallback_model = resolved_settings.openai_fallback_model
        else:
            primary_model = resolved_settings.gemini_primary_model
            fallback_model = resolved_settings.gemini_fallback_model
        return {
            "status": "ok",
            "service": "ai-prospect-discovery",
            "llm_provider": provider,
            "primary_model": primary_model,
            "fallback_model": fallback_model,
            "search_backend": resolved_settings.search_backend,
            "search_configured": service.search_backend.is_configured,
        }

    @application.post(
        "/prospect-discovery",
        response_model=ProspectResponse,
        responses={
            400: {"model": ErrorResponse, "description": "Invalid or non-prospect query"},
            422: {"model": ErrorResponse, "description": "Request schema validation failure"},
            503: {"model": ErrorResponse, "description": "Upstream LLM service unavailable"},
        },
        tags=["Prospect Discovery"],
    )
    async def prospect_discovery(
        payload: ProspectRequest,
        request: Request,
    ) -> ProspectResponse | JSONResponse:
        """Discover, consolidate, and verify public prospects for a natural-language query."""
        service: ProspectDiscoveryService = request.app.state.prospect_service
        try:
            return await service.discover(payload.query)
        except InvalidQueryError as exc:
            err = ErrorResponse(
                success=False,
                query=payload.query,
                error="invalid_query",
                detail=str(exc),
            )
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=err.model_dump(),
            )
        except LLMServiceError as exc:
            err = ErrorResponse(
                success=False,
                query=payload.query,
                error="llm_unavailable",
                detail=str(exc),
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=err.model_dump(),
            )

    return application


app = create_app()

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
    )
