from __future__ import annotations

from contextlib import asynccontextmanager
import ipaddress
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from loguru import logger

from audio.conf.app_config import app_config
from audio.router import init_routes
from audio.service.access_control import (
    ACCESS_CODE_HEADER,
    LanAccessControlMiddleware,
    configured_access_code,
)
from audio.service.asr_service import shutdown_services, warmup
from audio.setup.logger import setup_logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    await warmup()
    try:
        yield
    finally:
        logger.info("Shutting down model services")
        await shutdown_services()


def create_app() -> FastAPI:
    setup_logger()
    application = FastAPI(
        title="声迹工作台",
        description="本地 ASR、说话人分离、声纹与实时麦克风工作台",
        version="0.4.0",
        lifespan=lifespan,
    )
    application.add_middleware(LanAccessControlMiddleware)
    origins = app_config.cors_origins()
    if origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type", ACCESS_CODE_HEADER],
        )

    @application.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.status_code, "message": message, "data": None},
            headers=exc.headers,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"code": 422, "message": str(exc), "data": None},
        )

    web_root = Path(__file__).resolve().parent / "audio" / "web"
    if web_root.is_dir():
        application.mount(
            "/product-assets",
            StaticFiles(directory=str(web_root)),
            name="product-assets",
        )

        @application.get("/", include_in_schema=False)
        async def product_home() -> FileResponse:
            return FileResponse(web_root / "index.html")

        @application.get("/favicon.ico", include_in_schema=False)
        async def product_favicon() -> Response:
            # Avoid a noisy browser-console 404 without adding a decorative
            # binary asset to the local-only product bundle.
            return Response(status_code=204)

    init_routes(application)
    return application


app = create_app()


def _standalone_host() -> str:
    host = os.environ.get("APP_HOST", "").strip() or "127.0.0.1"
    normalized = host.strip("[]").lower()
    is_loopback = normalized == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(normalized).is_loopback
        except ValueError:
            is_loopback = False

    if not is_loopback and configured_access_code() is None:
        raise RuntimeError(
            "Refusing to bind APP_HOST to a non-loopback address without "
            "CUBE_LAN_ACCESS_CODE. Use start-lan.ps1 or configure a strong "
            "access code explicitly."
        )
    return host


def main() -> None:
    import uvicorn

    uvicorn.run(
        "main:app",
        host=_standalone_host(),
        port=app_config.APP_PORT,
        reload=False,
        log_config=None,
    )


if __name__ == "__main__":
    main()
