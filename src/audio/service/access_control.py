"""Access-code protection used when the product is shared on a LAN.

The access code is deliberately read for every request instead of being cached
at import time.  This keeps local mode backwards compatible and lets launchers
or tests enable/disable LAN protection through the process environment.
"""

from __future__ import annotations

import hmac
import os
from typing import Any

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


ACCESS_CODE_ENV = "CUBE_LAN_ACCESS_CODE"
ACCESS_CODE_HEADER = "X-Cube-Access-Code"
ACCESS_DENIED_MESSAGE = "局域网访问码缺失或无效"


def configured_access_code() -> str | None:
    """Return the current non-blank LAN access code, if protection is enabled."""

    value = os.environ.get(ACCESS_CODE_ENV, "").strip()
    return value or None


def is_access_code_valid(candidate: Any) -> bool:
    """Validate a supplied code without exposing timing differences."""

    expected = configured_access_code()
    if expected is None:
        return True
    if not isinstance(candidate, str):
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


class LanAccessControlMiddleware:
    """Require the LAN access-code header for every HTTP endpoint under /avs."""

    def __init__(self, app: ASGIApp, *, protected_prefix: str = "/avs") -> None:
        self.app = app
        self.protected_prefix = protected_prefix.rstrip("/") or "/"

    def _is_protected(self, path: str) -> bool:
        return path == self.protected_prefix or path.startswith(
            f"{self.protected_prefix}/"
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] == "http"
            and configured_access_code() is not None
            and self._is_protected(scope.get("path", ""))
        ):
            candidate = Headers(scope=scope).get(ACCESS_CODE_HEADER)
            if not is_access_code_valid(candidate):
                response = JSONResponse(
                    status_code=401,
                    content={
                        "code": 401,
                        "message": ACCESS_DENIED_MESSAGE,
                        "data": None,
                    },
                )
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)


__all__ = [
    "ACCESS_CODE_ENV",
    "ACCESS_CODE_HEADER",
    "ACCESS_DENIED_MESSAGE",
    "LanAccessControlMiddleware",
    "configured_access_code",
    "is_access_code_valid",
]
