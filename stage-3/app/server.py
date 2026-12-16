"""Raw ASGI entrypoint served by single-worker uvicorn for Exposure Stage 3."""

from __future__ import annotations

import asyncio
import os
import threading
from typing import Any, Awaitable, Callable

from app.api import handle_http_request
from app.state import ExposureService


Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]


def create_app(
    db_path: str | None = None,
    plan_fn: Any = None,
) -> Callable[[Scope, Receive, Send], Awaitable[None]]:
    """Create raw ASGI application bound to SQLite DB path."""
    if db_path is None:
        data_dir = os.environ.get("DATA_DIR", "/data")
        db_path = os.path.join(data_dir, "exposure.db")

    init_lock = threading.Lock()
    service_holder: dict[str, ExposureService | None] = {"service": None}

    def get_service() -> ExposureService:
        svc = service_holder["service"]
        if svc is None:
            with init_lock:
                svc = service_holder["service"]
                if svc is None:
                    svc = ExposureService(db_path=db_path, plan_fn=plan_fn)
                    service_holder["service"] = svc
        return svc

    async def asgi_app(scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope["type"]
        if scope_type == "lifespan":
            while True:
                msg = await receive()
                mtype = msg["type"]
                if mtype == "lifespan.startup":
                    try:
                        get_service()
                    except Exception as exc:
                        await send({"type": "lifespan.startup.failed", "message": str(exc)})
                        return
                    await send({"type": "lifespan.startup.complete"})
                elif mtype == "lifespan.shutdown":
                    svc = service_holder["service"]
                    if svc is not None:
                        svc.close()
                        service_holder["service"] = None
                    await send({"type": "lifespan.shutdown.complete"})
                    return
            return

        if scope_type != "http":
            return

        method: str = scope["method"]
        path: str = scope["path"]

        if method == "GET" and path == "/health":
            get_service()
            body_bytes = b'{"status":"ok"}'
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body_bytes)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body_bytes, "more_body": False})
            return

        chunks: list[bytes] = []
        while True:
            event = await receive()
            if event["type"] == "http.request":
                chunk = event.get("body", b"")
                if chunk:
                    chunks.append(chunk)
                if not event.get("more_body", False):
                    break
            elif event["type"] == "http.disconnect":
                return

        raw_body = b"".join(chunks)
        query_bytes: bytes = scope.get("query_string", b"")
        query_string = query_bytes.decode("latin-1")
        headers: list[tuple[str, str]] = [
            (k.decode("latin-1"), v.decode("latin-1"))
            for k, v in scope.get("headers", ())
        ]

        svc = get_service()
        status, content_type, resp_text = await asyncio.to_thread(
            handle_http_request,
            svc,
            method,
            path,
            query_string,
            headers,
            raw_body,
        )

        if status == 204:
            await send({"type": "http.response.start", "status": 204, "headers": []})
            await send({"type": "http.response.body", "body": b"", "more_body": False})
            return

        resp_bytes = resp_text.encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", content_type.encode("ascii")),
                    (b"content-length", str(len(resp_bytes)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": resp_bytes, "more_body": False})

    return asgi_app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        workers=1,
        log_level="warning",
        access_log=False,
    )
