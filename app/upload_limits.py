"""Bound multipart upload bytes while ASGI receives them, before spooling files."""

from fastapi.responses import JSONResponse

from app.config import get_settings


class _UploadTooLarge(Exception):
    pass


class UploadBodyLimitMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] not in {
            "/documents", "/documents/batches",
        }:
            await self.app(scope, receive, send)
            return
        settings = get_settings()
        content_limit = (settings.max_batch_total_bytes if scope["path"].endswith("/batches")
                         else settings.max_upload_size_bytes)
        # Allow bounded multipart framing and headers; this is a wire limit,
        # separate from the per-file and accepted-content limits.
        wire_limit = content_limit + 1024 * 1024
        consumed = 0
        response_started = False
        limit_exceeded = False

        async def limited_receive():
            nonlocal consumed, limit_exceeded
            if limit_exceeded:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                consumed += len(message.get("body", b""))
                if consumed > wire_limit:
                    limit_exceeded = True
                    return {"type": "http.disconnect"}
            return message

        async def tracked_send(message):
            nonlocal response_started
            if limit_exceeded:
                if not response_started:
                    response_started = True
                    await JSONResponse({"detail": "Upload request exceeds the configured size limit"}, status_code=413)(
                        scope, receive, send,
                    )
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            # Content-Length is only an early rejection; the receive counter is
            # authoritative even when the header is absent or dishonest.
            headers = dict(scope.get("headers", []))
            try:
                declared_length = int(headers.get(b"content-length", b"0"))
            except ValueError:
                declared_length = 0  # The counted receive stream remains authoritative.
            if declared_length > wire_limit:
                raise _UploadTooLarge
            await self.app(scope, limited_receive, tracked_send)
        except Exception:
            if not limit_exceeded and declared_length <= wire_limit:
                raise
            if response_started:
                return
            await JSONResponse({"detail": "Upload request exceeds the configured size limit"}, status_code=413)(
                scope, receive, send,
            )
