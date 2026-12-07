"""Real-time job status event broker supporting Server-Sent Events (SSE) in inline and Redis modes."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator

from app.config import Settings
from app.schemas import JobRecord

logger = logging.getLogger(__name__)

_SUB_LOCK = threading.Lock()
_LOCAL_SUBSCRIBERS: dict[str, set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[str]]]] = {}


def event_channel_name(job_id: str) -> str:
    """Return the Redis Pub/Sub channel name for a job's real-time status stream."""
    return f"worksheet:events:{job_id}"


def publish_job_status(
    record: JobRecord, settings: Settings, redis_client: object | None = None
) -> None:
    """Broadcast a job's latest ``JobStatusResponse`` JSON to local SSE listeners and Redis Pub/Sub."""
    payload = record.to_status_response(api_prefix=settings.api_prefix).model_dump_json()

    # 1. Deliver to any in-process SSE subscribers (inline mode or same-process tests)
    with _SUB_LOCK:
        subscribers = list(_LOCAL_SUBSCRIBERS.get(record.job_id, ()))

    for loop, queue in subscribers:

        def _enqueue(q: asyncio.Queue[str] = queue, msg: str = payload) -> None:
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass

        try:
            loop.call_soon_threadsafe(_enqueue)
        except RuntimeError:
            pass

    # 2. Publish to Redis Pub/Sub so separate worker containers push live updates to the API SSE stream
    if settings.queue_mode == "redis" and redis_client is not None:
        try:
            redis_client.publish(event_channel_name(record.job_id), payload)  # type: ignore[attr-defined]
        except Exception as exc:
            logger.debug("Failed publishing SSE event to Redis for job %s: %s", record.job_id, exc)


def _is_terminal_payload(raw_json: str) -> bool:
    try:
        status = json.loads(raw_json).get("status")
        return status in ("completed", "failed")
    except Exception:
        return False


async def stream_job_events(
    job_id: str,
    settings: Settings,
    keepalive_seconds: float = 15.0,
) -> AsyncIterator[str]:
    """Yield formatted SSE frames (``event: status`` or keepalive comments) until job terminates."""
    from app.storage import JobStorage

    storage = JobStorage(settings)
    initial = storage.get_job(job_id)
    if initial is None:
        return

    initial_json = initial.to_status_response(api_prefix=settings.api_prefix).model_dump_json()
    yield f"event: status\ndata: {initial_json}\n\n"
    if initial.status in ("completed", "failed"):
        return

    if settings.queue_mode == "redis":
        try:
            import redis.asyncio as aioredis

            client = aioredis.from_url(settings.redis_url, decode_responses=True)
            pubsub = client.pubsub()
            channel = event_channel_name(job_id)
            try:
                await pubsub.subscribe(channel)
                # Re-check after subscribing to close any race window before subscribe completed
                latest = storage.get_job(job_id)
                if latest is not None:
                    latest_json = latest.to_status_response(
                        api_prefix=settings.api_prefix
                    ).model_dump_json()
                    if latest_json != initial_json:
                        yield f"event: status\ndata: {latest_json}\n\n"
                        initial_json = latest_json
                    if latest.status in ("completed", "failed"):
                        return

                while True:
                    message = await pubsub.get_message(
                        ignore_subscribe_messages=True,
                        timeout=keepalive_seconds,
                    )
                    if message is None:
                        # Periodic keepalive + state check in case a worker crashed without publishing
                        check = storage.get_job(job_id)
                        if check is None:
                            return
                        check_json = check.to_status_response(
                            api_prefix=settings.api_prefix
                        ).model_dump_json()
                        if check_json != initial_json:
                            yield f"event: status\ndata: {check_json}\n\n"
                            initial_json = check_json
                            if check.status in ("completed", "failed"):
                                return
                        else:
                            yield ": keepalive\n\n"
                        continue

                    data = message.get("data")
                    if isinstance(data, str):
                        initial_json = data
                        yield f"event: status\ndata: {data}\n\n"
                        if _is_terminal_payload(data):
                            return
            finally:
                try:
                    await pubsub.unsubscribe(channel)
                    await pubsub.aclose()
                    await client.aclose()
                except Exception:
                    pass
            return
        except Exception as exc:
            logger.warning(
                "Redis SSE pubsub unavailable for job %s (%s); using local stream", job_id, exc
            )

    # Inline / local mode: thread-safe asyncio.Queue subscription
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=64)
    entry = (loop, queue)
    with _SUB_LOCK:
        _LOCAL_SUBSCRIBERS.setdefault(job_id, set()).add(entry)

    try:
        # Re-check after subscribing to close any race window
        latest = storage.get_job(job_id)
        if latest is not None:
            latest_json = latest.to_status_response(api_prefix=settings.api_prefix).model_dump_json()
            if latest_json != initial_json:
                yield f"event: status\ndata: {latest_json}\n\n"
                initial_json = latest_json
            if latest.status in ("completed", "failed"):
                return

        while True:
            try:
                data = await asyncio.wait_for(queue.get(), timeout=keepalive_seconds)
            except TimeoutError:
                check = storage.get_job(job_id)
                if check is None:
                    return
                if check.status in ("completed", "failed"):
                    final_json = check.to_status_response(
                        api_prefix=settings.api_prefix
                    ).model_dump_json()
                    yield f"event: status\ndata: {final_json}\n\n"
                    return
                yield ": keepalive\n\n"
                continue

            yield f"event: status\ndata: {data}\n\n"
            if _is_terminal_payload(data):
                return
    finally:
        with _SUB_LOCK:
            subs = _LOCAL_SUBSCRIBERS.get(job_id)
            if subs is not None:
                subs.discard(entry)
                if not subs:
                    _LOCAL_SUBSCRIBERS.pop(job_id, None)
