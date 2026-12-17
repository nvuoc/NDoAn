"""Đo thời gian cục bộ. ContextVar tách các thao tác chạy đồng thời."""
import asyncio
import functools
import sqlite3
import time
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import uuid4

_current = ContextVar("booking_trace", default=None)


def ms(start):
    return round((time.perf_counter() - start) * 1000, 4)


@contextmanager
def scope(events, draft_id, action_id=None, **fields):
    token = _current.set((events, dict(draft_id=draft_id, action_id=str(action_id) if action_id else None,
                                       **fields))) if events else _current.set(None)
    try:
        yield
    finally:
        _current.reset(token)


def emit(event, **fields):
    if ctx := _current.get():
        ctx[0].record(event, **{**ctx[1], **fields})


def failure(exc):
    result = dict(status="error", error_type=type(exc).__name__)
    if isinstance(exc, asyncio.CancelledError):
        result["status"] = "cancelled"
    elif isinstance(exc, sqlite3.Error):
        result["error_code"] = getattr(exc, "sqlite_errorname", None)
    elif hasattr(exc, "code"):
        result.update(status="rejected", error_code=str(exc.code))
    return result


@contextmanager
def measure(component, operation, *, record=emit, **metadata):
    fields = dict(component=component, operation=operation, status="ok",
                  span_id=uuid4().hex, **metadata)
    start = time.perf_counter()
    try:
        yield fields
    except BaseException as exc:
        fields.update(failure(exc))
        raise
    finally:
        fields["elapsed_ms"] = ms(start)
        record("component_timing", **fields)


def timed(component, operation):
    def decorate(fn):
        @functools.wraps(fn)
        def sync(*args, **kwargs):
            with measure(component, operation):
                return fn(*args, **kwargs)

        @functools.wraps(fn)
        async def async_call(*args, **kwargs):
            with measure(component, operation):
                return await fn(*args, **kwargs)
        return async_call if asyncio.iscoroutinefunction(fn) else sync
    return decorate


class TracedConnection(sqlite3.Connection):
    """Giữ nguyên cơ chế commit/rollback của sqlite3."""
    def execute(self, sql, parameters=(), /):
        if not _current.get():
            return super().execute(sql, parameters)
        operation = sql.lstrip().split(maxsplit=1)[0].lower()
        if operation == "begin" and "IMMEDIATE" in sql:
            operation = "begin_immediate"
        with measure("sqlite", operation):
            return super().execute(sql, parameters)

    def __exit__(self, *info):
        if not _current.get() or not self.in_transaction:
            return super().__exit__(*info)
        with measure("sqlite", "rollback" if info[0] else "commit"):
            return super().__exit__(*info)
