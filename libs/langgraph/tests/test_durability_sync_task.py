"""Functional API `@task` writes and initial checkpoints must be durable before
progressing under `durability="sync"`."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from langgraph._internal._constants import RETURN
from langgraph.func import entrypoint, task
from langgraph.pregel._loop import AsyncPregelLoop, SyncPregelLoop

pytestmark = pytest.mark.anyio


class _SyncGatedSaver(InMemorySaver):
    def __init__(self) -> None:
        super().__init__()
        self.input_put_done = threading.Event()
        self.write_started = threading.Event()
        self.allow_write = threading.Event()
        self.write_done = threading.Event()

    def put(
        self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any
    ) -> Any:
        result = super().put(config, checkpoint, metadata, new_versions)
        if metadata.get("source") == "input":
            self.input_put_done.set()
        return result

    def put_writes(
        self, config: Any, writes: Any, task_id: str, task_path: str = ""
    ) -> None:
        if any(ch == RETURN for ch, _ in writes):
            self.write_started.set()
            assert self.allow_write.wait(timeout=5.0)
        super().put_writes(config, writes, task_id, task_path)
        if any(ch == RETURN for ch, _ in writes):
            self.write_done.set()


class _AsyncGatedSaver(InMemorySaver):
    def __init__(self) -> None:
        super().__init__()
        self.input_put_done = asyncio.Event()
        self.write_started = asyncio.Event()
        self.allow_write = asyncio.Event()
        self.write_done = asyncio.Event()

    async def aput(
        self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any
    ) -> Any:
        result = await super().aput(config, checkpoint, metadata, new_versions)
        if metadata.get("source") == "input":
            self.input_put_done.set()
        return result

    async def aput_writes(
        self, config: Any, writes: Any, task_id: str, task_path: str = ""
    ) -> None:
        if any(ch == RETURN for ch, _ in writes):
            self.write_started.set()
            await asyncio.wait_for(self.allow_write.wait(), timeout=5.0)
        await super().aput_writes(config, writes, task_id, task_path)
        if any(ch == RETURN for ch, _ in writes):
            self.write_done.set()


class _FailingWriteSaver(InMemorySaver):
    def put_writes(
        self, config: Any, writes: Any, task_id: str, task_path: str = ""
    ) -> None:
        if any(ch == RETURN for ch, _ in writes):
            raise ConnectionError("task write failed")
        super().put_writes(config, writes, task_id, task_path)

    async def aput_writes(
        self, config: Any, writes: Any, task_id: str, task_path: str = ""
    ) -> None:
        if any(ch == RETURN for ch, _ in writes):
            raise ConnectionError("task write failed")
        await super().aput_writes(config, writes, task_id, task_path)


def test_sync_durability_waits_for_task_put_writes_before_future_resolves() -> None:
    saver = _SyncGatedSaver()
    input_saved_before_body = False
    write_saved_when_result_returned = False

    @task
    def side_effect() -> str:
        return "done"

    @entrypoint(checkpointer=saver)
    def workflow(x: int) -> str:
        nonlocal input_saved_before_body, write_saved_when_result_returned
        input_saved_before_body = saver.input_put_done.is_set()
        fut = side_effect()
        assert saver.write_started.wait(timeout=5.0)
        # Task finished and write started, but future must not resolve until
        # put_writes finishes persisting.
        assert not fut.done()
        saver.allow_write.set()
        assert fut.result(timeout=5.0) == "done"
        write_saved_when_result_returned = saver.write_done.is_set()
        return "ok"

    cfg = {"configurable": {"thread_id": "t-sync"}}
    assert workflow.invoke(1, cfg, durability="sync") == "ok"
    assert input_saved_before_body
    assert write_saved_when_result_returned


async def test_async_durability_waits_for_task_aput_writes_before_future_resolves() -> (
    None
):
    saver = _AsyncGatedSaver()
    input_saved_before_body = False
    write_saved_when_result_returned = False

    @task
    async def side_effect() -> str:
        return "done"

    @entrypoint(checkpointer=saver)
    async def workflow(x: int) -> str:
        nonlocal input_saved_before_body, write_saved_when_result_returned
        input_saved_before_body = saver.input_put_done.is_set()
        fut = side_effect()
        await asyncio.wait_for(saver.write_started.wait(), timeout=5.0)
        # Task finished and aput_writes started, but future must remain pending
        # until aput_writes finishes.
        assert not fut.done()
        saver.allow_write.set()
        assert await asyncio.wait_for(fut, timeout=5.0) == "done"
        write_saved_when_result_returned = saver.write_done.is_set()
        return "ok"

    cfg = {"configurable": {"thread_id": "t-async"}}
    assert await workflow.ainvoke(1, cfg, durability="sync") == "ok"
    assert input_saved_before_body
    assert write_saved_when_result_returned


def test_async_durability_mode_does_not_block_sync_task_future() -> None:
    saver = _SyncGatedSaver()
    write_was_still_pending = False

    @task
    def side_effect() -> str:
        return "done"

    @entrypoint(checkpointer=saver)
    def workflow(x: int) -> str:
        nonlocal write_was_still_pending
        fut = side_effect()
        assert fut.result(timeout=5.0) == "done"
        write_was_still_pending = not saver.write_done.is_set()
        saver.allow_write.set()
        return "ok"

    cfg = {"configurable": {"thread_id": "t-async-mode-sync"}}
    assert workflow.invoke(1, cfg, durability="async") == "ok"
    assert write_was_still_pending


async def test_async_durability_mode_does_not_block_async_task_future() -> None:
    saver = _AsyncGatedSaver()
    write_was_still_pending = False

    @task
    async def side_effect() -> str:
        return "done"

    @entrypoint(checkpointer=saver)
    async def workflow(x: int) -> str:
        nonlocal write_was_still_pending
        fut = side_effect()
        assert await asyncio.wait_for(fut, timeout=5.0) == "done"
        write_was_still_pending = not saver.write_done.is_set()
        saver.allow_write.set()
        return "ok"

    cfg = {"configurable": {"thread_id": "t-async-mode-async"}}
    assert await workflow.ainvoke(1, cfg, durability="async") == "ok"
    assert write_was_still_pending


def test_sync_durability_no_deadlock_when_executor_is_saturated() -> None:
    saver = InMemorySaver()

    @task
    def step_a(v: int) -> int:
        return v + 1

    @task
    def step_b(v: int) -> int:
        return v * 2

    @entrypoint(checkpointer=saver)
    def workflow(x: int) -> int:
        a = step_a(x).result()
        b = step_b(a).result()
        return b

    # Sync entrypoint uses 3 concurrent pool slots while a task runs:
    # stream waiter + entrypoint + child task (0 spare worker threads).
    # Ensuring put_writes runs without blocking the task's worker avoids deadlock.
    cfg = {"configurable": {"thread_id": "t-mc3-sync"}, "max_concurrency": 3}
    assert workflow.invoke(3, cfg, durability="sync") == 8


async def test_async_durability_no_deadlock_when_semaphore_is_saturated() -> None:
    saver = InMemorySaver()

    @task
    async def step_a(v: int) -> int:
        return v + 1

    @task
    async def step_b(v: int) -> int:
        return v * 2

    @entrypoint(checkpointer=saver)
    async def workflow(x: int) -> int:
        a = await step_a(x)
        b = await step_b(a)
        return b

    # Async entrypoint holds 1 semaphore slot + child task holds 1 slot (2 total).
    cfg = {"configurable": {"thread_id": "t-mc2-async"}, "max_concurrency": 2}
    assert await workflow.ainvoke(3, cfg, durability="sync") == 8


def test_sync_durability_surfaces_put_writes_error_on_task_future() -> None:
    saver = _FailingWriteSaver()

    @task
    def side_effect() -> str:
        return "done"

    @entrypoint(checkpointer=saver)
    def workflow(x: int) -> str:
        return side_effect().result()

    cfg = {"configurable": {"thread_id": "t-err-sync"}}
    with pytest.raises(ConnectionError, match="task write failed"):
        workflow.invoke(1, cfg, durability="sync")


async def test_async_durability_surfaces_aput_writes_error_on_task_future() -> None:
    saver = _FailingWriteSaver()

    @task
    async def side_effect() -> str:
        return "done"

    @entrypoint(checkpointer=saver)
    async def workflow(x: int) -> str:
        return await side_effect()

    cfg = {"configurable": {"thread_id": "t-err-async"}}
    with pytest.raises(ConnectionError, match="task write failed"):
        await workflow.ainvoke(1, cfg, durability="sync")


def test_sync_durability_sqlite_persists_checkpoint_and_task_write_on_disk(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "cp_sync.sqlite")
    calls = 0

    @task
    def side_effect() -> str:
        nonlocal calls
        calls += 1
        return "done"

    with SqliteSaver.from_conn_string(db_path) as saver:

        @entrypoint(checkpointer=saver)
        def workflow(x: int) -> str:
            assert side_effect().result() == "done"
            # Immediately inspect from an independent connection to verify both
            # the input checkpoint and the task RETURN write are on disk before
            # the entrypoint continues.
            with SqliteSaver.from_conn_string(db_path) as reader:
                saved = reader.get_tuple({"configurable": {"thread_id": "t-sqlite"}})
                assert saved is not None
                assert saved.pending_writes is not None
                assert any(
                    ch == RETURN and val == "done"
                    for _, ch, val in saved.pending_writes
                )
            return "ok"

        cfg = {"configurable": {"thread_id": "t-sqlite"}}
        assert workflow.invoke(1, cfg, durability="sync") == "ok"
        assert calls == 1


async def test_async_durability_sqlite_persists_checkpoint_and_task_write_on_disk(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "cp_async.sqlite")
    calls = 0

    @task
    async def side_effect() -> str:
        nonlocal calls
        calls += 1
        return "done"

    async with AsyncSqliteSaver.from_conn_string(db_path) as saver:

        @entrypoint(checkpointer=saver)
        async def workflow(x: int) -> str:
            assert await side_effect() == "done"
            async with AsyncSqliteSaver.from_conn_string(db_path) as reader:
                saved = await reader.aget_tuple(
                    {"configurable": {"thread_id": "t-asqlite"}}
                )
                assert saved is not None
                assert saved.pending_writes is not None
                assert any(
                    ch == RETURN and val == "done"
                    for _, ch, val in saved.pending_writes
                )
            return "ok"

        cfg = {"configurable": {"thread_id": "t-asqlite"}}
        assert await workflow.ainvoke(1, cfg, durability="sync") == "ok"
        assert calls == 1


def _snapshot_sqlite(src_path: str, dst_path: str) -> None:
    """Copy the currently committed SQLite state via an independent connection."""
    with sqlite3.connect(src_path) as src, sqlite3.connect(dst_path) as dst:
        src.backup(dst)


def test_sync_durability_sqlite_resume_after_task_does_not_replay(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "live_sync.sqlite")
    crash_db_path = str(tmp_path / "crash_sync.sqlite")
    calls = 0

    @task
    def side_effect() -> str:
        nonlocal calls
        calls += 1
        return "done"

    def make_workflow(cp: SqliteSaver, *, snapshot: bool) -> Any:
        @entrypoint(checkpointer=cp)
        def workflow(x: int) -> str:
            assert side_effect().result() == "done"
            if snapshot:
                # Snapshot on-disk state right after the task future resolves to
                # simulate an immediate process crash before the entrypoint finishes.
                _snapshot_sqlite(db_path, crash_db_path)
            return "ok"

        return workflow

    cfg = {"configurable": {"thread_id": "t-resume-sync"}}
    with SqliteSaver.from_conn_string(db_path) as saver:
        assert (
            make_workflow(saver, snapshot=True).invoke(1, cfg, durability="sync")
            == "ok"
        )
        assert calls == 1

    # Resume from the pre-completion crash snapshot on a fresh checkpointer:
    # the initial checkpoint must exist and side_effect must not rerun.
    with SqliteSaver.from_conn_string(crash_db_path) as resumed_saver:
        assert (
            make_workflow(resumed_saver, snapshot=False).invoke(
                None, cfg, durability="sync"
            )
            == "ok"
        )
        assert calls == 1


async def test_async_durability_sqlite_resume_after_task_does_not_replay(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "live_async.sqlite")
    crash_db_path = str(tmp_path / "crash_async.sqlite")
    calls = 0

    @task
    async def side_effect() -> str:
        nonlocal calls
        calls += 1
        return "done"

    def make_workflow(cp: AsyncSqliteSaver, *, snapshot: bool) -> Any:
        @entrypoint(checkpointer=cp)
        async def workflow(x: int) -> str:
            assert await side_effect() == "done"
            if snapshot:
                # Snapshot on-disk state right after awaiting the task to simulate
                # an immediate crash before the entrypoint returns.
                _snapshot_sqlite(db_path, crash_db_path)
            return "ok"

        return workflow

    cfg = {"configurable": {"thread_id": "t-resume-async"}}
    async with AsyncSqliteSaver.from_conn_string(db_path) as saver:
        assert (
            await make_workflow(saver, snapshot=True).ainvoke(1, cfg, durability="sync")
            == "ok"
        )
        assert calls == 1

    # Resume from the crash snapshot on a fresh AsyncSqliteSaver:
    # must not fail with EmptyInputError and must not rerun side_effect.
    async with AsyncSqliteSaver.from_conn_string(crash_db_path) as resumed_saver:
        assert (
            await make_workflow(resumed_saver, snapshot=False).ainvoke(
                None, cfg, durability="sync"
            )
            == "ok"
        )
        assert calls == 1


def test_sync_task_future_does_not_hang_if_commit_raises(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    saver = InMemorySaver()
    orig_loop_put_writes = SyncPregelLoop.put_writes

    def failing_loop_put_writes(
        self: SyncPregelLoop, task_id: str, writes: Any, *, cached: bool = False
    ) -> None:
        if any(ch == RETURN for ch, _ in writes):
            raise RuntimeError("commit failed synchronously")
        orig_loop_put_writes(self, task_id, writes, cached=cached)

    monkeypatch.setattr(SyncPregelLoop, "put_writes", failing_loop_put_writes)

    @task
    def side_effect() -> str:
        return "done"

    @entrypoint(checkpointer=saver)
    def workflow(x: int) -> str:
        return side_effect().result(timeout=5.0)

    cfg = {"configurable": {"thread_id": "t-commit-err-sync"}}
    with caplog.at_level("ERROR", logger="concurrent.futures"):
        with pytest.raises(RuntimeError, match="commit failed synchronously"):
            workflow.invoke(1, cfg, durability="sync")
    assert not caplog.records


async def test_async_task_future_does_not_hang_if_commit_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    orig_loop_put_writes = AsyncPregelLoop.put_writes

    def failing_loop_put_writes(
        self: AsyncPregelLoop, task_id: str, writes: Any, *, cached: bool = False
    ) -> None:
        if any(ch == RETURN for ch, _ in writes):
            raise RuntimeError("async commit failed synchronously")
        orig_loop_put_writes(self, task_id, writes, cached=cached)

    monkeypatch.setattr(AsyncPregelLoop, "put_writes", failing_loop_put_writes)

    @task
    async def side_effect() -> str:
        return "done"

    @entrypoint(checkpointer=saver)
    async def workflow(x: int) -> str:
        return await asyncio.wait_for(side_effect(), timeout=5.0)

    cfg = {"configurable": {"thread_id": "t-commit-err-async"}}
    with pytest.raises(RuntimeError, match="async commit failed synchronously"):
        await workflow.ainvoke(1, cfg, durability="sync")
