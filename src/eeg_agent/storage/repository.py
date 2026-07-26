"""SQLite repository with explicit state transitions and event persistence."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import aiosqlite

from eeg_agent.domain import (
    AgentEvent,
    AgentStep,
    Artifact,
    EventType,
    Observation,
    PermissionDecision,
    PermissionRequest,
    PermissionScope,
    PermissionStatus,
    PlannerDecision,
    RiskLevel,
    RunGoal,
    RunRecord,
    RunStatus,
    UploadedFile,
    UserInputRequest,
    UserInputStatus,
    VerificationDecision,
)
from eeg_agent.domain.models import utc_now


class NotFoundError(LookupError):
    pass


class StateConflictError(RuntimeError):
    pass


def _dump(value: Any) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=lambda item: (
            item.model_dump(mode="json")
            if hasattr(item, "model_dump")
            else item.isoformat()
            if isinstance(item, datetime)
            else str(item)
        ),
    )


def _load(value: str) -> Any:
    return json.loads(value)


def _dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


class Repository:
    """Small async repository designed for a single-process local service."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    @asynccontextmanager
    async def _connect(self) -> AsyncIterator[aiosqlite.Connection]:
        connection = await aiosqlite.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        await connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
        finally:
            await connection.close()

    async def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        async with self._connect() as db:
            await db.executescript(
                """
                PRAGMA journal_mode = WAL;

                CREATE TABLE IF NOT EXISTS schema_meta (
                    version INTEGER NOT NULL
                );
                INSERT INTO schema_meta(version)
                SELECT 1 WHERE NOT EXISTS (SELECT 1 FROM schema_meta);

                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    goal_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    max_turns INTEGER NOT NULL,
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    auto_allow_json TEXT NOT NULL,
                    final_response TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS steps (
                    step_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    sequence INTEGER NOT NULL,
                    plan_json TEXT NOT NULL,
                    observation_json TEXT,
                    verification_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(run_id, sequence)
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS events_run_id_event_id
                ON events(run_id, event_id);

                CREATE TABLE IF NOT EXISTS permissions (
                    request_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    step_id TEXT NOT NULL REFERENCES steps(step_id) ON DELETE CASCADE,
                    tool_name TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    status TEXT NOT NULL,
                    decision TEXT,
                    scope TEXT,
                    feedback TEXT,
                    processed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    decided_at TEXT
                );

                CREATE TABLE IF NOT EXISTS user_requests (
                    request_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    step_id TEXT NOT NULL REFERENCES steps(step_id) ON DELETE CASCADE,
                    question TEXT NOT NULL,
                    status TEXT NOT NULL,
                    answer TEXT,
                    created_at TEXT NOT NULL,
                    answered_at TEXT
                );

                CREATE TABLE IF NOT EXISTS uploaded_files (
                    file_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    original_name TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    media_type TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(run_id, original_name),
                    UNIQUE(run_id, relative_path)
                );

                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    artifact_type TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    created_by_step TEXT,
                    description TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(run_id, relative_path)
                );

                CREATE TABLE IF NOT EXISTS run_grants (
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    tool_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(run_id, tool_name)
                );

                CREATE TABLE IF NOT EXISTS run_skills (
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    skill_name TEXT NOT NULL,
                    activated_at TEXT NOT NULL,
                    PRIMARY KEY(run_id, skill_name)
                );

                UPDATE schema_meta SET version = 2;
                """
            )
            await db.commit()

    async def schema_version(self) -> int:
        async with self._connect() as db:
            cursor = await db.execute("SELECT version FROM schema_meta LIMIT 1")
            row = await cursor.fetchone()
        if row is None:
            raise RuntimeError("Database schema is not initialized")
        return int(row["version"])

    async def mark_active_runs_interrupted(self) -> int:
        now = utc_now().isoformat()
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT run_id, status FROM runs WHERE status IN (?, ?)",
                (RunStatus.QUEUED, RunStatus.RUNNING),
            )
            rows = list(await cursor.fetchall())
            for row in rows:
                await db.execute(
                    "UPDATE runs SET status = ?, error = ?, updated_at = ? WHERE run_id = ?",
                    (RunStatus.INTERRUPTED, "service_restart", now, row["run_id"]),
                )
                await self._insert_event(
                    db,
                    row["run_id"],
                    EventType.RUN_STATUS_CHANGED,
                    {
                        "from": row["status"],
                        "to": RunStatus.INTERRUPTED,
                        "reason": "service_restart",
                    },
                    now,
                )
            await db.commit()
        return len(rows)

    async def create_run(
        self,
        goal: RunGoal,
        *,
        max_turns: int,
        auto_allow_tools: set[str],
    ) -> RunRecord:
        run_id = f"run_{uuid4().hex}"
        now = utc_now().isoformat()
        async with self._connect() as db:
            await db.execute(
                """
                INSERT INTO runs(
                    run_id, goal_json, status, max_turns, turn_count,
                    auto_allow_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    run_id,
                    _dump(goal),
                    RunStatus.CREATED,
                    max_turns,
                    _dump(sorted(auto_allow_tools)),
                    now,
                    now,
                ),
            )
            await self._insert_event(
                db,
                run_id,
                EventType.RUN_CREATED,
                {"goal": goal.model_dump(mode="json")},
                now,
            )
            await db.commit()
        return await self.get_run(run_id)

    async def get_run(self, run_id: str) -> RunRecord:
        async with self._connect() as db:
            cursor = await db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,))
            row = await cursor.fetchone()
        if row is None:
            raise NotFoundError(f"Run not found: {run_id}")
        return self._run_from_row(row)

    async def list_runs(self) -> list[RunRecord]:
        async with self._connect() as db:
            cursor = await db.execute("SELECT * FROM runs ORDER BY created_at DESC")
            rows = await cursor.fetchall()
        return [self._run_from_row(row) for row in rows]

    async def delete_runs(self, run_ids: list[str]) -> None:
        """Delete an already validated run set in one transaction.

        The second validation closes the gap between filesystem staging and the
        database mutation.  Callers can then restore staged workspaces when this
        method raises.
        """

        if not run_ids:
            return
        placeholders = ",".join("?" for _ in run_ids)
        async with self._connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            cursor = await db.execute(
                f"SELECT run_id, status FROM runs WHERE run_id IN ({placeholders})",  # noqa: S608
                run_ids,
            )
            rows = list(await cursor.fetchall())
            found = {str(row["run_id"]) for row in rows}
            missing = [run_id for run_id in run_ids if run_id not in found]
            if missing:
                await db.rollback()
                raise NotFoundError(f"Runs not found: {', '.join(missing)}")
            active = [
                str(row["run_id"])
                for row in rows
                if RunStatus(row["status"]) in {RunStatus.QUEUED, RunStatus.RUNNING}
            ]
            if active:
                await db.rollback()
                raise StateConflictError(f"Active runs cannot be deleted: {', '.join(active)}")
            await db.execute(
                f"DELETE FROM runs WHERE run_id IN ({placeholders})",  # noqa: S608
                run_ids,
            )
            await db.commit()

    async def set_run_status(
        self,
        run_id: str,
        status: RunStatus,
        *,
        reason: str | None = None,
        final_response: str | None = None,
        error: str | None = None,
        expected: set[RunStatus] | None = None,
    ) -> RunRecord:
        now = utc_now().isoformat()
        async with self._connect() as db:
            cursor = await db.execute("SELECT status FROM runs WHERE run_id = ?", (run_id,))
            row = await cursor.fetchone()
            if row is None:
                raise NotFoundError(f"Run not found: {run_id}")
            previous = RunStatus(row["status"])
            if expected is not None and previous not in expected:
                raise StateConflictError(
                    f"Run {run_id} is {previous}; expected one of {sorted(expected)}"
                )
            await db.execute(
                """
                UPDATE runs
                SET status = ?, final_response = COALESCE(?, final_response),
                    error = ?, updated_at = ?
                WHERE run_id = ?
                """,
                (status, final_response, error, now, run_id),
            )
            await self._insert_event(
                db,
                run_id,
                EventType.RUN_STATUS_CHANGED,
                {"from": previous, "to": status, "reason": reason},
                now,
            )
            await db.commit()
        return await self.get_run(run_id)

    async def create_step(self, run_id: str, plan: PlannerDecision) -> AgentStep:
        step_id = f"step_{uuid4().hex}"
        now = utc_now().isoformat()
        async with self._connect() as db:
            cursor = await db.execute("SELECT turn_count FROM runs WHERE run_id = ?", (run_id,))
            row = await cursor.fetchone()
            if row is None:
                raise NotFoundError(f"Run not found: {run_id}")
            sequence = int(row["turn_count"]) + 1
            await db.execute(
                "UPDATE runs SET turn_count = ?, updated_at = ? WHERE run_id = ?",
                (sequence, now, run_id),
            )
            await db.execute(
                """
                INSERT INTO steps(
                    step_id, run_id, sequence, plan_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (step_id, run_id, sequence, _dump(plan), now, now),
            )
            await self._insert_event(
                db,
                run_id,
                EventType.PLAN_CREATED,
                {"step_id": step_id, "sequence": sequence, "plan": plan.model_dump(mode="json")},
                now,
            )
            await db.commit()
        return await self.get_step(step_id)

    async def get_step(self, step_id: str) -> AgentStep:
        async with self._connect() as db:
            cursor = await db.execute("SELECT * FROM steps WHERE step_id = ?", (step_id,))
            row = await cursor.fetchone()
        if row is None:
            raise NotFoundError(f"Step not found: {step_id}")
        return self._step_from_row(row)

    async def list_steps(self, run_id: str) -> list[AgentStep]:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY sequence", (run_id,)
            )
            rows = await cursor.fetchall()
        return [self._step_from_row(row) for row in rows]

    async def update_step(
        self,
        step_id: str,
        *,
        observation: Observation | None = None,
        verification: VerificationDecision | None = None,
    ) -> AgentStep:
        now = utc_now().isoformat()
        updates = ["updated_at = ?"]
        params: list[Any] = [now]
        if observation is not None:
            updates.append("observation_json = ?")
            params.append(_dump(observation))
        if verification is not None:
            updates.append("verification_json = ?")
            params.append(_dump(verification))
        params.append(step_id)
        async with self._connect() as db:
            cursor = await db.execute(
                f"UPDATE steps SET {', '.join(updates)} WHERE step_id = ?",  # noqa: S608
                params,
            )
            if cursor.rowcount == 0:
                raise NotFoundError(f"Step not found: {step_id}")
            await db.commit()
        return await self.get_step(step_id)

    async def append_event(
        self,
        run_id: str,
        event_type: EventType,
        payload: dict[str, Any],
    ) -> AgentEvent:
        now = utc_now().isoformat()
        async with self._connect() as db:
            event_id = await self._insert_event(db, run_id, event_type, payload, now)
            await db.commit()
        return AgentEvent(
            event_id=event_id,
            run_id=run_id,
            event_type=event_type,
            payload=payload,
            created_at=datetime.fromisoformat(now),
        )

    async def list_events(
        self,
        run_id: str,
        *,
        after_event_id: int = 0,
        limit: int = 500,
    ) -> list[AgentEvent]:
        async with self._connect() as db:
            cursor = await db.execute(
                """
                SELECT * FROM events
                WHERE run_id = ? AND event_id > ?
                ORDER BY event_id LIMIT ?
                """,
                (run_id, after_event_id, limit),
            )
            rows = await cursor.fetchall()
        return [
            AgentEvent(
                event_id=row["event_id"],
                run_id=row["run_id"],
                event_type=EventType(row["event_type"]),
                payload=_load(row["payload_json"]),
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]

    async def create_permission(self, request: PermissionRequest) -> PermissionRequest:
        async with self._connect() as db:
            await db.execute(
                """
                INSERT INTO permissions(
                    request_id, run_id, step_id, tool_name, input_json, input_hash,
                    reason, risk_level, status, processed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    request.request_id,
                    request.run_id,
                    request.step_id,
                    request.tool_name,
                    _dump(request.tool_input),
                    request.input_hash,
                    request.reason,
                    request.risk_level,
                    request.status,
                    request.created_at.isoformat(),
                ),
            )
            await self._insert_event(
                db,
                request.run_id,
                EventType.PERMISSION_REQUESTED,
                request.model_dump(mode="json"),
                request.created_at.isoformat(),
            )
            await db.commit()
        return request

    async def get_permission(self, request_id: str) -> PermissionRequest:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT * FROM permissions WHERE request_id = ?", (request_id,)
            )
            row = await cursor.fetchone()
        if row is None:
            raise NotFoundError(f"Permission request not found: {request_id}")
        return self._permission_from_row(row)

    async def get_pending_permission(self, run_id: str) -> PermissionRequest | None:
        async with self._connect() as db:
            cursor = await db.execute(
                """
                SELECT * FROM permissions
                WHERE run_id = ? AND status = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (run_id, PermissionStatus.PENDING),
            )
            row = await cursor.fetchone()
        return self._permission_from_row(row) if row else None

    async def decide_permission(
        self,
        request_id: str,
        *,
        decision: PermissionDecision,
        scope: PermissionScope | None,
        feedback: str | None,
    ) -> PermissionRequest:
        now = utc_now().isoformat()
        status = (
            PermissionStatus.APPROVED
            if decision is PermissionDecision.APPROVE
            else PermissionStatus.REJECTED
        )
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT * FROM permissions WHERE request_id = ?", (request_id,)
            )
            row = await cursor.fetchone()
            if row is None:
                raise NotFoundError(f"Permission request not found: {request_id}")
            if row["status"] != PermissionStatus.PENDING:
                raise StateConflictError(f"Permission request {request_id} was already decided")
            await db.execute(
                """
                UPDATE permissions
                SET status = ?, decision = ?, scope = ?, feedback = ?, decided_at = ?
                WHERE request_id = ?
                """,
                (status, decision, scope, feedback, now, request_id),
            )
            if decision is PermissionDecision.APPROVE and scope is PermissionScope.RUN:
                await db.execute(
                    """
                    INSERT OR IGNORE INTO run_grants(run_id, tool_name, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (row["run_id"], row["tool_name"], now),
                )
            await self._insert_event(
                db,
                row["run_id"],
                EventType.PERMISSION_DECIDED,
                {
                    "request_id": request_id,
                    "decision": decision,
                    "scope": scope,
                    "feedback": feedback,
                },
                now,
            )
            await db.commit()
        return await self.get_permission(request_id)

    async def get_unprocessed_permission(self, run_id: str) -> PermissionRequest | None:
        async with self._connect() as db:
            cursor = await db.execute(
                """
                SELECT * FROM permissions
                WHERE run_id = ? AND status IN (?, ?) AND processed = 0
                ORDER BY created_at LIMIT 1
                """,
                (run_id, PermissionStatus.APPROVED, PermissionStatus.REJECTED),
            )
            row = await cursor.fetchone()
        return self._permission_from_row(row) if row else None

    async def mark_permission_processed(self, request_id: str) -> None:
        async with self._connect() as db:
            await db.execute(
                "UPDATE permissions SET processed = 1 WHERE request_id = ?", (request_id,)
            )
            await db.commit()

    async def has_tool_grant(self, run_id: str, tool_name: str) -> bool:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT 1 FROM run_grants WHERE run_id = ? AND tool_name = ?",
                (run_id, tool_name),
            )
            return await cursor.fetchone() is not None

    async def activate_skill(self, run_id: str, skill_name: str) -> None:
        now = utc_now().isoformat()
        async with self._connect() as db:
            await db.execute(
                """
                INSERT OR IGNORE INTO run_skills(run_id, skill_name, activated_at)
                VALUES (?, ?, ?)
                """,
                (run_id, skill_name, now),
            )
            await db.commit()

    async def list_active_skills(self, run_id: str) -> list[str]:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT skill_name FROM run_skills WHERE run_id = ? ORDER BY activated_at",
                (run_id,),
            )
            rows = await cursor.fetchall()
        return [str(row["skill_name"]) for row in rows]

    async def create_user_request(
        self,
        *,
        run_id: str,
        step_id: str,
        question: str,
    ) -> UserInputRequest:
        request = UserInputRequest(
            request_id=f"input_{uuid4().hex}",
            run_id=run_id,
            step_id=step_id,
            question=question,
            created_at=utc_now(),
        )
        async with self._connect() as db:
            await db.execute(
                """
                INSERT INTO user_requests(
                    request_id, run_id, step_id, question, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    request.request_id,
                    run_id,
                    step_id,
                    question,
                    request.status,
                    request.created_at.isoformat(),
                ),
            )
            await self._insert_event(
                db,
                run_id,
                EventType.USER_INPUT_REQUESTED,
                request.model_dump(mode="json"),
                request.created_at.isoformat(),
            )
            await db.commit()
        return request

    async def list_user_requests(self, run_id: str) -> list[UserInputRequest]:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT * FROM user_requests WHERE run_id = ? ORDER BY created_at", (run_id,)
            )
            rows = await cursor.fetchall()
        return [self._user_request_from_row(row) for row in rows]

    async def get_user_request(self, request_id: str) -> UserInputRequest:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT * FROM user_requests WHERE request_id = ?", (request_id,)
            )
            row = await cursor.fetchone()
        if row is None:
            raise NotFoundError(f"User input request not found: {request_id}")
        return self._user_request_from_row(row)

    async def get_pending_user_request(self, run_id: str) -> UserInputRequest | None:
        async with self._connect() as db:
            cursor = await db.execute(
                """
                SELECT * FROM user_requests
                WHERE run_id = ? AND status = 'pending'
                ORDER BY created_at DESC LIMIT 1
                """,
                (run_id,),
            )
            row = await cursor.fetchone()
        return self._user_request_from_row(row) if row else None

    async def answer_user_request(self, request_id: str, answer: str) -> UserInputRequest:
        now = utc_now().isoformat()
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT * FROM user_requests WHERE request_id = ?", (request_id,)
            )
            row = await cursor.fetchone()
            if row is None:
                raise NotFoundError(f"User input request not found: {request_id}")
            if row["status"] != "pending":
                raise StateConflictError(f"User input request {request_id} was already answered")
            await db.execute(
                """
                UPDATE user_requests
                SET status = ?, answer = ?, answered_at = ?
                WHERE request_id = ?
                """,
                (UserInputStatus.ANSWERED, answer, now, request_id),
            )
            await self._insert_event(
                db,
                row["run_id"],
                EventType.USER_INPUT_RECEIVED,
                {"request_id": request_id, "answer": answer},
                now,
            )
            await db.commit()
        requests = await self.list_user_requests(row["run_id"])
        return next(request for request in requests if request.request_id == request_id)

    async def add_uploaded_file(self, uploaded_file: UploadedFile) -> UploadedFile:
        async with self._connect() as db:
            try:
                await db.execute(
                    """
                    INSERT INTO uploaded_files(
                        file_id, run_id, original_name, relative_path, size_bytes,
                        sha256, media_type, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uploaded_file.file_id,
                        uploaded_file.run_id,
                        uploaded_file.original_name,
                        uploaded_file.relative_path,
                        uploaded_file.size_bytes,
                        uploaded_file.sha256,
                        uploaded_file.media_type,
                        uploaded_file.created_at.isoformat(),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise StateConflictError(
                    f"File already exists in run: {uploaded_file.original_name}"
                ) from exc
            await self._insert_event(
                db,
                uploaded_file.run_id,
                EventType.FILE_UPLOADED,
                uploaded_file.model_dump(mode="json"),
                uploaded_file.created_at.isoformat(),
            )
            await db.commit()
        return uploaded_file

    async def list_uploaded_files(self, run_id: str) -> list[UploadedFile]:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT * FROM uploaded_files WHERE run_id = ? ORDER BY created_at", (run_id,)
            )
            rows = await cursor.fetchall()
        return [self._uploaded_file_from_row(row) for row in rows]

    async def total_upload_bytes(self, run_id: str) -> int:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) AS total FROM uploaded_files WHERE run_id = ?",
                (run_id,),
            )
            row = await cursor.fetchone()
        return int(row["total"]) if row else 0

    async def add_artifact(self, artifact: Artifact) -> Artifact:
        await self.add_artifacts([artifact])
        return artifact

    async def add_artifacts(self, artifacts: list[Artifact]) -> list[Artifact]:
        """Register an artifact bundle and its events in one SQLite transaction."""

        if not artifacts:
            return []
        async with self._connect() as db:
            try:
                for artifact in artifacts:
                    await db.execute(
                        """
                        INSERT INTO artifacts(
                            artifact_id, run_id, artifact_type, relative_path, created_by_step,
                            description, size_bytes, sha256, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            artifact.artifact_id,
                            artifact.run_id,
                            artifact.artifact_type,
                            artifact.relative_path,
                            artifact.created_by_step,
                            artifact.description,
                            artifact.size_bytes,
                            artifact.sha256,
                            artifact.created_at.isoformat(),
                        ),
                    )
                for artifact in artifacts:
                    await self._insert_event(
                        db,
                        artifact.run_id,
                        EventType.ARTIFACT_CREATED,
                        artifact.model_dump(mode="json"),
                        artifact.created_at.isoformat(),
                    )
            except sqlite3.IntegrityError as exc:
                await db.rollback()
                raise StateConflictError(
                    "Artifact already exists in run while registering an artifact bundle"
                ) from exc
            await db.commit()
        return artifacts

    async def list_artifacts(self, run_id: str) -> list[Artifact]:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT * FROM artifacts WHERE run_id = ? ORDER BY created_at", (run_id,)
            )
            rows = await cursor.fetchall()
        return [self._artifact_from_row(row) for row in rows]

    async def get_artifact(self, artifact_id: str) -> Artifact:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
            )
            row = await cursor.fetchone()
        if row is None:
            raise NotFoundError(f"Artifact not found: {artifact_id}")
        return self._artifact_from_row(row)

    async def _insert_event(
        self,
        db: aiosqlite.Connection,
        run_id: str,
        event_type: EventType,
        payload: dict[str, Any],
        created_at: str,
    ) -> int:
        cursor = await db.execute(
            "INSERT INTO events(run_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (run_id, event_type, _dump(payload), created_at),
        )
        if cursor.lastrowid is None:
            raise RuntimeError("SQLite did not return an event id")
        return int(cursor.lastrowid)

    @staticmethod
    def _run_from_row(row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            run_id=row["run_id"],
            goal=RunGoal.model_validate(_load(row["goal_json"])),
            status=RunStatus(row["status"]),
            max_turns=row["max_turns"],
            turn_count=row["turn_count"],
            auto_allow_tools=set(_load(row["auto_allow_json"])),
            final_response=row["final_response"],
            error=row["error"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    @staticmethod
    def _step_from_row(row: sqlite3.Row) -> AgentStep:
        return AgentStep(
            step_id=row["step_id"],
            run_id=row["run_id"],
            sequence=row["sequence"],
            plan=PlannerDecision.model_validate(_load(row["plan_json"])),
            observation=Observation.model_validate(_load(row["observation_json"]))
            if row["observation_json"]
            else None,
            verification=VerificationDecision.model_validate(_load(row["verification_json"]))
            if row["verification_json"]
            else None,
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    @staticmethod
    def _permission_from_row(row: sqlite3.Row) -> PermissionRequest:
        return PermissionRequest(
            request_id=row["request_id"],
            run_id=row["run_id"],
            step_id=row["step_id"],
            tool_name=row["tool_name"],
            tool_input=_load(row["input_json"]),
            input_hash=row["input_hash"],
            reason=row["reason"],
            risk_level=RiskLevel(row["risk_level"]),
            status=PermissionStatus(row["status"]),
            decision=PermissionDecision(row["decision"]) if row["decision"] else None,
            scope=PermissionScope(row["scope"]) if row["scope"] else None,
            feedback=row["feedback"],
            processed=bool(row["processed"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            decided_at=_dt(row["decided_at"]),
        )

    @staticmethod
    def _user_request_from_row(row: sqlite3.Row) -> UserInputRequest:
        return UserInputRequest(
            request_id=row["request_id"],
            run_id=row["run_id"],
            step_id=row["step_id"],
            question=row["question"],
            status=UserInputStatus(row["status"]),
            answer=row["answer"],
            created_at=datetime.fromisoformat(row["created_at"]),
            answered_at=_dt(row["answered_at"]),
        )

    @staticmethod
    def _uploaded_file_from_row(row: sqlite3.Row) -> UploadedFile:
        return UploadedFile(
            file_id=row["file_id"],
            run_id=row["run_id"],
            original_name=row["original_name"],
            relative_path=row["relative_path"],
            size_bytes=row["size_bytes"],
            sha256=row["sha256"],
            media_type=row["media_type"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _artifact_from_row(row: sqlite3.Row) -> Artifact:
        return Artifact(
            artifact_id=row["artifact_id"],
            run_id=row["run_id"],
            artifact_type=row["artifact_type"],
            relative_path=row["relative_path"],
            created_by_step=row["created_by_step"],
            description=row["description"],
            size_bytes=row["size_bytes"],
            sha256=row["sha256"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )
