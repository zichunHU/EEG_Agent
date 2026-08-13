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

from eeg_agent.canonical import review_execution_hash
from eeg_agent.domain import (
    AgentEvent,
    AgentStep,
    Artifact,
    DatasetStage,
    DatasetVersion,
    EventType,
    Observation,
    PermissionDecision,
    PermissionRequest,
    PermissionScope,
    PermissionStatus,
    PlannerDecision,
    ReviewDecisionInput,
    ReviewKind,
    ReviewRequest,
    ReviewStatus,
    RiskLevel,
    RunGoal,
    RunRecord,
    RunStatus,
    UploadedFile,
    UserInputRequest,
    UserInputStatus,
    VerificationDecision,
    VisionConsent,
    VisualEvidenceRef,
)
from eeg_agent.domain.models import utc_now


class NotFoundError(LookupError):
    pass


class StateConflictError(RuntimeError):
    pass


_REVIEW_OVERRIDE_FIELDS: dict[ReviewKind, set[str]] = {
    ReviewKind.RECORDING: {"paths", "crop_end_samples"},
    ReviewKind.CONTINUOUS: {
        "source_path",
        "analysis_highpass_hz",
        "analysis_lowpass_hz",
        "ica_highpass_hz",
        "ica_lowpass_hz",
        "reference",
        "reference_channels",
        "auxiliary_channels",
        "asr_enabled",
        "asr_burst_criterion",
    },
    ReviewKind.ICA: set(),
    ReviewKind.EPOCH: {
        "event_types",
        "epoch_window_seconds",
        "baseline_ms",
        "amplitude_threshold_uv",
        "joint_probability_z",
        "tfr_window_seconds",
    },
    ReviewKind.VISION: {"configuration"},
}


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
                    input_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(run_id, tool_name, input_hash)
                );

                CREATE TABLE IF NOT EXISTS run_skills (
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    skill_name TEXT NOT NULL,
                    activated_at TEXT NOT NULL,
                    PRIMARY KEY(run_id, skill_name)
                );

                CREATE TABLE IF NOT EXISTS dataset_versions (
                    version_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    stage TEXT NOT NULL,
                    parent_version_id TEXT REFERENCES dataset_versions(version_id),
                    profile_name TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    source_hashes_json TEXT NOT NULL,
                    artifacts_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_by_step TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS dataset_versions_run_created
                ON dataset_versions(run_id, created_at);

                CREATE TABLE IF NOT EXISTS reviews (
                    review_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    kind TEXT NOT NULL,
                    proposal_hash TEXT NOT NULL,
                    execution_config_hash TEXT NOT NULL,
                    parent_version_id TEXT REFERENCES dataset_versions(version_id),
                    proposal_json TEXT NOT NULL,
                    candidate_ids_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    selected_candidate_ids_json TEXT NOT NULL,
                    config_overrides_json TEXT NOT NULL,
                    feedback TEXT,
                    created_by_step TEXT,
                    created_at TEXT NOT NULL,
                    decided_at TEXT
                );
                CREATE INDEX IF NOT EXISTS reviews_run_status
                ON reviews(run_id, status, created_at);

                CREATE TABLE IF NOT EXISTS visual_evidence (
                    visual_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    source_kind TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    created_by_step TEXT,
                    selected INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    UNIQUE(run_id, source_kind, source_id)
                );

                CREATE TABLE IF NOT EXISTS vision_consents (
                    run_id TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
                    profile_id TEXT NOT NULL,
                    source_kinds_json TEXT NOT NULL,
                    granted_at TEXT NOT NULL
                );

                """
            )
            grant_columns = {
                str(row["name"])
                for row in await (await db.execute("PRAGMA table_info(run_grants)")).fetchall()
            }
            if "input_hash" not in grant_columns:
                # Security migration: legacy run+tool grants were too broad and are
                # intentionally not carried forward to the policy-hash table.
                await db.executescript(
                    """
                    ALTER TABLE run_grants RENAME TO run_grants_legacy;
                    CREATE TABLE run_grants (
                        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                        tool_name TEXT NOT NULL,
                        input_hash TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY(run_id, tool_name, input_hash)
                    );
                    DROP TABLE run_grants_legacy;
                    """
                )
            review_columns = {
                str(row["name"])
                for row in await (await db.execute("PRAGMA table_info(reviews)")).fetchall()
            }
            if "execution_config_hash" not in review_columns:
                await db.execute("ALTER TABLE reviews ADD COLUMN execution_config_hash TEXT")
                rows = await (await db.execute("SELECT * FROM reviews")).fetchall()
                for row in rows:
                    execution_hash = review_execution_hash(
                        proposal=_load(row["proposal_json"]),
                        selected_candidate_ids=_load(row["selected_candidate_ids_json"]),
                        config_overrides=_load(row["config_overrides_json"]),
                    )
                    await db.execute(
                        "UPDATE reviews SET execution_config_hash = ? WHERE review_id = ?",
                        (execution_hash, row["review_id"]),
                    )
            await db.execute("UPDATE schema_meta SET version = 4")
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
                    INSERT OR IGNORE INTO run_grants(
                        run_id, tool_name, input_hash, created_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (row["run_id"], row["tool_name"], row["input_hash"], now),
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

    async def has_tool_grant(self, run_id: str, tool_name: str, input_hash: str) -> bool:
        async with self._connect() as db:
            cursor = await db.execute(
                """
                SELECT 1 FROM run_grants
                WHERE run_id = ? AND tool_name = ? AND input_hash = ?
                """,
                (run_id, tool_name, input_hash),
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

    async def add_dataset_version(self, version: DatasetVersion) -> DatasetVersion:
        async with self._connect() as db:
            try:
                if version.parent_version_id is not None:
                    parent = await (
                        await db.execute(
                            "SELECT run_id FROM dataset_versions WHERE version_id = ?",
                            (version.parent_version_id,),
                        )
                    ).fetchone()
                    if parent is None:
                        raise StateConflictError(
                            f"Dataset parent does not exist: {version.parent_version_id}"
                        )
                    if parent["run_id"] != version.run_id:
                        raise StateConflictError("Dataset parent belongs to another Run")
                await db.execute(
                    """
                    INSERT INTO dataset_versions(
                        version_id, run_id, stage, parent_version_id, profile_name,
                        config_hash, source_hashes_json, artifacts_json, metadata_json,
                        created_by_step, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        version.version_id,
                        version.run_id,
                        version.stage,
                        version.parent_version_id,
                        version.profile_name,
                        version.config_hash,
                        _dump(version.source_hashes),
                        _dump(version.artifacts),
                        _dump(version.metadata),
                        version.created_by_step,
                        version.created_at.isoformat(),
                    ),
                )
                await self._insert_event(
                    db,
                    version.run_id,
                    EventType.DATASET_VERSION_CREATED,
                    version.model_dump(mode="json"),
                    version.created_at.isoformat(),
                )
                await db.commit()
            except sqlite3.IntegrityError as exc:
                raise StateConflictError(
                    f"Dataset version could not be registered: {version.version_id}"
                ) from exc
        return version

    async def get_dataset_version(self, version_id: str) -> DatasetVersion:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT * FROM dataset_versions WHERE version_id = ?", (version_id,)
            )
            row = await cursor.fetchone()
        if row is None:
            raise NotFoundError(f"Dataset version not found: {version_id}")
        return self._dataset_version_from_row(row)

    async def list_dataset_versions(self, run_id: str) -> list[DatasetVersion]:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT * FROM dataset_versions WHERE run_id = ? ORDER BY created_at",
                (run_id,),
            )
            rows = await cursor.fetchall()
        return [self._dataset_version_from_row(row) for row in rows]

    async def create_review(self, review: ReviewRequest) -> ReviewRequest:
        async with self._connect() as db:
            try:
                await db.execute(
                    """
                    INSERT INTO reviews(
                        review_id, run_id, kind, proposal_hash, execution_config_hash,
                        parent_version_id,
                        proposal_json, candidate_ids_json, status,
                        selected_candidate_ids_json, config_overrides_json, feedback,
                        created_by_step, created_at, decided_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        review.review_id,
                        review.run_id,
                        review.kind,
                        review.proposal_hash,
                        review.execution_config_hash,
                        review.parent_version_id,
                        _dump(review.proposal),
                        _dump(review.candidate_ids),
                        review.status,
                        _dump(review.selected_candidate_ids),
                        _dump(review.config_overrides),
                        review.feedback,
                        review.created_by_step,
                        review.created_at.isoformat(),
                        review.decided_at.isoformat() if review.decided_at else None,
                    ),
                )
                await self._insert_event(
                    db,
                    review.run_id,
                    EventType.REVIEW_REQUESTED,
                    review.model_dump(mode="json"),
                    review.created_at.isoformat(),
                )
                await db.commit()
            except sqlite3.IntegrityError as exc:
                raise StateConflictError(f"Review already exists: {review.review_id}") from exc
        return review

    async def get_review(self, review_id: str) -> ReviewRequest:
        async with self._connect() as db:
            cursor = await db.execute("SELECT * FROM reviews WHERE review_id = ?", (review_id,))
            row = await cursor.fetchone()
        if row is None:
            raise NotFoundError(f"Review not found: {review_id}")
        return self._review_from_row(row)

    async def list_reviews(
        self,
        run_id: str,
        *,
        status: ReviewStatus | None = None,
    ) -> list[ReviewRequest]:
        async with self._connect() as db:
            if status is None:
                cursor = await db.execute(
                    "SELECT * FROM reviews WHERE run_id = ? ORDER BY created_at",
                    (run_id,),
                )
            else:
                cursor = await db.execute(
                    """
                    SELECT * FROM reviews
                    WHERE run_id = ? AND status = ? ORDER BY created_at
                    """,
                    (run_id, status),
                )
            rows = await cursor.fetchall()
        return [self._review_from_row(row) for row in rows]

    async def decide_review(
        self,
        review_id: str,
        decision: ReviewDecisionInput,
    ) -> ReviewRequest:
        now = utc_now()
        status = ReviewStatus.APPROVED if decision.decision == "approve" else ReviewStatus.REJECTED
        async with self._connect() as db:
            cursor = await db.execute("SELECT * FROM reviews WHERE review_id = ?", (review_id,))
            row = await cursor.fetchone()
            if row is None:
                raise NotFoundError(f"Review not found: {review_id}")
            if ReviewStatus(row["status"]) is not ReviewStatus.PENDING:
                raise StateConflictError(f"Review was already decided: {review_id}")
            if row["proposal_hash"] != decision.proposal_hash:
                raise StateConflictError("Review proposal changed; request a fresh review")
            candidates = set(_load(row["candidate_ids_json"]))
            selected = set(decision.selected_candidate_ids)
            if not selected <= candidates:
                raise StateConflictError("Review selected unknown candidates")
            kind = ReviewKind(row["kind"])
            unknown_overrides = set(decision.config_overrides) - _REVIEW_OVERRIDE_FIELDS[kind]
            if unknown_overrides:
                raise StateConflictError(
                    f"Review contains unsupported configuration overrides: "
                    f"{sorted(unknown_overrides)}"
                )
            execution_config_hash = review_execution_hash(
                proposal=_load(row["proposal_json"]),
                selected_candidate_ids=decision.selected_candidate_ids,
                config_overrides=decision.config_overrides,
            )
            await db.execute(
                """
                UPDATE reviews
                SET status = ?, selected_candidate_ids_json = ?,
                    config_overrides_json = ?, execution_config_hash = ?,
                    feedback = ?, decided_at = ?
                WHERE review_id = ?
                """,
                (
                    status,
                    _dump(decision.selected_candidate_ids),
                    _dump(decision.config_overrides),
                    execution_config_hash,
                    decision.feedback,
                    now.isoformat(),
                    review_id,
                ),
            )
            await self._insert_event(
                db,
                row["run_id"],
                EventType.REVIEW_DECIDED,
                {
                    "review_id": review_id,
                    "decision": decision.decision,
                    "selected_candidate_ids": decision.selected_candidate_ids,
                    "config_overrides": decision.config_overrides,
                    "feedback": decision.feedback,
                },
                now.isoformat(),
            )
            await db.commit()
        return await self.get_review(review_id)

    async def add_visual_evidence(self, visual: VisualEvidenceRef) -> VisualEvidenceRef:
        async with self._connect() as db:
            try:
                await db.execute(
                    """
                    INSERT INTO visual_evidence(
                        visual_id, run_id, source_kind, source_id, relative_path,
                        sha256, media_type, description, created_by_step, selected, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        visual.visual_id,
                        visual.run_id,
                        visual.source_kind,
                        visual.source_id,
                        visual.relative_path,
                        visual.sha256,
                        visual.media_type,
                        visual.description,
                        visual.created_by_step,
                        int(visual.selected),
                        visual.created_at.isoformat(),
                    ),
                )
                await db.commit()
            except sqlite3.IntegrityError as exc:
                raise StateConflictError(
                    f"Visual evidence already exists: {visual.source_id}"
                ) from exc
        return visual

    async def list_visual_evidence(self, run_id: str) -> list[VisualEvidenceRef]:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT * FROM visual_evidence WHERE run_id = ? ORDER BY created_at",
                (run_id,),
            )
            rows = await cursor.fetchall()
        return [self._visual_from_row(row) for row in rows]

    async def select_visual_evidence(
        self, run_id: str, visual_ids: list[str]
    ) -> list[VisualEvidenceRef]:
        if len(visual_ids) > 4:
            raise StateConflictError("At most four visual evidence items may be selected")
        async with self._connect() as db:
            await db.execute("UPDATE visual_evidence SET selected = 0 WHERE run_id = ?", (run_id,))
            for visual_id in visual_ids:
                cursor = await db.execute(
                    """
                    UPDATE visual_evidence SET selected = 1
                    WHERE run_id = ? AND visual_id = ?
                    """,
                    (run_id, visual_id),
                )
                if cursor.rowcount == 0:
                    await db.rollback()
                    raise NotFoundError(f"Visual evidence not found in run: {visual_id}")
            await self._insert_event(
                db,
                run_id,
                EventType.VISUAL_EVIDENCE_SELECTED,
                {"visual_ids": visual_ids},
                utc_now().isoformat(),
            )
            await db.commit()
        return [visual for visual in await self.list_visual_evidence(run_id) if visual.selected]

    async def grant_vision_consent(self, consent: VisionConsent) -> VisionConsent:
        async with self._connect() as db:
            await db.execute(
                """
                INSERT INTO vision_consents(run_id, profile_id, source_kinds_json, granted_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    profile_id = excluded.profile_id,
                    source_kinds_json = excluded.source_kinds_json,
                    granted_at = excluded.granted_at
                """,
                (
                    consent.run_id,
                    consent.profile_id,
                    _dump(sorted(consent.source_kinds)),
                    consent.granted_at.isoformat(),
                ),
            )
            await self._insert_event(
                db,
                consent.run_id,
                EventType.VISION_CONSENT_GRANTED,
                consent.model_dump(mode="json"),
                consent.granted_at.isoformat(),
            )
            await db.commit()
        return consent

    async def get_vision_consent(self, run_id: str) -> VisionConsent | None:
        async with self._connect() as db:
            cursor = await db.execute("SELECT * FROM vision_consents WHERE run_id = ?", (run_id,))
            row = await cursor.fetchone()
        if row is None:
            return None
        return VisionConsent(
            run_id=row["run_id"],
            profile_id=row["profile_id"],
            source_kinds=set(_load(row["source_kinds_json"])),
            granted_at=datetime.fromisoformat(row["granted_at"]),
        )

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

    @staticmethod
    def _dataset_version_from_row(row: sqlite3.Row) -> DatasetVersion:
        return DatasetVersion(
            version_id=row["version_id"],
            run_id=row["run_id"],
            stage=DatasetStage(row["stage"]),
            parent_version_id=row["parent_version_id"],
            profile_name=row["profile_name"],
            config_hash=row["config_hash"],
            source_hashes=_load(row["source_hashes_json"]),
            artifacts=_load(row["artifacts_json"]),
            metadata=_load(row["metadata_json"]),
            created_by_step=row["created_by_step"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _review_from_row(row: sqlite3.Row) -> ReviewRequest:
        return ReviewRequest(
            review_id=row["review_id"],
            run_id=row["run_id"],
            kind=ReviewKind(row["kind"]),
            proposal_hash=row["proposal_hash"],
            execution_config_hash=row["execution_config_hash"],
            parent_version_id=row["parent_version_id"],
            proposal=_load(row["proposal_json"]),
            candidate_ids=_load(row["candidate_ids_json"]),
            status=ReviewStatus(row["status"]),
            selected_candidate_ids=_load(row["selected_candidate_ids_json"]),
            config_overrides=_load(row["config_overrides_json"]),
            feedback=row["feedback"],
            created_by_step=row["created_by_step"],
            created_at=datetime.fromisoformat(row["created_at"]),
            decided_at=_dt(row["decided_at"]),
        )

    @staticmethod
    def _visual_from_row(row: sqlite3.Row) -> VisualEvidenceRef:
        return VisualEvidenceRef(
            visual_id=row["visual_id"],
            run_id=row["run_id"],
            source_kind=row["source_kind"],
            source_id=row["source_id"],
            relative_path=row["relative_path"],
            sha256=row["sha256"],
            media_type=row["media_type"],
            description=row["description"],
            created_by_step=row["created_by_step"],
            selected=bool(row["selected"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )
