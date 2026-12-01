"""SQLite persistence for human-in-the-loop deployment approvals."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from resq.schemas import Allocation, ApprovalStatus


def init_approval_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS approvals (
                run_id TEXT NOT NULL,
                allocation_id TEXT NOT NULL,
                status TEXT NOT NULL,
                approver TEXT NOT NULL,
                approved_at TEXT NOT NULL,
                PRIMARY KEY (run_id, allocation_id)
            )
            """
        )
        conn.commit()


def record_approval(
    db_path: Path,
    run_id: str,
    allocation_id: str,
    status: ApprovalStatus,
    approver: str,
) -> str:
    init_approval_db(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO approvals (run_id, allocation_id, status, approver, approved_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(run_id, allocation_id) DO UPDATE SET
                status = excluded.status,
                approver = excluded.approver,
                approved_at = excluded.approved_at
            """,
            (run_id, allocation_id, status, approver.strip() or "Operator", ts),
        )
        conn.commit()
    return ts


def load_approvals(db_path: Path, run_id: str) -> dict[str, tuple[ApprovalStatus, str, str]]:
    if not db_path.exists():
        return {}
    init_approval_db(db_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT allocation_id, status, approver, approved_at FROM approvals WHERE run_id = ?",
            (run_id,),
        ).fetchall()
    return {r[0]: (r[1], r[2], r[3]) for r in rows}


def apply_approvals_to_allocations(
    db_path: Path,
    run_id: str,
    allocations: list[Allocation],
) -> list[Allocation]:
    saved = load_approvals(db_path, run_id)
    updated: list[Allocation] = []
    for a in allocations:
        if a.allocation_id in saved:
            st, who, when = saved[a.allocation_id]
            updated.append(a.model_copy(update={"status": st, "approver": who, "approved_at": when}))
        else:
            updated.append(a)
    return updated
