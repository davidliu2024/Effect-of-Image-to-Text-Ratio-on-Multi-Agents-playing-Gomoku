"""Append-only JSON Lines logs. Each unit of work (baseline, one run, perception)
writes its own files, named by an attempt id, so parallel processes never share
a file and an interrupted attempt can be ignored by the analysis."""
from __future__ import annotations

import json
import time
from pathlib import Path


class UnitLog:
    def __init__(self, run_dir: Path, unit: str) -> None:
        self.unit = unit
        self.attempt = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000:06d}"
        self.dir = Path(run_dir) / "logs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._files = {}

    def path(self, kind: str) -> Path:
        return self.dir / f"{self.unit}.{self.attempt}.{kind}.jsonl"

    def write(self, kind: str, row: dict) -> None:
        fh = self._files.get(kind)
        if fh is None:
            fh = self._files[kind] = open(self.path(kind), "a", encoding="utf-8")
        fh.write(json.dumps(row, default=str) + "\n")
        fh.flush()

    def close(self) -> None:
        for fh in self._files.values():
            fh.close()
        self._files.clear()


def marker_path(run_dir: Path, unit: str) -> Path:
    return Path(run_dir) / "markers" / f"{unit}.done.json"


def mark_done(run_dir: Path, log: UnitLog, extra: dict | None = None) -> None:
    path = marker_path(run_dir, log.unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"unit": log.unit, "attempt": log.attempt, **(extra or {})}, indent=2))


def is_done(run_dir: Path, unit: str) -> bool:
    return marker_path(run_dir, unit).exists()


def completed_log_files(run_dir: Path, kind: str) -> list[Path]:
    """Log files of completed attempts only."""
    out = []
    for marker in sorted((Path(run_dir) / "markers").glob("*.done.json")):
        info = json.loads(marker.read_text())
        f = Path(run_dir) / "logs" / f"{info['unit']}.{info['attempt']}.{kind}.jsonl"
        if f.exists():
            out.append(f)
    return out


def read_jsonl(paths) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    return rows
