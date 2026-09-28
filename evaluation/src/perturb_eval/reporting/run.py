"""Run records and reporting (Stage 2.15).

Every evaluation writes results.json, results.csv and report.md, stamped with
enough provenance to be re-run: config, dataset version, split, model,
checkpoint, git commit, environment, metric version, seed, timestamp.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

METRIC_VERSION = "0.1.0"


def _git_commit(path: str = ".") -> str:
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "UNAVAILABLE (not a git repo -- see stage1/repo_provenance.md)"


def _environment() -> dict:
    pkgs = {}
    for m in ("numpy", "pandas", "scipy", "anndata", "h5py"):
        try:
            pkgs[m] = __import__(m).__version__
        except Exception:
            pkgs[m] = "absent"
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": pkgs}


@dataclass
class RunRecord:
    run_name: str
    dataset: str
    dataset_version: str
    model: str
    split_key: str
    seed: int
    config: dict = field(default_factory=dict)
    checkpoint: Optional[str] = None
    notes: dict = field(default_factory=dict)
    metric_version: str = METRIC_VERSION
    git_commit: str = field(default_factory=_git_commit)
    environment: dict = field(default_factory=_environment)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        return asdict(self)


def _jsonable(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    if isinstance(o, pd.Series):
        return o.to_dict()
    return str(o)


def write_results(outdir: str | Path, record: RunRecord, results: dict,
                  tables: Optional[dict[str, pd.DataFrame]] = None) -> Path:
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)

    payload = {"record": record.to_dict(), "results": results}
    (out / "results.json").write_text(json.dumps(payload, indent=2, default=_jsonable),
                                      encoding="utf-8")

    flat = {k: v for k, v in results.items() if isinstance(v, (int, float, str, bool))}
    pd.DataFrame([{**{"run": record.run_name, "model": record.model,
                      "split": record.split_key, "seed": record.seed}, **flat}]).to_csv(
        out / "results.csv", index=False)

    for name, df in (tables or {}).items():
        df.to_csv(out / f"{name}.csv", index=False)

    (out / "report.md").write_text(_markdown(record, results, tables), encoding="utf-8")
    return out


def _markdown(record: RunRecord, results: dict, tables=None) -> str:
    L = [f"# Evaluation report — {record.run_name}", ""]
    L += ["## Provenance", "", "| Field | Value |", "|---|---|"]
    for k in ("dataset", "dataset_version", "model", "split_key", "seed",
              "checkpoint", "metric_version", "git_commit", "timestamp"):
        L.append(f"| {k} | `{record.to_dict().get(k)}` |")
    L.append(f"| python | `{record.environment.get('python')}` |")
    L += ["", "## Results", "", "| Metric | Value |", "|---|---|"]
    for k, v in results.items():
        if isinstance(v, (int, float, str, bool)):
            L.append(f"| {k} | {v} |")
    nested = {k: v for k, v in results.items() if isinstance(v, dict)}
    for k, v in nested.items():
        L += ["", f"### {k}", "", "```json", json.dumps(v, indent=2, default=_jsonable)[:4000], "```"]
    if tables:
        for name, df in tables.items():
            L += ["", f"### table: {name}", "", df.head(30).to_markdown(index=False)]
    L += ["", "---",
          "*Aggregate and macro-per-gene metrics are reported together by policy; "
          "neither substitutes for the other.*"]
    return "\n".join(L)
