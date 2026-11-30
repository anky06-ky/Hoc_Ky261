"""Run directories, meta.json and status.json (SPEC §6.3). No torch import at module level.

Layout: runs/<hostname>/<YYYYMMDD-HHMM>_<job>[-N]/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from la.schemas import META_SCHEMA

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNS_ROOT = PROJECT_ROOT / "runs"
_DIR_RE = re.compile(r"^(?P<stamp>\d{8}-\d{4})_(?P<job>[a-z0-9_]+?)(?:-(?P<n>\d+))?$")
_HASH_SUFFIXES = (".py", ".yaml", ".sh", ".txt")


def hostname_short() -> str:
    return socket.gethostname().split(".")[0]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json_atomic(path: str | os.PathLike, obj: Any) -> None:
    """Write JSON via a temp file + os.replace, so readers never see a partial file."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def create_run_dir(job: str, root: str | os.PathLike | None = None,
                   when: datetime | None = None) -> str:
    """Create runs/<host>/<YYYYMMDD-HHMM>_<job>; on collision append -2, -3, ..."""
    if not re.match(r"^[a-z0-9_]+$", job):
        raise ValueError(f"job {job!r} must match [a-z0-9_]+")
    base = Path(root) if root is not None else RUNS_ROOT
    host_dir = base / hostname_short()
    host_dir.mkdir(parents=True, exist_ok=True)
    stamp = (when or datetime.now()).strftime("%Y%m%d-%H%M")
    n = 1
    while True:
        name = f"{stamp}_{job}" if n == 1 else f"{stamp}_{job}-{n}"
        p = host_dir / name
        try:
            p.mkdir()
        except FileExistsError:
            n += 1
            continue
        return str(p)


def run_id_of(run_dir: str | os.PathLike) -> str:
    p = Path(run_dir).resolve()
    return f"{p.parent.name}/{p.name}"


def list_run_dirs(job: str, root: str | os.PathLike | None = None) -> list[str]:
    """Run dirs of this job on this host, oldest first."""
    host_dir = (Path(root) if root is not None else RUNS_ROOT) / hostname_short()
    if not host_dir.is_dir():
        return []
    found = []
    for p in host_dir.iterdir():
        m = _DIR_RE.match(p.name)
        if p.is_dir() and m and m.group("job") == job:
            found.append((m.group("stamp"), int(m.group("n") or 1), str(p)))
    return [p for _, _, p in sorted(found)]


def find_resumable(job: str, root: str | os.PathLike | None = None) -> str | None:
    """Newest run dir of this job+host whose exit_code is missing or non-zero."""
    for p in reversed(list_run_dirs(job, root)):
        ec = Path(p) / "exit_code"
        if not ec.exists():
            return p
        try:
            code = int(ec.read_text().strip() or "1")
        except ValueError:
            return p
        return p if code != 0 else None
    return None


def src_sha256(paths=("src", "configs", "scripts"), root: str | os.PathLike | None = None) -> str:
    """sha256 over sorted (relative path, bytes) of *.py, *.yaml, *.sh, *.txt."""
    base = Path(root) if root is not None else PROJECT_ROOT
    files: list[Path] = []
    for rel in paths:
        top = base / rel
        if top.is_file():
            files.append(top)
            continue
        if not top.is_dir():
            continue
        for p in top.rglob("*"):
            if p.is_file() and p.suffix in _HASH_SUFFIXES and "__pycache__" not in p.parts:
                files.append(p)
    h = hashlib.sha256()
    for p in sorted(files, key=lambda q: q.relative_to(base).as_posix()):
        rel = p.relative_to(base).as_posix()
        h.update(rel.encode("utf-8") + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def file_sha256(path: str | os.PathLike) -> Optional[str]:
    p = Path(path)
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_info(root: str | os.PathLike | None = None) -> dict:
    base = Path(root) if root is not None else PROJECT_ROOT
    if not (base / ".git").exists():
        return {"git_commit": None, "git_dirty": None}
    try:
        commit = subprocess.run(["git", "-C", str(base), "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=20, check=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(base), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=60, check=True).stdout
        return {"git_commit": commit or None, "git_dirty": bool(status.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}


def software_info() -> dict:
    """Python/torch/transformers versions. torch is read only if already imported."""
    from importlib import metadata
    info: dict[str, Any] = {"python": platform.python_version(), "torch": None,
                            "transformers": None, "cuda_runtime": None}
    try:
        info["transformers"] = metadata.version("transformers")
    except metadata.PackageNotFoundError:
        pass
    torch = sys.modules.get("torch")
    if torch is not None:
        info["torch"] = getattr(torch, "__version__", None)
        info["cuda_runtime"] = getattr(getattr(torch, "version", None), "cuda", None)
    else:
        try:
            info["torch"] = metadata.version("torch")
        except metadata.PackageNotFoundError:
            pass
    return info


def write_meta(run_dir: str, cfg_dict: dict, extra: dict) -> None:
    """Create or update meta.json (schema la.meta/1).

    On an existing meta.json (resume) the original start_time is kept, the resume time is
    appended to "resumed_at", and end_time/exit_status are reset unless `extra` sets them.
    Provenance (hostname, git_commit, git_dirty, src_sha256) also keeps the original values;
    each resume's own values go to "resumes", and "provenance_mixed" is set when any differ,
    because preds.jsonl then holds lines from more than one code version or machine.
    """
    path = Path(run_dir) / "meta.json"
    old: dict = read_json(path) if path.exists() else {}
    model = cfg_dict.get("model", {}) if cfg_dict else {}
    meta: dict[str, Any] = {
        "schema": META_SCHEMA,
        "run_id": run_id_of(run_dir),
        "job": cfg_dict.get("job") if cfg_dict else None,
        "phase": cfg_dict.get("phase") if cfg_dict else None,
        "hostname": hostname_short(),
        "start_time": old.get("start_time") or now_iso(),
        "end_time": None,
        "exit_status": None,
        "cmdline": " ".join([sys.executable] + sys.argv),
        **git_info(),
        "src_sha256": src_sha256(),
        **software_info(),
        "driver": None,
        "gpu_name": None,
        "dtype": model.get("dtype"),
        "attn": "sdpa",
        "patches": model.get("patches"),
        "backend_report": {},
        "model_dir": model.get("dir"),
        "model_index_sha256": (file_sha256(Path(model["dir"]) / "model.safetensors.index.json")
                               if model.get("dir") else None),
        "adapter": model.get("adapter"),
        "in_token_limit": model.get("in_token_limit"),
        "datasets": {},
        "generation": cfg_dict.get("generation") if cfg_dict else None,
        "variants": (cfg_dict.get("decoding") or {}).get("variants") if cfg_dict else None,
        "n_runs_planned": 0,
        "gpu_other_procs_at_start": [],
    }
    if old:
        meta["resumed_at"] = list(old.get("resumed_at", [])) + [now_iso()]
        for k in ("gpu_other_procs_at_start", "driver", "gpu_name"):
            if old.get(k):
                meta[k] = old[k]
        prov = ("hostname", "git_commit", "git_dirty", "src_sha256")
        now = {k: meta[k] for k in prov}
        meta["resumes"] = list(old.get("resumes", [])) + [dict(now, time=meta["resumed_at"][-1])]
        for k in prov:
            if k in old:
                meta[k] = old[k]
        mixed = bool(old.get("provenance_mixed")) or any(now[k] != meta[k] for k in prov)
        meta["provenance_mixed"] = mixed
        if mixed:
            print(f"WARNING: resuming {run_dir} with different provenance than the original "
                  f"run (see meta.json 'resumes'); preds.jsonl mixes code versions/hosts",
                  file=sys.stderr)
    meta.update(extra)
    write_json_atomic(path, meta)


def update_meta(run_dir: str, **fields: Any) -> None:
    path = Path(run_dir) / "meta.json"
    meta = read_json(path) if path.exists() else {"schema": META_SCHEMA, "run_id": run_id_of(run_dir)}
    meta.update(fields)
    write_json_atomic(path, meta)


def write_status(run_dir: str, done: int, total: int, eta_s: Optional[float],
                 current: Optional[dict]) -> None:
    write_json_atomic(Path(run_dir) / "status.json",
                      {"done": int(done), "total": int(total),
                       "eta_s": None if eta_s is None else round(float(eta_s), 1),
                       "updated": now_iso(), "current": current})


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m la.runner.rundir")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create", help="create a run dir and print its path")
    c.add_argument("--job", required=True)
    c.add_argument("--root", default=None)
    r = sub.add_parser("resumable", help="print the newest unfinished run dir of a job")
    r.add_argument("--job", required=True)
    r.add_argument("--root", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "create":
        print(create_run_dir(a.job, root=a.root))
        return 0
    p = find_resumable(a.job, root=a.root)
    if p is None:
        return 1
    print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
