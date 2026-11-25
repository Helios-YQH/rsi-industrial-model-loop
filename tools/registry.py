"""Unified run registry and SwanLab dedupe ledger.

Design
------
Every serious run owns one directory under ``runs/``::

    runs/<UTC timestamp>-<tag>-<git sha7>/
        manifest.json     # git state, command, model, platform limits, datasets, python
        ...               # whatever the run writes (summaries, trajectories, work/)

Finished runs get exactly one line in ``results/index.jsonl`` (idempotent by
``run_id``: re-finishing updates that line instead of appending a duplicate).
The selected artifact of each dataset is pointed at from
``results/best/<dataset>/meta.json`` (pointer + metrics + sha, never a copy),
and a small shareable subset can be copied to ``results/published/<run_id>/``
with :func:`publish_run` (summaries, trajectory markdown, health.json,
manifest; checkpoints and protocol dumps are never copied).

The SwanLab logging tools share one append-only dedupe ledger,
``results/swanlab-import/index.jsonl``, with one
``{"key", "run_name", "logged_at"}`` line per logged run.  Keys are stable
hashes of canonical JSON, so repeating a ``log_*`` invocation skips the run
that is already recorded instead of creating a duplicate SwanLab run.

Only the standard library is imported here, and the logging tools import
swanlab lazily, so ``--help``, dedupe-only runs and the unit tests work in an
environment without swanlab installed or configured.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]

SCHEMA_RUN = "contest-run/v1"
SCHEMA_INDEX = "contest-run-index/v1"
SCHEMA_BEST = "contest-best/v1"

DEFAULT_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_MAX_OUTPUT_TOKENS = 1600

#: Files that must never end up in ``results/published`` (checkpoints are big)
CHECKPOINT_SUFFIXES = frozenset({
    ".npz", ".npy", ".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".onnx",
    ".pkl", ".pickle", ".joblib", ".h5", ".hdf5", ".tar", ".zip", ".gz",
})
#: Directories whose content is working state, not a shareable summary
PUBLISH_SKIP_DIRS = frozenset({"work", "experiments", "__pycache__", ".git", "swanlog"})
#: Non-checkpoint run internals that are still not published
PUBLISH_FORBIDDEN_NAMES = frozenset({"history.jsonl", "training.json", "record.json"})

_TAG_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
_DATASET_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_GIT_CACHE = None


# ---------------------------------------------------------------------------
# small helpers


def utc_now():
    """Current UTC time as ``YYYY-MM-DDTHH:MM:SSZ`` (sortable, second precision)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_stamp():
    """Current UTC time as a compact filesystem-safe stamp (``YYYYMMDDTHHMMSSZ``)."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _resolve(path):
    """Resolve a user supplied path: relative paths are relative to the repo root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _rel(path):
    """Repo-relative POSIX path when possible, absolute POSIX path otherwise."""
    resolved = _resolve(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def results_root(root=None):
    """Directory that holds ``index.jsonl``, ``best/`` and ``published/``.

    ``root`` wins; otherwise ``$CONTEST_RESULTS_ROOT``; otherwise ``<repo>/results``.
    """
    if root is not None:
        return _resolve(root)
    env = os.environ.get("CONTEST_RESULTS_ROOT")
    return _resolve(env) if env else ROOT / "results"


def index_path(path=None):
    """Path of the run index (one JSON object per finished run)."""
    if path is not None:
        return _resolve(path)
    return results_root() / "index.jsonl"


def best_root(root=None):
    """Directory holding per-dataset best-artifact pointers."""
    if root is not None:
        return _resolve(root)
    return results_root() / "best"


def import_index_path(path=None):
    """Path of the shared SwanLab dedupe ledger."""
    if path is not None:
        return _resolve(path)
    return results_root() / "swanlab-import" / "index.jsonl"


def _atomic_write_text(target, text):
    """Write ``text`` to ``target`` through a sibling temp file + ``os.replace``."""
    target = _resolve(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    if temporary.parent != target.parent:  # defensive: never move across directories
        raise ValueError(f"atomic write tempfile would escape {target.parent}")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, target)


def _read_text(path):
    path = _resolve(path)
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def sha256_file(path):
    """Streaming SHA-256 of a file (used for artifact hashes, not for copying)."""
    digest = hashlib.sha256()
    with _resolve(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info():
    """``{sha, short, dirty}`` for the repo; ``unknown`` values outside a git checkout."""
    global _GIT_CACHE
    if _GIT_CACHE is not None:
        return dict(_GIT_CACHE)
    sha = ""
    dirty = None
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10, check=False)
        if head.returncode == 0:
            sha = head.stdout.strip()
        status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=10, check=False)
        if status.returncode == 0:
            dirty = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    _GIT_CACHE = {"sha": sha or None, "short": sha[:7] if sha else "unknown", "dirty": dirty}
    return dict(_GIT_CACHE)


def _safe_tag(tag):
    clean = _TAG_PATTERN.sub("-", str(tag or "")).strip("-._")
    return clean[:40] or "run"


def _safe_dataset(dataset):
    name = str(dataset or "")
    if not _DATASET_PATTERN.fullmatch(name):
        raise ValueError(f"invalid dataset name: {dataset!r}")
    return name


def _json_default(value):
    if isinstance(value, Path):
        return value.as_posix()
    return str(value)


def _canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      default=_json_default)


def dedupe_key(*parts):
    """Stable 16 hex character key for a canonicalised ``parts`` tuple.

    Used by the ``log_*`` tools so the same record always maps to the same key
    regardless of dict insertion order or process.
    """
    digest = hashlib.sha256(_canonical_json({"parts": list(parts)}).encode("utf-8")).hexdigest()
    return digest[:16]


# ---------------------------------------------------------------------------
# runs


def new_run_dir(tag, root="runs", *, datasets=("A", "B", "C"), model=None,
                command=None, max_output_tokens=None):
    """Create ``runs/<UTC>-<tag>-<git7>/manifest.json`` and return the directory."""
    run_root = _resolve(root)
    info = git_info()
    stamp = utc_stamp()
    clean_tag = _safe_tag(tag)
    base = f"{stamp}-{clean_tag}-{info['short']}"
    run_id = base
    suffix = 2
    while (run_root / run_id).exists():
        run_id = f"{base}-{suffix}"
        suffix += 1
    run_dir = run_root / run_id
    run_dir.mkdir(parents=True)

    if max_output_tokens is None:
        raw_limit = os.environ.get("CONTEST_MAX_OUTPUT_TOKENS", "")
        try:
            max_output_tokens = int(raw_limit) if raw_limit else DEFAULT_MAX_OUTPUT_TOKENS
        except ValueError:
            max_output_tokens = DEFAULT_MAX_OUTPUT_TOKENS
    if model is None:
        model = os.environ.get("PYTRIO_MODEL") or DEFAULT_MODEL

    manifest = {
        "schema": SCHEMA_RUN,
        "run_id": run_id,
        "tag": clean_tag,
        "path": _rel(run_dir),
        "status": "running",
        "created": utc_now(),
        "started": utc_now(),
        "finished": None,
        "git_sha": info["sha"],
        "git_short": info["short"],
        "dirty": info["dirty"],
        "command": command if command is not None else " ".join(sys.argv),
        "argv": list(sys.argv),
        "model": model,
        "max_output_tokens": int(max_output_tokens),
        "datasets": list(datasets),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "swanlab": None,
    }
    _atomic_write_text(run_dir / "manifest.json",
                       json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return run_dir


def write_manifest(run_dir, *, tag=None, datasets=("A", "B", "C"), model=None,
                   command=None, max_output_tokens=None, status="running", run_id=None):
    """Create or update ``manifest.json`` inside an existing run directory.

    ``run_abc_tests`` keeps its historical ``results/final-qwen27b/run-XX`` layout, so
    the manifest is attached after the run instead of creating a fresh ``runs/`` dir.
    Existing fields (created/started/finished/swanlab) are preserved on update.
    """
    run_path = _resolve(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    existing = {}
    path = run_path / "manifest.json"
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    info = git_info()
    if model is None:
        model = os.environ.get("PYTRIO_MODEL") or DEFAULT_MODEL
    if max_output_tokens is None:
        raw_limit = os.environ.get("CONTEST_MAX_OUTPUT_TOKENS", "")
        try:
            max_output_tokens = int(raw_limit) if raw_limit else DEFAULT_MAX_OUTPUT_TOKENS
        except ValueError:
            max_output_tokens = DEFAULT_MAX_OUTPUT_TOKENS
    manifest = {
        "schema": SCHEMA_RUN,
        "run_id": run_id or existing.get("run_id") or run_path.name,
        "tag": tag or existing.get("tag") or _safe_tag(run_path.name),
        "path": _rel(run_path),
        "status": status,
        "created": existing.get("created") or utc_now(),
        "started": existing.get("started") or utc_now(),
        "finished": existing.get("finished"),
        "git_sha": info["sha"],
        "git_short": info["short"],
        "dirty": info["dirty"],
        "command": command if command is not None else existing.get("command") or " ".join(sys.argv),
        "argv": list(sys.argv),
        "model": model,
        "max_output_tokens": int(max_output_tokens),
        "datasets": list(datasets),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "swanlab": existing.get("swanlab"),
    }
    _atomic_write_text(path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def _load_manifest(run_dir):
    path = _resolve(run_dir) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"no manifest.json in run directory: {_resolve(run_dir)}")
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_datasets(datasets):
    """Normalise ``{dataset: value | {final, proxy, balanced, artifact_sha256}}``."""
    if not isinstance(datasets, dict):
        raise TypeError("datasets must be a dict mapping dataset -> metrics")
    normalized = {}
    for dataset, value in datasets.items():
        if isinstance(value, dict):
            sha = value.get("artifact_sha256", value.get("sha256"))
            normalized[str(dataset)] = {
                "final": value.get("final"),
                "proxy": value.get("proxy"),
                "balanced": value.get("balanced"),
                "artifact_sha256": sha,
            }
        else:
            normalized[str(dataset)] = {
                "final": value,
                "proxy": None,
                "balanced": None,
                "artifact_sha256": None,
            }
    return normalized


def _index_lines(path):
    return [line for line in _read_text(path).splitlines() if line.strip()]


def _write_index_lines(path, lines):
    _atomic_write_text(path, "\n".join(lines) + "\n")


def finish_run(run_dir, datasets, *, index_file=None, swanlab=None):
    """Record ``run_dir`` in ``results/index.jsonl`` (idempotent by ``run_id``).

    The same run may be finished repeatedly (e.g. after a retry): its existing
    index line is replaced in place instead of appending a second line.  The
    run's ``manifest.json`` gets ``finished``/``status`` updated too.

    ``datasets`` maps dataset -> ``{"final", "proxy", "balanced",
    "artifact_sha256"}`` (or a bare final value).  Returns the index record.
    """
    run_path = _resolve(run_dir)
    manifest = _load_manifest(run_path)
    finished = utc_now()

    swanlab_info = {}
    if isinstance(manifest.get("swanlab"), dict):
        swanlab_info.update(manifest["swanlab"])
    if isinstance(swanlab, dict):
        swanlab_info.update(swanlab)

    record = {
        "schema": SCHEMA_INDEX,
        "run_id": manifest.get("run_id") or run_path.name,
        "path": _rel(run_path),
        "tag": manifest.get("tag"),
        "git_sha": manifest.get("git_sha"),
        "git_short": manifest.get("git_short"),
        "dirty": manifest.get("dirty"),
        "model": manifest.get("model"),
        "max_output_tokens": manifest.get("max_output_tokens"),
        "command": manifest.get("command"),
        "started": manifest.get("started"),
        "finished": finished,
        "datasets": _normalize_datasets(datasets),
        "swanlab": swanlab_info,
    }

    target = index_path(index_file)
    lines = _index_lines(target)
    replaced = False
    rebuilt = []
    for line in lines:
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            rebuilt.append(line)
            continue
        if isinstance(parsed, dict) and parsed.get("run_id") == record["run_id"]:
            if not replaced:
                rebuilt.append(json.dumps(record, ensure_ascii=False, allow_nan=False))
                replaced = True
            # drop an accidental duplicate line for the same run_id
            continue
        rebuilt.append(line)
    if not replaced:
        rebuilt.append(json.dumps(record, ensure_ascii=False, allow_nan=False))
    _write_index_lines(target, rebuilt)

    updated_manifest = dict(manifest)
    updated_manifest["finished"] = finished
    updated_manifest["status"] = "finished"
    if swanlab_info:
        updated_manifest["swanlab"] = swanlab_info
    _atomic_write_text(run_path / "manifest.json",
                       json.dumps(updated_manifest, ensure_ascii=False, indent=2) + "\n")
    return record


def read_index(index_file=None):
    """Read ``results/index.jsonl`` as a list of run records (skips broken lines)."""
    target = index_path(index_file)
    records = []
    for line in _index_lines(target):
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def find_run(run_id, index_file=None):
    """Return the index record for ``run_id`` or ``None``."""
    wanted = str(run_id)
    for record in read_index(index_file=index_file):
        if record.get("run_id") == wanted:
            return record
    return None


# ---------------------------------------------------------------------------
# best artifact pointers


def update_best(dataset, artifact_path, metrics, sha, run_id, *, root=None):
    """Point ``results/best/<dataset>/meta.json`` at an artifact (no copy).

    Stores the artifact path/hash, the measured metrics and the run that
    produced them, e.g.::

        {"dataset": "A", "run_id": "20261124T...-a10-abc1234",
         "artifact_path": "results/.../checkpoint.npz",
         "artifact_sha256": "...", "metrics": {"macro_f1": 0.7382},
         "updated_at": "..."}
    """
    name = _safe_dataset(dataset)
    meta = {
        "schema": SCHEMA_BEST,
        "dataset": name,
        "run_id": str(run_id),
        "artifact_path": _rel(artifact_path),
        "artifact_sha256": str(sha),
        "metrics": dict(metrics or {}),
        "updated_at": utc_now(),
    }
    directory = best_root(root) / name
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(directory / "meta.json",
                       json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return meta


# ---------------------------------------------------------------------------
# publishing a small, shareable subset


def _publishable(relative):
    """Whether a run-relative file belongs in the published subset."""
    parts = [part.lower() for part in relative.parts]
    name = relative.name.lower()
    if relative.as_posix() == "manifest.json":
        return True
    if name == "health.json":
        return True
    if name in ("proxy.jsonl", "proxy_gate.json"):
        return True
    if "summaries" in parts[:-1]:
        return True
    if name == "summary.json":
        return True
    if name.startswith("summary-") and name.endswith(".json"):
        return True
    if name.endswith(".md") and "trajectory" in name:
        return True
    return False


def _forbidden(relative):
    """Checkpoints, protocol dumps and work state are never published."""
    parts = [part.lower() for part in relative.parts]
    name = relative.name.lower()
    if any(part in PUBLISH_SKIP_DIRS for part in parts[:-1]):
        return True
    if relative.suffix.lower() in CHECKPOINT_SUFFIXES:
        return True
    if "checkpoint" in name:
        return True
    if name == "protocol.json" or name.startswith("protocol"):
        return True
    if name in PUBLISH_FORBIDDEN_NAMES:
        return True
    return False


def publish_run(run_dir, published_root=None):
    """Copy the shareable subset of ``run_dir`` to ``results/published/<run_id>/``.

    Only summaries (``summaries/**``, ``**/summary.json``), trajectory
    markdown, ``health.json`` and the run ``manifest.json`` are copied.
    Checkpoints, protocol dumps and ``work/`` state are skipped.  Existing
    files at the destination are overwritten, never deleted.

    Returns ``{"run_id", "dest", "files": [...]}`` with repo-relative paths.
    """
    run_path = _resolve(run_dir)
    if not run_path.is_dir():
        raise FileNotFoundError(f"no run directory: {run_path}")
    manifest_path = run_path / "manifest.json"
    manifest = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_id = manifest.get("run_id") or run_path.name

    destination = (_resolve(published_root) if published_root is not None
                   else results_root() / "published") / run_id
    destination_resolved = destination.resolve()
    if run_path.resolve() == destination_resolved or run_path.resolve() in destination_resolved.parents:
        raise ValueError("published_root must not live inside the run directory")
    destination.mkdir(parents=True, exist_ok=True)

    files = []
    for source in sorted(run_path.rglob("*")):
        if not source.is_file():
            continue
        relative = source.relative_to(run_path)
        if not _publishable(relative):
            continue
        if _forbidden(relative):
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files.append(relative.as_posix())
    return {"run_id": run_id, "dest": _rel(destination), "files": sorted(files)}


# ---------------------------------------------------------------------------
# SwanLab import dedupe ledger


def load_import_index(path=None):
    """Read the dedupe ledger as ``{key: entry}``.

    The ledger is JSONL, one ``{"key", "run_name", "logged_at"}`` object per
    line.  A legacy JSON object mapping ``key -> {"name", "url"}`` (the old
    ``results/swanlab-import/*.json`` files) is also accepted for read-only
    compatibility.
    """
    target = import_index_path(path)
    entries = {}
    text = _read_text(target)
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("key"), str):
            entries[item["key"]] = item
            continue
        for key, value in item.items():
            if isinstance(value, dict):
                entries.setdefault(key, dict(value, key=key))
            else:
                entries.setdefault(key, {"key": key, "value": value})
    if not entries:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return entries
        if isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(value, dict):
                    entries.setdefault(key, dict(value, key=key))
                else:
                    entries.setdefault(key, {"key": key, "value": value})
    return entries


def is_imported(key, path=None):
    """Whether ``key`` is already recorded in the dedupe ledger."""
    return str(key) in load_import_index(path)


def mark_imported(key, run_name=None, *, url=None, path=None, logged_at=None):
    """Append one ledger line for ``key``; a repeated key is a no-op.

    Returns the stored entry (the already existing one when the key is known).
    """
    target = import_index_path(path)
    entry = {
        "key": str(key),
        "run_name": run_name,
        "logged_at": logged_at or utc_now(),
    }
    if url:
        entry["url"] = url
    existing = load_import_index(target)
    if entry["key"] in existing:
        return existing[entry["key"]]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
