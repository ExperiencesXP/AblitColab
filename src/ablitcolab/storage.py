"""Durable Drive-safe storage layout, verified atomic publication, and single-writer locking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable
import uuid

from ablitcolab.deadline import utc_now_iso
from ablitcolab.metrics import redact_secrets


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize payload deterministically to UTF-8 JSON bytes for digesting."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def canonical_json_digest(payload: Any) -> str:
    """Compute canonical SHA256 hex digest of a JSON-serializable object."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


@dataclass(frozen=True)
class PublishVerification:
    """Result of writing a file via temp->close->replace->readback verification."""

    path: str
    confirmed: bool
    status: str  # "confirmed" | "unknown"
    sha256: str | None
    attempts: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StorageLayout:
    """Canonical V1/V2/V3 directory hierarchy rooted at <drive_root>."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.batch_dir = self.root / "batch"
        self.pending_dir = self.batch_dir / "pending"
        self.completed_dir = self.batch_dir / "completed"
        self.failed_dir = self.batch_dir / "failed"
        self.archive_dir = self.batch_dir / "archive"
        self.sessions_dir = self.root / "sessions"
        self.runs_dir = self.root / "runs"
        self.bin_dir = self.root / "bin"
        self.subagent_dir = self.root / "subagent"
        self.orchestrator_dir = self.root / "orchestrator"
        self.experiments_dir = self.root / "experiments"
        self.live_endpoint_path = self.root / "live_endpoint.json"

    def ensure_dirs(self) -> None:
        for directory in (
            self.root,
            self.batch_dir,
            self.pending_dir,
            self.completed_dir,
            self.failed_dir,
            self.archive_dir,
            self.sessions_dir,
            self.runs_dir,
            self.bin_dir,
            self.subagent_dir,
            self.orchestrator_dir,
            self.experiments_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id: str) -> Path:
        path = self.runs_dir / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def session_dir(self, session_id: str) -> Path:
        path = self.sessions_dir / session_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def orchestrator_run_dir(self, workflow_id: str) -> Path:
        path = self.orchestrator_dir / workflow_id
        path.mkdir(parents=True, exist_ok=True)
        return path


def _fsync_dir_best_effort(directory: Path) -> None:
    """Best-effort fsync on parent directory (Drive FUSE may return EINVAL)."""
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


class DurableWriter:
    """Write-temp -> flush/fsync -> close -> replace -> read-back verify writer.

    Designed for Google Drive FUSE mounts where a rename or fixed sleep alone
    cannot prove cross-client visibility or durability. Unconfirmed writes are
    explicitly reported as status="unknown".
    """

    def __init__(
        self,
        *,
        verify_retries: int = 3,
        verify_backoff_seconds: float = 0.25,
        fault_injector: Callable[[Path], None] | None = None,
    ) -> None:
        self._verify_retries = max(1, verify_retries)
        self._verify_backoff_seconds = max(0.0, verify_backoff_seconds)
        self._fault_injector = fault_injector

    def write_json_verified(
        self,
        target: Path,
        payload: Any,
        *,
        redact: bool = True,
        deadline_monotonic: float | None = None,
    ) -> PublishVerification:
        safe_payload = redact_secrets(payload) if redact else payload
        expected_digest = canonical_json_digest(safe_payload)
        encoded = (
            json.dumps(safe_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        ).encode("utf-8")

        tmp_path: Path | None = None
        try:
            if self._fault_injector is not None:
                self._fault_injector(target)

            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_name = f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            tmp_path = target.parent / tmp_name

            with tmp_path.open("wb") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())

            os.replace(tmp_path, target)
            tmp_path = None
            _fsync_dir_best_effort(target.parent)
        except OSError as exc:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            return PublishVerification(
                path=str(target),
                confirmed=False,
                status="unknown",
                sha256=None,
                attempts=1,
                error=f"write/replace failed: {exc}",
            )

        last_err: str | None = None
        for attempt in range(1, self._verify_retries + 1):
            try:
                raw = target.read_bytes()
                parsed = json.loads(raw.decode("utf-8"))
                actual_digest = canonical_json_digest(parsed)
                if actual_digest == expected_digest:
                    return PublishVerification(
                        path=str(target),
                        confirmed=True,
                        status="confirmed",
                        sha256=actual_digest,
                        attempts=attempt,
                    )
                last_err = f"readback digest mismatch ({actual_digest} != {expected_digest})"
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                last_err = f"readback failed: {exc}"

            if attempt < self._verify_retries:
                sleep_s = self._verify_backoff_seconds * attempt
                if deadline_monotonic is not None:
                    rem = deadline_monotonic - time.monotonic()
                    if rem <= 0:
                        break
                    sleep_s = min(sleep_s, rem)
                if sleep_s > 0:
                    time.sleep(sleep_s)

        return PublishVerification(
            path=str(target),
            confirmed=False,
            status="unknown",
            sha256=None,
            attempts=self._verify_retries,
            error=last_err or "readback verification unconfirmed",
        )

    def write_text_verified(
        self,
        target: Path,
        content: str,
        *,
        redact: bool = True,
        deadline_monotonic: float | None = None,
    ) -> PublishVerification:
        safe_content = redact_secrets(content) if redact else content
        encoded = safe_content.encode("utf-8")
        expected_sha = hashlib.sha256(encoded).hexdigest()

        tmp_path: Path | None = None
        try:
            if self._fault_injector is not None:
                self._fault_injector(target)

            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_name = f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            tmp_path = target.parent / tmp_name

            with tmp_path.open("wb") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())

            os.replace(tmp_path, target)
            tmp_path = None
            _fsync_dir_best_effort(target.parent)
        except OSError as exc:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            return PublishVerification(
                path=str(target),
                confirmed=False,
                status="unknown",
                sha256=None,
                attempts=1,
                error=f"write/replace failed: {exc}",
            )

        last_err: str | None = None
        for attempt in range(1, self._verify_retries + 1):
            try:
                actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
                if actual_sha == expected_sha:
                    return PublishVerification(
                        path=str(target),
                        confirmed=True,
                        status="confirmed",
                        sha256=actual_sha,
                        attempts=attempt,
                    )
                last_err = f"readback sha mismatch ({actual_sha} != {expected_sha})"
            except OSError as exc:
                last_err = f"readback failed: {exc}"
            if attempt < self._verify_retries:
                sleep_s = self._verify_backoff_seconds * attempt
                if deadline_monotonic is not None:
                    rem = deadline_monotonic - time.monotonic()
                    if rem <= 0:
                        break
                    sleep_s = min(sleep_s, rem)
                if sleep_s > 0:
                    time.sleep(sleep_s)

        return PublishVerification(
            path=str(target),
            confirmed=False,
            status="unknown",
            sha256=None,
            attempts=self._verify_retries,
            error=last_err or "readback verification unconfirmed",
        )

    def append_jsonl_verified(
        self,
        target: Path,
        record: dict[str, Any],
        *,
        redact: bool = True,
    ) -> PublishVerification:
        """Append a JSONL line durably via rewrite-temp-replace to stay Drive/FUSE safe."""
        safe_record = redact_secrets(record) if redact else record
        line = json.dumps(safe_record, sort_keys=True, ensure_ascii=False)
        existing = ""
        if target.exists():
            try:
                existing = target.read_text(encoding="utf-8")
            except OSError as exc:
                return PublishVerification(
                    path=str(target),
                    confirmed=False,
                    status="unknown",
                    sha256=None,
                    attempts=1,
                    error=f"failed reading existing jsonl before append: {exc}",
                )
        if existing and not existing.endswith("\n"):
            existing += "\n"
        return self.write_text_verified(target, existing + line + "\n", redact=False)

    def archive_file_verified(
        self,
        src: Path,
        dst_dir: Path,
        *,
        target_name: str | None = None,
    ) -> PublishVerification:
        """Move an input file to archive/ and verify readability at destination."""
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / (target_name or src.name)
        try:
            if self._fault_injector is not None:
                self._fault_injector(dst)
            expected_sha = hashlib.sha256(src.read_bytes()).hexdigest()
            try:
                os.replace(src, dst)
            except OSError as exc:
                if exc.errno == errno.EXDEV:
                    shutil.copy2(src, dst)
                    src.unlink()
                else:
                    raise
            _fsync_dir_best_effort(dst_dir)
            actual_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            if actual_sha == expected_sha:
                return PublishVerification(
                    path=str(dst),
                    confirmed=True,
                    status="confirmed",
                    sha256=actual_sha,
                    attempts=1,
                )
            return PublishVerification(
                path=str(dst),
                confirmed=False,
                status="unknown",
                sha256=None,
                attempts=1,
                error="archived file digest mismatch",
            )
        except OSError as exc:
            return PublishVerification(
                path=str(dst),
                confirmed=False,
                status="unknown",
                sha256=None,
                attempts=1,
                error=f"archive failed: {exc}",
            )


class SingleWriterLockError(RuntimeError):
    """Raised when another active writer holds the batch directory lock."""


class SingleWriterLock:
    """Exclusive advisory lock enforcing one active writer per batch directory."""

    def __init__(
        self,
        batch_dir: Path,
        run_id: str,
        *,
        stale_after_seconds: float = 9000.0,
    ) -> None:
        self.lock_path = batch_dir / ".active_writer.lock"
        self.run_id = run_id
        self.stale_after_seconds = stale_after_seconds
        self._acquired = False

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "run_id": self.run_id,
                "pid": os.getpid(),
                "acquired_at_utc": utc_now_iso(),
                "acquired_epoch": time.time(),
            },
            sort_keys=True,
        ).encode("utf-8")

        for _ in range(2):
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                try:
                    os.write(fd, payload)
                    os.fsync(fd)
                finally:
                    os.close(fd)
                self._acquired = True
                return
            except FileExistsError:
                if not self._try_clear_stale_lock():
                    existing = self._read_lock_info()
                    raise SingleWriterLockError(
                        f"Batch directory already locked by active writer: {existing}"
                    )

        raise SingleWriterLockError(f"Could not acquire single-writer lock at {self.lock_path}")

    def _read_lock_info(self) -> dict[str, Any]:
        try:
            return json.loads(self.lock_path.read_text(encoding="utf-8"))
        except Exception:
            return {"raw_path": str(self.lock_path)}

    def _try_clear_stale_lock(self) -> bool:
        info = self._read_lock_info()
        acquired_epoch = info.get("acquired_epoch")
        if isinstance(acquired_epoch, (int, float)):
            age = time.time() - float(acquired_epoch)
            if age > self.stale_after_seconds:
                try:
                    self.lock_path.unlink(missing_ok=True)
                    return True
                except OSError:
                    return False
        return False

    def release(self) -> None:
        if not self._acquired:
            return
        try:
            info = self._read_lock_info()
            if info.get("run_id") == self.run_id:
                self.lock_path.unlink(missing_ok=True)
        except OSError:
            pass
        finally:
            self._acquired = False

    def __enter__(self) -> "SingleWriterLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()
