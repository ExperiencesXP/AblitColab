"""V2 Sub-Agent asynchronous read-only mailbox over Drive REST v3 (with local ID-addressed test backend).

Implements the exact V2 Sub-Agent contract from Colab-Inference-Design.md:
- Folder and object addressing strictly by ID
- Capture `changes.getStartPageToken` BEFORE initial inventory
- Drain all `changes.list` pages, filter by folder, advance durable cursor ONLY after processing
- Deduplicate replayed changes by `(job_id, input_digest)` and reject reused IDs with changed input
- Upload result, read back by file ID with matching digest, retry transient failures with bounded backoff
- Publish expiring worker heartbeat (`worker_run_id`) and scope stop requests strictly to that run
- Measure cross-client visibility latency and detect stale workers
- Exit cleanly after queue drain + measured warm idle window
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Protocol
from urllib.parse import urlencode
import uuid

from ablitcolab.client import CancellationToken, CompletionResult, classify_truncation_phase
from ablitcolab.deadline import RuntimeBudget, utc_now_iso
from ablitcolab.manifest import (
    DEFAULT_BATCH_REASONING_EFFORT,
    ModelManifest,
    SUPPORTED_REASONING_EFFORTS,
    SamplingConfig,
    ServingProfile,
)
from ablitcolab.server import LlamaServerManager
from ablitcolab.storage import DurableWriter, canonical_json_bytes, canonical_json_digest


def _utc_iso_plus(seconds: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def _parse_iso_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


@dataclass(frozen=True)
class MailboxFileMeta:
    file_id: str
    name: str
    parent_id: str
    sha256: str | None = None
    created_at_utc: str | None = None
    trashed: bool = False


@dataclass(frozen=True)
class MailboxChange:
    file_id: str
    removed: bool
    meta: MailboxFileMeta | None = None


@dataclass(frozen=True)
class MailboxChangesPage:
    changes: tuple[MailboxChange, ...]
    next_page_token: str | None
    new_start_page_token: str | None


class DriveMailboxBackend(Protocol):
    """Minimal Drive REST v3 subset required by the V2 Sub-Agent mailbox protocol."""

    def get_start_page_token(self) -> str: ...

    def list_changes(self, page_token: str) -> MailboxChangesPage: ...

    def list_folder(self, folder_id: str) -> list[MailboxFileMeta]: ...

    def upload_json(
        self,
        *,
        parent_id: str,
        name: str,
        payload: dict[str, Any],
        existing_file_id: str | None = None,
    ) -> MailboxFileMeta: ...

    def download_bytes(self, file_id: str) -> bytes: ...

    def get_file_meta(self, file_id: str) -> MailboxFileMeta | None: ...


@dataclass(frozen=True)
class MailboxFolders:
    requests_folder_id: str
    results_folder_id: str
    heartbeats_folder_id: str
    control_folder_id: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


class LocalFilesystemMailboxBackend:
    """ID-addressed local filesystem implementation of Drive REST v3 Changes API semantics.

    Used for offline end-to-end tests and local Drive-mount fallback while exercising the
    exact same startPageToken, changes.list pagination, read-back verification, and fault paths.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        fault_injector: Callable[[str, str], None] | None = None,
    ) -> None:
        self.root = Path(root)
        self.objects_dir = self.root / "objects"
        self.index_path = self.root / "index.json"
        self._lock = threading.Lock()
        self._fault_injector = fault_injector
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        if not self.index_path.exists():
            self._save_index({"files": {}, "changes": [], "folders": {}})

    def ensure_default_folders(self) -> MailboxFolders:
        with self._lock:
            idx = self._load_index()
            folders = idx.setdefault("folders", {})
            for key in ("requests", "results", "heartbeats", "control"):
                folders.setdefault(key, f"fld_{key}")
            self._save_index(idx)
            return MailboxFolders(
                requests_folder_id=folders["requests"],
                results_folder_id=folders["results"],
                heartbeats_folder_id=folders["heartbeats"],
                control_folder_id=folders["control"],
            )

    def _load_index(self) -> dict[str, Any]:
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _save_index(self, data: dict[str, Any]) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.index_path)

    def get_start_page_token(self) -> str:
        with self._lock:
            idx = self._load_index()
            return str(len(idx.get("changes", [])))

    def list_changes(self, page_token: str, *, page_size: int = 50) -> MailboxChangesPage:
        if self._fault_injector is not None:
            self._fault_injector("list_changes", page_token)
        with self._lock:
            idx = self._load_index()
            all_changes = idx.get("changes", [])
            start = max(0, int(page_token))
            end = min(len(all_changes), start + page_size)
            page_items: list[MailboxChange] = []
            files_map = idx.get("files", {})
            for ch in all_changes[start:end]:
                fid = str(ch["file_id"])
                finfo = files_map.get(fid)
                meta = (
                    MailboxFileMeta(
                        file_id=fid,
                        name=str(finfo["name"]),
                        parent_id=str(finfo["parent_id"]),
                        sha256=finfo.get("sha256"),
                        created_at_utc=finfo.get("created_at_utc"),
                        trashed=bool(finfo.get("trashed", False)),
                    )
                    if finfo is not None
                    else None
                )
                page_items.append(
                    MailboxChange(file_id=fid, removed=bool(ch.get("removed", False)), meta=meta)
                )
            if end < len(all_changes):
                return MailboxChangesPage(
                    changes=tuple(page_items),
                    next_page_token=str(end),
                    new_start_page_token=None,
                )
            return MailboxChangesPage(
                changes=tuple(page_items),
                next_page_token=None,
                new_start_page_token=str(len(all_changes)),
            )

    def list_folder(self, folder_id: str) -> list[MailboxFileMeta]:
        with self._lock:
            idx = self._load_index()
            out: list[MailboxFileMeta] = []
            for fid, finfo in idx.get("files", {}).items():
                if finfo.get("parent_id") == folder_id and not finfo.get("trashed", False):
                    out.append(
                        MailboxFileMeta(
                            file_id=fid,
                            name=str(finfo["name"]),
                            parent_id=str(finfo["parent_id"]),
                            sha256=finfo.get("sha256"),
                            created_at_utc=finfo.get("created_at_utc"),
                            trashed=False,
                        )
                    )
            return out

    def upload_json(
        self,
        *,
        parent_id: str,
        name: str,
        payload: dict[str, Any],
        existing_file_id: str | None = None,
    ) -> MailboxFileMeta:
        if self._fault_injector is not None:
            self._fault_injector("upload_json", name)
        encoded = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        sha = hashlib.sha256(encoded).hexdigest()
        fid = existing_file_id or f"file_{uuid.uuid4().hex[:12]}"
        obj_path = self.objects_dir / f"{fid}.json"
        tmp = obj_path.with_suffix(".tmp")
        tmp.write_bytes(encoded)
        tmp.replace(obj_path)
        now_iso = utc_now_iso()
        with self._lock:
            idx = self._load_index()
            idx["files"][fid] = {
                "name": name,
                "parent_id": parent_id,
                "sha256": sha,
                "created_at_utc": now_iso,
                "trashed": False,
            }
            idx["changes"].append({"file_id": fid, "removed": False, "at_utc": now_iso})
            self._save_index(idx)
        return MailboxFileMeta(
            file_id=fid,
            name=name,
            parent_id=parent_id,
            sha256=sha,
            created_at_utc=now_iso,
            trashed=False,
        )

    def download_bytes(self, file_id: str) -> bytes:
        if self._fault_injector is not None:
            self._fault_injector("download_bytes", file_id)
        obj_path = self.objects_dir / f"{file_id}.json"
        if not obj_path.exists():
            raise FileNotFoundError(f"Mailbox object {file_id} not found")
        return obj_path.read_bytes()

    def get_file_meta(self, file_id: str) -> MailboxFileMeta | None:
        with self._lock:
            idx = self._load_index()
            finfo = idx.get("files", {}).get(file_id)
            if finfo is None:
                return None
            return MailboxFileMeta(
                file_id=file_id,
                name=str(finfo["name"]),
                parent_id=str(finfo["parent_id"]),
                sha256=finfo.get("sha256"),
                created_at_utc=finfo.get("created_at_utc"),
                trashed=bool(finfo.get("trashed", False)),
            )


class GoogleDriveRestV3Backend:
    """Direct Google Drive REST API v3 client using stdlib HTTPS + OAuth2 Bearer token.

    Accepts a scoped OAuth2 access token (or token provider callable using google-auth /
    Colab Secrets service account credentials). Supports shared drives (`supportsAllDrives=true`).
    """

    def __init__(
        self,
        *,
        token_provider: Callable[[], str],
        drive_id: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._token_provider = token_provider
        self.drive_id = drive_id
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_secret_or_env(
        cls,
        *,
        drive_id: str | None = None,
        oauth_token: str | None = None,
        service_account_json: str | None = None,
    ) -> "GoogleDriveRestV3Backend":
        """Build a Drive REST v3 backend from explicit token, Colab Secrets, or environment."""
        sa_raw = service_account_json or os.environ.get("DRIVE_SERVICE_ACCOUNT_JSON")
        tok_raw = oauth_token or os.environ.get("DRIVE_OAUTH_TOKEN")
        if not sa_raw and not tok_raw:
            try:
                from google.colab import userdata  # type: ignore[import-not-found]

                sa_raw = userdata.get("DRIVE_SERVICE_ACCOUNT_JSON") or None
                tok_raw = userdata.get("DRIVE_OAUTH_TOKEN") or None
            except Exception:
                pass

        if tok_raw:
            static_tok = str(tok_raw).strip()
            return cls(token_provider=lambda: static_tok, drive_id=drive_id)

        if sa_raw:
            try:
                from google.auth.transport.requests import Request  # type: ignore[import-not-found]
                from google.oauth2 import service_account  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "google-auth is required for DRIVE_SERVICE_ACCOUNT_JSON authentication"
                ) from exc
            info = json.loads(sa_raw) if isinstance(sa_raw, str) and sa_raw.strip().startswith("{") else json.loads(Path(sa_raw).read_text(encoding="utf-8"))
            creds = service_account.Credentials.from_service_account_info(
                info, scopes=["https://www.googleapis.com/auth/drive"]
            )

            def _get_sa_token() -> str:
                if not creds.valid or creds.expired:
                    creds.refresh(Request())
                assert creds.token
                return str(creds.token)

            return cls(token_provider=_get_sa_token, drive_id=drive_id)

        raise RuntimeError(
            "No Drive REST v3 credentials found. Provide DRIVE_OAUTH_TOKEN or DRIVE_SERVICE_ACCOUNT_JSON "
            "via Colab Secrets or environment variables."
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        body: bytes | None = None,
        content_type: str | None = None,
    ) -> tuple[int, bytes]:
        qs = f"?{urlencode(query)}" if query else ""
        conn = http.client.HTTPSConnection("www.googleapis.com", 443, timeout=self.timeout_seconds)
        try:
            headers = {"Authorization": f"Bearer {self._token_provider()}"}
            if content_type:
                headers["Content-Type"] = content_type
            conn.request(method, f"{path}{qs}", body=body, headers=headers)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def _common_drive_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"supportsAllDrives": "true"}
        if self.drive_id:
            params["driveId"] = self.drive_id
            params["includeItemsFromAllDrives"] = "true"
        return params

    def get_start_page_token(self) -> str:
        params = self._common_drive_params()
        status, raw = self._request("GET", "/drive/v3/changes/startPageToken", query=params)
        if status != 200:
            raise RuntimeError(f"Drive getStartPageToken failed (HTTP {status}): {raw[:300]!r}")
        data = json.loads(raw.decode("utf-8"))
        return str(data["startPageToken"])

    def list_changes(self, page_token: str) -> MailboxChangesPage:
        params = {
            **self._common_drive_params(),
            "pageToken": page_token,
            "includeItemsFromAllDrives": "true",
            "fields": "nextPageToken,newStartPageToken,changes(fileId,removed,file(id,name,parents,sha256Checksum,createdTime,trashed))",
        }
        status, raw = self._request("GET", "/drive/v3/changes", query=params)
        if status != 200:
            raise RuntimeError(f"Drive changes.list failed (HTTP {status}): {raw[:300]!r}")
        data = json.loads(raw.decode("utf-8"))
        items: list[MailboxChange] = []
        for ch in data.get("changes") or []:
            f = ch.get("file")
            meta = None
            if isinstance(f, dict):
                parents = f.get("parents") or []
                meta = MailboxFileMeta(
                    file_id=str(f.get("id") or ch.get("fileId")),
                    name=str(f.get("name") or ""),
                    parent_id=str(parents[0]) if parents else "",
                    sha256=f.get("sha256Checksum"),
                    created_at_utc=f.get("createdTime"),
                    trashed=bool(f.get("trashed", False)),
                )
            items.append(
                MailboxChange(
                    file_id=str(ch.get("fileId") or ""),
                    removed=bool(ch.get("removed", False)),
                    meta=meta,
                )
            )
        return MailboxChangesPage(
            changes=tuple(items),
            next_page_token=data.get("nextPageToken"),
            new_start_page_token=data.get("newStartPageToken"),
        )

    def list_folder(self, folder_id: str) -> list[MailboxFileMeta]:
        out: list[MailboxFileMeta] = []
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                **self._common_drive_params(),
                "includeItemsFromAllDrives": "true",
                "q": f"'{folder_id}' in parents and trashed = false",
                "fields": "nextPageToken,files(id,name,parents,sha256Checksum,createdTime,trashed)",
            }
            if page_token:
                params["pageToken"] = page_token
            status, raw = self._request("GET", "/drive/v3/files", query=params)
            if status != 200:
                raise RuntimeError(f"Drive files.list failed (HTTP {status}): {raw[:300]!r}")
            data = json.loads(raw.decode("utf-8"))
            for f in data.get("files") or []:
                parents = f.get("parents") or [folder_id]
                out.append(
                    MailboxFileMeta(
                        file_id=str(f["id"]),
                        name=str(f.get("name") or ""),
                        parent_id=str(parents[0]),
                        sha256=f.get("sha256Checksum"),
                        created_at_utc=f.get("createdTime"),
                        trashed=bool(f.get("trashed", False)),
                    )
                )
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return out

    def upload_json(
        self,
        *,
        parent_id: str,
        name: str,
        payload: dict[str, Any],
        existing_file_id: str | None = None,
    ) -> MailboxFileMeta:
        boundary = f"ablit_{uuid.uuid4().hex}"
        meta_doc: dict[str, Any] = {"name": name, "mimeType": "application/json"}
        if existing_file_id is None:
            meta_doc["parents"] = [parent_id]
        content_bytes = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        parts = [
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8"),
            json.dumps(meta_doc).encode("utf-8"),
            f"\r\n--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8"),
            content_bytes,
            f"\r\n--{boundary}--\r\n".encode("utf-8"),
        ]
        body = b"".join(parts)
        query = {
            **self._common_drive_params(),
            "uploadType": "multipart",
            "fields": "id,name,parents,sha256Checksum,createdTime,trashed",
        }
        if existing_file_id is not None:
            method, path = "PATCH", f"/upload/drive/v3/files/{existing_file_id}"
        else:
            method, path = "POST", "/upload/drive/v3/files"
        status, raw = self._request(
            method,
            path,
            query=query,
            body=body,
            content_type=f"multipart/related; boundary={boundary}",
        )
        if status not in (200, 201):
            raise RuntimeError(f"Drive multipart upload failed (HTTP {status}): {raw[:300]!r}")
        f = json.loads(raw.decode("utf-8"))
        parents = f.get("parents") or [parent_id]
        return MailboxFileMeta(
            file_id=str(f["id"]),
            name=str(f.get("name") or name),
            parent_id=str(parents[0]),
            sha256=f.get("sha256Checksum"),
            created_at_utc=f.get("createdTime"),
            trashed=bool(f.get("trashed", False)),
        )

    def download_bytes(self, file_id: str) -> bytes:
        params = {**self._common_drive_params(), "alt": "media"}
        status, raw = self._request("GET", f"/drive/v3/files/{file_id}", query=params)
        if status != 200:
            raise RuntimeError(f"Drive download {file_id} failed (HTTP {status}): {raw[:300]!r}")
        return raw

    def get_file_meta(self, file_id: str) -> MailboxFileMeta | None:
        params = {
            **self._common_drive_params(),
            "fields": "id,name,parents,sha256Checksum,createdTime,trashed",
        }
        status, raw = self._request("GET", f"/drive/v3/files/{file_id}", query=params)
        if status == 404:
            return None
        if status != 200:
            raise RuntimeError(f"Drive get_file_meta {file_id} failed (HTTP {status}): {raw[:300]!r}")
        f = json.loads(raw.decode("utf-8"))
        parents = f.get("parents") or [""]
        return MailboxFileMeta(
            file_id=str(f["id"]),
            name=str(f.get("name") or ""),
            parent_id=str(parents[0]),
            sha256=f.get("sha256Checksum"),
            created_at_utc=f.get("createdTime"),
            trashed=bool(f.get("trashed", False)),
        )


@dataclass
class SubagentWorkerSummary:
    worker_run_id: str
    exit_reason: str
    processed_job_ids: list[str]
    skipped_duplicate_job_ids: list[str]
    rejected_job_ids: list[str]
    failed_job_ids: list[str]
    visibility_latencies_seconds: list[float]
    readback_latencies_seconds: list[float]
    final_cursor_token: str | None
    warm_idle_seconds_configured: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_subagent_input_digest(job_doc: dict[str, Any]) -> str:
    canonical_input = {
        "job_id": job_doc.get("job_id"),
        "messages": job_doc.get("messages"),
        "max_tokens": job_doc.get("max_tokens"),
        "reasoning_effort": job_doc.get("reasoning_effort", DEFAULT_BATCH_REASONING_EFFORT),
        "tools": job_doc.get("tools") or [],
        "read_only": True,
    }
    return canonical_json_digest(canonical_input)


class SubagentWorker:
    """V2 asynchronous read-only sub-agent worker over Drive REST v3 mailbox."""

    def __init__(
        self,
        *,
        backend: DriveMailboxBackend,
        folders: MailboxFolders,
        server: LlamaServerManager,
        manifest: ModelManifest,
        llama_build_id: str,
        profile: ServingProfile,
        worker_run_id: str,
        cursor_path: Path,
        budget: RuntimeBudget,
        warm_idle_seconds: float = 300.0,
        heartbeat_interval_seconds: float = 15.0,
        heartbeat_ttl_seconds: float = 60.0,
        poll_interval_seconds: float = 1.0,
        upload_max_retries: int = 4,
        cancel_token: CancellationToken | None = None,
    ) -> None:
        self.backend = backend
        self.folders = folders
        self.server = server
        self.manifest = manifest
        self.llama_build_id = llama_build_id
        self.profile = profile
        self.worker_run_id = worker_run_id
        self.cursor_path = cursor_path
        self.budget = budget
        self.warm_idle_seconds = max(0.0, warm_idle_seconds)
        self.heartbeat_interval_seconds = max(0.2, heartbeat_interval_seconds)
        self.heartbeat_ttl_seconds = max(5.0, heartbeat_ttl_seconds)
        self.poll_interval_seconds = max(0.05, poll_interval_seconds)
        self.upload_max_retries = max(1, upload_max_retries)
        self.cancel_token = cancel_token or CancellationToken()
        self.writer = DurableWriter(verify_retries=2, verify_backoff_seconds=0.05)

        self._heartbeat_file_id: str | None = None
        self._last_heartbeat_mono: float = 0.0
        self._cursor_token: str | None = None
        # job_id -> (input_digest, result_file_id, status)
        self._known_results: dict[str, tuple[str, str, str]] = {}

    def _load_saved_cursor(self) -> str | None:
        if not self.cursor_path.exists():
            return None
        try:
            data = json.loads(self.cursor_path.read_text(encoding="utf-8"))
            tok = data.get("page_token")
            return str(tok) if tok else None
        except Exception:
            return None

    def _save_cursor(self, token: str) -> None:
        self._cursor_token = token
        self.writer.write_json_verified(
            self.cursor_path,
            {
                "worker_run_id": self.worker_run_id,
                "page_token": token,
                "updated_at_utc": utc_now_iso(),
            },
            deadline_monotonic=self.budget.total_deadline_monotonic,
        )

    def _publish_heartbeat(self, *, status: str, active_job_id: str | None = None) -> None:
        now_mono = time.monotonic()
        if (
            status == "ready"
            and self._heartbeat_file_id is not None
            and (now_mono - self._last_heartbeat_mono) < self.heartbeat_interval_seconds
        ):
            return
        payload = {
            "worker_run_id": self.worker_run_id,
            "status": status,
            "active_job_id": active_job_id,
            "model_repo_id": self.manifest.repo_id,
            "model_revision": self.manifest.revision,
            "llama_build_id": self.llama_build_id,
            "effective_n_ctx_slot": self.profile.ctx_size,
            "updated_at_utc": utc_now_iso(),
            "expires_at_utc": _utc_iso_plus(self.heartbeat_ttl_seconds if status != "stopped" else 0.0),
        }
        try:
            meta = self.backend.upload_json(
                parent_id=self.folders.heartbeats_folder_id,
                name=f"heartbeat_{self.worker_run_id}.json",
                payload=payload,
                existing_file_id=self._heartbeat_file_id,
            )
            self._heartbeat_file_id = meta.file_id
            self._last_heartbeat_mono = now_mono
        except Exception:
            pass

    def _upload_and_verify_result(
        self,
        *,
        job_id: str,
        payload: dict[str, Any],
    ) -> tuple[str | None, float | None, str | None]:
        """Upload result JSON, read back by file ID, and verify matching canonical digest with bounded backoff."""
        expected_digest = canonical_json_digest(payload)
        last_err: str | None = None
        uploaded_file_id: str | None = None
        for attempt in range(1, self.upload_max_retries + 1):
            t0 = time.monotonic()
            try:
                meta = self.backend.upload_json(
                    parent_id=self.folders.results_folder_id,
                    name=f"{job_id}.result.json",
                    payload=payload,
                    existing_file_id=uploaded_file_id,
                )
                uploaded_file_id = meta.file_id
                raw = self.backend.download_bytes(meta.file_id)
                parsed = json.loads(raw.decode("utf-8"))
                if canonical_json_digest(parsed) == expected_digest:
                    return meta.file_id, round(time.monotonic() - t0, 4), None
                last_err = "read-back digest mismatch"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            if attempt < self.upload_max_retries:
                backoff = min(2.0, 0.1 * (2 ** (attempt - 1)))
                time.sleep(backoff)
        return uploaded_file_id, None, last_err or "upload verification failed"

    def _index_existing_results(self) -> None:
        for meta in self.backend.list_folder(self.folders.results_folder_id):
            if not meta.name.endswith(".json"):
                continue
            try:
                doc = json.loads(self.backend.download_bytes(meta.file_id).decode("utf-8"))
                jid = str(doc.get("job_id") or "")
                dig = str(doc.get("input_digest") or "")
                st = str(doc.get("status") or "")
                if jid and dig:
                    self._known_results[jid] = (dig, meta.file_id, st)
            except Exception:
                continue

    def _check_run_scoped_stop(self, metas: list[MailboxFileMeta]) -> bool:
        for meta in metas:
            if meta.parent_id != self.folders.control_folder_id or meta.trashed:
                continue
            try:
                doc = json.loads(self.backend.download_bytes(meta.file_id).decode("utf-8"))
                if doc.get("action") == "stop" and doc.get("target_run_id") == self.worker_run_id:
                    return True
            except Exception:
                continue
        return False

    def _process_request_file(
        self,
        meta: MailboxFileMeta,
        summary: SubagentWorkerSummary,
    ) -> bool:
        """Process one request file ID. Returns True if real work was executed (resets warm idle clock)."""
        try:
            doc = json.loads(self.backend.download_bytes(meta.file_id).decode("utf-8"))
        except Exception as exc:
            summary.rejected_job_ids.append(meta.file_id)
            return False

        job_id = str(doc.get("job_id") or "").strip()
        if not job_id or not isinstance(doc.get("messages"), list) or not doc["messages"]:
            summary.rejected_job_ids.append(job_id or meta.file_id)
            return False

        # V2 Read-only guard: reject any job declaring read_only=False
        if doc.get("read_only", True) is not True:
            err_doc = {
                "job_id": job_id,
                "input_digest": _compute_subagent_input_digest(doc),
                "worker_run_id": self.worker_run_id,
                "status": "rejected",
                "error": "V2 sub-agent jobs must be read_only=true",
                "finished_at_utc": utc_now_iso(),
            }
            self._upload_and_verify_result(job_id=job_id, payload=err_doc)
            summary.rejected_job_ids.append(job_id)
            return False

        input_digest = _compute_subagent_input_digest(doc)

        # Deduplication & conflict detection
        if job_id in self._known_results:
            prev_digest, _prev_fid, _prev_status = self._known_results[job_id]
            if prev_digest == input_digest:
                summary.skipped_duplicate_job_ids.append(job_id)
                return False
            # Changed inputs for reused job_id -> reject without overwriting authoritative result
            conflict_doc = {
                "job_id": f"{job_id}__conflict_{uuid.uuid4().hex[:6]}",
                "conflicting_job_id": job_id,
                "input_digest": input_digest,
                "existing_digest": prev_digest,
                "worker_run_id": self.worker_run_id,
                "status": "rejected_digest_conflict",
                "error": f"Reused job_id {job_id!r} with changed input digest; preserving authoritative result.",
                "finished_at_utc": utc_now_iso(),
            }
            self._upload_and_verify_result(job_id=conflict_doc["job_id"], payload=conflict_doc)
            summary.rejected_job_ids.append(job_id)
            return False

        # Measure cross-client submission-to-consumption visibility latency
        submitted_dt = _parse_iso_utc(doc.get("submitted_at_utc") or meta.created_at_utc)
        if submitted_dt is not None:
            vis_s = max(0.0, (datetime.now(timezone.utc) - submitted_dt).total_seconds())
            summary.visibility_latencies_seconds.append(round(vis_s, 4))

        # Check per-job deadline before executing
        job_deadline_dt = _parse_iso_utc(doc.get("deadline_utc"))
        if job_deadline_dt is not None and datetime.now(timezone.utc) >= job_deadline_dt:
            expired_doc = {
                "job_id": job_id,
                "input_digest": input_digest,
                "worker_run_id": self.worker_run_id,
                "model_revision": self.manifest.revision,
                "status": "deadline_exceeded",
                "error": "Job deadline_utc expired prior to execution",
                "finished_at_utc": utc_now_iso(),
            }
            fid, rb_lat, _err = self._upload_and_verify_result(job_id=job_id, payload=expired_doc)
            if fid:
                self._known_results[job_id] = (input_digest, fid, "deadline_exceeded")
            if rb_lat is not None:
                summary.readback_latencies_seconds.append(rb_lat)
            summary.failed_job_ids.append(job_id)
            return True

        effort = str(doc.get("reasoning_effort") or DEFAULT_BATCH_REASONING_EFFORT)
        if effort not in SUPPORTED_REASONING_EFFORTS:
            effort = DEFAULT_BATCH_REASONING_EFFORT
        max_tokens = int(doc.get("max_tokens") or self.profile.reserved_output_tokens)
        req_timeout = float(doc.get("timeout_seconds") or 300.0)
        eff_timeout = self.budget.bound_work_timeout(req_timeout)
        if job_deadline_dt is not None:
            rem_job = max(0.1, (job_deadline_dt - datetime.now(timezone.utc)).total_seconds())
            eff_timeout = min(eff_timeout, rem_job)

        self._publish_heartbeat(status="busy", active_job_id=job_id)
        sampling = SamplingConfig.thinking_defaults(reasoning_effort=effort)
        res: CompletionResult = self.server.client.stream_chat_completion(
            messages=doc["messages"],
            max_tokens=max_tokens,
            sampling=sampling,
            tools=doc.get("tools"),
            timeout_seconds=max(1.0, eff_timeout),
            cancel_token=self.cancel_token,
            slot_n_ctx=self.profile.ctx_size,
            validate_prompt_fit=True,
        )
        if res.status != "completed":
            self.server.ensure_slot_released_or_restart(grace_seconds=8.0, budget=self.budget)

        trunc_phase = classify_truncation_phase(
            finish_reason=res.finish_reason,
            content=res.content,
            reasoning_content=res.reasoning_content,
            tool_calls=res.tool_calls,
            saw_any_delta=res.chunks_received > 0,
        )
        result_doc = {
            "job_id": job_id,
            "input_digest": input_digest,
            "request_file_id": meta.file_id,
            "worker_run_id": self.worker_run_id,
            "model_repo_id": self.manifest.repo_id,
            "model_revision": self.manifest.revision,
            "llama_build_id": self.llama_build_id,
            "status": res.status,
            "finish_reason": res.finish_reason,
            "truncation_phase": trunc_phase,
            "output": res.to_output_dict(),
            "error": res.error,
            "timing": res.to_timing_dict(),
            "tokens": res.to_tokens_dict(),
            "finished_at_utc": utc_now_iso(),
        }
        fid, rb_lat, up_err = self._upload_and_verify_result(job_id=job_id, payload=result_doc)
        if rb_lat is not None:
            summary.readback_latencies_seconds.append(rb_lat)
        if up_err is None and fid is not None:
            self._known_results[job_id] = (input_digest, fid, res.status)
            if res.status == "completed":
                summary.processed_job_ids.append(job_id)
            else:
                summary.failed_job_ids.append(job_id)
        else:
            summary.failed_job_ids.append(job_id)
        self._publish_heartbeat(status="ready", active_job_id=None)
        return True

    def run(self) -> SubagentWorkerSummary:
        """Execute the V2 Sub-Agent event loop until stop request, warm idle expiry, or budget deadline."""
        summary = SubagentWorkerSummary(
            worker_run_id=self.worker_run_id,
            exit_reason="in_progress",
            processed_job_ids=[],
            skipped_duplicate_job_ids=[],
            rejected_job_ids=[],
            failed_job_ids=[],
            visibility_latencies_seconds=[],
            readback_latencies_seconds=[],
            final_cursor_token=None,
            warm_idle_seconds_configured=self.warm_idle_seconds,
        )

        # CRITICAL V2 PROTOCOL STEP: Capture startPageToken BEFORE initial inventory
        saved_cursor = self._load_saved_cursor()
        cursor = saved_cursor or self.backend.get_start_page_token()
        self._index_existing_results()
        self._publish_heartbeat(status="ready", active_job_id=None)

        last_work_mono = time.monotonic()

        # Initial inventory drain
        initial_controls = self.backend.list_folder(self.folders.control_folder_id)
        if self._check_run_scoped_stop(initial_controls):
            summary.exit_reason = "stop_requested"
            self._save_cursor(cursor)
            summary.final_cursor_token = cursor
            self._publish_heartbeat(status="stopped")
            return summary

        initial_requests = sorted(
            self.backend.list_folder(self.folders.requests_folder_id),
            key=lambda m: (m.created_at_utc or "", m.name, m.file_id),
        )
        for req_meta in initial_requests:
            if self.budget.work_deadline_expired():
                summary.exit_reason = "deadline_exceeded"
                break
            if self._process_request_file(req_meta, summary):
                last_work_mono = time.monotonic()

        self._save_cursor(cursor)

        # Changes API loop
        while summary.exit_reason == "in_progress":
            if self.cancel_token.is_cancelled():
                summary.exit_reason = "cancelled"
                break
            if self.budget.work_deadline_expired():
                summary.exit_reason = "deadline_exceeded"
                break

            self._publish_heartbeat(status="ready", active_job_id=None)

            # Drain ALL changes.list pages before advancing durable cursor
            page_tok: str | None = cursor
            new_start_tok: str | None = None
            batch_changes: list[MailboxChange] = []
            while page_tok is not None:
                page = self.backend.list_changes(page_tok)
                batch_changes.extend(page.changes)
                page_tok = page.next_page_token
                if page.new_start_page_token is not None:
                    new_start_tok = page.new_start_page_token

            req_metas: list[MailboxFileMeta] = []
            ctrl_metas: list[MailboxFileMeta] = []
            for ch in batch_changes:
                if ch.removed or ch.meta is None or ch.meta.trashed:
                    continue
                if ch.meta.parent_id == self.folders.requests_folder_id:
                    req_metas.append(ch.meta)
                elif ch.meta.parent_id == self.folders.control_folder_id:
                    ctrl_metas.append(ch.meta)

            if self._check_run_scoped_stop(ctrl_metas):
                summary.exit_reason = "stop_requested"
                if new_start_tok is not None:
                    cursor = new_start_tok
                    self._save_cursor(cursor)
                break

            for req_meta in req_metas:
                if self.budget.work_deadline_expired():
                    summary.exit_reason = "deadline_exceeded"
                    break
                if self._process_request_file(req_meta, summary):
                    last_work_mono = time.monotonic()

            # Advance durable cursor ONLY AFTER processing drained batch
            if new_start_tok is not None and new_start_tok != cursor:
                cursor = new_start_tok
                self._save_cursor(cursor)

            if summary.exit_reason != "in_progress":
                break

            if (time.monotonic() - last_work_mono) >= self.warm_idle_seconds:
                summary.exit_reason = "warm_idle_exit"
                break

            time.sleep(self.poll_interval_seconds)

        summary.final_cursor_token = cursor
        self._publish_heartbeat(status="stopped")
        return summary


class SubagentClient:
    """Local client for submitting bounded read-only jobs to a V2 Sub-Agent mailbox."""

    def __init__(self, *, backend: DriveMailboxBackend, folders: MailboxFolders) -> None:
        self.backend = backend
        self.folders = folders

    def latest_active_worker(self) -> dict[str, Any] | None:
        """Inspect heartbeats folder and return the freshest non-expired ready/busy worker, or None."""
        now = datetime.now(timezone.utc)
        freshest: tuple[datetime, dict[str, Any]] | None = None
        for meta in self.backend.list_folder(self.folders.heartbeats_folder_id):
            if not meta.name.endswith(".json"):
                continue
            try:
                doc = json.loads(self.backend.download_bytes(meta.file_id).decode("utf-8"))
                if doc.get("status") not in ("ready", "busy"):
                    continue
                exp = _parse_iso_utc(doc.get("expires_at_utc"))
                upd = _parse_iso_utc(doc.get("updated_at_utc")) or now
                if exp is not None and exp > now:
                    if freshest is None or upd > freshest[0]:
                        freshest = (upd, doc)
            except Exception:
                continue
        return freshest[1] if freshest is not None else None

    def send_stop_request(self, target_run_id: str) -> MailboxFileMeta:
        """Publish a run-scoped stop request targeting a specific worker_run_id."""
        return self.backend.upload_json(
            parent_id=self.folders.control_folder_id,
            name=f"stop_{target_run_id}.json",
            payload={
                "action": "stop",
                "target_run_id": target_run_id,
                "issued_at_utc": utc_now_iso(),
            },
        )

    def submit_and_wait(
        self,
        *,
        job_id: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 2048,
        reasoning_effort: str = DEFAULT_BATCH_REASONING_EFFORT,
        tools: list[dict[str, Any]] | None = None,
        timeout_seconds: float = 120.0,
        poll_interval_seconds: float = 0.5,
        require_live_worker: bool = True,
    ) -> dict[str, Any]:
        """Submit a bounded read-only analysis job and await its verified durable result."""
        if require_live_worker and self.latest_active_worker() is None:
            return {
                "job_id": job_id,
                "status": "stale_worker",
                "error": "No active, unexpired sub-agent worker heartbeat found in mailbox.",
            }

        job_doc: dict[str, Any] = {
            "job_id": job_id,
            "read_only": True,
            "messages": messages,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "tools": tools or [],
            "submitted_at_utc": utc_now_iso(),
            "deadline_utc": _utc_iso_plus(timeout_seconds),
            "timeout_seconds": timeout_seconds,
        }
        expected_digest = _compute_subagent_input_digest(job_doc)
        self.backend.upload_json(
            parent_id=self.folders.requests_folder_id,
            name=f"{job_id}.request.json",
            payload=job_doc,
        )

        deadline = time.monotonic() + max(0.5, timeout_seconds)
        while time.monotonic() < deadline:
            for meta in self.backend.list_folder(self.folders.results_folder_id):
                if not meta.name.startswith(f"{job_id}."):
                    continue
                try:
                    res_doc = json.loads(self.backend.download_bytes(meta.file_id).decode("utf-8"))
                    if res_doc.get("job_id") == job_id and res_doc.get("input_digest") == expected_digest:
                        return res_doc
                except Exception:
                    continue
            if require_live_worker and self.latest_active_worker() is None:
                return {
                    "job_id": job_id,
                    "status": "stale_worker",
                    "error": "Worker heartbeat expired before result was published.",
                }
            time.sleep(min(poll_interval_seconds, max(0.05, deadline - time.monotonic())))

        return {
            "job_id": job_id,
            "status": "timeout",
            "error": f"Timed out after {timeout_seconds:.1f}s waiting for verified result for {job_id}",
        }


__all__ = [
    "DriveMailboxBackend",
    "GoogleDriveRestV3Backend",
    "LocalFilesystemMailboxBackend",
    "MailboxChange",
    "MailboxChangesPage",
    "MailboxFileMeta",
    "MailboxFolders",
    "SubagentClient",
    "SubagentWorker",
    "SubagentWorkerSummary",
]
