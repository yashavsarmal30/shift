"""Pluggable local and S3-compatible artifact storage with SHA-256 verification."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import shutil
import socket
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from shift.training.lora import compute_adapter_dir_digest


class ArtifactStorageError(RuntimeError):
    """Raised on storage I/O, path traversal, SSRF, or integrity verification failures."""


class ArtifactStore(Protocol):
    """Common interface for durable candidate and policy adapter storage."""

    backend_kind: str

    def put_file(self, key: str, local_path: Path) -> str: ...

    def get_file(self, key: str, dest_path: Path) -> str: ...

    def put_directory(self, prefix: str, local_dir: Path) -> dict[str, Any]: ...

    def get_directory(
        self, prefix: str, dest_dir: Path, *, expected_sha256: str | None = None
    ) -> tuple[str, int]: ...

    def exists(self, key: str) -> bool: ...

    def delete(self, key: str) -> bool: ...


def _sanitize_key(key: str) -> str:
    cleaned = key.replace("\\", "/").strip("/")
    if not cleaned or "\x00" in cleaned:
        raise ArtifactStorageError(f"Invalid storage key: {key!r}")
    parts = [p for p in cleaned.split("/") if p]
    if any(p in {".", ".."} for p in parts):
        raise ArtifactStorageError(f"Path traversal rejected in storage key: {key!r}")
    return "/".join(parts)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class LocalArtifactStore:
    """Atomic local filesystem artifact store guarded against path traversal."""

    backend_kind = "local"

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.expanduser().resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        safe = _sanitize_key(key)
        target = (self.root_dir / safe).resolve()
        try:
            target.relative_to(self.root_dir)
        except ValueError as exc:
            raise ArtifactStorageError(f"Storage key escapes root: {key!r}") from exc
        return target

    def put_file(self, key: str, local_path: Path) -> str:
        src = local_path.expanduser().resolve()
        if not src.is_file():
            raise ArtifactStorageError(f"Source file missing: {src}")
        dest = self._resolve(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dest)
        return _file_sha256(dest)

    def get_file(self, key: str, dest_path: Path) -> str:
        src = self._resolve(key)
        if not src.is_file():
            raise ArtifactStorageError(f"Artifact file not found: {key!r}")
        dest = dest_path.expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dest)
        return _file_sha256(dest)

    def put_directory(self, prefix: str, local_dir: Path) -> dict[str, Any]:
        safe_prefix = _sanitize_key(prefix)
        src_dir = local_dir.expanduser().resolve()
        dir_sha, dir_bytes = compute_adapter_dir_digest(src_dir)
        files: list[dict[str, Any]] = []
        for f in sorted(p for p in src_dir.rglob("*") if p.is_file()):
            rel = f.relative_to(src_dir).as_posix()
            f_sha = self.put_file(f"{safe_prefix}/{rel}", f)
            files.append({"rel_path": rel, "sha256": f_sha, "bytes": f.stat().st_size})
        manifest = {
            "prefix": safe_prefix,
            "adapter_sha256": dir_sha,
            "adapter_bytes": dir_bytes,
            "files": files,
        }
        mpath = self._resolve(f"{safe_prefix}/.shift_manifest.json")
        mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return manifest

    def get_directory(
        self, prefix: str, dest_dir: Path, *, expected_sha256: str | None = None
    ) -> tuple[str, int]:
        safe_prefix = _sanitize_key(prefix)
        manifest_path = self._resolve(f"{safe_prefix}/.shift_manifest.json")
        if not manifest_path.is_file():
            raise ArtifactStorageError(f"Manifest missing for prefix {safe_prefix!r}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        out = dest_dir.expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        for entry in manifest["files"]:
            rel = _sanitize_key(str(entry["rel_path"]))
            got_sha = self.get_file(f"{safe_prefix}/{rel}", out / rel)
            if got_sha != entry["sha256"]:
                raise ArtifactStorageError(
                    f"Checksum mismatch for {rel}: expected {entry['sha256']}, got {got_sha}"
                )
        actual_sha, actual_bytes = compute_adapter_dir_digest(out)
        want_sha = expected_sha256 or manifest.get("adapter_sha256")
        if want_sha and actual_sha != want_sha:
            raise ArtifactStorageError(
                f"Directory SHA-256 mismatch for {safe_prefix!r}: "
                f"expected {want_sha}, got {actual_sha}"
            )
        return actual_sha, actual_bytes

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()

    def delete(self, key: str) -> bool:
        target = self._resolve(key)
        if target.is_file():
            target.unlink()
            return True
        return False


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sigv4_headers(
    *,
    method: str,
    url: str,
    region: str,
    access_key: str,
    secret_key: str,
    payload: bytes,
    content_type: str = "application/octet-stream",
    now: datetime | None = None,
) -> dict[str, str]:
    parsed = urllib.parse.urlparse(url)
    ts = now or datetime.now(timezone.utc)
    amz_date = ts.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = ts.strftime("%Y%m%d")
    payload_hash = hashlib.sha256(payload).hexdigest()
    host = parsed.netloc
    canonical_uri = urllib.parse.quote(parsed.path or "/", safe="/-_.~")
    canonical_query = parsed.query
    canonical_headers = f"host:{host}\nx-amz-content-sha256:{payload_hash}\nx-amz-date:{amz_date}\n"
    signed_headers = "host;x-amz-content-sha256;x-amz-date"
    canonical_request = "\n".join(
        [method, canonical_uri, canonical_query, canonical_headers, signed_headers, payload_hash]
    )
    credential_scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )
    k_date = _hmac_sha256(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, "s3")
    k_signing = _hmac_sha256(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    auth = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    headers = {
        "Host": host,
        "x-amz-date": amz_date,
        "x-amz-content-sha256": payload_hash,
        "Authorization": auth,
    }
    if method in {"PUT", "POST"}:
        headers["Content-Type"] = content_type
    return headers


def _validate_s3_endpoint(endpoint_url: str, *, allow_loopback: bool) -> str:
    parsed = urllib.parse.urlparse(endpoint_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ArtifactStorageError(f"Invalid S3 endpoint URL: {endpoint_url!r}")
    if parsed.scheme == "http" and not allow_loopback:
        raise ArtifactStorageError("Plain HTTP S3 endpoint rejected unless allow_loopback=True")
    host = parsed.hostname
    if not allow_loopback:
        try:
            addrs = socket.getaddrinfo(host, parsed.port or 443, proto=socket.IPPROTO_TCP)
        except OSError as exc:
            raise ArtifactStorageError(f"Cannot resolve S3 endpoint {host!r}: {exc}") from exc
        for info in addrs:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast:
                raise ArtifactStorageError(f"SSRF guard blocked S3 endpoint IP: {ip}")
    return endpoint_url.rstrip("/")


class S3ArtifactStore:
    """Zero-dependency AWS SigV4 HTTP client for S3-compatible stores (AWS S3, MinIO, R2)."""

    backend_kind = "s3"

    def __init__(
        self,
        *,
        endpoint_url: str,
        bucket: str,
        access_key: str,
        secret_key: str,
        region: str = "us-east-1",
        prefix: str = "",
        allow_loopback: bool = False,
        timeout: float = 30.0,
    ) -> None:
        self.endpoint_url = _validate_s3_endpoint(endpoint_url, allow_loopback=allow_loopback)
        self.bucket = bucket.strip("/")
        if not self.bucket:
            raise ArtifactStorageError("S3 bucket name is required")
        self.access_key = access_key
        self.secret_key = secret_key
        self.region = region
        self.prefix = prefix.strip("/")
        self.timeout = timeout

    def _object_url(self, key: str) -> str:
        safe = _sanitize_key(key)
        full_key = f"{self.prefix}/{safe}" if self.prefix else safe
        return f"{self.endpoint_url}/{self.bucket}/{full_key}"

    def _request(
        self,
        method: str,
        key: str,
        payload: bytes = b"",
        content_type: str = "application/octet-stream",
    ) -> tuple[int, bytes]:
        url = self._object_url(key)
        headers = _sigv4_headers(
            method=method,
            url=url,
            region=self.region,
            access_key=self.access_key,
            secret_key=self.secret_key,
            payload=payload,
            content_type=content_type,
        )
        req = urllib.request.Request(
            url,
            data=payload if method in {"PUT", "POST"} else None,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and method in {"HEAD", "DELETE"}:
                return 404, b""
            body = exc.read().decode("utf-8", errors="replace")
            raise ArtifactStorageError(
                f"S3 {method} {key!r} failed HTTP {exc.code}: {body}"
            ) from exc
        except OSError as exc:
            raise ArtifactStorageError(f"S3 {method} {key!r} failed: {exc}") from exc

    def put_file(self, key: str, local_path: Path) -> str:
        src = local_path.expanduser().resolve()
        if not src.is_file():
            raise ArtifactStorageError(f"Source file missing: {src}")
        data = src.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        ctype = "application/json" if src.suffix == ".json" else "application/octet-stream"
        self._request("PUT", key, data, content_type=ctype)
        return digest

    def get_file(self, key: str, dest_path: Path) -> str:
        _, data = self._request("GET", key)
        dest = dest_path.expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        return hashlib.sha256(data).hexdigest()

    def put_directory(self, prefix: str, local_dir: Path) -> dict[str, Any]:
        safe_prefix = _sanitize_key(prefix)
        src_dir = local_dir.expanduser().resolve()
        dir_sha, dir_bytes = compute_adapter_dir_digest(src_dir)
        files: list[dict[str, Any]] = []
        for f in sorted(p for p in src_dir.rglob("*") if p.is_file()):
            rel = f.relative_to(src_dir).as_posix()
            f_sha = self.put_file(f"{safe_prefix}/{rel}", f)
            files.append({"rel_path": rel, "sha256": f_sha, "bytes": f.stat().st_size})
        manifest = {
            "prefix": safe_prefix,
            "adapter_sha256": dir_sha,
            "adapter_bytes": dir_bytes,
            "files": files,
        }
        raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        self._request(
            "PUT", f"{safe_prefix}/.shift_manifest.json", raw, content_type="application/json"
        )
        return manifest

    def get_directory(
        self, prefix: str, dest_dir: Path, *, expected_sha256: str | None = None
    ) -> tuple[str, int]:
        safe_prefix = _sanitize_key(prefix)
        _, raw = self._request("GET", f"{safe_prefix}/.shift_manifest.json")
        manifest = json.loads(raw.decode("utf-8"))
        out = dest_dir.expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        for entry in manifest["files"]:
            rel = _sanitize_key(str(entry["rel_path"]))
            got_sha = self.get_file(f"{safe_prefix}/{rel}", out / rel)
            if got_sha != entry["sha256"]:
                raise ArtifactStorageError(
                    f"S3 checksum mismatch for {rel}: expected {entry['sha256']}, got {got_sha}"
                )
        actual_sha, actual_bytes = compute_adapter_dir_digest(out)
        want_sha = expected_sha256 or manifest.get("adapter_sha256")
        if want_sha and actual_sha != want_sha:
            raise ArtifactStorageError(
                f"S3 directory SHA-256 mismatch for {safe_prefix!r}: "
                f"expected {want_sha}, got {actual_sha}"
            )
        return actual_sha, actual_bytes

    def exists(self, key: str) -> bool:
        code, _ = self._request("HEAD", key)
        return 200 <= code < 300

    def delete(self, key: str) -> bool:
        code, _ = self._request("DELETE", key)
        return code != 404


def open_artifact_store(default_root: Path) -> ArtifactStore:
    """Open S3ArtifactStore when S3 env vars are set, else LocalArtifactStore."""
    bucket = os.environ.get("SHIFT_S3_BUCKET", "").strip()
    endpoint = os.environ.get("SHIFT_S3_ENDPOINT", "").strip()
    if bucket and endpoint:
        return S3ArtifactStore(
            endpoint_url=endpoint,
            bucket=bucket,
            access_key=os.environ.get("SHIFT_S3_ACCESS_KEY", ""),
            secret_key=os.environ.get("SHIFT_S3_SECRET_KEY", ""),
            region=os.environ.get("SHIFT_S3_REGION", "us-east-1"),
            prefix=os.environ.get("SHIFT_S3_PREFIX", ""),
            allow_loopback=os.environ.get("SHIFT_S3_ALLOW_LOOPBACK", "").lower()
            in {"1", "true", "yes"},
        )
    return LocalArtifactStore(default_root)
