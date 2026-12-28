"""Safe, zero-dependency auto-updater for tidecast. (GitHub Releases, HTTPS manifest JSON, or local .zip)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

from . import __version__

USER_AGENT = f"tidecast-updater/{__version__}"
_ALLOWED_TOP_FILES = {
    "main.py",
    "launch.ps1",
    "run_windows.bat",
    "requirements.txt",
    "README.md",
}
_ALLOWED_PREFIXES = ("fisch_macro/", "assets/")
_SHA256_RE = re.compile(r"\b([a-fA-F0-9]{64})\b")
_GH_SHORT_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_GH_URL_RE = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git|/.*)?$")


@dataclass(frozen=True)
class UpdateInfo:
    """Metadata describing an available or current release."""

    version: str
    download_url: str
    sha256: str = ""
    notes: str = ""
    source_kind: str = "manifest"


@dataclass(frozen=True)
class UpdateCheckResult:
    """Outcome of checking a remote or local update source."""

    ok: bool
    update_available: bool
    current_version: str
    latest: Optional[UpdateInfo] = None
    message: str = ""


def parse_version(raw: str) -> tuple[int, ...]:
    """Parse a semantic version string such as 'v2.3.1' into a comparable integer tuple."""
    cleaned = (raw or "").strip().lstrip("vV")
    cleaned = cleaned.split("-", 1)[0].split("+", 1)[0]
    nums = [int(p) for p in re.findall(r"\d+", cleaned)]
    return tuple(nums) if nums else (0,)


def is_newer_version(latest: str, current: str = __version__) -> bool:
    """Return True if `latest` is strictly newer than `current`."""
    lv = parse_version(latest)
    cv = parse_version(current)
    max_len = max(len(lv), len(cv))
    lv_pad = lv + (0,) * (max_len - len(lv))
    cv_pad = cv + (0,) * (max_len - len(cv))
    return lv_pad > cv_pad


def compute_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _is_safe_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https" and bool(parsed.netloc):
        return True
    if parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1"):
        return True
    return False


def resolve_source(source: str) -> Tuple[str, str]:
    """
    Classify an update source string into (kind, target):
      - 'owner/repo' or 'https://github.com/owner/repo' -> ('github', api_url)
      - 'https://.../version.json' -> ('manifest', url)
      - existing local .json file -> ('local_manifest', path)
    """
    s = (source or "").strip()
    if not s:
        raise ValueError("No update source configured.")

    if _GH_SHORT_RE.match(s):
        return "github", f"https://api.github.com/repos/{s}/releases/latest"

    m = _GH_URL_RE.match(s)
    if m and not s.lower().endswith(".json"):
        repo = m.group(1)
        return "github", f"https://api.github.com/repos/{repo}/releases/latest"

    if s.startswith(("https://", "http://")):
        if not _is_safe_url(s):
            raise ValueError("Update URL must use HTTPS (or localhost for local testing).")
        return "manifest", s

    p = Path(s)
    if p.exists() and p.is_file():
        return "local_manifest", str(p)

    raise ValueError("Enter a GitHub repo (owner/repo) or an HTTPS manifest JSON URL.")


def _fetch_json(url: str, timeout: float = 8.0) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json, application/json",
            "User-Agent": USER_AGENT,
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(2 * 1024 * 1024)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Update manifest is not a JSON object.")
    return data


def _extract_github_release(data: dict) -> UpdateInfo:
    tag = str(data.get("tag_name") or data.get("name") or "").strip()
    if not tag:
        raise ValueError("GitHub release is missing tag_name.")
    body = str(data.get("body") or "").strip()

    assets = data.get("assets") if isinstance(data.get("assets"), list) else []
    chosen = None
    for preferred in ("tidecast-patch.zip", "tidecast-windows.zip"):
        for a in assets:
            if isinstance(a, dict) and str(a.get("name", "")).lower() == preferred:
                chosen = a
                break
        if chosen is not None:
            break
    if chosen is None:
        for a in assets:
            if isinstance(a, dict) and str(a.get("name", "")).lower().endswith(".zip"):
                chosen = a
                break

    sha = ""
    if chosen is not None and chosen.get("browser_download_url"):
        dl_url = str(chosen["browser_download_url"])
        digest = str(chosen.get("digest") or "")
        if digest.lower().startswith("sha256:"):
            sha = digest.split(":", 1)[1].strip().lower()
    else:
        dl_url = str(data.get("zipball_url") or "")

    if not dl_url or not _is_safe_url(dl_url):
        raise ValueError("No valid HTTPS .zip asset found in latest GitHub release.")

    if chosen is not None and not sha and body:
        m = _SHA256_RE.search(body)
        if m:
            sha = m.group(1).lower()

    first_line = body.splitlines()[0].strip() if body else ""
    return UpdateInfo(
        version=tag.lstrip("vV"),
        download_url=dl_url,
        sha256=sha,
        notes=first_line[:140],
        source_kind="github",
    )


def _extract_manifest(data: dict, base_source: str) -> UpdateInfo:
    version = str(data.get("version") or "").strip().lstrip("vV")
    dl_url = str(data.get("url") or data.get("download_url") or "").strip()
    sha = str(data.get("sha256") or "").strip().lower()
    notes = str(data.get("notes") or "").strip()
    if not version or not dl_url:
        raise ValueError("Manifest JSON must contain 'version' and 'url'.")

    if not dl_url.startswith(("https://", "http://")):
        # Allow relative local zip path next to a local manifest file
        base_p = Path(base_source)
        if base_p.exists():
            resolved = (base_p.parent / dl_url).resolve()
            dl_url = str(resolved)
        else:
            raise ValueError("Manifest download URL must be HTTPS.")
    elif not _is_safe_url(dl_url):
        raise ValueError("Manifest download URL must use HTTPS.")

    return UpdateInfo(
        version=version,
        download_url=dl_url,
        sha256=sha,
        notes=notes[:140],
        source_kind="manifest",
    )


def _fetch_github_release_web_fallback(repo: str, timeout: float = 8.0) -> UpdateInfo:
    """
    Fallback when api.github.com hits the 60/hr unauthenticated IP rate limit (HTTP 403/429).
    Follows https://github.com/{repo}/releases/latest -> .../releases/tag/{tag} and builds
    the direct HTTPS source archive URL (zero API rate limits).
    """
    latest_url = f"https://github.com/{repo}/releases/latest"
    req = urllib.request.Request(latest_url, headers={"User-Agent": USER_AGENT}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        final_url = resp.geturl()
    m = re.search(r"/releases/tag/([^/?#]+)", final_url)
    if not m:
        raise ValueError("No published GitHub releases found yet.")
    tag = urllib.parse.unquote(m.group(1)).strip()
    dl_url = f"https://github.com/{repo}/archive/refs/tags/{urllib.parse.quote(tag)}.zip"
    return UpdateInfo(
        version=tag.lstrip("vV"),
        download_url=dl_url,
        sha256="",
        notes="Latest GitHub Release",
        source_kind="github",
    )


def check_for_updates(
    source: str,
    current_version: str = __version__,
    timeout: float = 8.0,
) -> UpdateCheckResult:
    """Check GitHub Releases or an HTTPS manifest JSON for a newer tidecast. release."""
    try:
        kind, target = resolve_source(source)
        if kind == "local_manifest":
            data = json.loads(Path(target).read_text(encoding="utf-8"))
            info = _extract_manifest(data, target)
        elif kind == "github":
            repo_match = re.search(r"/repos/([^/]+/[^/]+)/releases/latest$", target)
            repo_slug = repo_match.group(1) if repo_match else ""
            try:
                data = _fetch_json(target, timeout=timeout)
                info = _extract_github_release(data)
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 429) and repo_slug:
                    info = _fetch_github_release_web_fallback(repo_slug, timeout=timeout)
                else:
                    raise
        else:
            data = _fetch_json(target, timeout=timeout)
            info = _extract_manifest(data, target)
    except urllib.error.HTTPError as exc:
        return UpdateCheckResult(False, False, current_version, None, f"HTTP {exc.code}: {exc.reason}")
    except Exception as exc:
        return UpdateCheckResult(False, False, current_version, None, str(exc))

    newer = is_newer_version(info.version, current_version)
    if newer:
        msg = f"v{info.version} available" + (f" — {info.notes}" if info.notes else "")
    else:
        msg = f"Up to date (v{current_version})"
    return UpdateCheckResult(True, newer, current_version, info, msg)


def _normalize_member_rel(name: str) -> Optional[str]:
    """
    Validate a zip member path against traversal and strip an optional single wrapper directory
    (e.g., GitHub zipball 'owner-tidecast-abc123/fisch_macro/app.py' -> 'fisch_macro/app.py').
    """
    clean = name.replace("\\", "/").strip("/")
    if not clean or clean.endswith("/"):
        return None
    parts = [p for p in clean.split("/") if p]
    if any(p in ("..", ".") or ":" in p for p in parts):
        raise ValueError(f"Unsafe path inside update archive: {name}")

    # Direct match at archive root
    joined = "/".join(parts)
    if joined in _ALLOWED_TOP_FILES or joined.startswith(_ALLOWED_PREFIXES):
        return joined

    # Nested inside a single top-level folder (GitHub zipball / release folder)
    if len(parts) >= 2:
        sub = "/".join(parts[1:])
        if sub in _ALLOWED_TOP_FILES or sub.startswith(_ALLOWED_PREFIXES):
            return sub
    return None


def apply_zip_update(
    zip_path: Path,
    app_dir: Path,
    expected_sha256: str = "",
) -> Tuple[bool, str]:
    """
    Safely apply a tidecast update .zip onto `app_dir` while preserving config.json, profiles/, and .venv/.
    Creates a backup of overwritten files and rolls back automatically on any extraction failure.
    """
    zip_path = Path(zip_path)
    app_dir = Path(app_dir).resolve()
    if not zip_path.exists():
        return False, "Update archive does not exist."

    if expected_sha256:
        actual = compute_sha256(zip_path)
        if actual != expected_sha256.strip().lower():
            return False, f"SHA-256 mismatch (expected {expected_sha256[:12]}…, got {actual[:12]}…)"

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            staged_members: list[Tuple[zipfile.ZipInfo, str]] = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = _normalize_member_rel(info.filename)
                if rel is not None and "__pycache__" not in rel.split("/"):
                    staged_members.append((info, rel))

            if not any(rel.startswith("fisch_macro/") and rel.endswith(".py") for _, rel in staged_members):
                return False, "Archive does not contain tidecast. Python modules (fisch_macro/*.py)."

            backup_dir = app_dir / "_update_backup"
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            backup_dir.mkdir(parents=True, exist_ok=True)

            replaced: list[Path] = []
            created: list[Path] = []
            try:
                for info, rel in staged_members:
                    dest = (app_dir / rel).resolve()
                    # Ensure resolved path stays strictly inside app_dir
                    dest.relative_to(app_dir)
                    if dest.exists():
                        b_dest = backup_dir / rel
                        b_dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(dest, b_dest)
                        replaced.append(dest)
                    else:
                        created.append(dest)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, dest.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
            except Exception as exc:
                # Roll back cleanly on partial failure
                for p in created:
                    try:
                        if p.exists():
                            p.unlink()
                    except Exception:
                        pass
                for p in replaced:
                    try:
                        rel = p.relative_to(app_dir)
                        b_src = backup_dir / rel
                        if b_src.exists():
                            shutil.copy2(b_src, p)
                    except Exception:
                        pass
                return False, f"Update failed and was rolled back: {exc}"

            shutil.rmtree(backup_dir, ignore_errors=True)
            return True, f"Updated {len(staged_members)} files (config.json & profiles preserved)."
    except zipfile.BadZipFile:
        return False, "Invalid or corrupted .zip archive."
    except Exception as exc:
        return False, str(exc)


def download_and_apply(
    download_url: str,
    app_dir: Path,
    expected_sha256: str = "",
    progress_cb: Optional[Callable[[float], None]] = None,
    timeout: float = 20.0,
) -> Tuple[bool, str]:
    """Download a remote HTTPS update .zip (or use local path) and apply it safely."""
    tmp_path: Optional[Path] = None
    try:
        local_candidate = Path(download_url)
        if local_candidate.exists() and local_candidate.is_file():
            if progress_cb:
                progress_cb(1.0)
            return apply_zip_update(local_candidate, app_dir, expected_sha256=expected_sha256)

        if not _is_safe_url(download_url):
            return False, "Download URL must use HTTPS."

        req = urllib.request.Request(download_url, headers={"User-Agent": USER_AGENT}, method="GET")
        fd, tmp_str = tempfile.mkstemp(prefix="tidecast_upd_", suffix=".zip")
        os.close(fd)
        tmp_path = Path(tmp_str)

        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            read_bytes = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
                read_bytes += len(chunk)
                if progress_cb and total > 0:
                    progress_cb(min(1.0, read_bytes / total))

        if progress_cb:
            progress_cb(1.0)
        return apply_zip_update(tmp_path, app_dir, expected_sha256=expected_sha256)
    except Exception as exc:
        return False, f"Download failed: {exc}"
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


def relaunch_app(app_dir: Path) -> bool:
    """Spawn a detached fresh tidecast. process so the current process can exit cleanly."""
    app_dir = Path(app_dir).resolve()
    main_py = app_dir / "main.py"
    if not main_py.exists():
        return False

    if sys.platform == "win32":
        pyw = app_dir / ".venv" / "Scripts" / "pythonw.exe"
        py = app_dir / ".venv" / "Scripts" / "python.exe"
        exe = str(pyw if pyw.exists() else (py if py.exists() else Path(sys.executable)))
        flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
        )
        subprocess.Popen([exe, str(main_py)], cwd=str(app_dir), creationflags=flags)
        return True

    subprocess.Popen([sys.executable, str(main_py)], cwd=str(app_dir), start_new_session=True)
    return True
