from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import uuid

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
import requests
from requests.adapters import HTTPAdapter
from starlette.concurrency import run_in_threadpool
from starlette.middleware.gzip import GZipMiddleware
import yt_dlp


# ==========================================
# CONFIGURATION & PATHS
# ==========================================
# Anchor paths to the script's directory so systemd works from any working directory
BASE_DIR = Path(__file__).resolve().parent
STORAGE_BASE = (BASE_DIR / "vault_storage").resolve()
STORAGE_BASE.mkdir(parents=True, exist_ok=True)

SYNC_STATE_PATH = STORAGE_BASE / ".sync_state.json"
AI_STATE_PATH = STORAGE_BASE / ".ai_state.json"

HISTORY_FOLDER = "Saved History"
MEMORIES_FOLDER = "Memories"
DEFAULT_FOLDERS = [
    "General", "Images", "Videos", "Documents",
    "Music", HISTORY_FOLDER, MEMORIES_FOLDER,
]
DEFAULT_FOLDERS_SET = frozenset(DEFAULT_FOLDERS)

OLLAMA_BASE = os.getenv("OLLAMA_BASE", "http://localhost:11434").rstrip("/")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE}/api/chat"
OLLAMA_GEN_URL = f"{OLLAMA_BASE}/api/generate"
MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "10m")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
OLLAMA_CONNECT_TIMEOUT = float(os.getenv("OLLAMA_CONNECT_TIMEOUT", "5"))
OLLAMA_READ_TIMEOUT = float(os.getenv("OLLAMA_READ_TIMEOUT", "90"))
_OLLAMA_NUM_THREAD_RAW = os.getenv("OLLAMA_NUM_THREAD", "").strip()
OLLAMA_NUM_THREAD: Optional[int] = (
    int(_OLLAMA_NUM_THREAD_RAW) if _OLLAMA_NUM_THREAD_RAW.isdigit() else None
)

VAULT_CACHE_TTL = float(os.getenv("VAULT_CACHE_TTL", "5.0"))
MAX_PROMPT_FILES = int(os.getenv("MAX_PROMPT_FILES", "40"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks
YOUTUBE_MAX_WORKERS = max(1, int(os.getenv("YOUTUBE_MAX_WORKERS", "2")))

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".avif"})
IMAGE_UTILITY_TOKENS = ("thumb", "icon", "preview", "screenshot", "tmp", "cache")
TEMP_FOLDER_KEYWORDS = ("temp", "tmp", "cache", "scratch", "draft")
INTERNAL_STATE_FILES = frozenset({".sync_state.json", ".ai_state.json"})

FILE_QUERY_KEYWORDS = frozenset({
    "file", "files", "folder", "folders", "vault", "storage", "image", "images",
    "video", "videos", "music", "song", "audio", "document", "documents", "pdf",
    "mp4", "mp3", "jpg", "jpeg", "png", "gif", "webp", "download", "uploaded",
    "find", "search", "show", "list", "directory", "drive", "photo", "photos",
})
STOP_WORDS = frozenset({
    "with", "from", "this", "that", "into", "your", "about", "have", "there",
    "their", "would", "could", "should", "what", "when", "where", "them", "they",
    "only", "just", "been", "over", "under", "after", "before", "user", "thinking",
})

VALID_AI_MODES = frozenset({"normal", "filesystem", "roleplay", "coding"})
VALID_THEMES = frozenset({"dark", "light", "system"})
VALID_PERSISTENCE = frozenset({"local", "session", "none"})
VALID_TONES = frozenset({"balanced", "friendly", "professional", "creative"})

TONE_MAP = {
    "balanced": "Adopt a natural, balanced, and grounded tone.",
    "friendly": "Adopt a warm, friendly, and conversational tone.",
    "professional": "Adopt a crisp, direct, and professional tone.",
    "creative": "Adopt an expressive, imaginative, and creative tone.",
}

TONE_TEMPERATURE = {
    "balanced": 0.6,
    "friendly": 0.75,
    "professional": 0.3,
    "creative": 0.85,
}

# Pre-compiled regexes
_RE_ILLEGAL_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RE_HISTORY_CHARS = re.compile(r"[^A-Za-z0-9 _\-.]")
_RE_ALNUM_TOKENS = re.compile(r"[a-z0-9_.]+")
_RE_NON_ALNUM_DASH = re.compile(r"[^a-z0-9\s-]")
_RE_NON_ALNUM_SPACE = re.compile(r"[^a-z0-9\s]")
_RE_NEWLINES = re.compile(r"[\r\n]+")

DEFAULT_AI_STATE: Dict[str, Any] = {
    "allow_vault_access": False,
    "model": MODEL_NAME,
    "ai_mode": "normal",  # "normal" | "filesystem" | "roleplay" | "coding"
    "think_about_files": False,
    "roleplay_mode": False,
    "coding_mode": False,
    "enable_memory": True,
    "memory_persistence": "local",
    "personality_tone": "balanced",
    "custom_personality": "Be concise, helpful, and natural when answering.",
    "use_ai_profile": True,
    "ai_name": "VaultBot",
    "remember_preferences": True,
    "ui_theme": "dark",
    "font_size": 15,
    "compact_layout": False,
    "show_previews": True,
}

# ==========================================
# SHARED RUNTIME OBJECTS & LOCKS
# ==========================================
STATE_LOCK = threading.Lock()
CACHE_LOCK = threading.Lock()
JOBS_LOCK = threading.Lock()

# Reuse TCP keep-alive connections to Ollama instead of opening a socket per chat turn
OLLAMA_SESSION = requests.Session()
_ollama_adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=0)
OLLAMA_SESSION.mount("http://", _ollama_adapter)
OLLAMA_SESSION.mount("https://", _ollama_adapter)
_ollama_use_generate_fallback = False

# Cap concurrent yt-dlp / ffmpeg jobs so Pi 5 RAM/CPU won't thrash
YOUTUBE_EXECUTOR = ThreadPoolExecutor(
    max_workers=YOUTUBE_MAX_WORKERS,
    thread_name_prefix="pivault-yt",
)
YOUTUBE_JOBS: deque = deque(maxlen=20)

# In-memory caches (avoid repeated microSD/USB disk walks)
_HTML_CACHE: Dict[str, Tuple[int, str]] = {}
_VAULT_CACHE: Dict[str, Any] = {
    "ts": 0.0,
    "vault_map": {},
    "catalog": [],
    "folder_counts": {},
    "all_folders": [],
}
_MEMORY_CACHE: Dict[str, Dict[str, Any]] = {}  # filename -> parsed record + mtime_ns/size
_SYNC_CACHE: Dict[str, Any] = {"mtime_ns": -1, "data": {}}


# ==========================================
# MIDDLEWARE & LIFESPAN
# ==========================================
class SelectiveGZipMiddleware:
    """Compress HTML and JSON responses without wasting Pi 5 CPU on binary downloads."""

    def __init__(self, asgi_app: Any, minimum_size: int = 1024):
        self.app = asgi_app
        self.gzip = GZipMiddleware(asgi_app, minimum_size=minimum_size)

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope.get("path", "").startswith("/files/download/"):
            await self.app(scope, receive, send)
        else:
            await self.gzip(scope, receive, send)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    for folder in DEFAULT_FOLDERS:
        (STORAGE_BASE / folder).mkdir(parents=True, exist_ok=True)
    # Warm templates/state lightly on startup without blocking if Ollama is offline
    yield
    OLLAMA_SESSION.close()
    YOUTUBE_EXECUTOR.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="PiVault Local Core Engine (Pi 5)", lifespan=lifespan)
app.add_middleware(SelectiveGZipMiddleware, minimum_size=1024)


# ==========================================
# SECURITY, ATOMIC I/O & PATH HELPERS
# ==========================================
def atomic_write_text(path: Path, text: str) -> None:
    """Write via temp file + POSIX os.replace() to prevent corruption on power loss."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def sanitize_name(name: str, default: str = "unnamed") -> str:
    """Strip directory traversal characters and illegal path symbols."""
    base = os.path.basename(str(name).strip())
    clean = _RE_ILLEGAL_CHARS.sub("_", base)
    return clean if clean and clean not in (".", "..") else default


def sanitize_rel_parts(rel_path: str, default_parts: Optional[List[str]] = None) -> List[str]:
    """Sanitize a slash-separated relative folder path while preserving nesting."""
    parts: List[str] = []
    for raw_seg in str(rel_path or "").replace("\\", "/").split("/"):
        seg = raw_seg.strip()
        if not seg or seg == ".":
            continue
        if seg == "..":
            raise HTTPException(status_code=400, detail="Invalid path segment.")
        parts.append(sanitize_name(seg))
    if not parts:
        if default_parts is not None:
            return list(default_parts)
        raise HTTPException(status_code=400, detail="Invalid folder path.")
    return parts


def resolve_vault_path(*parts: str) -> Path:
    """Safely resolve a path inside STORAGE_BASE and prevent path traversal."""
    target = STORAGE_BASE.joinpath(*parts).resolve()
    if target != STORAGE_BASE and STORAGE_BASE not in target.parents:
        raise HTTPException(status_code=400, detail="Invalid path outside vault storage.")
    return target


def read_html_template(filename: str) -> str:
    """Serve HTML templates from RAM cache, auto-reloading when file mtime changes."""
    file_path = BASE_DIR / filename
    try:
        mtime_ns = file_path.stat().st_mtime_ns
    except OSError:
        raise HTTPException(status_code=404, detail=f"UI template '{filename}' not found.")

    with CACHE_LOCK:
        cached = _HTML_CACHE.get(filename)
        if cached and cached[0] == mtime_ns:
            return cached[1]

    content = file_path.read_text(encoding="utf-8")
    with CACHE_LOCK:
        _HTML_CACHE[filename] = (mtime_ns, content)
    return content


def invalidate_vault_cache() -> None:
    with CACHE_LOCK:
        _VAULT_CACHE["ts"] = 0.0


def _scan_vault_snapshot(force: bool = False) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    List[Dict[str, str]],
    Dict[str, int],
    List[str],
]:
    """Single-pass os.scandir() crawl producing vault_map, AI catalog, and recursive counts."""
    now = time.monotonic()
    with CACHE_LOCK:
        if not force and _VAULT_CACHE["ts"] > 0 and (now - _VAULT_CACHE["ts"]) < VAULT_CACHE_TTL:
            return (
                _VAULT_CACHE["vault_map"],
                _VAULT_CACHE["catalog"],
                _VAULT_CACHE["folder_counts"],
                _VAULT_CACHE["all_folders"],
            )

        vault_map: Dict[str, List[Dict[str, Any]]] = {}
        catalog: List[Dict[str, str]] = []
        folder_counts: Dict[str, int] = {}
        all_folders_set = set()

        def walk_dir(dir_path: Path, rel_folder: str, include_in_catalog: bool) -> int:
            all_folders_set.add(rel_folder)
            files_here: List[Dict[str, Any]] = []
            subdirs: List[Tuple[Path, str]] = []

            try:
                with os.scandir(dir_path) as it:
                    for entry in it:
                        name = entry.name
                        if name.startswith("."):
                            continue
                        try:
                            if entry.is_symlink():
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                sub_rel = f"{rel_folder}/{name}"
                                subdirs.append((Path(entry.path), sub_rel))
                            elif entry.is_file(follow_symlinks=False):
                                size = entry.stat(follow_symlinks=False).st_size
                                files_here.append({"name": name, "size": size})
                        except OSError:
                            continue
            except OSError:
                folder_counts[rel_folder] = 0
                return 0

            if files_here:
                files_here.sort(key=lambda f: f["name"])
                vault_map[rel_folder] = files_here
                if include_in_catalog:
                    for item in files_here:
                        catalog.append({
                            "name": item["name"],
                            "folder": rel_folder,
                            "name_lower": item["name"].lower(),
                        })

            total = len(files_here)
            for sub_path, sub_rel in subdirs:
                total += walk_dir(sub_path, sub_rel, include_in_catalog)

            folder_counts[rel_folder] = total
            return total

        top_dirs: List[Tuple[str, Path]] = []
        try:
            with os.scandir(STORAGE_BASE) as it:
                for entry in it:
                    if entry.name.startswith("."):
                        continue
                    try:
                        if not entry.is_symlink() and entry.is_dir(follow_symlinks=False):
                            top_dirs.append((entry.name, Path(entry.path)))
                    except OSError:
                        continue
        except OSError:
            pass

        for top_name, top_path in sorted(top_dirs, key=lambda pair: pair[0]):
            include_cat = top_name not in (HISTORY_FOLDER, MEMORIES_FOLDER)
            walk_dir(top_path, top_name, include_cat)

        sorted_vault_map = dict(sorted(vault_map.items()))
        all_folders = sorted(all_folders_set)

        _VAULT_CACHE["ts"] = time.monotonic()
        _VAULT_CACHE["vault_map"] = sorted_vault_map
        _VAULT_CACHE["catalog"] = catalog
        _VAULT_CACHE["folder_counts"] = folder_counts
        _VAULT_CACHE["all_folders"] = all_folders
        return sorted_vault_map, catalog, folder_counts, all_folders


# ==========================================
# PERSISTENT STATE MANAGEMENT
# ==========================================
def _write_ai_state_unlocked(state: Dict[str, Any]) -> None:
    atomic_write_text(AI_STATE_PATH, json.dumps(state, indent=2))


def load_ai_state() -> Dict[str, Any]:
    if not AI_STATE_PATH.is_file():
        with STATE_LOCK:
            _write_ai_state_unlocked(DEFAULT_AI_STATE)
        return dict(DEFAULT_AI_STATE)
    try:
        data = json.loads(AI_STATE_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return dict(DEFAULT_AI_STATE)
        return {**DEFAULT_AI_STATE, **data}
    except Exception:
        return dict(DEFAULT_AI_STATE)


def snapshot_ai_state() -> Dict[str, Any]:
    with STATE_LOCK:
        return dict(AI_SYSTEM_STATE)


def coerce_state_updates(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and coerce incoming settings without rejecting partial updates."""
    updates: Dict[str, Any] = {}
    bool_keys = (
        "allow_vault_access", "think_about_files", "roleplay_mode", "coding_mode",
        "enable_memory", "use_ai_profile", "remember_preferences",
        "compact_layout", "show_previews",
    )
    for key in bool_keys:
        if key in payload:
            updates[key] = bool(payload[key])

    if "model" in payload:
        val = str(payload["model"]).strip()
        if val:
            updates["model"] = val[:128]
    if "ai_name" in payload:
        val = _RE_NEWLINES.sub(" ", str(payload["ai_name"])).strip()
        if val:
            updates["ai_name"] = val[:64]
    if "custom_personality" in payload:
        updates["custom_personality"] = str(payload["custom_personality"]).strip()[:2000]
    if "font_size" in payload:
        try:
            updates["font_size"] = max(12, min(20, int(payload["font_size"])))
        except (TypeError, ValueError):
            pass
    if "ai_mode" in payload and str(payload["ai_mode"]) in VALID_AI_MODES:
        updates["ai_mode"] = str(payload["ai_mode"])
    if "ui_theme" in payload and str(payload["ui_theme"]) in VALID_THEMES:
        updates["ui_theme"] = str(payload["ui_theme"])
    if "memory_persistence" in payload and str(payload["memory_persistence"]) in VALID_PERSISTENCE:
        updates["memory_persistence"] = str(payload["memory_persistence"])
    if "personality_tone" in payload and str(payload["personality_tone"]) in VALID_TONES:
        updates["personality_tone"] = str(payload["personality_tone"])

    # Keep allow_vault_access and think_about_files synchronized
    if "think_about_files" in updates:
        updates["allow_vault_access"] = updates["think_about_files"]
    elif "allow_vault_access" in updates:
        updates["think_about_files"] = updates["allow_vault_access"]

    # Keep roleplay and coding mutually exclusive if both come in true
    if updates.get("roleplay_mode") and updates.get("coding_mode"):
        updates["coding_mode"] = False

    return updates


AI_SYSTEM_STATE = load_ai_state()


def load_sync_state() -> Dict[str, Dict[str, Any]]:
    with STATE_LOCK:
        if not SYNC_STATE_PATH.is_file():
            state = {
                folder: {
                    "enabled": True,
                    "on_demand": False,
                    "last_sync": None,
                    "synced": True,
                }
                for folder in DEFAULT_FOLDERS
            }
            atomic_write_text(SYNC_STATE_PATH, json.dumps(state, indent=2))
            _SYNC_CACHE["mtime_ns"] = SYNC_STATE_PATH.stat().st_mtime_ns
            _SYNC_CACHE["data"] = state
            return {k: dict(v) for k, v in state.items()}

        try:
            mtime_ns = SYNC_STATE_PATH.stat().st_mtime_ns
            if _SYNC_CACHE["mtime_ns"] == mtime_ns and _SYNC_CACHE["data"]:
                return {k: dict(v) for k, v in _SYNC_CACHE["data"].items()}
            data = json.loads(SYNC_STATE_PATH.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
            _SYNC_CACHE["mtime_ns"] = mtime_ns
            _SYNC_CACHE["data"] = data
            return {k: dict(v) for k, v in data.items()}
        except Exception:
            return {}


def save_sync_state(state: Dict[str, Dict[str, Any]]) -> None:
    with STATE_LOCK:
        atomic_write_text(SYNC_STATE_PATH, json.dumps(state, indent=2))
        try:
            _SYNC_CACHE["mtime_ns"] = SYNC_STATE_PATH.stat().st_mtime_ns
        except OSError:
            _SYNC_CACHE["mtime_ns"] = -1
        _SYNC_CACHE["data"] = {k: dict(v) for k, v in state.items()}


for _folder in DEFAULT_FOLDERS:
    (STORAGE_BASE / _folder).mkdir(parents=True, exist_ok=True)


# ==========================================
# VAULT UTILITY OPERATIONS
# ==========================================
def image_sort_bucket(filename: str, size_bytes: int) -> str:
    lowered = filename.lower()
    if any(token in lowered for token in IMAGE_UTILITY_TOKENS):
        return "Utility"
    if size_bytes >= 3 * 1024 * 1024:
        return "High Quality"
    if size_bytes >= 500 * 1024:
        return "Reference"
    return "Low Quality"


def sort_images_in_vault() -> Dict[str, Any]:
    destination_root = resolve_vault_path("Images")
    destination_root.mkdir(parents=True, exist_ok=True)
    history_root = resolve_vault_path(HISTORY_FOLDER)
    memories_root = resolve_vault_path(MEMORIES_FOLDER)

    moved: List[Dict[str, str]] = []
    skipped: List[str] = []

    for root, dirs, files in os.walk(STORAGE_BASE, followlinks=False):
        root_path = Path(root).resolve()
        # Prune dot-dirs, chat history, memories, and already-sorted Images subfolders
        dirs[:] = [
            d for d in dirs
            if not d.startswith(".")
            and (root_path / d).resolve() not in (history_root, memories_root)
            and root_path != destination_root
        ]
        if destination_root in root_path.parents:
            continue

        for filename in files:
            if filename.startswith("."):
                continue
            ext = os.path.splitext(filename)[1].lower()
            if ext not in IMAGE_EXTS:
                continue

            full_path = root_path / filename
            try:
                if full_path.is_symlink():
                    continue
                size_bytes = full_path.stat().st_size
            except OSError:
                continue

            bucket = image_sort_bucket(filename, size_bytes)
            target_dir = destination_root / bucket
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / filename

            if target_path.exists():
                skipped.append(filename)
                continue

            try:
                shutil.move(str(full_path), str(target_path))
                moved.append({
                    "from": str(full_path.relative_to(STORAGE_BASE)),
                    "to": str(target_path.relative_to(STORAGE_BASE)),
                    "bucket": bucket,
                })
            except OSError:
                skipped.append(filename)

    if moved:
        invalidate_vault_cache()
    return {"moved": len(moved), "files": moved, "skipped": skipped}


def mount_drive_to_vault(label: str, source_path: str) -> Dict[str, Any]:
    src = Path(source_path).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Drive path not found: {source_path}")

    # Prevent infinite self-copy if source overlaps vault storage
    if src == STORAGE_BASE or STORAGE_BASE in src.parents or src in STORAGE_BASE.parents:
        raise HTTPException(
            status_code=400,
            detail="Source path cannot overlap the PiVault storage directory.",
        )

    safe_label = sanitize_name(label.strip() or src.name, default="External_Drive")
    target_dir = resolve_vault_path("Mounted Drives", safe_label)
    target_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for root, _, files in os.walk(src, followlinks=False):
        rel_root = os.path.relpath(root, src)
        dest_dir = target_dir if rel_root == "." else (target_dir / rel_root)
        dest_dir_created = False

        for filename in files:
            source_file = Path(root) / filename
            try:
                if source_file.is_symlink() or not source_file.is_file():
                    continue
                dest_path = dest_dir / filename
                if dest_path.exists():
                    continue
                if not dest_dir_created:
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    dest_dir_created = True
                shutil.copy2(source_file, dest_path)
                copied += 1
            except (OSError, shutil.Error):
                continue

    if copied > 0:
        invalidate_vault_cache()

    return {
        "label": safe_label,
        "source": str(src),
        "target": str(target_dir),
        "copied": copied,
    }


def cleanup_temp_folders(max_age_hours: int = 72, dry_run: bool = True) -> Dict[str, Any]:
    safe_hours = max(1, int(max_age_hours))
    cutoff_ts = time.time() - (safe_hours * 3600)
    deletes: List[str] = []
    kept: List[str] = []

    try:
        with os.scandir(STORAGE_BASE) as it:
            candidate_dirs = [
                Path(entry.path)
                for entry in it
                if not entry.name.startswith(".")
                and entry.is_dir(follow_symlinks=False)
                and any(kw in entry.name.lower() for kw in TEMP_FOLDER_KEYWORDS)
            ]
    except OSError:
        candidate_dirs = []

    for folder_path in candidate_dirs:
        for root, _, files in os.walk(folder_path, followlinks=False):
            for filename in files:
                full_path = Path(root) / filename
                try:
                    mtime_ts = full_path.stat().st_mtime
                except OSError:
                    continue

                rel_str = str(full_path.relative_to(STORAGE_BASE))
                if mtime_ts < cutoff_ts:
                    if dry_run:
                        deletes.append(rel_str)
                    else:
                        try:
                            full_path.unlink()
                            deletes.append(rel_str)
                        except OSError:
                            kept.append(rel_str)
                else:
                    kept.append(rel_str)

    if not dry_run and deletes:
        invalidate_vault_cache()

    return {"dry_run": dry_run, "deleted": deletes, "kept": kept, "count": len(deletes)}


def get_sync_targets() -> List[Dict[str, Any]]:
    state = load_sync_state()
    _, _, folder_counts, all_folders = _scan_vault_snapshot()

    # Include top-level folders plus any nested folder explicitly tracked in sync state
    top_level = [f for f in all_folders if "/" not in f]
    tracked_nested = [f for f in state.keys() if "/" in f and f in folder_counts]
    folders_to_report = sorted(set(top_level + tracked_nested))

    targets = []
    for folder in folders_to_report:
        if folder.startswith(".") or folder not in folder_counts:
            continue
        entry = state.get(folder, {
            "enabled": True,
            "on_demand": False,
            "last_sync": None,
            "synced": True,
        })
        targets.append({
            "name": folder,
            "enabled": bool(entry.get("enabled", True)),
            "on_demand": bool(entry.get("on_demand", False)),
            "synced": bool(entry.get("synced", True)),
            "last_sync": entry.get("last_sync"),
            "count": folder_counts[folder],
        })
    return targets


# ==========================================
# PYDANTIC SCHEMAS
# ==========================================
class AiContextSchema(BaseModel):
    allow_vault_access: bool


class ChatMessageSchema(BaseModel):
    message: str
    history: Optional[List[Dict[str, str]]] = None


class YoutubeConvertSchema(BaseModel):
    url: str
    folder: str = "Videos"
    format: str = "mp4"


# ==========================================
# HTML UI & HEALTH ROUTES
# ==========================================
@app.get("/", response_class=HTMLResponse)
def serve_ai_interface():
    return read_html_template("index.html")


@app.get("/files-ui", response_class=HTMLResponse)
def serve_file_interface():
    return read_html_template("files.html")


@app.get("/settings.html", response_class=HTMLResponse)
def serve_settings_interface():
    return read_html_template("settings.html")


@app.get("/games.html", response_class=HTMLResponse)
def serve_games_interface():
    return read_html_template("games.html")


@app.get("/health")
def health_check():
    with JOBS_LOCK:
        active_yt = sum(1 for j in YOUTUBE_JOBS if j["status"] in ("queued", "running"))
    return {
        "status": "ok",
        "ollama_base": OLLAMA_BASE,
        "model": snapshot_ai_state().get("model", MODEL_NAME),
        "youtube_active_jobs": active_yt,
    }


# ==========================================
# SETTINGS & AI MODE CONFIGURATION APIs
# ==========================================
@app.get("/settings/config")
def get_settings_config():
    return snapshot_ai_state()


@app.post("/settings/config")
def update_settings_config(payload: Dict[str, Any] = Body(...)):
    updates = coerce_state_updates(payload)
    with STATE_LOCK:
        AI_SYSTEM_STATE.update(updates)
        _write_ai_state_unlocked(AI_SYSTEM_STATE)
        current = dict(AI_SYSTEM_STATE)
    return {"status": "saved", "settings": current}


@app.get("/ai/context")
def get_ai_context():
    return snapshot_ai_state()


@app.post("/ai/context")
def update_ai_context(payload: AiContextSchema):
    with STATE_LOCK:
        AI_SYSTEM_STATE["allow_vault_access"] = bool(payload.allow_vault_access)
        AI_SYSTEM_STATE["think_about_files"] = bool(payload.allow_vault_access)
        _write_ai_state_unlocked(AI_SYSTEM_STATE)
    return {"status": "success", "allow_vault_access": bool(payload.allow_vault_access)}


# ==========================================
# YOUTUBE DOWNLOADER API (BOUNDED POOL)
# ==========================================
@app.get("/youtube/status")
def youtube_status():
    with JOBS_LOCK:
        return {"jobs": list(YOUTUBE_JOBS)}


@app.post("/youtube/convert")
def youtube_convert(payload: YoutubeConvertSchema):
    raw_url = payload.url.strip()
    parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(
            status_code=400,
            detail="Invalid URL. Must start with http:// or https://",
        )

    safe_parts = sanitize_rel_parts(payload.folder, default_parts=["Videos"])
    folder_label = "/".join(safe_parts)
    target_dir = resolve_vault_path(*safe_parts)
    target_dir.mkdir(parents=True, exist_ok=True)

    fmt = payload.format.lower().strip()
    if fmt not in ("mp3", "mp4"):
        fmt = "mp4"

    job = {
        "id": uuid.uuid4().hex[:8],
        "url": raw_url,
        "folder": folder_label,
        "format": fmt,
        "status": "queued",
        "error": None,
        "created_at": datetime.now().isoformat(),
    }
    with JOBS_LOCK:
        YOUTUBE_JOBS.appendleft(job)

    def convert_youtube_task(job_ref: Dict[str, Any], dest_dir: Path) -> None:
        with JOBS_LOCK:
            job_ref["status"] = "running"
        try:
            ydl_opts: Dict[str, Any] = {
                "quiet": True,
                "no_warnings": True,
                "restrictfilenames": False,
                "outtmpl": str(dest_dir / "%(title)s.%(ext)s"),
            }
            if fmt == "mp3":
                ydl_opts.update({
                    "format": "bestaudio/best",
                    "postprocessors": [{
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": "mp3",
                        "preferredquality": "192",
                    }],
                })
            else:
                ydl_opts.update({"format": "best[ext=mp4]/best"})

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([raw_url])

            with JOBS_LOCK:
                job_ref["status"] = "completed"
        except Exception as exc:
            with JOBS_LOCK:
                job_ref["status"] = "failed"
                job_ref["error"] = str(exc)
            print(f"[PiVault YouTube Error] {exc}")
        finally:
            invalidate_vault_cache()

    YOUTUBE_EXECUTOR.submit(convert_youtube_task, job, target_dir)

    return {
        "status": "queued",
        "message": f"Download queued. Converting to {fmt.upper()} and saving to '{folder_label}'.",
    }


# ==========================================
# SMART AI PROMPT BUILDER & CHAT PIPELINE
# ==========================================
def is_file_related_query(text: str, catalog: List[Dict[str, str]]) -> bool:
    """Detect whether the user is asking about files, media, or storage."""
    lowered = text.lower()
    tokens = set(_RE_ALNUM_TOKENS.findall(lowered))
    if tokens.intersection(FILE_QUERY_KEYWORDS):
        return True
    for item in catalog:
        if item["name_lower"] in lowered:
            return True
    return False


def select_prompt_catalog_items(
    user_msg: str,
    catalog: List[Dict[str, str]],
    limit: int,
) -> List[Dict[str, str]]:
    """Prioritize filenames/folders matching query tokens to keep 1B prompt eval fast."""
    if len(catalog) <= limit:
        return catalog

    query_tokens = [t for t in _RE_NON_ALNUM_SPACE.sub(" ", user_msg.lower()).split() if len(t) > 1]
    if not query_tokens:
        return catalog[:limit]

    scored: List[Tuple[int, Dict[str, str]]] = []
    for item in catalog:
        name_l = item["name_lower"]
        folder_l = item["folder"].lower()
        score = 0
        for tok in query_tokens:
            if tok in name_l:
                score += 3
            elif tok in folder_l:
                score += 1
        scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:limit]]


def build_system_prompt(
    user_msg: str,
    state: Dict[str, Any],
    catalog_items: List[Dict[str, str]],
    folder_counts: Dict[str, int],
) -> str:
    """Build a lean, mode-aware system prompt tuned for fast Pi 5 / 1B inference."""
    ai_name = str(state.get("ai_name", "VaultBot")).strip() or "VaultBot"
    use_profile = bool(state.get("use_ai_profile", True))
    tone = str(state.get("personality_tone", "balanced"))
    custom_persona = str(state.get("custom_personality", "")).strip()

    think_files = bool(state.get("think_about_files") or state.get("allow_vault_access"))
    roleplay_mode = bool(state.get("roleplay_mode") or state.get("ai_mode") == "roleplay")
    coding_mode = bool(state.get("coding_mode") or state.get("ai_mode") == "coding")

    lines: List[str] = []
    if use_profile:
        lines.append(f"Your name is {ai_name}.")
    lines.append(TONE_MAP.get(tone, TONE_MAP["balanced"]))

    if custom_persona:
        lines.append(f"Personality instructions: {custom_persona}")

    # 1. ROLEPLAY or CODING MODE (mutually exclusive)
    if roleplay_mode:
        lines.append(
            "MODE: ROLEPLAY MODE. Stay completely in character and engage creatively with the user. "
            "Respond naturally to greetings, dialogue, and scenarios. "
            "Do NOT mention Raspberry Pi, Linux commands, file systems, or being an AI assistant without context."
        )
    elif coding_mode:
        lines.append(
            "MODE: CODING & ENGINEERING MODE. You are an expert software engineer. "
            "When asked programming or technical questions, write clean, well-commented code inside markdown code blocks "
            "(```language ... ```) with concise explanations. If the user just says hello, greet them normally and ask what you are building today."
        )

    # 2. FILE SYSTEM AWARENESS (only inject full listing when query is file-related!)
    if think_files:
        if catalog_items and is_file_related_query(user_msg, catalog_items):
            top_counts = [
                f"{folder}: {count}"
                for folder, count in sorted(folder_counts.items())
                if "/" not in folder and folder not in (HISTORY_FOLDER, MEMORIES_FOLDER) and count > 0
            ]
            selected = select_prompt_catalog_items(user_msg, catalog_items, MAX_PROMPT_FILES)
            lines.append(
                "MODE: FILE SYSTEM AWARENESS ENABLED. Use the PiVault catalog below to answer the user's question accurately. "
                "When you mention a specific file, write its exact filename including extension (e.g. video.mp4, notes.pdf)."
            )
            if top_counts:
                lines.append("Folder Totals: " + ", ".join(top_counts))
            vault_lines = [f"- '{item['name']}' ({item['folder']})" for item in selected]
            header = f"Accessible PiVault Files (showing {len(selected)} of {len(catalog_items)}):"
            lines.append(header + "\n" + "\n".join(vault_lines))
        else:
            lines.append(
                f"MODE: FILE SYSTEM AWARENESS ENABLED ({len(catalog_items)} files indexed). "
                "ONLY mention files, folders, or storage when the user asks about them. "
                "For casual greetings or unrelated questions, respond naturally and briefly without listing files or terminal commands."
            )
    elif not roleplay_mode and not coding_mode:
        lines.append(
            "MODE: NORMAL CONVERSATIONAL MODE. Chat naturally like a helpful friend or assistant. "
            "CRITICAL RULE: Do NOT mention file systems, Raspberry Pi, terminal commands (like ls -l), or local storage "
            "unless the user explicitly asks about them. If the user says hello, just greet them back warmly!"
        )

    # 3. SAVED MEMORIES CONTEXT (served from RAM cache)
    if state.get("enable_memory", True):
        relevant_memories = search_memories_internal(user_msg)[:3]
        if relevant_memories:
            mem_lines = [
                f"- Memory '{m['title']}' (Tags: {m['tags']}): {m['snippet']}"
                for m in relevant_memories
            ]
            lines.append("Relevant Past Memories:\n" + "\n".join(mem_lines))

    return "\n\n".join(lines)


def _match_mentioned_files(reply_text: str, catalog_items: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Fast substring pre-filter + boundary check so small names don't false-match."""
    if not reply_text or not catalog_items:
        return []
    reply_lower = reply_text.lower()
    seen = set()
    matched: List[Dict[str, str]] = []

    for item in catalog_items:
        if item["name_lower"] not in reply_lower:
            continue
        key = (item["folder"], item["name"])
        if key in seen:
            continue
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(item["name"]) + r"(?![A-Za-z0-9_])"
        if re.search(pattern, reply_text, re.IGNORECASE):
            seen.add(key)
            matched.append({"name": item["name"], "folder": item["folder"]})
    return matched


@app.post("/ai/chat")
def chat_with_local_llama(payload: ChatMessageSchema):
    global _ollama_use_generate_fallback

    user_msg = payload.message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Empty chat message.")

    state = snapshot_ai_state()
    think_files = bool(state.get("think_about_files") or state.get("allow_vault_access"))
    show_previews = bool(state.get("show_previews", True))

    # Skip vault scan completely when file access is off
    if think_files:
        _, catalog_items, folder_counts, _ = _scan_vault_snapshot()
    else:
        catalog_items, folder_counts = [], {}

    system_prompt = build_system_prompt(user_msg, state, catalog_items, folder_counts)
    active_model = str(state.get("model", MODEL_NAME))

    # Pick balanced temperature for mode/tone
    if state.get("coding_mode") or state.get("ai_mode") == "coding":
        temperature = 0.2
    elif state.get("roleplay_mode") or state.get("ai_mode") == "roleplay":
        temperature = 0.85
    else:
        temperature = TONE_TEMPERATURE.get(state.get("personality_tone", "balanced"), 0.6)

    ollama_options: Dict[str, Any] = {
        "num_ctx": OLLAMA_NUM_CTX,
        "temperature": temperature,
    }
    if OLLAMA_NUM_THREAD:
        ollama_options["num_thread"] = OLLAMA_NUM_THREAD

    # Build message list (honor optional bounded history if supplied)
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if payload.history:
        for turn in payload.history[-MAX_HISTORY_TURNS:]:
            role = str(turn.get("role", "")).lower()
            if role == "ai":
                role = "assistant"
            if role not in ("user", "assistant"):
                continue
            content = str(turn.get("content", "")).strip()
            if content:
                messages.append({"role": role, "content": content[:1000]})
    messages.append({"role": "user", "content": user_msg})

    ai_text_response = "Could not connect to Ollama on port 11434. Verify that the Ollama service is running."
    matched_files: List[Dict[str, str]] = []
    req_timeout = (OLLAMA_CONNECT_TIMEOUT, OLLAMA_READ_TIMEOUT)

    try:
        response = None
        if not _ollama_use_generate_fallback:
            chat_payload = {
                "model": active_model,
                "messages": messages,
                "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": ollama_options,
            }
            response = OLLAMA_SESSION.post(OLLAMA_CHAT_URL, json=chat_payload, timeout=req_timeout)
            if response.status_code == 404:
                _ollama_use_generate_fallback = True
                response = None

        if response is None:
            gen_payload = {
                "model": active_model,
                "system": system_prompt,
                "prompt": user_msg,
                "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": ollama_options,
            }
            response = OLLAMA_SESSION.post(OLLAMA_GEN_URL, json=gen_payload, timeout=req_timeout)

        if response.status_code == 200:
            data = response.json()
            ai_text_response = (
                data.get("message", {}).get("content", "").strip()
                or data.get("response", "").strip()
                or "No response generated."
            )
        else:
            ai_text_response = f"Ollama engine returned HTTP {response.status_code}."

        if think_files and show_previews and catalog_items:
            matched_files = _match_mentioned_files(ai_text_response, catalog_items)

    except requests.exceptions.ConnectionError:
        pass
    except requests.exceptions.Timeout:
        ai_text_response = "Ollama request timed out while generating a response on the Pi 5."
    except requests.exceptions.RequestException as exc:
        ai_text_response = f"Ollama communication error: {exc}"

    return {
        "response": ai_text_response,
        "matched_files": matched_files,
    }


# ==========================================
# CORE FILE STORAGE APIs
# ==========================================
@app.get("/files")
def list_vault_by_collections() -> Dict[str, List[Dict[str, Any]]]:
    vault_map, _, _, _ = _scan_vault_snapshot()
    return vault_map


@app.post("/vault/sort-images")
def sort_images_endpoint():
    try:
        result = sort_images_in_vault()
        return {"status": "success", "result": result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/vault/mount-drive")
def mount_drive_endpoint(payload: Dict[str, str] = Body(...)):
    try:
        if "path" not in payload or not str(payload["path"]).strip():
            raise HTTPException(status_code=400, detail="Missing mount path")
        raw_path = str(payload["path"]).strip()
        label = payload.get("label") or os.path.basename(raw_path.rstrip("/\\")) or "External_Drive"
        result = mount_drive_to_vault(label, raw_path)
        return {"status": "mounted", "result": result}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Mount error: {str(exc)}")


@app.post("/vault/cleanup-temp")
def cleanup_temp_endpoint(payload: Dict[str, Any] = Body(...)):
    try:
        max_age_hours = int(payload.get("max_age_hours", 72))
        dry_run = bool(payload.get("dry_run", True))
        return cleanup_temp_folders(max_age_hours=max_age_hours, dry_run=dry_run)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Cleanup error: {str(exc)}")


@app.get("/sync/state")
def get_sync_state():
    return {
        "virtual_filesystem": True,
        "targets": get_sync_targets(),
    }


@app.post("/sync/toggle")
def toggle_sync_target(payload: Dict[str, Any] = Body(...)):
    if "folder" not in payload:
        raise HTTPException(status_code=400, detail="Missing folder name")

    folder = "/".join(sanitize_rel_parts(str(payload["folder"])))
    state = load_sync_state()
    entry = state.setdefault(folder, {"enabled": True, "on_demand": False, "last_sync": None, "synced": True})
    entry["enabled"] = bool(payload.get("enabled", entry.get("enabled", True)))
    entry["on_demand"] = bool(payload.get("on_demand", entry.get("on_demand", False)))
    save_sync_state(state)
    return {"status": "updated", "folder": folder, "state": entry}


@app.post("/sync/refresh")
def refresh_sync_target(payload: Dict[str, Any] = Body(...)):
    if "folder" not in payload:
        raise HTTPException(status_code=400, detail="Missing folder name")

    folder = "/".join(sanitize_rel_parts(str(payload["folder"])))
    state = load_sync_state()
    entry = state.setdefault(folder, {"enabled": True, "on_demand": False, "last_sync": None, "synced": True})
    entry["last_sync"] = datetime.now().isoformat()
    entry["synced"] = True
    save_sync_state(state)
    return {"status": "synced", "folder": folder, "last_sync": entry["last_sync"]}


def _write_upload_atomic(src_file: Any, target_path: Path) -> None:
    tmp_path = target_path.parent / f".{target_path.name}.{uuid.uuid4().hex}.part"
    try:
        with open(tmp_path, "wb") as buffer:
            shutil.copyfileobj(src_file, buffer, length=UPLOAD_CHUNK_BYTES)
        os.replace(tmp_path, target_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@app.post("/files/upload")
async def upload_to_collection(folder: str = Query(...), file: UploadFile = File(...)):
    safe_parts = sanitize_rel_parts(folder, default_parts=["General"])
    target_dir = resolve_vault_path(*safe_parts)
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_filename = sanitize_name(file.filename or "uploaded_file")
    if safe_filename.startswith("."):
        safe_filename = "_" + safe_filename[1:]
    target_path = target_dir / safe_filename

    try:
        # Offload blocking disk write so chat/UI remain responsive during large uploads
        await run_in_threadpool(_write_upload_atomic, file.file, target_path)
    finally:
        await file.close()

    invalidate_vault_cache()
    return {"status": "success", "folder": "/".join(safe_parts), "filename": safe_filename}


@app.get("/files/download/{folder:path}/{filename}")
def download_from_collection(folder: str, filename: str):
    safe_parts = sanitize_rel_parts(folder)
    safe_filename = sanitize_name(filename)
    if safe_filename in INTERNAL_STATE_FILES:
        raise HTTPException(status_code=403, detail="Access denied.")

    target_path = resolve_vault_path(*safe_parts, safe_filename)
    if not target_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    # Serve inline so PDFs/images/media preview cleanly; <a download> still downloads
    return FileResponse(
        path=str(target_path),
        filename=safe_filename,
        content_disposition_type="inline",
    )


@app.delete("/files/delete/{folder:path}/{filename}")
def delete_from_collection(folder: str, filename: str):
    safe_parts = sanitize_rel_parts(folder)
    safe_filename = sanitize_name(filename)
    if safe_filename in INTERNAL_STATE_FILES:
        raise HTTPException(status_code=403, detail="Access denied.")

    target_path = resolve_vault_path(*safe_parts, safe_filename)
    if not target_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    target_path.unlink()

    # Prune empty non-default ancestor directories up to STORAGE_BASE
    parent_dir = target_path.parent
    while parent_dir != STORAGE_BASE:
        if parent_dir.parent == STORAGE_BASE and parent_dir.name in DEFAULT_FOLDERS_SET:
            break
        try:
            parent_dir.rmdir()  # Only succeeds when directory is empty
        except OSError:
            break
        parent_dir = parent_dir.parent

    invalidate_vault_cache()
    if safe_parts == [MEMORIES_FOLDER]:
        with CACHE_LOCK:
            _MEMORY_CACHE.pop(safe_filename, None)

    return {"status": "deleted"}


# ==========================================
# CHAT SESSION HISTORY APIs
# ==========================================
def sanitize_history_filename(name: str) -> str:
    clean = _RE_HISTORY_CHARS.sub("_", os.path.basename(name.strip()))
    if not clean.lower().endswith(".txt"):
        clean += ".txt"
    return clean if clean != ".txt" else "chat_session.txt"


@app.get("/history/list")
def list_saved_history():
    folder_path = resolve_vault_path(HISTORY_FOLDER)
    folder_path.mkdir(parents=True, exist_ok=True)
    files = []
    try:
        with os.scandir(folder_path) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                try:
                    if entry.is_file(follow_symlinks=False):
                        files.append({
                            "name": entry.name,
                            "size": entry.stat(follow_symlinks=False).st_size,
                        })
                except OSError:
                    continue
    except OSError:
        return []
    files.sort(key=lambda f: f["name"])
    return files


@app.post("/history/save")
def save_history_file(payload: Dict[str, str] = Body(...)):
    if "name" not in payload or "content" not in payload:
        raise HTTPException(status_code=400, detail="Missing name or content")
    filename = sanitize_history_filename(payload["name"])
    folder_path = resolve_vault_path(HISTORY_FOLDER)
    folder_path.mkdir(parents=True, exist_ok=True)
    atomic_write_text(folder_path / filename, str(payload["content"]))
    invalidate_vault_cache()
    return {"status": "saved", "message": f"Saved history as {filename}."}


@app.get("/history/load")
def load_history_file(name: str = Query(...)):
    filename = sanitize_history_filename(name)
    target_path = resolve_vault_path(HISTORY_FOLDER, filename)
    if not target_path.is_file():
        raise HTTPException(status_code=404, detail="History file not found")
    return {"name": filename, "content": target_path.read_text(encoding="utf-8")}


@app.post("/history/rename")
def rename_history_file(payload: Dict[str, str] = Body(...)):
    if "old_name" not in payload or "new_name" not in payload:
        raise HTTPException(status_code=400, detail="Missing old_name or new_name")
    old_filename = sanitize_history_filename(payload["old_name"])
    new_filename = sanitize_history_filename(payload["new_name"])
    folder_path = resolve_vault_path(HISTORY_FOLDER)
    old_path = folder_path / old_filename
    new_path = folder_path / new_filename

    if not old_path.is_file():
        raise HTTPException(status_code=404, detail="Original history file not found")
    if new_path.exists():
        raise HTTPException(status_code=400, detail="A session with the new name already exists")

    old_path.rename(new_path)
    invalidate_vault_cache()
    return {"status": "renamed", "message": f"Renamed to {new_filename}."}


# ==========================================
# CHAT MEMORIES SYSTEM (CACHED INDEX)
# ==========================================
def extract_memory_tags(title: str, content: str, user_tags: str = "") -> str:
    """Local, zero-cloud tag extraction for conversation memories."""
    text = _RE_NON_ALNUM_DASH.sub(" ", f"{title} {content} {user_tags}".lower())
    seen_cleaned = set()
    cleaned: List[str] = []
    for raw_tok in text.split():
        tok = raw_tok.strip("-")
        if len(tok) > 3 and tok not in STOP_WORDS and tok not in seen_cleaned:
            seen_cleaned.add(tok)
            cleaned.append(tok)
            if len(cleaned) >= 10:
                break

    user_labels = [label.strip().lower() for label in user_tags.split(",") if label.strip()]
    return ", ".join(dict.fromkeys(user_labels + cleaned))


def _parse_memory_file(file_path: Path, stat_result: os.stat_result) -> Dict[str, Any]:
    content = file_path.read_text(encoding="utf-8")
    lines = content.split("\n")

    title = (
        lines[0].removeprefix("[Title] ").strip()
        if lines and lines[0].startswith("[Title] ")
        else file_path.name
    )
    timestamp = (
        lines[1].removeprefix("[Timestamp] ").strip()
        if len(lines) > 1 and lines[1].startswith("[Timestamp] ")
        else ""
    )
    tags = (
        lines[2].removeprefix("[Tags] ").strip()
        if len(lines) > 2 and lines[2].startswith("[Tags] ")
        else ""
    )
    body_start = 4 if len(lines) > 3 and lines[3].startswith("[Content]") else 0
    body_text = "\n".join(lines[body_start:]).strip()

    title_lower = title.lower()
    tags_lower = tags.lower()
    blob_lower = f"{title_lower} {tags_lower} {body_text.lower()}"

    return {
        "filename": file_path.name,
        "title": title,
        "timestamp": timestamp,
        "tags": tags,
        "snippet": body_text[:200],
        "size": stat_result.st_size,
        "mtime_ns": stat_result.st_mtime_ns,
        "title_lower": title_lower,
        "tags_lower": tags_lower,
        "blob_lower": blob_lower,
    }


def _get_memory_index() -> List[Dict[str, Any]]:
    """Sync in-memory index against directory metadata, parsing only changed/new files."""
    folder_path = resolve_vault_path(MEMORIES_FOLDER)
    folder_path.mkdir(parents=True, exist_ok=True)

    present_files: Dict[str, Tuple[Path, os.stat_result]] = {}
    try:
        with os.scandir(folder_path) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                try:
                    if entry.is_file(follow_symlinks=False):
                        present_files[entry.name] = (
                            Path(entry.path),
                            entry.stat(follow_symlinks=False),
                        )
                except OSError:
                    continue
    except OSError:
        return []

    with CACHE_LOCK:
        # Remove deleted files
        for cached_name in list(_MEMORY_CACHE.keys()):
            if cached_name not in present_files:
                _MEMORY_CACHE.pop(cached_name, None)

        # Parse only new or modified memory files
        for name, (fp, st) in present_files.items():
            cached = _MEMORY_CACHE.get(name)
            if cached and cached["mtime_ns"] == st.st_mtime_ns and cached["size"] == st.st_size:
                continue
            try:
                _MEMORY_CACHE[name] = _parse_memory_file(fp, st)
            except OSError:
                continue

        records = sorted(
            _MEMORY_CACHE.values(),
            key=lambda r: r["filename"],
            reverse=True,
        )
    return records


def search_memories_internal(q: str) -> List[Dict[str, Any]]:
    query = _RE_NON_ALNUM_SPACE.sub(" ", (q or "").lower())
    query_tokens = [token for token in query.split() if len(token) > 2]
    if not query_tokens:
        return []

    matches: List[Dict[str, Any]] = []
    for record in _get_memory_index():
        blob_l = record["blob_lower"]
        tags_l = record["tags_lower"]
        title_l = record["title_lower"]
        score = 0
        for token in query_tokens:
            if token in blob_l:
                score += 2
            if token in tags_l:
                score += 6
            if token in title_l:
                score += 4
        if score > 0:
            matches.append({**record, "score": score})

    matches.sort(key=lambda item: item["score"], reverse=True)
    return matches


@app.post("/memories/save")
def save_memory(payload: Dict[str, str] = Body(...)):
    if "content" not in payload or not str(payload["content"]).strip():
        raise HTTPException(status_code=400, detail="Missing memory content")

    folder_path = resolve_vault_path(MEMORIES_FOLDER)
    folder_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().isoformat()
    memory_id = f"{timestamp.replace(':', '-').replace('.', '-')}_{uuid.uuid4().hex[:4]}"
    filename = f"memory_{memory_id}.txt"
    target_path = folder_path / filename

    content = str(payload.get("content", ""))
    # Strip newlines in header fields so users can't spoof [Tags]/[Content] markers
    title = _RE_NEWLINES.sub(" ", str(payload.get("title", "Memory"))).strip() or "Memory"
    user_tags = _RE_NEWLINES.sub(" ", str(payload.get("tags", "")))
    auto_tags = extract_memory_tags(title, content, user_tags)

    formatted_content = f"[Title] {title}\n[Timestamp] {timestamp}\n[Tags] {auto_tags}\n[Content]\n{content}"
    atomic_write_text(target_path, formatted_content)

    # Immediately index the newly saved memory in RAM
    try:
        st = target_path.stat()
        parsed = _parse_memory_file(target_path, st)
        with CACHE_LOCK:
            _MEMORY_CACHE[filename] = parsed
    except OSError:
        pass
    invalidate_vault_cache()

    return {"status": "saved", "memory_id": memory_id, "message": "Memory saved successfully."}


@app.get("/memories/list")
def list_memories():
    return [
        {
            "filename": record["filename"],
            "title": record["title"],
            "timestamp": record["timestamp"],
            "tags": record["tags"],
            "size": record["size"],
        }
        for record in _get_memory_index()
    ]


@app.get("/memories/search")
def search_memories(q: str = Query(default="")):
    if not q or not q.strip():
        return list_memories()

    return [
        {
            "filename": item["filename"],
            "title": item["title"],
            "timestamp": item["timestamp"],
            "tags": item["tags"],
            "size": item["size"],
            "score": item["score"],
        }
        for item in search_memories_internal(q)
    ]


@app.get("/memories/load")
def load_memory(filename: str = Query(...)):
    safe_file = sanitize_name(filename)
    target_path = resolve_vault_path(MEMORIES_FOLDER, safe_file)
    if not target_path.is_file():
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"filename": safe_file, "content": target_path.read_text(encoding="utf-8")}


@app.delete("/memories/delete")
def delete_memory(filename: str = Query(...)):
    safe_file = sanitize_name(filename)
    target_path = resolve_vault_path(MEMORIES_FOLDER, safe_file)
    if not target_path.is_file():
        raise HTTPException(status_code=404, detail="Memory not found")

    target_path.unlink()
    with CACHE_LOCK:
        _MEMORY_CACHE.pop(safe_file, None)
    invalidate_vault_cache()
    return {"status": "deleted", "message": "Memory deleted."}
