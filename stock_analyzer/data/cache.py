"""
Thread-safe disk-based cache with TTL and per-host slot-reservation rate limiter.
Uses atomic temp-file replacement for safe concurrent writes.
"""
import hashlib
import logging
import os
import pickle
import threading
import time
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

IS_VERCEL = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
_DEFAULT_CACHE_DIR = (
    "/tmp/.cache"
    if IS_VERCEL
    else os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".cache")
)


class DiskCache:
    """Thread-safe pickle-based disk cache with TTL and atomic writes."""

    def __init__(self, cache_dir: str = _DEFAULT_CACHE_DIR, ttl_hours: float = 4.0):
        self.cache_dir = cache_dir
        self.ttl_seconds = float(ttl_hours) * 3600.0
        self._lock = threading.Lock()
        os.makedirs(cache_dir, exist_ok=True)

    def _key_path(self, key: str) -> str:
        h = hashlib.md5(key.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, f"{h}.pkl")

    def get(self, key: str, ttl_hours: float | None = None):
        """Return cached value or None if missing/expired."""
        path = self._key_path(key)
        with self._lock:
            if not os.path.exists(path):
                return None
            try:
                with open(path, "rb") as f:
                    stored = pickle.load(f)
            except Exception as e:
                logger.debug(f"[cache] Read error for key {key}: {e}")
                return None

        ts = stored.get("ts")
        if isinstance(ts, (int, float)):
            age_sec = time.time() - ts
        elif isinstance(ts, datetime):
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age_sec = (datetime.now(timezone.utc) - ts).total_seconds()
        else:
            return None

        max_age = (ttl_hours * 3600.0) if ttl_hours is not None else self.ttl_seconds
        if age_sec > max_age:
            with self._lock:
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except OSError:
                    pass
            return None
        return stored["value"]

    def set(self, key: str, value) -> None:
        """Atomically store value with current epoch timestamp."""
        path = self._key_path(key)
        tmp_path = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            with open(tmp_path, "wb") as f:
                pickle.dump({"ts": time.time(), "value": value}, f)
            with self._lock:
                os.replace(tmp_path, path)
        except Exception as e:
            logger.warning(f"[cache] Write error for key {key}: {e}")
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass

    def clear(self) -> None:
        """Delete all cache files."""
        with self._lock:
            if not os.path.exists(self.cache_dir):
                return
            for fname in os.listdir(self.cache_dir):
                if fname.endswith(".pkl"):
                    try:
                        os.remove(os.path.join(self.cache_dir, fname))
                    except OSError:
                        pass


class RateLimiter:
    """Thread-safe per-host slot-reservation rate limiter."""

    def __init__(self, delay_sec: float = 0.35):
        self.delay = float(delay_sec)
        self._lock = threading.Lock()
        self._next_allowed: dict[str, float] = {}

    def wait(self, host: str = "default") -> None:
        if self.delay <= 0:
            return
        with self._lock:
            now = time.monotonic()
            scheduled = max(now, self._next_allowed.get(host, 0.0))
            self._next_allowed[host] = scheduled + self.delay
            sleep_for = scheduled - now
        if sleep_for > 0:
            time.sleep(sleep_for)


_singleton_lock = threading.Lock()
_cache_instance: DiskCache | None = None
_rate_limiter: RateLimiter | None = None


def init_cache(
    cache_dir: str = _DEFAULT_CACHE_DIR,
    ttl_hours: float = 4.0,
    delay_sec: float = 0.35,
):
    global _cache_instance, _rate_limiter
    if IS_VERCEL and not str(cache_dir).startswith("/tmp"):
        cache_dir = _DEFAULT_CACHE_DIR
    with _singleton_lock:
        _cache_instance = DiskCache(cache_dir=cache_dir, ttl_hours=ttl_hours)
        _rate_limiter = RateLimiter(delay_sec=delay_sec)


def get_cache() -> DiskCache:
    if _cache_instance is None:
        init_cache()
    return _cache_instance  # type: ignore


def get_rate_limiter() -> RateLimiter:
    if _rate_limiter is None:
        init_cache()
    return _rate_limiter  # type: ignore
