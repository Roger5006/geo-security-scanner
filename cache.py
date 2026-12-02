from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from scanner import normalize_url


DEFAULT_DB_PATH = Path(os.getenv("SCANNER_DB_PATH", "scanner_cache.db"))
CACHE_TTL_DAYS = 7


def _canonicalize_url(raw_url: str) -> str:
    """将 URL 归一化，避免尾斜杠或大小写差异导致重复扫库烧 Token。"""
    normalized = normalize_url(raw_url)
    parsed = urlparse(normalized)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{scheme}://{netloc}{path}{query}"


def make_cache_key(url: str, keyword: str, lang: str = "zh") -> tuple[str, str, str, str]:
    """返回 (cache_key_hash, canonical_url, norm_keyword, norm_lang)。"""
    canonical_url = _canonicalize_url(url)
    norm_keyword = " ".join(keyword.strip().lower().split())
    norm_lang = lang.strip().lower() or "zh"
    raw = f"{canonical_url}||{norm_keyword}||{norm_lang}"
    key_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return key_hash, canonical_url, norm_keyword, norm_lang


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """初始化本地 SQLite 缓存表（支持自动创建父目录与并发超时）。"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path, timeout=10.0) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_cache (
                cache_key TEXT PRIMARY KEY,
                canonical_url TEXT NOT NULL,
                keyword TEXT NOT NULL,
                lang TEXT NOT NULL,
                geo_score INTEGER,
                security_score INTEGER,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_scan_cache_created_at ON scan_cache(created_at DESC)"
        )
        conn.commit()


def get_cached_report(
    url: str,
    keyword: str,
    lang: str = "zh",
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """查询 7 天有效缓存；命中时返回完整报告并标记 cache_info.hit=True。"""
    init_db(db_path)
    key_hash, _, _, _ = make_cache_key(url, keyword, lang)
    now = datetime.now(timezone.utc)

    with sqlite3.connect(db_path, timeout=10.0) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT report_json, created_at, expires_at
            FROM scan_cache
            WHERE cache_key = ?
            """,
            (key_hash,),
        ).fetchone()

    if not row:
        return None

    try:
        expires_dt = datetime.fromisoformat(row["expires_at"])
    except ValueError:
        return None

    if expires_dt <= now:
        with sqlite3.connect(db_path, timeout=10.0) as conn:
            conn.execute("DELETE FROM scan_cache WHERE cache_key = ?", (key_hash,))
            conn.commit()
        return None

    report_data: dict[str, Any] = json.loads(row["report_json"])
    report_data["cache_info"] = {
        "hit": True,
        "cached_at": row["created_at"],
        "expires_at": row["expires_at"],
        "ttl_days": CACHE_TTL_DAYS,
    }
    return report_data


def save_cached_report(
    url: str,
    keyword: str,
    lang: str,
    full_report: dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
) -> bool:
    """仅当大模型分析成功（analysis_mode == 'gemini'）时写入 7 天缓存。"""
    ai_analysis = full_report.get("ai_analysis", {})
    if ai_analysis.get("analysis_mode") != "gemini":
        return False

    init_db(db_path)
    key_hash, canonical_url, norm_keyword, norm_lang = make_cache_key(url, keyword, lang)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(days=CACHE_TTL_DAYS)

    report_body = ai_analysis.get("report", {})
    geo_score = report_body.get("geo_score")
    security_score = report_body.get("security_score")

    clean_payload = {k: v for k, v in full_report.items() if k != "cache_info"}

    with sqlite3.connect(db_path, timeout=10.0) as conn:
        conn.execute(
            """
            INSERT INTO scan_cache (
                cache_key, canonical_url, keyword, lang,
                geo_score, security_score, report_json, created_at, expires_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                geo_score = excluded.geo_score,
                security_score = excluded.security_score,
                report_json = excluded.report_json,
                created_at = excluded.created_at,
                expires_at = excluded.expires_at
            """,
            (
                key_hash,
                canonical_url,
                norm_keyword,
                norm_lang,
                geo_score,
                security_score,
                json.dumps(clean_payload, ensure_ascii=False),
                now.isoformat(),
                expires_at.isoformat(),
            ),
        )
        conn.commit()

    return True


def list_recent_scans(
    limit: int = 10, db_path: Path = DEFAULT_DB_PATH
) -> list[dict[str, Any]]:
    """获取最近未过期的历史扫描摘要，供前端历史记录展示。"""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(db_path, timeout=10.0) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT canonical_url, keyword, lang, geo_score, security_score, created_at, expires_at
            FROM scan_cache
            WHERE expires_at > ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (now_iso, limit),
        ).fetchall()

    return [dict(r) for r in rows]
