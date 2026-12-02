from __future__ import annotations

import copy
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from ai_analyzer import analyze_scan_result
from cache import get_cached_report, list_recent_scans, make_cache_key, save_cached_report
from scanner import scan_website


STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"

app = FastAPI(
    title="GEO & AI Security Scanner API",
    description="AI 推荐可见度 (GEO) + 网站安全与防投毒合规体检服务",
    version="0.3.0",
)

# 内存兜底缓存（最多保留 20 条），确保即使在规则降级模式下点击解锁也能 0 Token 取回完整报告
_MEMORY_FALLBACK_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_MEMORY_CACHE = 20


def _get_pro_unlock_code() -> str:
    load_dotenv(override=True)
    return os.getenv("PRO_UNLOCK_CODE", "DEMO19").strip() or "DEMO19"


def _get_stripe_payment_link() -> str:
    load_dotenv(override=True)
    return os.getenv("STRIPE_PAYMENT_LINK", "").strip()


def _is_pro_unlocked(pro_code: str | None) -> bool:
    if not pro_code:
        return False
    return pro_code.strip() == _get_pro_unlock_code()


def _remember_in_memory(url: str, keyword: str, lang: str, report: dict[str, Any]) -> None:
    try:
        key_hash, _, _, _ = make_cache_key(url, keyword, lang)
    except ValueError:
        return
    _MEMORY_FALLBACK_CACHE[key_hash] = copy.deepcopy(report)
    _MEMORY_FALLBACK_CACHE.move_to_end(key_hash)
    while len(_MEMORY_FALLBACK_CACHE) > _MAX_MEMORY_CACHE:
        _MEMORY_FALLBACK_CACHE.popitem(last=False)


def _get_from_memory(url: str, keyword: str, lang: str) -> dict[str, Any] | None:
    try:
        key_hash, _, _, _ = make_cache_key(url, keyword, lang)
    except ValueError:
        return None
    item = _MEMORY_FALLBACK_CACHE.get(key_hash)
    return copy.deepcopy(item) if item is not None else None


def _redact_for_free_tier(full_report: dict[str, Any]) -> dict[str, Any]:
    """服务端对免费层数据脱敏，防止未付费请求通过抓包直接获取完整 Pro 内容。"""
    redacted = copy.deepcopy(full_report)
    redacted["tier"] = "free"

    ai_report = redacted.get("ai_analysis", {}).get("report", {})
    all_qa = ai_report.get("simulated_qa", [])
    all_actions = ai_report.get("top_3_actions", [])
    all_faqs = ai_report.get("suggested_faq", [])
    llms_draft = ai_report.get("suggested_llms_txt", "")

    typo = (
        redacted.get("scan_data", {})
        .get("security", {})
        .get("brand_typosquatting", {})
    )
    active_typos = typo.get("registered_or_resolvable_variants", [])

    redacted["locked_stats"] = {
        "total_qa_count": len(all_qa),
        "locked_qa_count": max(0, len(all_qa) - 1),
        "total_actions_count": len(all_actions),
        "locked_actions_count": max(0, len(all_actions) - 1),
        "locked_faq_count": len(all_faqs),
        "llms_txt_chars": len(llms_draft),
        "active_typosquats_count": len(active_typos),
    }

    ai_report["simulated_qa"] = all_qa[:1]
    ai_report["top_3_actions"] = all_actions[:1]
    ai_report["suggested_faq"] = []
    ai_report["suggested_llms_txt"] = ""

    if active_typos:
        typo["registered_or_resolvable_variants"] = active_typos[:2]
        typo["redacted_for_free_tier"] = len(active_typos) > 2

    return redacted


def _format_response_by_tier(
    full_report: dict[str, Any], pro_code: str | None
) -> dict[str, Any]:
    if _is_pro_unlocked(pro_code):
        out = copy.deepcopy(full_report)
        out["tier"] = "pro"
        out["locked_stats"] = None
        return out
    return _redact_for_free_tier(full_report)


class ScanRequest(BaseModel):
    url: str = Field(..., min_length=3, description="目标网站 URL")
    keyword: str = Field(..., min_length=1, description="核心业务/产品关键词")
    lang: Literal["zh", "en"] = Field(default="zh", description="AI 报告语言")
    force_refresh: bool = Field(
        default=False, description="是否跳过 7 天缓存强制重新扫描"
    )
    use_ai: bool = Field(default=True, description="是否启用 Gemini AI 分析")
    pro_code: str = Field(default="", description="可选 Pro 解锁码")


class UnlockRequest(BaseModel):
    url: str = Field(..., min_length=3)
    keyword: str = Field(..., min_length=1)
    lang: Literal["zh", "en"] = Field(default="zh")
    pro_code: str = Field(..., min_length=1)


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="前端页面 static/index.html 不存在")
    return FileResponse(INDEX_HTML, headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config")
def get_public_config() -> dict[str, Any]:
    """返回前端展示所需的公开商业化配置（不暴露真实解锁码）。"""
    stripe_link = _get_stripe_payment_link()
    return {
        "has_stripe_link": bool(stripe_link),
        "stripe_payment_link": stripe_link or None,
        "demo_hint": "MVP 演示阶段可使用测试解锁码 DEMO19（可在 .env 配置 PRO_UNLOCK_CODE）",
    }


@app.post("/api/scan")
def run_scan(req: ScanRequest) -> JSONResponse:
    url = req.url.strip()
    keyword = req.keyword.strip()
    if not url or not keyword:
        raise HTTPException(status_code=400, detail="URL 和关键词均不能为空")

    if not req.force_refresh and req.use_ai:
        try:
            cached = get_cached_report(url, keyword, lang=req.lang)
            if cached is not None:
                _remember_in_memory(url, keyword, req.lang, cached)
                return JSONResponse(
                    content=_format_response_by_tier(cached, req.pro_code)
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        scan_data = scan_website(url, keyword)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"网页扫描失败: {exc}") from exc

    ai_analysis = analyze_scan_result(
        scan_data=scan_data,
        keyword=keyword,
        use_ai=req.use_ai,
        lang=req.lang,
    )

    full_report: dict[str, Any] = {
        "scan_data": scan_data,
        "ai_analysis": ai_analysis,
        "cache_info": {"hit": False},
    }

    _remember_in_memory(url, keyword, req.lang, full_report)
    if req.use_ai:
        save_cached_report(url, keyword, req.lang, full_report)

    return JSONResponse(content=_format_response_by_tier(full_report, req.pro_code))


@app.post("/api/unlock")
def unlock_pro_report(req: UnlockRequest) -> JSONResponse:
    """校验 Pro 解锁码后，直接从缓存 0 Token 返回完整未脱敏报告。"""
    if not _is_pro_unlocked(req.pro_code):
        raise HTTPException(status_code=403, detail="解锁码无效，请核对后重试")

    cached = get_cached_report(req.url, req.keyword, lang=req.lang)
    if cached is None:
        cached = _get_from_memory(req.url, req.keyword, req.lang)

    if cached is None:
        raise HTTPException(
            status_code=404, detail="未找到对应的扫描记录，请重新执行一次体检"
        )

    return JSONResponse(content=_format_response_by_tier(cached, req.pro_code))


@app.get("/api/history")
def get_history(limit: int = Query(default=12, ge=1, le=50)) -> dict[str, Any]:
    return {"items": list_recent_scans(limit=limit)}


@app.get("/api/history/report")
def get_history_report(
    url: str = Query(...),
    keyword: str = Query(...),
    lang: Literal["zh", "en"] = Query(default="zh"),
    pro_code: str = Query(default=""),
) -> JSONResponse:
    try:
        cached = get_cached_report(url, keyword, lang=lang)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if cached is None:
        raise HTTPException(status_code=404, detail="缓存不存在或已过期")
    _remember_in_memory(url, keyword, lang, cached)
    return JSONResponse(content=_format_response_by_tier(cached, pro_code))
