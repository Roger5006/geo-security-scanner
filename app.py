from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from ai_analyzer import analyze_scan_result
from cache import get_cached_report, list_recent_scans, save_cached_report
from scanner import scan_website


STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"

app = FastAPI(
    title="GEO & AI Security Scanner API",
    description="AI 推荐可见度 (GEO) + 网站安全与防投毒合规体检服务",
    version="0.2.0",
)


class ScanRequest(BaseModel):
    url: str = Field(..., min_length=3, description="目标网站 URL")
    keyword: str = Field(..., min_length=1, description="核心业务/产品关键词")
    lang: Literal["zh", "en"] = Field(default="zh", description="AI 报告语言")
    force_refresh: bool = Field(
        default=False, description="是否跳过 7 天缓存强制重新扫描"
    )
    use_ai: bool = Field(default=True, description="是否启用 Gemini AI 分析")


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="前端页面 static/index.html 不存在")
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/scan")
def run_scan(req: ScanRequest) -> JSONResponse:
    """
    注意：使用同步 def 让 FastAPI 自动放到线程池执行，
    避免 httpx / socket / Gemini 阻塞异步事件循环。
    """
    url = req.url.strip()
    keyword = req.keyword.strip()
    if not url or not keyword:
        raise HTTPException(status_code=400, detail="URL 和关键词均不能为空")

    if not req.force_refresh and req.use_ai:
        try:
            cached = get_cached_report(url, keyword, lang=req.lang)
            if cached is not None:
                return JSONResponse(content=cached)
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

    if req.use_ai:
        save_cached_report(url, keyword, req.lang, full_report)

    return JSONResponse(content=full_report)


@app.get("/api/history")
def get_history(limit: int = Query(default=12, ge=1, le=50)) -> dict[str, Any]:
    return {"items": list_recent_scans(limit=limit)}


@app.get("/api/history/report")
def get_history_report(
    url: str = Query(...),
    keyword: str = Query(...),
    lang: Literal["zh", "en"] = Query(default="zh"),
) -> JSONResponse:
    try:
        cached = get_cached_report(url, keyword, lang=lang)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if cached is None:
        raise HTTPException(status_code=404, detail="缓存不存在或已过期")
    return JSONResponse(content=cached)
