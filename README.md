# GEO & AI Security Scanner

AI 推荐可见度（GEO）+ 网站安全合规双视角体检工具。

## 核心特性
- **0 Token 初筛**：纯 Python 抓取网页并完成 AI 爬虫策略（`robots.txt` / `llms.txt`）、`Schema.org JSON-LD`、HTTPS/安全响应头、间接提示词注入与品牌仿冒域名扫描。
- **低 Token AI 分析**：仅发送清洗后的高密度摘要给 Gemini Flash，1 次调用输出 3 组模拟买家问答、双维度评分、Top 3 修复建议、`/llms.txt` 草稿与官网 FAQ。
- **7 天防重缓存**：内置 SQLite 缓存，命中缓存 0 Token 秒级返回。
- **商业化钩子**：服务端区分 Free 预览与 Pro 解锁视图，支持一键导出 Markdown 体检报告。

## 本地运行

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env
    python -m uvicorn app:app --reload --port 8000

## Docker 运行

    docker build -t geo-security-scanner .
    docker run -p 8000:8000 --env-file .env geo-security-scanner
