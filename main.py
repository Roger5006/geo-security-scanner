from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ai_analyzer import analyze_scan_result
from cache import get_cached_report, save_cached_report
from scanner import scan_website


def _print_summary(full_report: dict[str, Any], output_path: Path) -> None:
    """在终端打印结构清晰的可读摘要。"""
    meta = full_report["scan_data"]["meta"]
    ai_read = full_report["scan_data"]["ai_crawler_readability"]
    sec = full_report["scan_data"]["security"]
    analysis = full_report["ai_analysis"]
    report = analysis["report"]
    tokens = analysis["token_usage"]
    cache_info = full_report.get("cache_info", {"hit": False})

    print("\n" + "=" * 68)
    print("  GEO & AI Security Scanner 体检报告摘要")
    print("=" * 68)
    print(f"目标站点 : {meta['final_url']} (HTTP {meta['http_status']})")
    print(f"核心词   : {meta['keyword']}")
    print(f"分析模式 : {analysis['analysis_mode']} ({analysis.get('model') or 'rule-only'})")
    if cache_info.get("hit"):
        print(f"缓存状态 : ⚡ 命中 7 天本地缓存 (0 Token) | 过期时间: {cache_info['expires_at']}")
    else:
        print("缓存状态 : 实时扫描")
    if analysis.get("fallback_reason"):
        print(f"降级提示 : {analysis['fallback_reason']}")
    if meta.get("fetch_error"):
        print(f"抓取提示 : {meta['fetch_error']}")

    print("-" * 68)
    print(
        f"GEO 可见度评分 : {report['geo_score']}/100  |  "
        f"网站安全合规评分 : {report['security_score']}/100"
    )
    print(f"GEO 理由       : {report['geo_score_reason']}")
    print(f"安全理由       : {report['security_score_reason']}")

    print("-" * 68)
    crawlers = ai_read["robots_txt"]["crawlers"]
    blocked = [b for b, info in crawlers.items() if info.get("status") == "blocked"]
    llms_exists = ai_read["llms_txt"]["exists"]
    print(
        f"AI 爬虫策略    : "
        f"{'全部未全站屏蔽' if not blocked else '存在屏蔽: ' + ', '.join(blocked)}"
    )
    print(
        f"llms.txt 状态  : "
        f"{'已部署 (' + str(ai_read['llms_txt']['content_length']) + ' chars)' if llms_exists else '未部署'}"
    )

    https_hdrs = sec["https_and_headers"]
    inj = sec["prompt_injection_check"]
    typo = sec["brand_typosquatting"]
    active_typos = typo.get("registered_or_resolvable_variants", [])
    print(
        f"HTTPS / 安全头 : HTTPS={'是' if https_hdrs['uses_https'] else '否'}, "
        f"SSL={'有效' if https_hdrs['ssl']['valid'] else '无效'}, "
        f"安全头={https_hdrs['headers_present_count']}/{https_hdrs['headers_total_checked']}"
    )
    print(
        f"防投毒初筛     : 风险={inj['risk_level']}, "
        f"隐藏文本节点={inj['hidden_elements_count']}, "
        f"可疑注入匹配={len(inj['suspicious_injections'])}"
    )
    print(
        f"品牌仿冒变体   : 抽查 {typo['variants_checked_count']} 个变体，"
        f"发现 {len(active_typos)} 个可解析域名"
        + (f" ({', '.join(active_typos[:5])}{'...' if len(active_typos) > 5 else ''})" if active_typos else "")
    )

    print("-" * 68)
    print("模拟 AI 推荐测试（3 个典型选型提问）:")
    for idx, qa in enumerate(report.get("simulated_qa", []), start=1):
        mentioned = "已提及" if qa["target_mentioned"] else "未提及"
        print(f"  Q{idx}: {qa['question']}")
        print(f"      表现: {mentioned} ({qa['mention_position']})")
        print(f"      竞品分析: {qa['competitor_reasons']}")

    print("-" * 68)
    print("Top 3 优先级修复建议:")
    for act in report.get("top_3_actions", []):
        print(f"  [{act['priority']}] ({act['category']}) {act['title']}")
        print(f"      执行: {act['action_detail']}")

    print("-" * 68)
    display_tokens = (
        {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        if cache_info.get("hit")
        else tokens
    )
    print(
        f"本次实际 Token 消耗: Input={display_tokens['prompt_tokens']}, "
        f"Output={display_tokens['output_tokens']}, Total={display_tokens['total_tokens']}"
    )
    print(f"完整 JSON 报告已保存至: {output_path.resolve()}")
    print("=" * 68 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="GEO & AI Security Scanner - AI 推荐可见度与网站安全合规体检工具"
    )
    parser.add_argument("url", nargs="?", help="目标网站 URL，例如 https://stripe.com")
    parser.add_argument("keyword", nargs="?", help="核心业务关键词，例如 payment gateway")
    parser.add_argument(
        "-o",
        "--output",
        default="report_output.json",
        help="完整报告输出 JSON 路径（默认 report_output.json）",
    )
    parser.add_argument(
        "--lang",
        choices=["zh", "en"],
        default="zh",
        help="AI 报告输出语言（zh 或 en，默认 zh）",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="跳过 7 天缓存，强制重新扫描",
    )
    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="跳过大模型调用，仅运行 0 Token 规则报告",
    )
    args = parser.parse_args()

    url = args.url or input("请输入目标网站 URL (例如 https://stripe.com): ").strip()
    keyword = args.keyword or input("请输入核心业务/产品关键词 (例如 payment gateway): ").strip()

    if not url or not keyword:
        print("错误：URL 和关键词均不能为空。", file=sys.stderr)
        return 1

    full_report: dict[str, Any] | None = None
    if not args.refresh and not args.no_ai:
        full_report = get_cached_report(url, keyword, lang=args.lang)

    if full_report is None:
        print(f"[1/2] 正在执行 0 Token 网页抓取与安全合规扫描: {url} ...")
        try:
            scan_data = scan_website(url, keyword)
        except Exception as exc:
            print(f"扫描初始化失败: {exc}", file=sys.stderr)
            return 1

        print(f"[2/2] 正在生成 GEO 模拟推荐评估与修复建议 (lang={args.lang}) ...")
        ai_analysis = analyze_scan_result(
            scan_data=scan_data,
            keyword=keyword,
            use_ai=not args.no_ai,
            lang=args.lang,
        )

        full_report = {
            "scan_data": scan_data,
            "ai_analysis": ai_analysis,
            "cache_info": {"hit": False},
        }

        if not args.no_ai:
            save_cached_report(url, keyword, args.lang, full_report)

    output_path = Path(args.output)
    output_path.write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _print_summary(full_report, output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
