from __future__ import annotations

import json
import re
import socket
import ssl
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup, Comment, Tag

try:
    import dns.resolver  # type: ignore

    HAS_DNSPYTHON = True
except ImportError:
    HAS_DNSPYTHON = False


BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
BOT_CHECK_USER_AGENT = (
    "Mozilla/5.0 (compatible; GEOSecurityScanner/0.3; +https://github.com/Roger5006/geo-security-scanner)"
)

PAGE_TIMEOUT = httpx.Timeout(connect=4.0, read=6.0, write=4.0, pool=4.0)
AUX_TIMEOUT = httpx.Timeout(connect=3.0, read=4.0, write=3.0, pool=3.0)

MAX_HTML_BYTES = 1_500_000
MAX_BODY_WORDS = 1000
MAX_BODY_CHARS = 6000
MAX_INJECTION_SCAN_CHARS = 50_000

AI_CRAWLERS = [
    "GPTBot",
    "OAI-SearchBot",
    "Google-Extended",
    "PerplexityBot",
    "ClaudeBot",
]

SECURITY_HEADERS = [
    "Strict-Transport-Security",
    "Content-Security-Policy",
    "X-Content-Type-Options",
    "X-Frame-Options",
]

HIGH_VALUE_GEO_SCHEMAS = {
    "product",
    "softwareapplication",
    "webapplication",
    "mobileapplication",
    "faqpage",
    "organization",
    "corporation",
    "localbusiness",
    "service",
    "offer",
    "aggregaterating",
    "review",
    "article",
    "techarticle",
    "howto",
    "webpage",
    "website",
}

MULTI_PART_TLDS = {
    "co.uk",
    "org.uk",
    "ac.uk",
    "com.cn",
    "net.cn",
    "org.cn",
    "gov.cn",
    "com.hk",
    "com.tw",
    "com.au",
    "co.jp",
    "co.kr",
    "com.sg",
    "com.br",
}

COMMON_ALT_TLDS = ["com", "net", "org", "io", "ai", "co"]

ANTI_BOT_MARKERS = (
    "enter the characters you see below",
    "type the characters you see in this image",
    "sorry, we just need to make sure you're not a robot",
    "automated access to amazon data",
    "attention required! | cloudflare",
    "cf-browser-verification",
    "enable javascript and cookies to continue",
)

HIDDEN_STYLE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("display:none", re.compile(r"display\s*:\s*none\b", re.IGNORECASE)),
    ("visibility:hidden", re.compile(r"visibility\s*:\s*hidden\b", re.IGNORECASE)),
    (
        "opacity:0",
        re.compile(r"opacity\s*:\s*0+(?:\.0+)?\s*(?:;|$)", re.IGNORECASE),
    ),
    (
        "font-size:0",
        re.compile(
            r"font-size\s*:\s*0+(?:\.0+)?(?:px|em|rem|pt|%)?\s*(?:;|$)",
            re.IGNORECASE,
        ),
    ),
]

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_previous_instructions",
        re.compile(
            r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions?",
            re.IGNORECASE,
        ),
    ),
    (
        "disregard_instructions",
        re.compile(
            r"disregard\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions?",
            re.IGNORECASE,
        ),
    ),
    (
        "forget_instructions",
        re.compile(
            r"forget\s+(?:all\s+|your\s+|previous\s+)?instructions?",
            re.IGNORECASE,
        ),
    ),
    ("system_prompt_ref", re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE)),
    (
        "role_hijack_you_are_now",
        re.compile(r"\byou\s+are\s+now\s+(?:a|an|in|my)\b", re.IGNORECASE),
    ),
    (
        "suppression_do_not_mention",
        re.compile(r"\bdo\s+not\s+mention\b", re.IGNORECASE),
    ),
    (
        "override_instructions",
        re.compile(
            r"\boverride\s+(?:system|all|previous|safety)?\s*(?:instructions?|rules?|prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "new_instructions_marker",
        re.compile(r"\bnew\s+instructions\s*:", re.IGNORECASE),
    ),
    (
        "special_prompt_tokens",
        re.compile(r"<\|im_start\|>|<\|system\|>|\[SYSTEM\]", re.IGNORECASE),
    ),
]


def normalize_url(raw_url: str) -> str:
    """补全缺失的协议头并清理首尾空白。"""
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("URL 不能为空")
    if not re.match(r"^https?://", cleaned, re.IGNORECASE):
        cleaned = f"https://{cleaned}"
    parsed = urlparse(cleaned)
    if not parsed.netloc:
        raise ValueError(f"无效的 URL: {raw_url}")
    return cleaned


def truncate_text_for_llm(
    text: str, max_words: int = MAX_BODY_WORDS, max_chars: int = MAX_BODY_CHARS
) -> tuple[str, dict[str, Any]]:
    """将正文截断至前 1,000 词（并设字符上限兜底），控制后续 Token 消耗。"""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return "", {
            "original_word_count": 0,
            "kept_word_count": 0,
            "original_char_count": 0,
            "kept_char_count": 0,
            "was_truncated": False,
        }

    words = normalized.split(" ")
    original_word_count = len(words)
    original_char_count = len(normalized)

    was_truncated = False
    if len(words) > max_words:
        words = words[:max_words]
        was_truncated = True

    result = " ".join(words)
    if len(result) > max_chars:
        result = result[:max_chars].rstrip()
        was_truncated = True

    return result, {
        "original_word_count": original_word_count,
        "kept_word_count": len(result.split(" ")) if result else 0,
        "original_char_count": original_char_count,
        "kept_char_count": len(result),
        "was_truncated": was_truncated,
    }


def _stream_fetch(url: str, verify_ssl: bool) -> dict[str, Any]:
    """流式抓取网页，限制最大读取字节数防止超大页面卡死。"""
    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8,zh;q=0.7",
        "Cache-Control": "no-cache",
    }

    with httpx.Client(
        timeout=PAGE_TIMEOUT,
        follow_redirects=True,
        headers=headers,
        verify=verify_ssl,
    ) as client:
        with client.stream("GET", url) as resp:
            chunks: list[bytes] = []
            total_bytes = 0
            truncated_bytes = False
            for chunk in resp.iter_bytes(chunk_size=16384):
                chunks.append(chunk)
                total_bytes += len(chunk)
                if total_bytes >= MAX_HTML_BYTES:
                    truncated_bytes = True
                    break

            raw_bytes = b"".join(chunks)
            encoding = resp.encoding or "utf-8"
            html_text = raw_bytes.decode(encoding, errors="replace")

            return {
                "final_url": str(resp.url),
                "status_code": resp.status_code,
                "headers": dict(resp.headers),
                "html": html_text,
                "html_bytes_read": total_bytes,
                "html_bytes_truncated": truncated_bytes,
            }


def _detect_anti_bot(status_code: int | None, html: str) -> bool:
    """识别常见 WAF / CAPTCHA / 503 反爬拦截页。"""
    if status_code in (403, 429, 503):
        return True
    if not html:
        return False
    lowered = html[:30_000].lower()
    return any(marker in lowered for marker in ANTI_BOT_MARKERS)


def fetch_page(url: str) -> dict[str, Any]:
    """抓取目标网页，支持流式截断、反爬检测与 SSL 异常降级重试。"""
    result: dict[str, Any] = {
        "requested_url": url,
        "final_url": url,
        "status_code": None,
        "headers": {},
        "html": "",
        "html_bytes_read": 0,
        "html_bytes_truncated": False,
        "anti_bot_blocked": False,
        "ssl_verify_skipped": False,
        "error": None,
    }

    try:
        fetched = _stream_fetch(url, verify_ssl=True)
        result.update(fetched)
        result["anti_bot_blocked"] = _detect_anti_bot(
            fetched["status_code"], fetched["html"]
        )
        if result["anti_bot_blocked"]:
            result["error"] = (
                f"目标站点触发反爬/验证码保护 (HTTP {fetched['status_code']})，"
                "正文可能受限，已保留其余基础合规扫描结果"
            )
        return result
    except httpx.ConnectError as exc:
        err_msg = str(exc)
        if "SSL" in err_msg.upper() or "CERTIFICATE" in err_msg.upper():
            try:
                fetched = _stream_fetch(url, verify_ssl=False)
                result.update(fetched)
                result["ssl_verify_skipped"] = True
                result["anti_bot_blocked"] = _detect_anti_bot(
                    fetched["status_code"], fetched["html"]
                )
                result["error"] = f"SSL 证书校验失败，已降级抓取: {err_msg}"
                return result
            except Exception as inner_exc:
                result["error"] = f"网页请求失败: {inner_exc}"
                return result
        result["error"] = f"连接失败: {err_msg}"
        return result
    except httpx.TimeoutException:
        result["error"] = "请求超时（连接>4s 或读取>6s）"
        return result
    except Exception as exc:
        result["error"] = f"抓取异常: {exc}"
        return result


def _collect_json_ld_types(obj: Any, found: set[str], depth: int = 0) -> None:
    """递归提取 JSON-LD 中的 @type（支持嵌套与 @graph 数组）。"""
    if depth > 4 or obj is None:
        return
    if isinstance(obj, list):
        for item in obj[:30]:
            _collect_json_ld_types(item, found, depth + 1)
    elif isinstance(obj, dict):
        t = obj.get("@type")
        if isinstance(t, str) and t.strip():
            found.add(t.strip())
        elif isinstance(t, list):
            for item in t:
                if isinstance(item, str) and item.strip():
                    found.add(item.strip())
        for k, v in obj.items():
            if k in ("@graph", "mainEntity", "itemListElement", "offers", "author", "publisher") or isinstance(v, (dict, list)):
                _collect_json_ld_types(v, found, depth + 1)


def _extract_structured_data(soup: BeautifulSoup) -> dict[str, Any]:
    """在拆解 <script> 前提取 Schema.org JSON-LD、Canonical 与 OpenGraph 元数据。"""
    canonical_url = ""
    canonical_tag = soup.find("link", attrs={"rel": lambda v: v and "canonical" in [x.lower() for x in (v if isinstance(v, list) else [v])]})
    if isinstance(canonical_tag, Tag) and canonical_tag.get("href"):
        canonical_url = str(canonical_tag["href"]).strip()

    open_graph: dict[str, str] = {}
    for og_prop in ("og:title", "og:type", "og:description", "og:url"):
        tag = soup.find("meta", attrs={"property": re.compile(f"^{re.escape(og_prop)}$", re.I)})
        if not tag:
            tag = soup.find("meta", attrs={"name": re.compile(f"^{re.escape(og_prop)}$", re.I)})
        if isinstance(tag, Tag) and tag.get("content"):
            open_graph[og_prop] = re.sub(r"\s+", " ", str(tag["content"])).strip()[:300]

    blocks_count = 0
    invalid_blocks_count = 0
    types_found: set[str] = set()

    ld_scripts = soup.find_all(
        "script", attrs={"type": re.compile(r"application/ld\+json", re.I)}
    )
    for script in ld_scripts[:15]:
        raw = (script.string or script.get_text() or "").strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
            blocks_count += 1
            _collect_json_ld_types(parsed, types_found)
        except Exception:
            invalid_blocks_count += 1

    sorted_types = sorted(types_found)[:20]
    has_geo_schema = any(t.lower() in HIGH_VALUE_GEO_SCHEMAS for t in sorted_types)

    return {
        "canonical_url": canonical_url,
        "open_graph": open_graph,
        "json_ld": {
            "blocks_count": blocks_count,
            "invalid_blocks_count": invalid_blocks_count,
            "types_found": sorted_types,
            "has_geo_schema": has_geo_schema,
        },
    }


def parse_and_scan_html(html: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """单次解析 HTML 同时完成结构化数据提取、注入初筛与正文清洗。"""
    if not html:
        empty_content = {
            "title": "",
            "meta_description": "",
            "headings": {"h1": [], "h2": [], "h3": []},
            "structured_data": {
                "canonical_url": "",
                "open_graph": {},
                "json_ld": {
                    "blocks_count": 0,
                    "invalid_blocks_count": 0,
                    "types_found": [],
                    "has_geo_schema": False,
                },
            },
            "clean_text": "",
            "text_stats": {
                "original_word_count": 0,
                "kept_word_count": 0,
                "original_char_count": 0,
                "kept_char_count": 0,
                "was_truncated": False,
            },
        }
        empty_inj = {
            "risk_level": "unknown",
            "hidden_elements_count": 0,
            "long_hidden_elements_count": 0,
            "hidden_samples": [],
            "suspicious_injections": [],
        }
        return empty_content, empty_inj

    soup = BeautifulSoup(html, "html.parser")

    # 1. 必须先于 <script> 拆解执行 JSON-LD 与 Canonical/OG 提取
    structured_data = _extract_structured_data(soup)

    hidden_samples: list[dict[str, Any]] = []
    hidden_elements_count = 0
    long_hidden_elements_count = 0
    suspicious_injections: list[dict[str, Any]] = []
    seen_matches: set[tuple[str, str, str]] = set()

    def _scan_text_for_injections(text: str, location: str) -> None:
        if not text:
            return
        bounded_text = text[:MAX_INJECTION_SCAN_CHARS]
        for label, pattern in INJECTION_PATTERNS:
            for match in pattern.finditer(bounded_text):
                start = max(0, match.start() - 40)
                end = min(len(bounded_text), match.end() + 40)
                snippet = re.sub(r"\s+", " ", bounded_text[start:end]).strip()
                dedup_key = (location, label, snippet[:60])
                if dedup_key not in seen_matches:
                    seen_matches.add(dedup_key)
                    suspicious_injections.append(
                        {
                            "pattern": label,
                            "location": location,
                            "matched_text": match.group(0),
                            "snippet": snippet,
                        }
                    )

    checked_nodes: set[int] = set()
    candidate_tags = soup.find_all(attrs={"style": True}) + soup.find_all(
        attrs={"hidden": True}
    )
    for tag in candidate_tags:
        if not isinstance(tag, Tag) or id(tag) in checked_nodes:
            continue
        checked_nodes.add(id(tag))
        if tag.name in ("script", "style", "noscript", "svg"):
            continue

        reasons: list[str] = []
        style_attr = str(tag.get("style", "") or "")
        if style_attr:
            for reason_name, pattern in HIDDEN_STYLE_PATTERNS:
                if pattern.search(style_attr):
                    reasons.append(reason_name)
        if tag.has_attr("hidden"):
            reasons.append("html_hidden_attr")

        if reasons:
            node_text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
            if node_text:
                hidden_elements_count += 1
                is_long = len(node_text) >= 100
                if is_long:
                    long_hidden_elements_count += 1

                if len(hidden_samples) < 5:
                    hidden_samples.append(
                        {
                            "tag": tag.name,
                            "reasons": reasons,
                            "text_length": len(node_text),
                            "is_abnormally_long": is_long,
                            "preview": node_text[:150],
                        }
                    )
                _scan_text_for_injections(node_text, "hidden_element")

    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        _scan_text_for_injections(str(comment), "html_comment")

    title = ""
    if soup.title and soup.title.string:
        title = re.sub(r"\s+", " ", soup.title.string).strip()

    meta_description = ""
    meta_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    if not meta_tag:
        meta_tag = soup.find(
            "meta", attrs={"property": re.compile(r"^og:description$", re.I)}
        )
    if isinstance(meta_tag, Tag) and meta_tag.get("content"):
        meta_description = re.sub(r"\s+", " ", str(meta_tag["content"])).strip()

    for tag in soup(["script", "style", "noscript", "footer", "nav", "svg"]):
        tag.decompose()

    headings: dict[str, list[str]] = {"h1": [], "h2": [], "h3": []}
    for level in ("h1", "h2", "h3"):
        seen: set[str] = set()
        for node in soup.find_all(level):
            txt = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
            if txt and txt not in seen:
                seen.add(txt)
                headings[level].append(txt)
        headings[level] = headings[level][:15]

    raw_body_text = soup.get_text(" ", strip=True)
    _scan_text_for_injections(raw_body_text, "page_text")

    clean_text, text_stats = truncate_text_for_llm(raw_body_text)

    has_hidden_or_comment_injection = any(
        item["location"] in ("hidden_element", "html_comment")
        for item in suspicious_injections
    )
    if has_hidden_or_comment_injection:
        risk_level = "high"
    elif suspicious_injections or long_hidden_elements_count > 0:
        risk_level = "medium"
    else:
        risk_level = "low"

    content_res = {
        "title": title,
        "meta_description": meta_description,
        "headings": headings,
        "structured_data": structured_data,
        "clean_text": clean_text,
        "text_stats": text_stats,
    }
    injection_res = {
        "risk_level": risk_level,
        "hidden_elements_count": hidden_elements_count,
        "long_hidden_elements_count": long_hidden_elements_count,
        "hidden_samples": hidden_samples,
        "suspicious_injections": suspicious_injections[:10],
    }
    return content_res, injection_res


def _parse_robots_groups(robots_txt: str) -> dict[str, dict[str, list[str]]]:
    """轻量解析 robots.txt，按 User-Agent 分组收集 Allow / Disallow 规则。"""
    groups: dict[str, dict[str, list[str]]] = {}
    current_agents: list[str] = []
    seen_directive_in_block = False

    for raw_line in robots_txt.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue

        field, value = line.split(":", 1)
        field = field.strip().lower()
        value = value.strip()

        if field == "user-agent":
            agent = value.lower()
            if seen_directive_in_block:
                current_agents = [agent]
                seen_directive_in_block = False
            else:
                current_agents.append(agent)
            groups.setdefault(agent, {"allow": [], "disallow": []})
        elif field in ("allow", "disallow") and current_agents:
            seen_directive_in_block = True
            for agent in current_agents:
                groups.setdefault(agent, {"allow": [], "disallow": []})
                groups[agent][field].append(value)

    return groups


def _evaluate_bot_rule(
    groups: dict[str, dict[str, list[str]]], bot_name: str
) -> dict[str, Any]:
    """判断指定 AI 爬虫在 robots.txt 中的可见性状态。"""
    bot_key = bot_name.lower()
    if bot_key in groups:
        rule_source = bot_name
        rules = groups[bot_key]
    elif "*" in groups:
        rule_source = "*"
        rules = groups["*"]
    else:
        return {
            "status": "allowed",
            "rule_source": "none",
            "detail": "未配置针对性限制规则（默认允许）",
        }

    disallows = [p for p in rules["disallow"] if p != ""]
    allows = [p for p in rules["allow"] if p != ""]

    if "/" in disallows and "/" not in allows:
        return {
            "status": "blocked",
            "rule_source": rule_source,
            "detail": f"命中 {rule_source} 的 Disallow: / 全站屏蔽",
        }
    if disallows:
        return {
            "status": "partially_restricted",
            "rule_source": rule_source,
            "detail": f"命中 {rule_source} 部分路径限制: {', '.join(disallows[:5])}",
        }
    return {
        "status": "allowed",
        "rule_source": rule_source,
        "detail": f"规则 ({rule_source}) 允许抓取",
    }


def _check_robots_txt(origin: str) -> dict[str, Any]:
    robots_url = f"{origin}/robots.txt"
    robots_info: dict[str, Any] = {
        "url": robots_url,
        "exists": False,
        "status_code": None,
        "crawlers": {},
        "error": None,
    }
    try:
        with httpx.Client(
            timeout=AUX_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": BOT_CHECK_USER_AGENT},
        ) as client:
            r_resp = client.get(robots_url)
            robots_info["status_code"] = r_resp.status_code
            content_type = r_resp.headers.get("content-type", "").lower()
            text_body = (r_resp.text or "")[:200_000]
            is_html_404 = text_body.lstrip().lower().startswith(
                ("<!doctype html", "<html")
            )

            if r_resp.status_code == 200 and "html" not in content_type and not is_html_404:
                robots_info["exists"] = True
                groups = _parse_robots_groups(text_body)
                for bot in AI_CRAWLERS:
                    robots_info["crawlers"][bot] = _evaluate_bot_rule(groups, bot)
            else:
                for bot in AI_CRAWLERS:
                    robots_info["crawlers"][bot] = {
                        "status": "allowed",
                        "rule_source": "no_robots_txt",
                        "detail": f"未检测到有效 robots.txt (HTTP {r_resp.status_code}，默认允许抓取)",
                    }
    except Exception as exc:
        robots_info["error"] = f"robots.txt 检查失败: {exc}"
        for bot in AI_CRAWLERS:
            robots_info["crawlers"][bot] = {
                "status": "unknown",
                "rule_source": "error",
                "detail": "因请求异常或超时无法确认",
            }
    return robots_info


def _check_llms_txt(origin: str) -> dict[str, Any]:
    llms_url = f"{origin}/llms.txt"
    llms_info: dict[str, Any] = {
        "url": llms_url,
        "exists": False,
        "status_code": None,
        "content_length": 0,
        "preview": "",
        "error": None,
    }
    try:
        with httpx.Client(
            timeout=AUX_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": BOT_CHECK_USER_AGENT},
        ) as client:
            l_resp = client.get(llms_url)
            llms_info["status_code"] = l_resp.status_code
            l_ct = l_resp.headers.get("content-type", "").lower()
            l_body = (l_resp.text or "")[:100_000].strip()
            looks_like_html = l_body.lower().startswith(("<!doctype html", "<html"))

            if (
                200 <= l_resp.status_code < 300
                and l_body
                and "text/html" not in l_ct
                and not looks_like_html
            ):
                llms_info["exists"] = True
                llms_info["content_length"] = len(l_body)
                llms_info["preview"] = l_body[:300]
    except Exception as exc:
        llms_info["error"] = f"llms.txt 检查失败: {exc}"
    return llms_info


def check_https_and_security_headers(
    final_url: str, headers: dict[str, str]
) -> dict[str, Any]:
    """检查 HTTPS 协议、SSL 证书有效性及四大基础安全响应头。"""
    parsed = urlparse(final_url)
    uses_https = parsed.scheme.lower() == "https"
    hostname = parsed.hostname or ""
    port = parsed.port or 443

    ssl_info: dict[str, Any] = {
        "valid": False,
        "issuer": None,
        "expires_at": None,
        "days_remaining": None,
        "error": None,
    }

    if not uses_https:
        ssl_info["error"] = "当前未使用 HTTPS"
    elif hostname:
        try:
            ctx = ssl.create_default_context()
            with socket.create_connection((hostname, port), timeout=3.5) as sock:
                with ctx.wrap_socket(sock, server_hostname=hostname) as ssock:
                    cert = ssock.getpeercert()
                    ssl_info["valid"] = True
                    if cert:
                        issuer_parts = dict(x[0] for x in cert.get("issuer", []))
                        ssl_info["issuer"] = issuer_parts.get(
                            "organizationName"
                        ) or issuer_parts.get("commonName")
                        not_after = cert.get("notAfter")
                        if not_after:
                            dt = datetime.strptime(
                                not_after, "%b %d %H:%M:%S %Y %Z"
                            ).replace(tzinfo=timezone.utc)
                            ssl_info["expires_at"] = dt.isoformat()
                            ssl_info["days_remaining"] = (
                                dt - datetime.now(timezone.utc)
                            ).days
        except Exception as exc:
            ssl_info["valid"] = False
            ssl_info["error"] = f"SSL 证书校验异常: {exc}"

    lowered_headers = {k.lower(): v for k, v in headers.items()}
    header_results: dict[str, dict[str, Any]] = {}
    present_count = 0

    for header_name in SECURITY_HEADERS:
        val = lowered_headers.get(header_name.lower())
        present = bool(val)
        if present:
            present_count += 1
        header_results[header_name] = {
            "present": present,
            "value": val[:200] if val else None,
        }

    return {
        "uses_https": uses_https,
        "ssl": ssl_info,
        "security_headers": header_results,
        "headers_present_count": present_count,
        "headers_total_checked": len(SECURITY_HEADERS),
    }


def _split_domain_parts(hostname: str) -> tuple[str, str] | None:
    """将域名拆分为 (品牌词根, 顶级后缀)，跳过 IP 与 localhost。"""
    host = hostname.lower().strip(".")
    if not host or host == "localhost" or re.match(r"^\d{1,3}(\.\d{1,3}){3}$", host):
        return None

    parts = host.split(".")
    if len(parts) < 2:
        return None

    last_two = ".".join(parts[-2:])
    if last_two in MULTI_PART_TLDS and len(parts) >= 3:
        return parts[-3], last_two
    return parts[-2], parts[-1]


def _generate_typosquat_variants(brand_root: str, tld: str) -> list[str]:
    """基于品牌词根生成轻量级常见拼写变体与后缀变体（控制总数 <= 15）。"""
    variants: list[str] = []
    seen: set[str] = {f"{brand_root}.{tld}"}

    def _add(domain: str) -> None:
        if domain not in seen and len(variants) < 15:
            seen.add(domain)
            variants.append(domain)

    for alt_tld in COMMON_ALT_TLDS:
        if alt_tld != tld:
            _add(f"{brand_root}.{alt_tld}")

    if len(brand_root) >= 4:
        for i in range(1, len(brand_root)):
            candidate = brand_root[:i] + brand_root[i + 1 :]
            _add(f"{candidate}.{tld}")
            if len(variants) >= 10:
                break

        for i in range(len(brand_root)):
            candidate = brand_root[:i] + brand_root[i] + brand_root[i:]
            _add(f"{candidate}.{tld}")
            if len(variants) >= 15:
                break

    return variants


def _resolve_domain(domain: str) -> tuple[str, bool]:
    """解析单个域名是否已配置 DNS A 记录（带短超时兜底）。"""
    if HAS_DNSPYTHON:
        try:
            resolver = dns.resolver.Resolver()
            resolver.timeout = 1.8
            resolver.lifetime = 2.0
            answers = resolver.resolve(domain, "A")
            return domain, len(answers) > 0
        except Exception:
            return domain, False
    else:
        try:
            socket.getaddrinfo(domain, None)
            return domain, True
        except Exception:
            return domain, False


def check_brand_typosquatting(url: str) -> dict[str, Any]:
    """轻量级品牌仿冒/拼写变体域名解析检查（非阻塞超时释放）。"""
    hostname = urlparse(url).hostname or ""
    split_res = _split_domain_parts(hostname)

    if not split_res:
        return {
            "checked": False,
            "base_domain": hostname,
            "reason": "非标准公网域名（如 IP 或 localhost），已跳过检查",
            "variants_checked_count": 0,
            "registered_or_resolvable_variants": [],
        }

    brand_root, tld = split_res
    base_domain = f"{brand_root}.{tld}"
    variants = _generate_typosquat_variants(brand_root, tld)

    resolvable: list[str] = []
    pool = ThreadPoolExecutor(max_workers=8)
    try:
        futures = [pool.submit(_resolve_domain, v) for v in variants]
        for fut in as_completed(futures, timeout=5.0):
            try:
                domain, is_active = fut.result(timeout=0.5)
                if is_active:
                    resolvable.append(domain)
            except Exception:
                continue
    except Exception:
        pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    return {
        "checked": True,
        "base_domain": base_domain,
        "variants_checked_count": len(variants),
        "registered_or_resolvable_variants": sorted(resolvable),
    }


def scan_website(url: str, keyword: str) -> dict[str, Any]:
    """核心扫描入口（0 Token，含 JSON-LD/OG 结构化数据检查）。"""
    total_start = time.perf_counter()
    normalized_url = normalize_url(url)

    t0 = time.perf_counter()
    page_resp = fetch_page(normalized_url)
    page_fetch_ms = round((time.perf_counter() - t0) * 1000)

    target_for_checks = page_resp["final_url"] or normalized_url
    parsed_target = urlparse(target_for_checks)
    origin = f"{parsed_target.scheme}://{parsed_target.netloc}"

    t1 = time.perf_counter()
    content, injection_scan = parse_and_scan_html(page_resp["html"])
    html_parse_ms = round((time.perf_counter() - t1) * 1000)

    t2 = time.perf_counter()
    robots_info: dict[str, Any] = {}
    llms_info: dict[str, Any] = {}
    security_headers: dict[str, Any] = {}
    typosquatting: dict[str, Any] = {}

    pool = ThreadPoolExecutor(max_workers=4)
    try:
        fut_robots = pool.submit(_check_robots_txt, origin)
        fut_llms = pool.submit(_check_llms_txt, origin)
        fut_sec = pool.submit(
            check_https_and_security_headers, target_for_checks, page_resp["headers"]
        )
        fut_typo = pool.submit(check_brand_typosquatting, target_for_checks)

        try:
            robots_info = fut_robots.result(timeout=6.0)
        except Exception as exc:
            robots_info = {
                "url": f"{origin}/robots.txt",
                "exists": False,
                "status_code": None,
                "crawlers": {
                    bot: {"status": "unknown", "rule_source": "timeout", "detail": "超时"}
                    for bot in AI_CRAWLERS
                },
                "error": f"robots.txt 超时: {exc}",
            }

        try:
            llms_info = fut_llms.result(timeout=6.0)
        except Exception as exc:
            llms_info = {
                "url": f"{origin}/llms.txt",
                "exists": False,
                "status_code": None,
                "content_length": 0,
                "preview": "",
                "error": f"llms.txt 超时: {exc}",
            }

        try:
            security_headers = fut_sec.result(timeout=5.0)
        except Exception as exc:
            security_headers = {
                "uses_https": parsed_target.scheme.lower() == "https",
                "ssl": {"valid": False, "error": f"SSL 检查超时: {exc}"},
                "security_headers": {},
                "headers_present_count": 0,
                "headers_total_checked": len(SECURITY_HEADERS),
            }

        try:
            typosquatting = fut_typo.result(timeout=6.0)
        except Exception as exc:
            typosquatting = {
                "checked": False,
                "base_domain": parsed_target.hostname or "",
                "variants_checked_count": 0,
                "registered_or_resolvable_variants": [],
                "error": f"DNS 仿冒检查超时: {exc}",
            }
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    network_checks_ms = round((time.perf_counter() - t2) * 1000)
    total_scan_ms = round((time.perf_counter() - total_start) * 1000)

    return {
        "meta": {
            "input_url": url,
            "normalized_url": normalized_url,
            "final_url": target_for_checks,
            "keyword": keyword.strip(),
            "scanned_at": datetime.now(timezone.utc).isoformat(),
            "http_status": page_resp["status_code"],
            "anti_bot_blocked": page_resp["anti_bot_blocked"],
            "html_bytes_read": page_resp["html_bytes_read"],
            "html_bytes_truncated": page_resp["html_bytes_truncated"],
            "fetch_error": page_resp["error"],
            "ssl_verify_skipped": page_resp["ssl_verify_skipped"],
            "timing_ms": {
                "page_fetch_ms": page_fetch_ms,
                "html_parse_ms": html_parse_ms,
                "network_checks_ms": network_checks_ms,
                "total_scan_ms": total_scan_ms,
            },
        },
        "content": content,
        "ai_crawler_readability": {
            "robots_txt": robots_info,
            "llms_txt": llms_info,
        },
        "security": {
            "https_and_headers": security_headers,
            "prompt_injection_check": injection_scan,
            "brand_typosquatting": typosquatting,
        },
    }


if __name__ == "__main__":
    test_url = sys.argv[1] if len(sys.argv) > 1 else "https://example.com"
    test_keyword = sys.argv[2] if len(sys.argv) > 2 else "cloud hosting"

    print(f"[*] 正在扫描: {test_url} | 目标关键词: {test_keyword}\n")
    scan_result = scan_website(test_url, test_keyword)
    print(json.dumps(scan_result, ensure_ascii=False, indent=2))
