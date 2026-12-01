from __future__ import annotations

import json
import re
import socket
import ssl
import sys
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


DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; GEOSecurityScanner/0.1; +https://example.com/bot)"
)
REQUEST_TIMEOUT = 12.0
MAX_BODY_WORDS = 1000
MAX_BODY_CHARS = 6000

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


def fetch_page(url: str) -> dict[str, Any]:
    """抓取目标网页，支持重定向与 SSL 异常兜底重试。"""
    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8,zh;q=0.7",
    }

    result: dict[str, Any] = {
        "requested_url": url,
        "final_url": url,
        "status_code": None,
        "headers": {},
        "html": "",
        "ssl_verify_skipped": False,
        "error": None,
    }

    try:
        with httpx.Client(
            timeout=REQUEST_TIMEOUT,
            follow_redirects=True,
            headers=headers,
            verify=True,
        ) as client:
            resp = client.get(url)
            result["final_url"] = str(resp.url)
            result["status_code"] = resp.status_code
            result["headers"] = dict(resp.headers)
            result["html"] = resp.text
            return result
    except httpx.ConnectError as exc:
        err_msg = str(exc)
        if "SSL" in err_msg.upper() or "CERTIFICATE" in err_msg.upper():
            try:
                with httpx.Client(
                    timeout=REQUEST_TIMEOUT,
                    follow_redirects=True,
                    headers=headers,
                    verify=False,
                ) as client:
                    resp = client.get(url)
                    result["final_url"] = str(resp.url)
                    result["status_code"] = resp.status_code
                    result["headers"] = dict(resp.headers)
                    result["html"] = resp.text
                    result["ssl_verify_skipped"] = True
                    result["error"] = f"SSL 证书校验失败，已降级抓取: {err_msg}"
                    return result
            except Exception as inner_exc:
                result["error"] = f"网页请求失败: {inner_exc}"
                return result
        result["error"] = f"连接失败: {err_msg}"
        return result
    except httpx.TimeoutException:
        result["error"] = f"请求超时（>{REQUEST_TIMEOUT}s）"
        return result
    except Exception as exc:
        result["error"] = f"抓取异常: {exc}"
        return result


def extract_page_content(html: str) -> dict[str, Any]:
    """从 HTML 提取基础元数据、标题结构与清洗后的前 1,000 词正文。"""
    if not html:
        return {
            "title": "",
            "meta_description": "",
            "headings": {"h1": [], "h2": [], "h3": []},
            "clean_text": "",
            "text_stats": {
                "original_word_count": 0,
                "kept_word_count": 0,
                "original_char_count": 0,
                "kept_char_count": 0,
                "was_truncated": False,
            },
        }

    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = re.sub(r"\s+", " ", soup.title.string).strip()

    meta_description = ""
    meta_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    if not meta_tag:
        meta_tag = soup.find("meta", attrs={"property": re.compile(r"^og:description$", re.I)})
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
    clean_text, text_stats = truncate_text_for_llm(raw_body_text)

    return {
        "title": title,
        "meta_description": meta_description,
        "headings": headings,
        "clean_text": clean_text,
        "text_stats": text_stats,
    }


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


def check_ai_crawlers_and_llms(base_url: str) -> dict[str, Any]:
    """检查目标站点的 robots.txt AI 爬虫策略与 llms.txt 存在性。"""
    parsed = urlparse(base_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    robots_url = f"{origin}/robots.txt"
    llms_url = f"{origin}/llms.txt"

    headers = {"User-Agent": DEFAULT_USER_AGENT}

    robots_info: dict[str, Any] = {
        "url": robots_url,
        "exists": False,
        "status_code": None,
        "crawlers": {},
        "error": None,
    }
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
            timeout=REQUEST_TIMEOUT, follow_redirects=True, headers=headers
        ) as client:
            try:
                r_resp = client.get(robots_url)
                robots_info["status_code"] = r_resp.status_code
                content_type = r_resp.headers.get("content-type", "").lower()
                text_body = r_resp.text or ""
                is_html_404 = text_body.lstrip().lower().startswith(("<!doctype html", "<html"))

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
                            "detail": "未检测到有效 robots.txt（默认允许抓取）",
                        }
            except Exception as exc:
                robots_info["error"] = f"robots.txt 检查失败: {exc}"
                for bot in AI_CRAWLERS:
                    robots_info["crawlers"][bot] = {
                        "status": "unknown",
                        "rule_source": "error",
                        "detail": "因请求异常无法确认",
                    }

            try:
                l_resp = client.get(llms_url)
                llms_info["status_code"] = l_resp.status_code
                l_ct = l_resp.headers.get("content-type", "").lower()
                l_body = (l_resp.text or "").strip()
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

    except Exception as exc:
        robots_info["error"] = robots_info["error"] or f"客户端初始化失败: {exc}"
        llms_info["error"] = llms_info["error"] or f"客户端初始化失败: {exc}"

    return {"robots_txt": robots_info, "llms_txt": llms_info}


def scan_prompt_injection_and_hidden_text(html: str) -> dict[str, Any]:
    """在清洗 HTML 前进行隐藏文本与间接提示词注入初筛。"""
    if not html:
        return {
            "risk_level": "unknown",
            "hidden_elements_count": 0,
            "long_hidden_elements_count": 0,
            "hidden_samples": [],
            "suspicious_injections": [],
        }

    soup = BeautifulSoup(html, "html.parser")

    hidden_samples: list[dict[str, Any]] = []
    hidden_elements_count = 0
    long_hidden_elements_count = 0
    suspicious_injections: list[dict[str, Any]] = []
    seen_matches: set[tuple[str, str, str]] = set()

    def _scan_text_for_injections(text: str, location: str) -> None:
        if not text:
            return
        for label, pattern in INJECTION_PATTERNS:
            for match in pattern.finditer(text):
                start = max(0, match.start() - 40)
                end = min(len(text), match.end() + 40)
                snippet = re.sub(r"\s+", " ", text[start:end]).strip()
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

    for tag in soup.find_all(True):
        if not isinstance(tag, Tag):
            continue
        if tag.name in ("script", "style", "noscript"):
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

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    visible_text = soup.get_text(" ", strip=True)
    _scan_text_for_injections(visible_text, "page_text")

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

    return {
        "risk_level": risk_level,
        "hidden_elements_count": hidden_elements_count,
        "long_hidden_elements_count": long_hidden_elements_count,
        "hidden_samples": hidden_samples,
        "suspicious_injections": suspicious_injections[:10],
    }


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
            with socket.create_connection((hostname, port), timeout=5.0) as sock:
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
            resolver.timeout = 2.0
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
    """轻量级品牌仿冒/拼写变体域名解析检查。"""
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
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(_resolve_domain, v) for v in variants]
            for fut in as_completed(futures, timeout=10.0):
                try:
                    domain, is_active = fut.result()
                    if is_active:
                        resolvable.append(domain)
                except Exception:
                    continue
    except Exception as exc:
        return {
            "checked": True,
            "base_domain": base_domain,
            "variants_checked_count": len(variants),
            "registered_or_resolvable_variants": sorted(resolvable),
            "error": f"部分 DNS 查询超时或失败: {exc}",
        }

    return {
        "checked": True,
        "base_domain": base_domain,
        "variants_checked_count": len(variants),
        "registered_or_resolvable_variants": sorted(resolvable),
    }


def scan_website(url: str, keyword: str) -> dict[str, Any]:
    """核心扫描入口（0 Token）。"""
    normalized_url = normalize_url(url)
    page_resp = fetch_page(normalized_url)
    target_for_checks = page_resp["final_url"] or normalized_url

    injection_scan = scan_prompt_injection_and_hidden_text(page_resp["html"])
    content = extract_page_content(page_resp["html"])
    ai_readability = check_ai_crawlers_and_llms(target_for_checks)
    security_headers = check_https_and_security_headers(
        target_for_checks, page_resp["headers"]
    )
    typosquatting = check_brand_typosquatting(target_for_checks)

    return {
        "meta": {
            "input_url": url,
            "normalized_url": normalized_url,
            "final_url": target_for_checks,
            "keyword": keyword.strip(),
            "scanned_at": datetime.now(timezone.utc).isoformat(),
            "http_status": page_resp["status_code"],
            "fetch_error": page_resp["error"],
            "ssl_verify_skipped": page_resp["ssl_verify_skipped"],
        },
        "content": content,
        "ai_crawler_readability": ai_readability,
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
