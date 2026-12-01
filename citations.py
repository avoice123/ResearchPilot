"""引用有效性（validity）与证据支撑（support）检查。

这两项指标彼此独立，也不参与 Agent 的 task_success_rate。
检查规则全部是确定的字符串/数字匹配，不调用 Embedding 或生成式模型。

validity
    回答里出现的引用，其来源是否出现在本次检索返回的知识块中。
    未检索到的来源不算有效引用。没有引用时，rate 记为 None（不把空引用算作满分）。

support
    只对 validity 通过的引用检查：被引用块的正文是否支撑该引用所在论断。
    规则（同时满足才算支撑）：
      1. 论断中出现的每个数字，都必须能在被引用块中找到（数值相等即可，允许 1e-9 绝对公差，或文本中的同一写法）；
      2. 论断去掉引用标记后，用 rag.tokenize 得到的实词（去掉停用词和单字符）至少有
         SUPPORT_TOKEN_COVERAGE（固定 0.5）出现在被引用块的 token 集合中。
    无效引用不计入 support 的分母。论断去掉引用后既无数字也无实词时，该条 support 记为不适用，不计入分母。

认可的引用写法：
    [chunk_id:12] 或 [chunk_id=12]
    [chunk_key:abc123def456]
    [source:notes.md] 或 [source:notes.md#12]（# 后为 chunk_id）
    参考资料1（1-based，对应本次检索命中列表的第 N 条，兼容 answer_chunks 的编号）
"""
from __future__ import annotations

import json
import re
from typing import Any

from rag import chunk_key, tokenize

# 固定阈值，不随评测结果调整。
SUPPORT_TOKEN_COVERAGE = 0.5
SUPPORT_NUMBER_ABS_TOL = 1e-9

_STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "或", "及", "并", "对", "从", "为", "也", "都",
    "就", "把", "被", "让", "向", "以", "而", "则", "等", "中", "上", "下",
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are",
    "be", "by", "at", "this", "that", "with", "as", "it", "its",
}

_CITATION_RE = re.compile(
    r"\[(?:chunk_id\s*[:=]\s*(?P<chunk_id>[^\]\s]+)"
    r"|chunk_key\s*[:=]\s*(?P<chunk_key>[0-9a-fA-F]+)"
    r"|source\s*[:=]\s*(?P<source>[^\]]+?))\s*\]",
    re.IGNORECASE,
)
_REF_RE = re.compile(r"参考资料\s*(?P<ref>\d+)")
_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.\d+|\d+\.?|\.\d+)(?:[eE][-+]?\d+)?")
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;\n])")


def _as_chunk_id(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return int(text)
    return text


def _basename(path: str | None) -> str | None:
    if not path:
        return None
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


def extract_retrieved_hits(payload: Any) -> list[dict]:
    """把知识检索工具的返回值规范成带溯源字段的 hit 列表。"""
    if payload is None or payload == "":
        return []
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return []
    if isinstance(payload, dict):
        raw_hits = payload.get("hits") or payload.get("results") or []
    elif isinstance(payload, list):
        raw_hits = payload
    else:
        return []

    hits: list[dict] = []
    for item in raw_hits:
        if isinstance(item, dict):
            source = item.get("source") if isinstance(item.get("source"), dict) else {}
            text = item.get("text") if item.get("text") is not None else item.get("chunk")
            text = text or ""
            cid = item.get("chunk_id")
            if cid is None:
                cid = source.get("chunk_id")
            key = item.get("chunk_key") or source.get("chunk_key")
            if not key and isinstance(text, str) and text:
                key = chunk_key(text)
            hits.append({
                "chunk_id": _as_chunk_id(cid) if cid is not None else None,
                "chunk_key": key,
                "score": item.get("score"),
                "text": text,
                "source": source,
                "source_file": item.get("source_file") or source.get("source_file"),
                "title": item.get("title") or source.get("title"),
                "section": item.get("section") or source.get("section"),
            })
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            text, score, cid = item[0], item[1], item[2]
            key = chunk_key(text) if isinstance(text, str) and text else None
            hits.append({
                "chunk_id": _as_chunk_id(cid),
                "chunk_key": key,
                "score": score,
                "text": text,
                "source": {},
                "source_file": None,
                "title": None,
                "section": None,
            })
    return hits


def collect_retrieved_hits(tool_results) -> list[dict]:
    """从评测用的 [(tool_name, payload), ...] 中收集知识检索命中，按出现顺序去重。"""
    collected: list[dict] = []
    seen: set[tuple] = set()
    for item in tool_results or []:
        if isinstance(item, tuple) and len(item) == 2:
            name, raw = item
        elif isinstance(item, dict):
            name = item.get("tool") or item.get("tool_name")
            raw = item.get("result") or item.get("result_summary") or item.get("result_preview")
        else:
            continue
        if name and name != "search_research_knowledge":
            continue
        for hit in extract_retrieved_hits(raw):
            marker = (hit.get("chunk_id"), hit.get("chunk_key"), hit.get("text"))
            if marker in seen:
                continue
            seen.add(marker)
            collected.append(hit)
    return collected


def parse_citations(answer: str) -> list[dict]:
    """抽出回答中的引用及字符位置。"""
    text = answer or ""
    found: list[dict] = []
    for match in _CITATION_RE.finditer(text):
        groups = match.groupdict()
        citation = {
            "raw": match.group(0),
            "span": match.span(),
            "chunk_id": None,
            "chunk_key": None,
            "source_file": None,
        }
        if groups.get("chunk_id"):
            citation["chunk_id"] = _as_chunk_id(groups["chunk_id"])
        elif groups.get("chunk_key"):
            citation["chunk_key"] = groups["chunk_key"].lower()
        elif groups.get("source"):
            source = groups["source"].strip()
            if "#" in source:
                path, _, cid = source.partition("#")
                citation["source_file"] = path.strip()
                citation["chunk_id"] = _as_chunk_id(cid.strip()) if cid.strip() else None
            else:
                citation["source_file"] = source
        found.append(citation)
    for match in _REF_RE.finditer(text):
        # 避开已经被方括号引用覆盖的区间
        start, end = match.span()
        if any(s <= start < e or s < end <= e for s, e in (c["span"] for c in found)):
            continue
        found.append({
            "raw": match.group(0),
            "span": match.span(),
            "chunk_id": None,
            "chunk_key": None,
            "source_file": None,
            "ref_index": int(match.group("ref")),
        })
    found.sort(key=lambda c: c["span"][0])
    return found


def _sentence_spans(text: str) -> list[tuple[int, int, str]]:
    if not text:
        return []
    spans = []
    cursor = 0
    for piece in _SENTENCE_SPLIT.split(text):
        if piece == "":
            continue
        start = text.find(piece, cursor)
        if start < 0:
            start = cursor
        end = start + len(piece)
        spans.append((start, end, piece))
        cursor = end
    if not spans:
        spans.append((0, len(text), text))
    return spans


def split_claim_citations(answer: str) -> list[dict]:
    """把回答拆成论断，并把出现在该论断中（或紧随其后的独立引用行）的引用挂上去。"""
    text = answer or ""
    citations = parse_citations(text)
    sentences = _sentence_spans(text)
    claims: list[dict] = []
    assigned: set[int] = set()

    for start, end, piece in sentences:
        stripped = piece.strip()
        if not stripped:
            continue
        here = []
        for index, citation in enumerate(citations):
            cs, ce = citation["span"]
            if start <= cs < end or start < ce <= end:
                here.append(citation)
                assigned.add(index)
        only_citation = bool(here) and not _CITATION_RE.sub("", _REF_RE.sub("", stripped)).strip()
        if only_citation and claims:
            claims[-1]["citations"].extend(here)
            continue
        claims.append({"text": piece, "span": (start, end), "citations": here})

    # 未挂上的引用并入前一条论断；若还没有论断，单独成条
    for index, citation in enumerate(citations):
        if index in assigned:
            continue
        if claims:
            claims[-1]["citations"].append(citation)
        else:
            claims.append({"text": citation["raw"], "span": citation["span"], "citations": [citation]})
    return claims


def _ids_equal(left, right) -> bool:
    if left is None or right is None:
        return False
    return _as_chunk_id(left) == _as_chunk_id(right)


def _source_file_matches(cited: str | None, hit: dict) -> bool:
    if not cited:
        return False
    candidates = [
        hit.get("source_file"),
        (hit.get("source") or {}).get("source_file"),
        (hit.get("source") or {}).get("source_path"),
    ]
    cited_base = _basename(cited)
    cited_norm = cited.replace("\\", "/")
    for item in candidates:
        if not item:
            continue
        norm = str(item).replace("\\", "/")
        if cited_norm == norm or cited_base == _basename(item):
            return True
    return False


def find_hit_for_citation(citation: dict, hits: list[dict]) -> dict | None:
    if citation.get("ref_index") is not None:
        index = citation["ref_index"] - 1
        if 0 <= index < len(hits):
            return hits[index]
        return None
    matches = list(hits)
    if citation.get("chunk_key"):
        key = citation["chunk_key"].lower()
        matches = [h for h in matches if (h.get("chunk_key") or "").lower() == key]
    if citation.get("chunk_id") is not None:
        matches = [h for h in matches if _ids_equal(citation["chunk_id"], h.get("chunk_id"))]
    if citation.get("source_file"):
        matches = [h for h in matches if _source_file_matches(citation["source_file"], h)]
    return matches[0] if len(matches) == 1 or (matches and not citation.get("chunk_key") and citation.get("chunk_id") is not None) else (matches[0] if matches else None)


def citation_validity(citation: dict, hits: list[dict]) -> tuple[bool, str | None, dict | None]:
    hit = find_hit_for_citation(citation, hits)
    if hit is not None:
        return True, None, hit
    return False, "citation not in retrieved chunks", None


def _numbers_in(text: str) -> list[float]:
    values = []
    for match in _NUMBER_RE.findall(text or ""):
        try:
            values.append(float(match))
        except ValueError:
            continue
    return values


def _number_in_text(text: str, value: float) -> bool:
    target = float(value)
    for found in _numbers_in(text):
        if abs(found - target) <= SUPPORT_NUMBER_ABS_TOL:
            return True
    return False


def _content_tokens(text: str) -> list[str]:
    tokens = []
    for token in tokenize(text or ""):
        if token in _STOPWORDS or len(token) < 2:
            continue
        tokens.append(token)
    return tokens


def strip_citation_marks(text: str) -> str:
    return _REF_RE.sub("", _CITATION_RE.sub("", text or "")).strip()


def claim_supported_by_chunk(claim: str, chunk_text: str) -> tuple[bool | None, list[str], dict]:
    bare = strip_citation_marks(claim)
    numbers = _numbers_in(bare)
    tokens = _content_tokens(bare)
    detail = {"numbers": numbers, "token_coverage": None, "content_token_count": len(tokens)}
    if not numbers and not tokens:
        return None, ["empty claim"], detail

    reasons: list[str] = []
    for number in numbers:
        if not _number_in_text(chunk_text or "", number):
            reasons.append(f"missing number {number}")

    if tokens:
        chunk_tokens = set(_content_tokens(chunk_text or ""))
        covered = sum(1 for token in tokens if token in chunk_tokens)
        coverage = covered / len(tokens)
        detail["token_coverage"] = coverage
        if coverage < SUPPORT_TOKEN_COVERAGE:
            reasons.append(
                f"token coverage {coverage:.2f} < {SUPPORT_TOKEN_COVERAGE}"
            )
    return (not reasons), reasons, detail


def _normalize_retrieved_hits(retrieved_hits) -> list[dict]:
    if not retrieved_hits:
        return []
    if (
        isinstance(retrieved_hits, list)
        and isinstance(retrieved_hits[0], dict)
        and "text" in retrieved_hits[0]
        and ("chunk_id" in retrieved_hits[0] or "source" in retrieved_hits[0])
    ):
        return list(retrieved_hits)
    return extract_retrieved_hits(retrieved_hits)


def evaluate_answer_citations(answer: str | None, retrieved_hits) -> dict:
    """检查终结回答中的引用。返回互相独立的 validity 与 support 统计。"""
    hits = _normalize_retrieved_hits(retrieved_hits)

    claims = split_claim_citations(answer or "")
    validity_items: list[dict] = []
    support_items: list[dict] = []

    for claim in claims:
        for citation in claim["citations"]:
            valid, reason, hit = citation_validity(citation, hits)
            validity_items.append({
                "raw": citation.get("raw"),
                "valid": valid,
                "reason": reason,
                "chunk_id": citation.get("chunk_id"),
                "chunk_key": citation.get("chunk_key"),
                "source_file": citation.get("source_file"),
                "ref_index": citation.get("ref_index"),
            })
            if not valid:
                continue
            supported, reasons, detail = claim_supported_by_chunk(claim["text"], hit.get("text") if hit else "")
            if supported is None:
                support_items.append({
                    "raw": citation.get("raw"),
                    "supported": None,
                    "applicable": False,
                    "reasons": reasons,
                    "chunk_id": (hit or {}).get("chunk_id"),
                    **detail,
                })
                continue
            support_items.append({
                "raw": citation.get("raw"),
                "supported": bool(supported),
                "applicable": True,
                "reasons": reasons,
                "chunk_id": (hit or {}).get("chunk_id"),
                **detail,
            })

    v_total = len(validity_items)
    v_valid = sum(1 for item in validity_items if item["valid"])
    s_applicable = [item for item in support_items if item.get("applicable")]
    s_total = len(s_applicable)
    s_ok = sum(1 for item in s_applicable if item["supported"])

    return {
        "validity": {
            "total": v_total,
            "valid": v_valid,
            "rate": (v_valid / v_total) if v_total else None,
            "items": validity_items,
        },
        "support": {
            "total": s_total,
            "supported": s_ok,
            "rate": (s_ok / s_total) if s_total else None,
            "items": support_items,
        },
        "retrieved_count": len(hits),
    }


def empty_citation_metrics() -> dict:
    return {
        "validity": {"total": 0, "valid": 0, "rate": None, "items": []},
        "support": {"total": 0, "supported": 0, "rate": None, "items": []},
        "retrieved_count": 0,
    }
