import hashlib
import json
import math
import re
from collections import Counter
from typing import Callable, Sequence

from config import RAG_SEARCH_METHODS, get_settings
from llm_service import get_client, ask_llm


class EmbeddingError(ValueError):
    """Embedding 服务返回了空向量、非数字或 NaN/Inf 等异常结果。"""


def load_document(path):
    with open(path,"r",encoding="utf-8") as f:
        text=f.read()
    return text


def split_text(text,size=200,overlap=50, return_offsets=False):
    """按字符滑动窗口切分：窗口 size，相邻块重叠 overlap。

    参数要求 size > 0 且 0 <= overlap < size（否则步长 <= 0，原实现会报错或死循环）。
    空文本 / 纯空白文本返回 []。当某一块已经覆盖到文本末尾就停止，
    不再产生“完全包含在上一块里”的尾部碎片。
    return_offsets=True 时返回 (chunk, char_start, char_end)，供建索引时写入来源位置。
    """
    if not isinstance(size, int) or not isinstance(overlap, int):
        raise TypeError("size 和 overlap 必须是整数")
    if size <= 0:
        raise ValueError("size 必须大于 0")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap 必须满足 0 <= overlap < size")
    if not text or not text.strip():
        return []
    chunks=[]
    for i in range (0,len(text),size-overlap):
        piece = text[i:i+size]
        if return_offsets:
            chunks.append((piece, i, min(len(text), i + size)))
        else:
            chunks.append(piece)
        if i + size >= len(text):
            break
    return chunks


def chunk_key(text: str) -> str:
    """基于内容的稳定 ID（同样的文本永远得到同样的 key），用于替代易变的序号 ID。"""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


# 允许写入索引第 4 项、并在检索结果中露出的来源字段。
# 只使用仓库里真实存在或建索引时显式提供的信息，不虚构文件名或页码。
SOURCE_METADATA_FIELDS = (
    "source_file", "source_path", "title", "section", "page", "part",
    "char_start", "char_end", "experiment_id",
)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def _clean_source_fields(data) -> dict:
    if not isinstance(data, dict):
        return {}
    out = {}
    for key in SOURCE_METADATA_FIELDS:
        value = data.get(key)
        if value is None or value == "":
            continue
        out[key] = value
    return out


def extract_markdown_headings(text: str) -> list[tuple[int, str]]:
    """从块文本中抽出 Markdown 标题，返回 [(级别, 标题), ...]。"""
    found = []
    for match in _HEADING_RE.finditer(text or ""):
        title = match.group(2).strip()
        if title:
            found.append((len(match.group(1)), title))
    return found


def source_metadata_for_item(item, inferred: dict | None = None) -> dict:
    """从一条索引记录构造可溯源元数据。

    索引项为 (text, chunk_id, embedding) 或 (text, chunk_id, embedding, source_dict)。
    始终提供 chunk_id、chunk_key；其它字段仅在第 4 项里已有，或能从块内/语料标题推断时才写入。
    已存储字段优先于推断值。不凭空添加 source_file。
    """
    text, chunk_id = item[0], item[1]
    stored = _clean_source_fields(item[3] if len(item) > 3 else None)
    meta = {"chunk_id": chunk_id, "chunk_key": chunk_key(text) if isinstance(text, str) else None}
    meta.update(stored)
    inherited = inferred.get(chunk_id) if inferred else None
    headings = extract_markdown_headings(text if isinstance(text, str) else "")
    if "title" not in meta:
        if inherited and inherited.get("title"):
            meta["title"] = inherited["title"]
        elif headings:
            # 本块若有一级标题用它做 title，否则用本块第一条标题
            level1 = [title for level, title in headings if level == 1]
            meta["title"] = level1[0] if level1 else headings[0][1]
    if "section" not in meta:
        if headings:
            meta["section"] = headings[-1][1]
        elif inherited and inherited.get("section"):
            meta["section"] = inherited["section"]
    return {k: v for k, v in meta.items() if v is not None and v != ""}


def infer_index_sources(chunk_index) -> dict:
    """按索引顺序把最近一次出现的文档标题（#）和章节标题（#/##/...）向后继承。

    推断只来自块文本里已有的 Markdown 标题，不发明来源文件。
    """
    inferred: dict = {}
    title = None
    section = None
    for item in chunk_index or []:
        cid = item[1]
        headings = extract_markdown_headings(item[0] if item else "")
        for level, heading in headings:
            section = heading
            if level == 1:
                title = heading
        inferred[cid] = {"title": title, "section": section}
    return inferred


def attach_source_metadata(hits, chunk_index=None) -> list[dict]:
    """给检索命中补上来源元数据。search_chunks / BM25 / hybrid 的三元组都可以用。"""
    inferred = infer_index_sources(chunk_index) if chunk_index else {}
    lookup = {}
    if chunk_index:
        lookup = {item[1]: source_metadata_for_item(item, inferred) for item in chunk_index}
    out = []
    for hit in hits or []:
        if isinstance(hit, dict):
            text = hit.get("text") if hit.get("text") is not None else hit.get("chunk")
            score = hit.get("score")
            cid = hit.get("chunk_id")
        else:
            text, score, cid = hit[0], hit[1], hit[2]
        source = dict(lookup.get(cid) or source_metadata_for_item((text, cid, None), inferred))
        out.append({
            "chunk_id": cid,
            "chunk_key": source.get("chunk_key") or (chunk_key(text) if isinstance(text, str) and text else None),
            "score": score,
            "text": text,
            "source": source,
        })
    return out


def format_knowledge_hits(hits, chunk_index=None) -> dict:
    """Agent 工具输出形态：带溯源字段的 hits 列表。"""
    return {"hits": attach_source_metadata(hits, chunk_index)}


def validate_embedding(vector, expected_dim: int | None = None) -> list[float]:
    if not isinstance(vector, (list, tuple)) or len(vector) == 0:
        raise EmbeddingError("Embedding 结果为空或不是列表")
    cleaned = []
    for x in vector:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise EmbeddingError(f"Embedding 中包含非法数值: {x!r}")
        cleaned.append(float(x))
    if expected_dim is not None and len(cleaned) != expected_dim:
        raise EmbeddingError(f"Embedding 维度为 {len(cleaned)}，期望 {expected_dim}")
    return cleaned


def build_chunk_index(chunks: list, embed_fn: Callable[[str], list[float]] | None = None,
                      *, source=None, origins=None):
    """构建 (text, chunk_id, embedding[, source]) 索引。

    默认仍返回三元组，兼容已有索引。传入 source（整篇文档共享）或 origins（按块）
    时，把已提供的来源字段写入可选的第 4 项。chunks 也可以是 (text, char_start, char_end)
    或 (text, origin_dict)。空块会被跳过，chunk_id 仍使用输入序号。
    """
    embed_fn = embed_fn or get_embedding
    shared = _clean_source_fields(source)
    result=[]
    dim = None
    for i, chunk in enumerate(chunks):
        origin = {}
        text = chunk
        if isinstance(chunk, (tuple, list)) and chunk and not isinstance(chunk, (str, bytes)):
            text = chunk[0]
            if len(chunk) >= 3 and isinstance(chunk[1], int) and isinstance(chunk[2], int):
                origin = {"char_start": chunk[1], "char_end": chunk[2]}
            elif len(chunk) >= 2 and isinstance(chunk[1], dict):
                origin = _clean_source_fields(chunk[1])
        if not text or not str(text).strip():
            continue  # 空块没有检索意义
        embedding_vector = validate_embedding(embed_fn(text), dim)
        dim = len(embedding_vector)
        meta = dict(shared)
        if origins and i < len(origins):
            meta.update(_clean_source_fields(origins[i]))
        meta.update(origin)
        if meta:
            result.append((text, i, embedding_vector, meta))
        else:
            result.append((text, i, embedding_vector))
    return result


def get_embedding(text:str)-> list[float]:
    if not text or not text.strip():
        raise ValueError("不能为空文本生成 Embedding")
    response=get_client().embeddings.create(model=get_settings().embedding_model,input=text)
    if not response.data:
        raise EmbeddingError("Embedding 服务没有返回数据")
    return validate_embedding(response.data[0].embedding)


def cosine_similarity(a:list[float],b:list[float])-> float:
    if len(a) != len(b):
        raise ValueError(f"向量维度不一致: {len(a)} != {len(b)}")
    dot=sum(x * y for x,y in zip(a,b))
    norm_a=math.sqrt(sum(x*x for x in a))
    norm_b=math.sqrt(sum(y*y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0  # 零向量与任何向量都不相似，避免除以 0
    return dot/(norm_a*norm_b)


def _check_top_k(top_k) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k 必须是正整数")
    return top_k


def search_chunks(question:str,chunk_index,top_k=3, query_vector: list[float] | None = None):
    """Dense 检索：返回 [(chunk, score, chunk_id), ...]，按相似度降序，最多 top_k 条。

    query_vector 可以由调用方传入（离线评测 / 测试），否则调用 Embedding 服务。
    """
    top_k = _check_top_k(top_k)
    if not chunk_index:
        return []
    if query_vector is None:
        query_vector = get_embedding(question)
    else:
        query_vector = validate_embedding(query_vector)
    result=[]
    for item in chunk_index:
        # 兼容三元组与带可选来源字典的四元组
        chunk, i, embedding_vector = item[0], item[1], item[2]
        score = cosine_similarity(query_vector, embedding_vector)
        result.append((chunk,score,i))
    result.sort(key=lambda x:x[1],reverse=True)
    return result[:top_k]


# ---------------------------- BM25（纯 Python，无新依赖） ----------------------------
_WORD = re.compile(r"[a-z0-9_.]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """英文/数字按单词，中文按字的二元组（bigram），单字中文也保留。

    中文没有空格分词；不引入 jieba 的前提下，bigram 是 BM25 常用的简单做法。
    """
    tokens = []
    for piece in _WORD.findall(text.lower()):
        if re.match(r"[\u4e00-\u9fff]", piece):
            if len(piece) == 1:
                tokens.append(piece)
            else:
                tokens.extend(piece[i:i + 2] for i in range(len(piece) - 1))
        else:
            tokens.append(piece)
    return tokens


class BM25Index:
    """Okapi BM25：score(q, d) = Σ_t IDF(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1-b+b*|d|/avgdl))
    其中 IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))。
    """

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [Counter(tokenize(t)) for t in texts]
        self.doc_len = [sum(c.values()) for c in self.doc_tokens]
        self.n = len(texts)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        df = Counter()
        for c in self.doc_tokens:
            df.update(c.keys())
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q_terms = tokenize(query)
        out = []
        for counts, length in zip(self.doc_tokens, self.doc_len):
            s = 0.0
            for t in q_terms:
                tf = counts.get(t, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * length / (self.avgdl or 1))
                s += self.idf[t] * tf * (self.k1 + 1) / denom
            out.append(s)
        return out


_bm25_cache: dict[int, tuple[int, BM25Index]] = {}


def _get_bm25(chunk_index) -> BM25Index:
    key = id(chunk_index)
    cached = _bm25_cache.get(key)
    if cached is None or cached[0] != len(chunk_index):
        cached = (len(chunk_index), BM25Index([c[0] for c in chunk_index]))
        _bm25_cache[key] = cached
    return cached[1]


def search_chunks_bm25(question: str, chunk_index, top_k=3):
    """关键词检索：返回格式与 search_chunks 相同。得分为 0 的块不返回。"""
    top_k = _check_top_k(top_k)
    if not chunk_index:
        return []
    scores = _get_bm25(chunk_index).scores(question)
    result = [(c[0], s, c[1]) for c, s in zip(chunk_index, scores) if s > 0]
    result.sort(key=lambda x: x[1], reverse=True)
    return result[:top_k]


def rrf_fuse(ranked_lists: Sequence[Sequence], k: int = 60) -> list[tuple]:
    """Reciprocal Rank Fusion：RRF(d) = Σ_r 1 / (k + rank_r(d))，rank 从 1 开始。

    只看名次不看原始分数，因此余弦相似度和 BM25 分数尺度不同也能直接融合。
    每个列表元素为 (chunk, score, chunk_id)；返回 (chunk, rrf_score, chunk_id) 降序。
    """
    fused: dict = {}
    texts: dict = {}
    for ranked in ranked_lists:
        for rank, (chunk, _score, cid) in enumerate(ranked, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            texts[cid] = chunk
    out = [(texts[cid], score, cid) for cid, score in fused.items()]
    out.sort(key=lambda x: x[1], reverse=True)
    return out


def search_chunks_hybrid(question: str, chunk_index, top_k=3, query_vector=None,
                         candidate_k: int = 20, rrf_k: int = 60):
    """Dense + BM25 各取 candidate_k 个候选，用 RRF 融合后取 top_k。"""
    top_k = _check_top_k(top_k)
    if not chunk_index:
        return []
    candidate_k = max(candidate_k, top_k)
    dense = search_chunks(question, chunk_index, candidate_k, query_vector=query_vector)
    sparse = search_chunks_bm25(question, chunk_index, candidate_k)
    return rrf_fuse([dense, sparse], k=rrf_k)[:top_k]


def normalize_search_method(method: str) -> str:
    if not isinstance(method, str) or not method.strip():
        raise ValueError(
            f"检索方法必须是 {', '.join(RAG_SEARCH_METHODS)} 之一，当前值为 {method!r}"
        )
    value = method.strip().lower()
    if value not in RAG_SEARCH_METHODS:
        raise ValueError(
            f"检索方法必须是 {', '.join(RAG_SEARCH_METHODS)} 之一，当前值为 {method!r}"
        )
    return value


def search_by_method(
    method: str,
    question: str,
    chunk_index,
    top_k=3,
    query_vector=None,
    candidate_k: int = 20,
    rrf_k: int = 60,
):
    """按方法分发到已有的 Dense / BM25 / Hybrid 实现，不重新实现检索。

    bm25 不生成 Embedding；dense / hybrid 在未传入 query_vector 时各只调用一次 Embedding。
    """
    method = normalize_search_method(method)
    if method == "bm25":
        return search_chunks_bm25(question, chunk_index, top_k)
    if method == "dense":
        return search_chunks(question, chunk_index, top_k, query_vector=query_vector)
    return search_chunks_hybrid(
        question, chunk_index, top_k, query_vector=query_vector,
        candidate_k=candidate_k, rrf_k=rrf_k,
    )


def answer_chunks(question:str,chunk_index)->str:
    search_result=search_chunks(question,chunk_index)
    if not search_result:
        return "知识库中没有检索到相关资料，无法回答。"
    # 原实现固定取 [0][1][2]，检索结果不足 3 条时会 IndexError
    references = "\n".join(
        f"    参考资料{i}:{chunk}" for i, (chunk, _score, _cid) in enumerate(search_result, start=1)
    )
    prompt=f"""
    问题是:{question}
{references}
    请回答问题
    只能使用参考资料中明确出现的信息回答。

不得补充参考资料中没有提供的实验结果、文献结论、
统计显著性、物理机制或数值。

如果参考资料只能提出一种可能性，而不能证明原因，
必须明确写“参考资料不足以确定原因”。

回答中的每个主要结论请注明来自哪一个参考资料。
    """
    ask_result=ask_llm(prompt)
    return ask_result


def save_chunk_index(chunk_index, path):
    with open(path,"w",encoding="utf-8") as f:
        json.dump(chunk_index,f,ensure_ascii=False)


def load_chunk_index(path):
    with open(path,"r",encoding="utf-8") as f:
        data=json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"知识索引格式错误: {path}")
    dims = {len(item[2]) for item in data}
    if len(dims) > 1:
        raise ValueError(f"知识索引中的向量维度不一致: {sorted(dims)}")
    # 允许可选第 4 项来源字典；旧的三元组索引仍可直接使用。
    return data

if __name__ == "__main__":
    #text = load_document("C:\\Users\\Administrator\\Desktop\\DFB说明.txt")
    #chunk_index=build_chunk_index(split_text(text))
    #save_chunk_index(chunk_index,"./data/chunk_index.json")

    #tem_data=load_chunk_index("./data/chunk_index.json")
    #result=answer_chunks("在 DFB 激光储备计算中，IQ Readout 和 Intensity Readout 有什么区别？当 Nv=250 时，两者的状态维度分别是多少",tem_data)
    #print(result)

    if __name__ == "__main__":
        chunk_index = load_chunk_index("./data/chunk_index.json")

    question = "ResearchPilot 的科研资料中，Ridge Regression 的正则化参数 lambda 是如何选择的？为什么不直接用测试集选择 lambda？"

    results = search_chunks(question, chunk_index, top_k=3)

    for chunk, score, chunk_id in results:
        print(f"\nChunk ID: {chunk_id}")
        print(f"相似度: {score:.4f}")
        print(chunk)
        print("-" * 50)


