"""Aggressive Turnitin-style multi-source plagiarism & patchwriting detection engine.

Sources:
- Live Web Search (DuckDuckGo via ddgs + full-page fetch)
- Wikipedia (MediaWiki API full extracts)
- Academic Publications (OpenAlex, CrossRef, arXiv)
- Local Reference Corpus (PDF / DOCX / TXT / MD files in corpus/)

Matching tiers:
1. Verbatim / Near-Exact word k-gram shingle spans
2. Fuzzy sequence alignment (difflib SequenceMatcher)
3. Aggressive Mosaic / Patchwriting detection (TF-IDF word + char 4-gram cosine + rare content-word Jaccard)
"""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ai_detector import SentenceSpan, split_sentences_with_offsets
from extractor import extract_document

# Turnitin-inspired distinct source highlight palette
SOURCE_COLORS = [
    "#E11D48",  # Crimson
    "#9333EA",  # Purple
    "#0284C7",  # Ocean Blue
    "#D97706",  # Amber
    "#059669",  # Emerald
    "#EA580C",  # Orange
    "#4F46E5",  # Indigo
    "#BE185D",  # Magenta
    "#0D9488",  # Teal
    "#65A30D",  # Olive
    "#7C3AED",  # Violet
    "#DC2626",  # Red
]

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "up", "about", "into", "over", "after", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "shall", "should", "can", "could", "may", "might", "must", "that", "this", "these",
    "those", "it", "its", "they", "them", "their", "we", "us", "our", "you", "your",
    "he", "him", "his", "she", "her", "i", "me", "my", "as", "if", "than", "then",
    "so", "such", "not", "no", "nor", "only", "own", "same", "too", "very", "just",
    "also", "more", "most", "other", "some", "any", "all", "each", "both", "few",
    "which", "who", "whom", "what", "when", "where", "why", "how", "there", "here",
    "while", "during", "through", "between", "under", "again", "further", "once",
}

USER_AGENT = "NaqviCheck/2.0 (Local Research Integrity Checker; mailto:local@example.org)"

# In-memory cache for parsed local corpus files keyed by (path, mtime, size)
_CORPUS_CACHE: dict[tuple[str, float, int], str] = {}
PAPER_CACHE_DIR = Path(__file__).resolve().parent / ".paper_cache"
PAPER_CACHE_DIR.mkdir(exist_ok=True)


@dataclass
class CandidateSource:
    source_key: str
    title: str
    url: str
    category: str  # "Internet" | "Publications" | "Local Corpus"
    text: str
    provider: str  # "Web" | "Wikipedia" | "OpenAlex" | "CrossRef" | "arXiv" | "SemanticScholar" | "Local"
    pdf_url: str = ""
    full_text_loaded: bool = False


@dataclass
class MatchSpan:
    start: int
    end: int
    source_key: str
    match_type: str  # "exact" | "near_exact" | "paraphrase"
    similarity: float
    matched_text: str
    source_excerpt: str
    word_count: int


def _norm_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _light_stem(word: str) -> str:
    """Lightweight suffix stripper so morphological paraphrases ('navigating' vs 'navigation') match."""
    if len(word) <= 5:
        return word
    for suf in ("ation", "ition", "ment", "ness", "ings", "ing", "ized", "ised", "izes", "ises", "able", "ible", "ally", "ious", "eous", "ive", "ity", "ies", "ied", "ed", "es", "ly", "er", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[:-len(suf)]
    return word


def _content_words(text: str) -> set[str]:
    return {_light_stem(w) for w in _norm_tokens(text) if len(w) >= 4 and w not in STOPWORDS}


def _find_excluded_ranges(
    text: str,
    *,
    exclude_quotes: bool,
    exclude_bibliography: bool,
) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    if exclude_quotes:
        for m in re.finditer(r'"[^"\n]{8,}"|\u201c[^\u201d\n]{8,}\u201d', text):
            ranges.append((m.start(), m.end()))
    if exclude_bibliography and len(text) > 300:
        # Look for a standalone References/Bibliography heading in the latter 65% of the document
        search_from = int(len(text) * 0.35)
        m = re.search(
            r"(?im)^\s*(?:references|bibliography|works cited|sources cited)\s*:?\s*$",
            text[search_from:],
        )
        if m:
            ranges.append((search_from + m.start(), len(text)))
    return ranges


def _is_excluded(start: int, end: int, excluded: list[tuple[int, int]]) -> bool:
    mid = (start + end) // 2
    for es, ee in excluded:
        if es <= mid <= ee:
            return True
    return False


def _select_search_queries(
    sentences: list[SentenceSpan],
    excluded: list[tuple[int, int]],
    max_queries: int = 8,
) -> list[str]:
    """Select distinctive, evenly distributed search phrases across the entire document."""
    eligible = [
        s for s in sentences
        if s.word_count >= 7 and not _is_excluded(s.start, s.end, excluded)
    ]
    if not eligible:
        eligible = [s for s in sentences if s.word_count >= 4]
    if not eligible:
        return []

    # Score each sentence by rare/long content word richness
    scored: list[tuple[int, float, SentenceSpan]] = []
    for idx, s in enumerate(eligible):
        cw = _content_words(s.text)
        richness = sum(min(len(w), 12) for w in cw) / max(s.word_count, 1)
        scored.append((idx, richness, s))

    # Divide document into buckets so beginning, middle, and end are all scanned
    n_buckets = min(max_queries, len(eligible))
    bucket_size = len(eligible) / n_buckets
    chosen: list[SentenceSpan] = []
    for b in range(n_buckets):
        lo = int(b * bucket_size)
        hi = max(lo + 1, int((b + 1) * bucket_size))
        best = max(scored[lo:hi], key=lambda item: item[1])[2]
        chosen.append(best)

    queries: list[str] = []
    seen_q: set[str] = set()
    for s in chosen:
        words = re.findall(r"[A-Za-z0-9'-]+", s.text)
        if len(words) > 9:
            # Prefer an 8-word window weighted toward proper nouns, numbers, and distinctive words
            # Always evaluate the sentence lead (index 0) with a bonus since titles/subjects appear early
            best_w = words[:8]
            best_sc = -1.0
            for i in range(0, len(words) - 7):
                win = words[i:i + 8]
                sc = 0.0
                for idx_w, w in enumerate(win):
                    wl = w.lower()
                    if wl not in STOPWORDS:
                        sc += min(len(w), 11)
                    if w[0].isupper() and (i + idx_w) > 0:
                        sc += 8.0
                    if any(ch.isdigit() for ch in w):
                        sc += 6.0
                if i == 0:
                    sc += 12.0  # Lead phrase bonus (titles, definitions, named concepts)
                if sc > best_sc:
                    best_sc = sc
                    best_w = win
            q = " ".join(best_w)
        else:
            q = " ".join(words)
        q_key = q.lower()
        if q_key not in seen_q and len(q) >= 18:
            seen_q.add(q_key)
            queries.append(q)
    return queries


def _reconstruct_openalex_abstract(inv_index: dict[str, list[int]] | None) -> str:
    if not inv_index:
        return ""
    max_pos = 0
    for positions in inv_index.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    arr = [""] * (max_pos + 1)
    for word, positions in inv_index.items():
        for p in positions:
            if 0 <= p < len(arr):
                arr[p] = word
    return " ".join(w for w in arr if w)


async def _search_wikipedia(client: httpx.AsyncClient, queries: list[str]) -> list[CandidateSource]:
    sources: dict[str, CandidateSource] = {}
    titles_to_fetch: list[str] = []

    async def query_wiki(q: str) -> None:
        # Keep the raw 6-8 word query so proper-noun titles ("Attention Is All You Need") stay intact
        kw = " ".join(re.findall(r"[A-Za-z0-9'-]+", q)[:7])
        if not kw:
            return
        try:
            r = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": kw,
                    "srlimit": 3,
                    "format": "json",
                },
                timeout=8.0,
            )
            if r.status_code == 200:
                for item in r.json().get("query", {}).get("search", []):
                    title = item.get("title")
                    if title and title not in titles_to_fetch:
                        titles_to_fetch.append(title)
        except Exception:
            pass

    await asyncio.gather(*(query_wiki(q) for q in queries[:6]))

    # Batch-fetch full plain-text extracts for up to 8 unique Wikipedia articles
    for i in range(0, min(len(titles_to_fetch), 8), 4):
        batch = titles_to_fetch[i:i + 4]
        try:
            r = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "prop": "extracts|info",
                    "inprop": "url",
                    "explaintext": 1,
                    "exchars": 12000,
                    "titles": "|".join(batch),
                    "format": "json",
                },
                timeout=10.0,
            )
            if r.status_code == 200:
                pages = r.json().get("query", {}).get("pages", {})
                for page in pages.values():
                    extract = (page.get("extract") or "").strip()
                    title = page.get("title") or "Wikipedia Article"
                    url = page.get("fullurl") or f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
                    if len(extract) >= 120:
                        sources[url] = CandidateSource(
                            source_key=url,
                            title=f"{title} — Wikipedia",
                            url=url,
                            category="Internet",
                            text=extract,
                            provider="Wikipedia",
                        )
        except Exception:
            pass

    return list(sources.values())


async def _search_openalex(client: httpx.AsyncClient, queries: list[str]) -> list[CandidateSource]:
    sources: dict[str, CandidateSource] = {}

    async def query_oa(q: str) -> None:
        try:
            r = await client.get(
                "https://api.openalex.org/works",
                params={"search": q, "per-page": 3, "select": "id,title,doi,publication_year,abstract_inverted_index,best_oa_location"},
                timeout=9.0,
            )
            if r.status_code != 200:
                return
            for w in r.json().get("results", []):
                title = (w.get("title") or "").strip()
                abstract = _reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
                combined = f"{title}. {abstract}".strip()
                if len(combined) < 80:
                    continue
                url = w.get("doi") or w.get("id") or ""
                if not url:
                    continue
                oa_loc = w.get("best_oa_location") or {}
                pdf_url = oa_loc.get("pdf_url") or ""
                yr = w.get("publication_year")
                display = f"{title} ({yr})" if yr else title
                sources[url] = CandidateSource(
                    source_key=url,
                    title=display[:140],
                    url=url,
                    category="Publications",
                    text=combined,
                    provider="OpenAlex",
                    pdf_url=pdf_url,
                )
        except Exception:
            pass

    await asyncio.gather(*(query_oa(q) for q in queries[:6]))
    return list(sources.values())


async def _search_crossref(client: httpx.AsyncClient, queries: list[str]) -> list[CandidateSource]:
    sources: dict[str, CandidateSource] = {}

    async def query_cr(q: str) -> None:
        try:
            r = await client.get(
                "https://api.crossref.org/works",
                params={"query.bibliographic": q, "rows": 3, "select": "DOI,title,abstract,URL"},
                timeout=9.0,
            )
            if r.status_code != 200:
                return
            for item in r.json().get("message", {}).get("items", []):
                titles = item.get("title") or []
                title = titles[0] if titles else ""
                abstract = re.sub(r"<[^>]+>", " ", item.get("abstract") or "")
                abstract = re.sub(r"\s+", " ", abstract).strip()
                combined = f"{title}. {abstract}".strip()
                if len(combined) < 80:
                    continue
                doi = item.get("DOI") or ""
                url = item.get("URL") or (f"https://doi.org/{doi}" if doi else "")
                if not url:
                    continue
                sources[url] = CandidateSource(
                    source_key=url,
                    title=(title or doi)[:140],
                    url=url,
                    category="Publications",
                    text=combined,
                    provider="CrossRef",
                )
        except Exception:
            pass

    await asyncio.gather(*(query_cr(q) for q in queries[:4]))
    return list(sources.values())


async def _search_arxiv(client: httpx.AsyncClient, queries: list[str]) -> list[CandidateSource]:
    sources: dict[str, CandidateSource] = {}
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    async def query_ax(q: str) -> None:
        kw = " ".join([w for w in re.findall(r"[A-Za-z0-9]+", q) if w.lower() not in STOPWORDS][:6])
        if not kw:
            return
        try:
            r = await client.get(
                "https://export.arxiv.org/api/query",
                params={"search_query": f"all:{kw}", "max_results": 3},
                timeout=9.0,
            )
            if r.status_code != 200:
                return
            root = ET.fromstring(r.text)
            for entry in root.findall("atom:entry", ns):
                title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
                summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()
                url = (entry.findtext("atom:id", "", ns) or "").strip()
                combined = f"{title}. {summary}".strip()
                if url and len(combined) >= 80:
                    pdf_url = url.replace("/abs/", "/pdf/") + ".pdf" if "/abs/" in url else ""
                    sources[url] = CandidateSource(
                        source_key=url,
                        title=f"[arXiv] {title}"[:140],
                        url=url,
                        category="Publications",
                        text=combined,
                        provider="arXiv",
                        pdf_url=pdf_url,
                    )
        except Exception:
            pass

    await asyncio.gather(*(query_ax(q) for q in queries[:5]))
    return list(sources.values())


async def _search_semantic_scholar(client: httpx.AsyncClient, queries: list[str]) -> list[CandidateSource]:
    """Query Semantic Scholar Graph API for CS/Robotics papers & Open-Access PDF links."""
    sources: dict[str, CandidateSource] = {}

    async def query_s2(q: str) -> None:
        try:
            r = await client.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                params={"query": q, "limit": 3, "fields": "title,abstract,url,year,openAccessPdf"},
                timeout=8.0,
            )
            if r.status_code != 200:
                return
            for p in r.json().get("data", []):
                title = (p.get("title") or "").strip()
                abstract = (p.get("abstract") or "").strip()
                url = p.get("url") or ""
                combined = f"{title}. {abstract}".strip()
                if not url or len(combined) < 80:
                    continue
                pdf_url = (p.get("openAccessPdf") or {}).get("url") or ""
                yr = p.get("year")
                display = f"{title} ({yr})" if yr else title
                sources[url] = CandidateSource(
                    source_key=url,
                    title=display[:140],
                    url=url,
                    category="Publications",
                    text=combined,
                    provider="SemanticScholar",
                    pdf_url=pdf_url,
                )
        except Exception:
            pass

    await asyncio.gather(*(query_s2(q) for q in queries[:4]))
    return list(sources.values())


async def _enrich_top_open_access_pdfs(
    client: httpx.AsyncClient,
    doc_text: str,
    candidates: dict[str, CandidateSource],
    max_pdfs: int = 4,
) -> None:
    """Download & extract FULL-TEXT PDF body for the top overlapping open-access/arXiv papers (cached on disk)."""
    doc_cw = _content_words(doc_text)
    if not doc_cw:
        return

    oa_list = [s for s in candidates.values() if s.pdf_url and not s.full_text_loaded]
    if not oa_list:
        return

    # Rank OA papers by content-word overlap with submission so we fetch the most relevant full papers
    scored = []
    for s in oa_list:
        ov = len(doc_cw & _content_words(s.text))
        if ov >= 4:
            scored.append((ov, s))
    scored.sort(key=lambda x: -x[0])
    top_oa = [s for _, s in scored[:max_pdfs]]

    async def fetch_full_pdf(src: CandidateSource) -> None:
        key_hash = hashlib.md5(src.pdf_url.encode("utf-8")).hexdigest()[:16]
        cache_txt = PAPER_CACHE_DIR / f"{key_hash}.txt"
        if cache_txt.exists():
            try:
                body = cache_txt.read_text(encoding="utf-8", errors="ignore")
                if len(body) > len(src.text):
                    src.text = f"{src.text}\n\n{body[:45000]}"
                    src.full_text_loaded = True
                    src.provider = f"{src.provider} Full-PDF"
                return
            except Exception:
                pass
        try:
            r = await client.get(src.pdf_url, timeout=9.5, follow_redirects=True)
            if r.status_code != 200 or len(r.content) > 12_000_000 or not r.content.startswith(b"%PDF"):
                return
            extracted_doc = await asyncio.to_thread(
                extract_document, file_bytes=r.content, filename=f"{key_hash}.pdf"
            )
            body = extracted_doc.clean_text
            if len(body) > 300:
                cache_txt.write_text(body[:60000], encoding="utf-8")
                src.text = f"{src.text}\n\n{body[:45000]}"
                src.full_text_loaded = True
                src.provider = f"{src.provider} Full-PDF"
        except Exception:
            pass

    await asyncio.gather(*(fetch_full_pdf(s) for s in top_oa))


def _ddgs_sync_search(queries: list[str]) -> list[dict[str, str]]:
    """Run live web searches via ddgs (Bing primary + auto fallback) in a worker thread."""
    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    try:
        from ddgs import DDGS
    except ImportError:
        return results

    for q in queries[:6]:
        hits: list[dict[str, Any]] = []
        for backend in ("bing", "auto"):
            try:
                hits = list(DDGS().text(q, max_results=4, backend=backend))
                if hits:
                    break
            except Exception:
                continue
        for h in hits:
            url = h.get("href") or h.get("link") or ""
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            results.append({
                "url": url,
                "title": (h.get("title") or urlparse(url).netloc or "Web Source").strip(),
                "snippet": (h.get("body") or h.get("snippet") or "").strip(),
            })
    return results


async def _search_web(client: httpx.AsyncClient, queries: list[str]) -> list[CandidateSource]:
    raw_hits = await asyncio.to_thread(_ddgs_sync_search, queries)
    if not raw_hits:
        return []

    async def fetch_page(hit: dict[str, str]) -> CandidateSource | None:
        url = hit["url"]
        snippet = hit["snippet"]
        page_text = snippet
        # Skip binary downloads (pdf/doc/etc.) during lightweight HTML scrape
        if not re.search(r"\.(pdf|docx?|pptx?|zip|png|jpe?g)(\?|$)", url, re.IGNORECASE):
            try:
                r = await client.get(url, timeout=6.5, follow_redirects=True)
                ctype = r.headers.get("content-type", "").lower()
                if r.status_code == 200 and "html" in ctype and len(r.text) < 1_500_000:
                    soup = BeautifulSoup(r.text, "html.parser")
                    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "aside"]):
                        tag.decompose()
                    extracted = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
                    if len(extracted) > len(snippet):
                        page_text = f"{snippet}\n\n{extracted[:22000]}"
            except Exception:
                pass
        if len(page_text) < 40:
            return None
        domain = urlparse(url).netloc.replace("www.", "")
        title = hit["title"] or domain
        return CandidateSource(
            source_key=url,
            title=f"{title} ({domain})"[:140],
            url=url,
            category="Internet",
            text=page_text,
            provider="Web",
        )

    fetched = await asyncio.gather(*(fetch_page(h) for h in raw_hits[:10]))
    return [s for s in fetched if s is not None]


def load_local_corpus(corpus_dir: Path) -> list[CandidateSource]:
    """Load and cache all local reference documents (.pdf, .docx, .txt, .md)."""
    if not corpus_dir.exists():
        return []
    sources: list[CandidateSource] = []
    allowed = {".pdf", ".docx", ".txt", ".md", ".tex", ".latex"}
    for p in sorted(corpus_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in allowed:
            continue
        try:
            st = p.stat()
            cache_key = (str(p.resolve()), st.st_mtime, st.st_size)
            text = _CORPUS_CACHE.get(cache_key)
            if text is None:
                doc = extract_document(file_bytes=p.read_bytes(), filename=p.name)
                text = doc.clean_text
                _CORPUS_CACHE[cache_key] = text
            if len(text) >= 40:
                src_key = f"local://{p.name}"
                sources.append(CandidateSource(
                    source_key=src_key,
                    title=f"[Local Corpus] {p.name}",
                    url="",
                    category="Local Corpus",
                    text=text,
                    provider="Local",
                ))
        except Exception:
            continue
    return sources


def _match_source_against_sentences(
    sentences: list[SentenceSpan],
    excluded: list[tuple[int, int]],
    source: CandidateSource,
    *,
    min_match_words: int,
    aggressiveness: str,
) -> list[MatchSpan]:
    """Run 3-tier matching (exact shingle + fuzzy alignment + patchwriting TF-IDF/Jaccard)."""
    src_sents = split_sentences_with_offsets(source.text)
    if not src_sents:
        return []

    # Thresholds by aggressiveness
    if aggressiveness == "ultra_aggressive":
        shingle_k = max(4, min(min_match_words, 5))
        tfidf_thresh = 0.34
        jaccard_thresh = 0.36
        seq_thresh = 0.50
    elif aggressiveness == "strict":
        shingle_k = max(5, min(min_match_words, 6))
        tfidf_thresh = 0.44
        jaccard_thresh = 0.44
        seq_thresh = 0.58
    else:
        shingle_k = max(6, min(min_match_words, 8))
        tfidf_thresh = 0.56
        jaccard_thresh = 0.54
        seq_thresh = 0.68

    # Build source shingle index for fast verbatim / near-exact detection
    src_tokens = _norm_tokens(source.text)
    src_shingles: set[tuple[str, ...]] = set()
    if len(src_tokens) >= shingle_k:
        for i in range(len(src_tokens) - shingle_k + 1):
            src_shingles.add(tuple(src_tokens[i:i + shingle_k]))

    eligible_sents = [
        s for s in sentences
        if s.word_count >= min_match_words and not _is_excluded(s.start, s.end, excluded)
    ]
    if not eligible_sents:
        return []

    # Batch TF-IDF (word + char 4-gram) for fast patchwriting / paraphrase similarity
    all_texts = [s.text for s in eligible_sents] + [ss.text for ss in src_sents]
    try:
        vec_word = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
        mat_w = vec_word.fit_transform(all_texts)
        sim_word = cosine_similarity(mat_w[:len(eligible_sents)], mat_w[len(eligible_sents):])

        vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=1)
        mat_c = vec_char.fit_transform(all_texts)
        sim_char = cosine_similarity(mat_c[:len(eligible_sents)], mat_c[len(eligible_sents):])
        sim_combined = 0.62 * sim_word + 0.38 * sim_char
    except ValueError:
        return []

    src_cw_list = [_content_words(ss.text) for ss in src_sents]
    spans: list[MatchSpan] = []

    for i, s in enumerate(eligible_sents):
        s_toks = _norm_tokens(s.text)
        # 1. Check exact k-gram shingle hits inside the full source
        matched_shingle_positions = 0
        if len(s_toks) >= shingle_k and src_shingles:
            hit_flags = [False] * len(s_toks)
            for j in range(len(s_toks) - shingle_k + 1):
                if tuple(s_toks[j:j + shingle_k]) in src_shingles:
                    for k in range(j, j + shingle_k):
                        hit_flags[k] = True
            matched_shingle_positions = sum(hit_flags)
        shingle_ratio = matched_shingle_positions / max(len(s_toks), 1)

        # Find best matching source sentence from TF-IDF matrix
        row = sim_combined[i]
        best_j = int(row.argmax())
        best_tfidf = float(row[best_j])
        best_src_sent = src_sents[best_j]

        # 2. Content-word Jaccard overlap (catches synonym-swapped mosaic plagiarism)
        s_cw = _content_words(s.text)
        t_cw = src_cw_list[best_j]
        shared_cw = len(s_cw & t_cw)
        jaccard = shared_cw / max(len(s_cw | t_cw), 1)
        containment = shared_cw / max(min(len(s_cw), len(t_cw)), 1) if (s_cw and t_cw) else 0.0

        # 3. SequenceMatcher ratio for near-exact / minor-edit plagiarism
        seq_ratio = 0.0
        if best_tfidf >= 0.22 or shingle_ratio >= 0.25 or jaccard >= 0.28:
            seq_ratio = difflib.SequenceMatcher(
                None,
                " ".join(s_toks),
                " ".join(_norm_tokens(best_src_sent.text)),
            ).ratio()

        # Classify match tier
        match_type: str | None = None
        score = 0.0

        if matched_shingle_positions >= min_match_words and (shingle_ratio >= 0.55 or seq_ratio >= 0.78):
            match_type = "exact"
            score = max(shingle_ratio, seq_ratio, best_tfidf)
        elif (matched_shingle_positions >= min_match_words and shingle_ratio >= 0.30) or seq_ratio >= seq_thresh:
            match_type = "near_exact"
            score = max(seq_ratio, best_tfidf, shingle_ratio)
        elif (
            best_tfidf >= tfidf_thresh
            and shared_cw >= 3
            and (jaccard >= jaccard_thresh * 0.72 or containment >= 0.55)
        ) or (jaccard >= jaccard_thresh and shared_cw >= 4):
            match_type = "paraphrase"
            score = max(best_tfidf, jaccard, 0.5 * (best_tfidf + containment))

        if match_type is not None:
            spans.append(MatchSpan(
                start=s.start,
                end=s.end,
                source_key=source.source_key,
                match_type=match_type,
                similarity=round(min(0.999, score), 3),
                matched_text=s.text,
                source_excerpt=best_src_sent.text[:360],
                word_count=s.word_count,
            ))

    return spans


async def check_plagiarism(
    text: str,
    *,
    corpus_dir: Path,
    aggressiveness: str = "ultra_aggressive",
    enable_web: bool = True,
    enable_academic: bool = True,
    enable_local: bool = True,
    exclude_quotes: bool = False,
    exclude_bibliography: bool = True,
    min_match_words: int = 5,
) -> dict[str, Any]:
    """Run Turnitin-style plagiarism scan across web, academic databases, and local corpus."""
    sentences = split_sentences_with_offsets(text)
    if not sentences:
        return {
            "overall_similarity_percent": 0.0,
            "breakdown": {"internet_percent": 0.0, "publications_percent": 0.0, "local_corpus_percent": 0.0},
            "sources_scanned": 0,
            "queries_used": [],
            "sources": [],
            "spans": [],
        }

    excluded = _find_excluded_ranges(
        text,
        exclude_quotes=exclude_quotes,
        exclude_bibliography=exclude_bibliography,
    )
    qualifying_words = sum(
        s.word_count for s in sentences if not _is_excluded(s.start, s.end, excluded)
    )
    qualifying_words = max(qualifying_words, 1)

    base_q = 12 if len(sentences) >= 40 else (9 if aggressiveness == "ultra_aggressive" else 7)
    max_q = base_q if aggressiveness != "balanced" else min(6, base_q)
    queries = _select_search_queries(sentences, excluded, max_queries=max_q)

    # Gather all candidate sources concurrently
    candidates: dict[str, CandidateSource] = {}

    if enable_local:
        for src in load_local_corpus(corpus_dir):
            candidates[src.source_key] = src

    async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}) as client:
        tasks: list[Any] = []
        if enable_web and queries:
            tasks.append(_search_wikipedia(client, queries))
            tasks.append(_search_web(client, queries))
        if enable_academic and queries:
            tasks.append(_search_openalex(client, queries))
            tasks.append(_search_crossref(client, queries))
            tasks.append(_search_arxiv(client, queries))
            tasks.append(_search_semantic_scholar(client, queries))

        if tasks:
            batches = await asyncio.gather(*tasks, return_exceptions=True)
            for batch in batches:
                if isinstance(batch, list):
                    for src in batch:
                        if src.source_key not in candidates:
                            candidates[src.source_key] = src

        # Escalate top overlapping Open-Access / arXiv papers to FULL-TEXT PDF body scanning!
        if enable_academic and candidates:
            await _enrich_top_open_access_pdfs(client, text, candidates, max_pdfs=4)

    # Score every candidate source against the document
    all_candidate_list = list(candidates.values())
    all_raw_spans: list[MatchSpan] = []
    source_raw_spans: dict[str, list[MatchSpan]] = {}

    for src in all_candidate_list:
        matched = _match_source_against_sentences(
            sentences,
            excluded,
            src,
            min_match_words=min_match_words,
            aggressiveness=aggressiveness,
        )
        if matched:
            source_raw_spans[src.source_key] = matched
            all_raw_spans.extend(matched)

    # Resolve overlapping sentence spans: pick highest-confidence match per sentence
    # Priority: exact > near_exact > paraphrase, then higher similarity
    tier_prio = {"exact": 3, "near_exact": 2, "paraphrase": 1}
    best_per_span: dict[tuple[int, int], MatchSpan] = {}
    for sp in all_raw_spans:
        key = (sp.start, sp.end)
        prev = best_per_span.get(key)
        if prev is None or (tier_prio[sp.match_type], sp.similarity) > (tier_prio[prev.match_type], prev.similarity):
            best_per_span[key] = sp

    winning_spans = sorted(best_per_span.values(), key=lambda x: x.start)

    # Aggregate per-source stats (Turnitin ranks by total words matched by each source)
    source_stats: dict[str, dict[str, Any]] = {}
    for src_key, sp_list in source_raw_spans.items():
        # Primary words = words where this source is the winning highlight
        primary_words = sum(sp.word_count for sp in winning_spans if sp.source_key == src_key)
        total_words_src = sum(sp.word_count for sp in sp_list)
        if primary_words == 0 and total_words_src < min_match_words:
            continue
        src = candidates[src_key]
        best_tier = max(sp_list, key=lambda x: (tier_prio[x.match_type], x.similarity)).match_type
        source_stats[src_key] = {
            "source": src,
            "primary_words": primary_words,
            "total_words": total_words_src,
            "match_percent": round(min(100.0, (total_words_src / qualifying_words) * 100.0), 1),
            "primary_percent": round(min(100.0, (primary_words / qualifying_words) * 100.0), 1),
            "match_type": best_tier,
            "spans": sp_list,
        }

    # Rank sources (prefer sources that own winning spans, then highest match %)
    ranked_keys = sorted(
        source_stats.keys(),
        key=lambda k: (source_stats[k]["primary_words"], source_stats[k]["total_words"]),
        reverse=True,
    )

    source_rank_map: dict[str, tuple[int, str, str]] = {}
    formatted_sources: list[dict[str, Any]] = []
    for idx, sk in enumerate(ranked_keys, start=1):
        st = source_stats[sk]
        src: CandidateSource = st["source"]
        color = SOURCE_COLORS[(idx - 1) % len(SOURCE_COLORS)]
        sid = hashlib.md5(sk.encode("utf-8")).hexdigest()[:8]
        source_rank_map[sk] = (idx, color, sid)
        formatted_sources.append({
            "id": sid,
            "rank": idx,
            "color": color,
            "title": src.title,
            "url": src.url,
            "category": src.category,
            "provider": src.provider,
            "match_percent": st["match_percent"],
            "primary_percent": st["primary_percent"],
            "matched_words": st["total_words"],
            "match_type": st["match_type"],
            "excerpts": [
                {
                    "matched_text": sp.matched_text[:280],
                    "source_excerpt": sp.source_excerpt[:280],
                    "similarity": sp.similarity,
                    "match_type": sp.match_type,
                }
                for sp in st["spans"][:4]
            ],
        })

    # Format winning highlight spans & category breakdown
    cat_words = {"Internet": 0, "Publications": 0, "Local Corpus": 0}
    formatted_spans: list[dict[str, Any]] = []
    covered_words = 0

    for sp in winning_spans:
        if sp.source_key not in source_rank_map:
            continue
        rank, color, sid = source_rank_map[sp.source_key]
        src = candidates[sp.source_key]
        covered_words += sp.word_count
        cat_words[src.category] = cat_words.get(src.category, 0) + sp.word_count
        formatted_spans.append({
            "start": sp.start,
            "end": sp.end,
            "source_id": sid,
            "rank": rank,
            "color": color,
            "source_title": src.title,
            "source_url": src.url,
            "category": src.category,
            "match_type": sp.match_type,
            "similarity": sp.similarity,
            "word_count": sp.word_count,
            "matched_text": sp.matched_text,
            "source_excerpt": sp.source_excerpt,
        })

    overall_sim = round(min(100.0, (covered_words / qualifying_words) * 100.0), 1)

    return {
        "overall_similarity_percent": overall_sim,
        "breakdown": {
            "internet_percent": round(min(100.0, (cat_words["Internet"] / qualifying_words) * 100.0), 1),
            "publications_percent": round(min(100.0, (cat_words["Publications"] / qualifying_words) * 100.0), 1),
            "local_corpus_percent": round(min(100.0, (cat_words["Local Corpus"] / qualifying_words) * 100.0), 1),
        },
        "sources_scanned": len(all_candidate_list),
        "queries_used": queries,
        "sources": formatted_sources,
        "spans": formatted_spans,
    }
