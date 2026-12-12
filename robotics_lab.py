"""Robotics Research Lab:
1. Citation & Reference Integrity Auditor (CrossRef DOI + OpenAlex verification)
2. Pre-2022 arXiv cs.RO Human Robotics Baseline & Contrastive Calibration Trainer
3. Self-Updating AI Detection Radar (Hugging Face Hub models + latest arXiv detection papers)
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

BASE_DIR = Path(__file__).resolve().parent
CALIBRATION_FILE = BASE_DIR / "robotics_calibration.json"
UPDATES_CACHE_FILE = BASE_DIR / "updates_cache.json"
HUMAN_BASELINE_DIR = BASE_DIR / "human_baseline"
HUMAN_BASELINE_DIR.mkdir(exist_ok=True)

USER_AGENT = "NaqviCheck/2.0 (Robotics Research Integrity Checker; mailto:local@example.org)"

# Training background job state
TRAINING_STATE: dict[str, Any] = {
    "status": "idle",  # idle | running | done | error
    "progress": 0,
    "message": "Not started",
    "last_result": None,
}
_TRAIN_LOCK = threading.Lock()


def load_robotics_calibration() -> dict[str, Any] | None:
    if not CALIBRATION_FILE.exists():
        return None
    try:
        return json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def predict_robotics_calibrated_prob(signals: dict[str, Any], cal: dict[str, Any]) -> float | None:
    """Compute calibrated AI probability from generator-independent Robotics calibration weights."""
    try:
        feat_names = cal.get("feature_names") or []
        val_map = {
            "deberta_prob": float(signals.get("deberta_prob") if signals.get("deberta_prob") is not None else 0.5),
            "modernbert_prob": float(signals.get("modernbert_prob") if signals.get("modernbert_prob") is not None else 0.5),
            "stylometry_prob": float(signals.get("stylometry_prob") or 0.3),
            "burstiness_cv": float(signals.get("burstiness_cv") or 0.45),
            "mtld": float(min(150.0, signals.get("mtld") or 60.0)),
        }
        feats = [val_map.get(name, 0.5) for name in feat_names]
        mean = cal["scaler_mean"]
        scale = cal["scaler_scale"]
        coef = cal["coef"]
        intercept = float(cal["intercept"])
        z = intercept
        for x, m, s, w in zip(feats, mean, scale, coef):
            z += ((x - m) / max(s, 1e-6)) * w
        z = max(-20.0, min(20.0, z))
        return 1.0 / (1.0 + math.exp(-z))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 1. Citation & Reference Integrity Auditor
# ---------------------------------------------------------------------------

def _extract_references_list(text: str) -> list[dict[str, str]]:
    """Extract individual references from REFERENCES / Bibliography or LaTeX \\bibitem blocks."""
    # Support LaTeX \bibitem{key} ... entries directly if raw_tex is passed
    bibitems = list(re.finditer(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}([\s\S]*?)(?=\\bibitem|\\end\{thebibliography\}|$)", text))
    if bibitems:
        entries: list[dict[str, str]] = []
        for idx, bm in enumerate(bibitems[:30], start=1):
            body = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", bm.group(2))
            body = re.sub(r"\\[a-zA-Z]+\*?", " ", body)
            body = re.sub(r"[{}~]", " ", body)
            body = re.sub(r"\s+", " ", body).strip()
            if len(body) < 20:
                continue
            doi_m = re.search(r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", body)
            doi = doi_m.group(1).rstrip(".,;)") if doi_m else ""
            title_m = re.search(r"(?:``|\"|\u201c)([^\"'\u201d]{12,240})(?:''|\"|\u201d)", body)
            title = title_m.group(1).rstrip("., ") if title_m else ""
            entries.append({"index": str(idx), "raw": body[:420], "doi": doi, "title": title})
        if entries:
            return entries

    if len(text) < 200:
        return []
    search_from = int(len(text) * 0.35)
    m = re.search(
        r"(?im)^\s*(?:references|bibliography|works cited)\s*:?\s*$",
        text[search_from:],
    )
    if not m:
        # Also match inline IEEE PDF extraction where REFERENCES may be followed immediately by [1]
        m = re.search(r"(?i)\bREFERENCES\b\s*(?=\[1\])", text[search_from:])
    if not m:
        return []

    ref_block = text[search_from + m.end():].strip()
    if len(ref_block) < 30:
        return []

    # Split IEEE [1], [2], ... entries
    parts = re.split(r"(?=\[\d{1,3}\]\s+)", ref_block)
    entries: list[dict[str, str]] = []
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) < 25:
            continue
        num_m = re.match(r"^\[(\d{1,3})\]\s*(.*)$", p)
        if num_m:
            num, body = num_m.group(1), num_m.group(2)
        else:
            num, body = str(len(entries) + 1), p
        doi_m = re.search(r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", body)
        doi = doi_m.group(1).rstrip(".,;)") if doi_m else ""
        # Extract quoted title if present (IEEE style “Title,” or "Title,")
        title_m = re.search(r"[\"\u201c]([^\"\u201d]{12,240})[\"\u201d]", body)
        title = title_m.group(1).rstrip("., ") if title_m else ""
        entries.append({"index": num, "raw": body[:420], "doi": doi, "title": title})
    return entries[:30]


def _token_overlap(a: str, b: str) -> float:
    ta = {w for w in re.findall(r"[a-z0-9]+", a.lower()) if len(w) >= 3}
    tb = {w for w in re.findall(r"[a-z0-9]+", b.lower()) if len(w) >= 3}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(min(len(ta), len(tb)), 1)


async def audit_references(text: str) -> dict[str, Any]:
    """Verify every reference in the paper against CrossRef & OpenAlex to detect hallucinated citations."""
    entries = _extract_references_list(text)
    if not entries:
        return {"found": 0, "verified": 0, "mismatch": 0, "unverified": 0, "items": []}

    async def verify_one(client: httpx.AsyncClient, entry: dict[str, str]) -> dict[str, Any]:
        doi = entry["doi"]
        title = entry["title"]
        raw = entry["raw"]

        # 1. Exact DOI lookup via CrossRef
        if doi:
            try:
                r = await client.get(f"https://api.crossref.org/works/{doi}", timeout=8.0)
                if r.status_code == 200:
                    msg = r.json().get("message", {})
                    cr_title = ((msg.get("title") or [""])[0] or "").strip()
                    overlap = _token_overlap(title or raw, cr_title)
                    status = "verified" if overlap >= 0.45 else "mismatch"
                    return {
                        "index": entry["index"],
                        "status": status,
                        "doi": doi,
                        "claimed_title": title or raw[:120],
                        "resolved_title": cr_title,
                        "url": msg.get("URL") or f"https://doi.org/{doi}",
                        "note": "DOI verified in CrossRef" if status == "verified" else f"DOI exists, but title differs (overlap {overlap:.0%})",
                    }
            except Exception:
                pass

        # 2. Bibliographic title search via CrossRef
        query = title if len(title) >= 15 else raw[:160]
        try:
            r = await client.get(
                "https://api.crossref.org/works",
                params={"query.bibliographic": query, "rows": 2, "select": "DOI,title,URL"},
                timeout=8.0,
            )
            if r.status_code == 200:
                items = r.json().get("message", {}).get("items", [])
                for item in items:
                    cr_title = ((item.get("title") or [""])[0] or "").strip()
                    if _token_overlap(title or raw, cr_title) >= 0.58:
                        found_doi = item.get("DOI", "")
                        return {
                            "index": entry["index"],
                            "status": "verified",
                            "doi": found_doi,
                            "claimed_title": title or raw[:120],
                            "resolved_title": cr_title,
                            "url": item.get("URL") or (f"https://doi.org/{found_doi}" if found_doi else ""),
                            "note": "Title matched in CrossRef",
                        }
        except Exception:
            pass

        # 3. OpenAlex fallback
        try:
            r = await client.get(
                "https://api.openalex.org/works",
                params={"search": query[:140], "per-page": 2, "select": "title,doi,id"},
                timeout=8.0,
            )
            if r.status_code == 200:
                for w in r.json().get("results", []):
                    oa_title = (w.get("title") or "").strip()
                    if _token_overlap(title or raw, oa_title) >= 0.58:
                        return {
                            "index": entry["index"],
                            "status": "verified",
                            "doi": w.get("doi") or "",
                            "claimed_title": title or raw[:120],
                            "resolved_title": oa_title,
                            "url": w.get("doi") or w.get("id") or "",
                            "note": "Title matched in OpenAlex",
                        }
        except Exception:
            pass

        return {
            "index": entry["index"],
            "status": "unverified",
            "doi": doi,
            "claimed_title": title or raw[:120],
            "resolved_title": "",
            "url": "",
            "note": "Not found in CrossRef or OpenAlex — verify manually (possible hallucinated or non-indexed citation)",
        }

    async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}) as client:
        sem = asyncio.Semaphore(5)

        async def bounded(e):
            async with sem:
                return await verify_one(client, e)

        results = await asyncio.gather(*(bounded(e) for e in entries))

    verified = sum(1 for r in results if r["status"] == "verified")
    mismatch = sum(1 for r in results if r["status"] == "mismatch")
    unverified = sum(1 for r in results if r["status"] == "unverified")
    return {
        "found": len(results),
        "verified": verified,
        "mismatch": mismatch,
        "unverified": unverified,
        "items": results,
    }


# ---------------------------------------------------------------------------
# 2. Pre-2022 arXiv cs.RO Robotics Human Baseline Trainer
# ---------------------------------------------------------------------------

def _reconstruct_oa_abstract(inv_index: dict[str, list[int]] | None) -> str:
    if not inv_index:
        return ""
    max_pos = max((max(v) for v in inv_index.values() if v), default=0)
    arr = [""] * (max_pos + 1)
    for word, positions in inv_index.items():
        for p in positions:
            if 0 <= p < len(arr):
                arr[p] = word
    return " ".join(w for w in arr if w)


def _fetch_pre2022_robotics_abstracts(count: int = 36) -> list[dict[str, str]]:
    """Fetch verified pre-ChatGPT (2017-2022) human Robotics papers via OpenAlex (primary) with arXiv fallback."""
    papers: list[dict[str, str]] = []
    seen_titles: set[str] = set()

    # 1. OpenAlex: peer-reviewed pre-2022 Robotics (ICRA/IROS/TRO/Sensors/Autonomous Mobile Robots)
    try:
        r = httpx.get(
            "https://api.openalex.org/works",
            params={
                "search": "autonomous mobile robot obstacle avoidance SLAM sensor fusion trajectory planning",
                "filter": "publication_year:2017-2022,has_abstract:true,language:en",
                "per-page": min(80, max(count * 2, 40)),
                "select": "title,abstract_inverted_index,publication_year",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=20.0,
        )
        if r.status_code == 200:
            for w in r.json().get("results", []):
                title = (w.get("title") or "").strip()
                abstract = _reconstruct_oa_abstract(w.get("abstract_inverted_index")).strip()
                tkey = title.lower()
                if title and tkey not in seen_titles and len(abstract.split()) >= 75:
                    seen_titles.add(tkey)
                    papers.append({"title": title, "abstract": abstract})
                    if len(papers) >= count:
                        return papers
    except Exception:
        pass

    # 2. Fallback to arXiv cs.RO (2017-2022) if needed
    if len(papers) < count:
        try:
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            r = httpx.get(
                "https://export.arxiv.org/api/query",
                params={
                    "search_query": "cat:cs.RO AND submittedDate:[201701010000 TO 202210312359]",
                    "start": 0,
                    "max_results": min(60, count - len(papers) + 10),
                    "sortBy": "relevance",
                },
                headers={"User-Agent": USER_AGENT},
                timeout=20.0,
            )
            if r.status_code == 200:
                root = ET.fromstring(r.text)
                for entry in root.findall("atom:entry", ns):
                    title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
                    summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()
                    tkey = title.lower()
                    if title and tkey not in seen_titles and len(summary.split()) >= 75:
                        seen_titles.add(tkey)
                        papers.append({"title": title, "abstract": summary})
                        if len(papers) >= count:
                            break
        except Exception:
            pass
    return papers


def _generate_local_ai_robotics_samples(titles: list[str], max_samples: int = 24) -> list[str]:
    """Generate realistic AI-written robotics abstracts locally on RTX GPU using Qwen2.5-1.5B-Instruct."""
    import torch
    from ai_detector import ENGINE

    if not ENGINE.models_loaded["qwen_fast_detect_binoculars"]:
        ENGINE.load_models()
    if not ENGINE.models_loaded["qwen_fast_detect_binoculars"]:
        return []

    tok = ENGINE.qwen_tok
    mdl = ENGINE.perf_model
    device = torch.device("cuda" if ENGINE.cuda_available else "cpu")

    generated: list[str] = []
    with ENGINE._gpu_lock, torch.inference_mode():
        dev = next(mdl.parameters()).device
        for idx, title in enumerate(titles[:max_samples]):
            style = (
                "Write a formal 140-word IEEE robotics research paper abstract for the title below."
                if idx % 2 == 0
                else "Write a polished academic robotics abstract with clear motivation, methodology, and experimental results for the title below."
            )
            messages = [
                {"role": "system", "content": "You are an academic robotics researcher writing IEEE conference abstracts."},
                {"role": "user", "content": f"{style}\nTitle: {title}\nAbstract:"},
            ]
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            enc = tok(prompt, return_tensors="pt").to(dev)
            out = mdl.generate(
                **enc,
                max_new_tokens=165,
                do_sample=True,
                temperature=0.75,
                top_p=0.9,
                pad_token_id=tok.eos_token_id,
            )
            gen_ids = out[0][enc["input_ids"].shape[1]:]
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            if len(txt.split()) >= 55:
                generated.append(txt)
    return generated


def _mine_robotics_llm_tells(human_texts: list[str], ai_texts: list[str], top_k: int = 20) -> list[dict[str, Any]]:
    """Log-odds ('Fightin' Words') discovery of phrases overused by LLMs vs pre-2022 human roboticists."""
    def extract_ngrams(texts: list[str]) -> Counter:
        c: Counter = Counter()
        for t in texts:
            toks = [w for w in re.findall(r"\b[a-z]{4,}\b", t.lower())]
            for w in toks:
                c[w] += 1
            for i in range(len(toks) - 1):
                c[f"{toks[i]} {toks[i+1]}"] += 1
        return c

    hc = extract_ngrams(human_texts)
    ac = extract_ngrams(ai_texts)
    n_h = sum(hc.values()) + 1
    n_a = sum(ac.values()) + 1
    prior = 0.5
    vocab = set(ac.keys()) | set(hc.keys())
    alpha0 = prior * len(vocab)

    scored: list[tuple[float, str, int, int]] = []
    for term in vocab:
        ca, ch = ac[term], hc[term]
        if ca < 3:
            continue
        pa = (ca + prior) / (n_a + alpha0)
        ph = (ch + prior) / (n_h + alpha0)
        log_odds = math.log(pa / (1 - pa)) - math.log(ph / (1 - ph))
        var = 1.0 / (ca + prior) + 1.0 / (ch + prior)
        z = log_odds / math.sqrt(var)
        if z >= 1.6:
            scored.append((round(z, 2), term, ca, ch))

    scored.sort(reverse=True)
    return [{"phrase": t, "z_score": z, "ai_count": ca, "human_count": ch} for z, t, ca, ch in scored[:top_k]]


def _run_training_worker(sample_count: int) -> None:
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import StandardScaler
        import numpy as np

        from ai_detector import ENGINE, detect_ai
        from extractor import extract_document

        TRAINING_STATE.update({"status": "running", "progress": 10, "message": "Loading RTX GPU neural ensemble..."})
        ENGINE.load_models()

        TRAINING_STATE.update({"progress": 22, "message": f"Fetching {sample_count} public pre-2022 OpenAlex/arXiv cs.RO human robotics papers..."})
        papers = _fetch_pre2022_robotics_abstracts(count=sample_count)
        human_texts = [p["abstract"] for p in papers]
        titles = [p["title"] for p in papers]
        # Zero-retention privacy guarantee: NEVER train on any user-uploaded paper!
        user_human_cnt = 0

        n_ai = min(len(titles), max(16, sample_count))
        TRAINING_STATE.update({"progress": 42, "message": f"Generating {n_ai} matched AI robotics abstracts on RTX GPU..."})
        ai_texts = _generate_local_ai_robotics_samples(titles, max_samples=n_ai)
        if len(human_texts) < 10 or len(ai_texts) < 10:
            raise RuntimeError("Insufficient training samples collected.")

        TRAINING_STATE.update({"progress": 68, "message": "Scoring human vs AI robotics papers through DeBERTa + Qwen2.5 ensemble..."})
        X: list[list[float]] = []
        y: list[int] = []

        # Use strictly generator-independent features (no Qwen self-perplexity leakage!)
        # so the Robotics calibration generalizes across GPT-4/5, Claude, Gemini, Llama, and DeepSeek
        def extract_row(txt: str) -> list[float]:
            res = detect_ai(txt, aggressiveness="strict", research_paper_mode=False, use_robotics_calibration=False)
            s = res["signals"]
            return [
                float(s.get("deberta_prob") if s.get("deberta_prob") is not None else 0.5),
                float(s.get("modernbert_prob") if s.get("modernbert_prob") is not None else 0.5),
                float(s.get("stylometry_prob") or 0.3),
                float(s.get("burstiness_cv") or 0.45),
                float(min(150.0, s.get("mtld") or 60.0)),
            ]

        for ht in human_texts[:max(len(ai_texts) + 8, 32)]:
            X.append(extract_row(ht))
            y.append(0)
        for at in ai_texts:
            X.append(extract_row(at))
            y.append(1)

        TRAINING_STATE.update({"progress": 88, "message": "Fitting calibrated Robotics meta-detector & mining LLM tells..."})
        X_arr = np.array(X, dtype=float)
        y_arr = np.array(y, dtype=int)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_arr)
        clf = LogisticRegression(max_iter=500, class_weight="balanced")
        cv_folds = min(5, int(min((y_arr == 0).sum(), (y_arr == 1).sum())))
        cv_auc = float(cross_val_score(clf, X_scaled, y_arr, cv=max(2, cv_folds), scoring="roc_auc").mean())
        cv_acc = float(cross_val_score(clf, X_scaled, y_arr, cv=max(2, cv_folds), scoring="accuracy").mean())
        clf.fit(X_scaled, y_arr)

        mined_tells = _mine_robotics_llm_tells(human_texts, ai_texts, top_k=20)

        human_rows = X_arr[y_arr == 0]
        ai_rows = X_arr[y_arr == 1]

        cal_payload = {
            "trained_at": int(time.time()),
            "domain": "Pre-2022 Peer-Reviewed Robotics (OpenAlex / arXiv cs.RO)",
            "human_samples": int((y_arr == 0).sum()),
            "user_human_chunks": user_human_cnt,
            "ai_samples": int((y_arr == 1).sum()),
            "cv_roc_auc": round(cv_auc, 4),
            "cv_accuracy": round(cv_acc, 4),
            "feature_names": ["deberta_prob", "modernbert_prob", "stylometry_prob", "burstiness_cv", "mtld"],
            "scaler_mean": [round(float(v), 5) for v in scaler.mean_],
            "scaler_scale": [round(float(v), 5) for v in scaler.scale_],
            "coef": [round(float(v), 5) for v in clf.coef_[0]],
            "intercept": round(float(clf.intercept_[0]), 5),
            "human_baseline_means": {
                "deberta_prob": round(float(human_rows[:, 0].mean()), 3),
                "modernbert_prob": round(float(human_rows[:, 1].mean()), 3),
                "burstiness_cv": round(float(human_rows[:, 3].mean()), 3),
            },
            "ai_baseline_means": {
                "deberta_prob": round(float(ai_rows[:, 0].mean()), 3),
                "modernbert_prob": round(float(ai_rows[:, 1].mean()), 3),
                "burstiness_cv": round(float(ai_rows[:, 3].mean()), 3),
            },
            "mined_robotics_llm_tells": mined_tells,
        }
        CALIBRATION_FILE.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")

        TRAINING_STATE.update({
            "status": "done",
            "progress": 100,
            "message": f"Calibrated on {cal_payload['human_samples']} human cs.RO + {cal_payload['ai_samples']} AI samples (ROC-AUC: {cv_auc:.3f}, Acc: {cv_acc:.1%})",
            "last_result": cal_payload,
        })
    except Exception as exc:
        TRAINING_STATE.update({
            "status": "error",
            "progress": 0,
            "message": f"Training failed: {exc}",
        })


def start_robotics_training(sample_count: int = 24) -> dict[str, Any]:
    with _TRAIN_LOCK:
        if TRAINING_STATE["status"] == "running":
            return dict(TRAINING_STATE)
        TRAINING_STATE.update({"status": "running", "progress": 5, "message": "Starting Robotics cs.RO calibration..."})
        t = threading.Thread(target=_run_training_worker, args=(max(12, min(60, sample_count)),), daemon=True)
        t.start()
        return dict(TRAINING_STATE)


# ---------------------------------------------------------------------------
# 3. Self-Updating AI Detection Radar (Hugging Face Hub + arXiv cs.CL/cs.AI)
# ---------------------------------------------------------------------------

async def check_detection_updates(force: bool = False) -> dict[str, Any]:
    """Query Hugging Face Hub for top open-source AI detectors & arXiv for newest detection research."""
    if not force and UPDATES_CACHE_FILE.exists():
        try:
            cached = json.loads(UPDATES_CACHE_FILE.read_text(encoding="utf-8"))
            if time.time() - cached.get("checked_at", 0) < 21600:  # 6-hour cache
                return cached
        except Exception:
            pass

    hf_models: list[dict[str, Any]] = []
    arxiv_papers: list[dict[str, Any]] = []

    async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, timeout=12.0) as client:
        # 1. Hugging Face Hub top open-source AI text detectors
        try:
            r = await client.get(
                "https://huggingface.co/api/models",
                params={
                    "search": "ai-text-detector",
                    "sort": "downloads",
                    "direction": -1,
                    "limit": 12,
                },
            )
            if r.status_code == 200:
                for m in r.json():
                    mid = m.get("id") or m.get("modelId")
                    if not mid:
                        continue
                    hf_models.append({
                        "model_id": mid,
                        "downloads": m.get("downloads", 0),
                        "likes": m.get("likes", 0),
                        "pipeline_tag": m.get("pipeline_tag") or "text-classification",
                        "last_modified": (m.get("lastModified") or "")[:10],
                        "url": f"https://huggingface.co/{mid}",
                    })
        except Exception:
            pass

        # 2. Latest arXiv papers on AI text detection / watermarking / paraphrase detection
        try:
            r = await client.get(
                "https://export.arxiv.org/api/query",
                params={
                    "search_query": '(ti:"AI-generated text" OR ti:"LLM-generated text" OR ti:"machine-generated text") AND (ti:detection OR ti:detector OR ti:watermark)',
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                    "max_results": 8,
                },
            )
            if r.status_code == 200:
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                root = ET.fromstring(r.text)
                for entry in root.findall("atom:entry", ns):
                    title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
                    pub = (entry.findtext("atom:published", "", ns) or "")[:10]
                    url = (entry.findtext("atom:id", "", ns) or "").strip()
                    summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()
                    arxiv_papers.append({
                        "title": title,
                        "published": pub,
                        "url": url,
                        "summary": summary[:260] + ("..." if len(summary) > 260 else ""),
                    })
        except Exception:
            pass

    payload = {
        "checked_at": int(time.time()),
        "hf_detectors": hf_models,
        "latest_papers": arxiv_papers,
    }
    try:
        UPDATES_CACHE_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass
    return payload
