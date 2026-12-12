"""VeriCheck Studio — Turnitin-Style Native PDF/DOCX AI, Plagiarism & Robotics Research Checker."""

from __future__ import annotations

import asyncio
import html
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ai_detector import ENGINE, detect_ai, generate_human_alternatives
from extractor import (
    extract_document,
    render_annotated_docx,
    render_annotated_latex,
    render_annotated_pdf,
    render_pdf_page_png,
    resolve_latex_range,
    resolve_span_boxes,
)
from plagiarism import check_plagiarism
from robotics_lab import (
    TRAINING_STATE,
    audit_references,
    check_detection_updates,
    load_robotics_calibration,
    start_robotics_training,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
CORPUS_DIR = BASE_DIR / "corpus"
CORPUS_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

ALLOWED_EXTS = {".pdf", ".docx", ".txt", ".md", ".tex", ".latex"}
MAX_UPLOAD_BYTES = 35 * 1024 * 1024  # 35 MB

# Zero-retention policy: only the active scan is held in volatile RAM for PDF preview/export and never saved to disk or trained on
SCAN_SESSIONS: OrderedDict[str, dict[str, Any]] = OrderedDict()
MAX_SESSIONS = 2


def _store_session(scan_id: str, payload: dict[str, Any]) -> None:
    SCAN_SESSIONS[scan_id] = payload
    SCAN_SESSIONS.move_to_end(scan_id)
    while len(SCAN_SESSIONS) > MAX_SESSIONS:
        SCAN_SESSIONS.popitem(last=False)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload RTX GPU neural detectors in background so UI opens immediately
    threading.Thread(target=ENGINE.load_models, daemon=True).start()
    yield


app = FastAPI(title="Naqvi Check — Aggressive AI & Plagiarism Checker", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _list_dir_files(directory: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not directory.exists():
        return items
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTS:
            st = p.stat()
            items.append({
                "filename": p.name,
                "size_kb": round(st.st_size / 1024.0, 1),
                "modified": int(st.st_mtime),
            })
    return items


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    idx_file = STATIC_DIR / "index.html"
    if not idx_file.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return HTMLResponse(idx_file.read_text(encoding="utf-8"))


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    cal = load_robotics_calibration()
    return {
        "engine": ENGINE.get_status(),
        "corpus_count": len(_list_dir_files(CORPUS_DIR)),
        "robotics_calibrated": cal is not None,
        "robotics_auc": cal.get("cv_roc_auc") if cal else None,
        "training_status": TRAINING_STATE["status"],
    }


@app.post("/api/models/load")
async def api_load_models() -> dict[str, Any]:
    if ENGINE.status not in ("loading", "ready"):
        threading.Thread(target=ENGINE.load_models, daemon=True).start()
    return ENGINE.get_status()


@app.post("/api/models/add-extra")
async def api_add_extra_model(model_id: str = Form(...)) -> dict[str, Any]:
    mid = model_id.strip()
    if not mid or "/" not in mid or len(mid) > 120:
        raise HTTPException(status_code=400, detail="Invalid Hugging Face model ID (expected 'org/model-name').")
    try:
        status = await asyncio.to_thread(ENGINE.load_extra_detector, mid)
        return {"ok": True, "engine": status}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load {mid}: {exc}")


# --- Local Reference Corpus ---

@app.get("/api/corpus")
async def api_list_corpus() -> dict[str, Any]:
    return {"files": _list_dir_files(CORPUS_DIR)}


@app.post("/api/corpus/upload")
async def api_upload_corpus(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    saved: list[str] = []
    for f in files:
        safe_name = Path(f.filename or "reference.txt").name
        if Path(safe_name).suffix.lower() not in ALLOWED_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {safe_name}")
        data = await f.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"File too large: {safe_name}")
        (CORPUS_DIR / safe_name).write_bytes(data)
        saved.append(safe_name)
    return {"saved": saved, "files": _list_dir_files(CORPUS_DIR)}


@app.delete("/api/corpus/{filename}")
async def api_delete_corpus(filename: str) -> dict[str, Any]:
    safe_name = Path(filename).name
    target = CORPUS_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    target.unlink()
    return {"deleted": safe_name, "files": _list_dir_files(CORPUS_DIR)}


# --- Robotics Lab & Self-Updating Radar ---

@app.get("/api/robotics/status")
async def api_robotics_status() -> dict[str, Any]:
    return {
        "calibration": load_robotics_calibration(),
        "training": dict(TRAINING_STATE),
        "zero_retention_policy": True,
    }


@app.post("/api/robotics/train")
async def api_robotics_train(sample_count: int = Form(default=24)) -> dict[str, Any]:
    return start_robotics_training(sample_count=sample_count)


@app.post("/api/scan/{scan_id}/purge")
async def api_purge_scan(scan_id: str) -> dict[str, Any]:
    """Immediately wipe an uploaded document from volatile RAM."""
    removed = SCAN_SESSIONS.pop(scan_id, None) is not None
    return {"purged": removed}


@app.post("/api/suggest-rewrite")
async def api_suggest_rewrite(
    sentence: str = Form(...),
) -> JSONResponse:
    """Generate 2-3 human-academic alternative rewrites locally on RTX GPU & re-score with DeBERTa."""
    txt = sentence.strip()
    if len(txt.split()) < 4:
        raise HTTPException(status_code=400, detail="Sentence too short to rewrite.")
    res = await asyncio.to_thread(generate_human_alternatives, txt)
    return JSONResponse(res)


@app.get("/api/updates/radar")
async def api_updates_radar(force: bool = Query(default=False)) -> dict[str, Any]:
    return await check_detection_updates(force=force)


# --- Native PDF Page Streaming & Annotated File Downloads ---

@app.get("/api/scan/{scan_id}/page/{page_num}")
async def api_scan_pdf_page(scan_id: str, page_num: int, dpi: int = Query(default=155, ge=96, le=240)) -> Response:
    sess = SCAN_SESSIONS.get(scan_id)
    if not sess or sess.get("format") != "pdf" or not sess.get("file_bytes"):
        raise HTTPException(status_code=404, detail="PDF session not found")
    cache: dict[tuple[int, int], bytes] = sess.setdefault("page_png_cache", {})
    key = (page_num, dpi)
    png_bytes = cache.get(key)
    if png_bytes is None:
        try:
            png_bytes = await asyncio.to_thread(render_pdf_page_png, sess["file_bytes"], page_num, dpi)
        except IndexError:
            raise HTTPException(status_code=404, detail="Page out of range")
        cache[key] = png_bytes
    return Response(content=png_bytes, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/scan/{scan_id}/annotated-pdf")
async def api_download_annotated_pdf(scan_id: str, mode: str = Query(default="combined")) -> Response:
    sess = SCAN_SESSIONS.get(scan_id)
    if not sess or sess.get("format") != "pdf" or not sess.get("file_bytes"):
        raise HTTPException(status_code=404, detail="PDF session not found")
    if mode not in ("combined", "similarity", "ai"):
        mode = "combined"
    ai = sess.get("ai") or {}
    plag = sess.get("plagiarism") or {}
    doc_info = sess.get("document") or {}
    report_meta = {
        "report_id": f"AIR-{time.strftime('%Y%m%d')}-{scan_id[:8].upper()}",
        "filename": sess["filename"],
        "title": sess.get("paper_title") or Path(sess["filename"]).stem.replace("_", " ").replace("-", " ").strip(),
        "file_size_kb": round(len(sess["file_bytes"]) / 1024.0, 1),
        "word_count": doc_info.get("word_count", 0),
        "char_count": doc_info.get("char_count", 0),
        "aggressiveness": ai.get("aggressiveness", "ultra_aggressive"),
        "ai": ai,
        "plagiarism": plag,
        "flags": doc_info.get("flags") or [],
        "citations": sess.get("citations") or {},
    }
    pdf_out = await asyncio.to_thread(
        render_annotated_pdf,
        sess["file_bytes"],
        ai_sentences=ai.get("sentences") or [],
        plag_spans=plag.get("spans") or [],
        mode=mode,
        report_meta=report_meta,
    )
    stem = Path(sess["filename"]).stem
    return Response(
        content=pdf_out,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{stem}_Originality_AI_Report.pdf"'},
    )


@app.get("/api/scan/{scan_id}/annotated-docx")
async def api_download_annotated_docx(scan_id: str) -> Response:
    sess = SCAN_SESSIONS.get(scan_id)
    if not sess or sess.get("format") != "docx" or not sess.get("file_bytes"):
        raise HTTPException(status_code=404, detail="DOCX session not found")
    ai = sess.get("ai") or {}
    plag = sess.get("plagiarism") or {}
    docx_out = await asyncio.to_thread(
        render_annotated_docx,
        sess["file_bytes"],
        ai_sentences=ai.get("sentences") or [],
        plag_spans=plag.get("spans") or [],
    )
    stem = Path(sess["filename"]).stem
    return Response(
        content=docx_out,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{stem}_highlighted.docx"'},
    )


@app.get("/api/scan/{scan_id}/annotated-tex")
async def api_download_annotated_tex(scan_id: str, mode: str = Query(default="combined")) -> Response:
    sess = SCAN_SESSIONS.get(scan_id)
    if not sess or sess.get("format") != "tex" or not sess.get("raw_text"):
        raise HTTPException(status_code=404, detail="LaTeX session not found")
    if mode not in ("combined", "similarity", "ai"):
        mode = "combined"
    ai = sess.get("ai") or {}
    plag = sess.get("plagiarism") or {}
    tex_out = render_annotated_latex(
        sess["raw_text"],
        ai_sentences=ai.get("sentences") or [],
        plag_spans=plag.get("spans") or [],
        mode=mode,
    )
    stem = Path(sess["filename"]).stem
    return Response(
        content=tex_out.encode("utf-8"),
        media_type="application/x-tex",
        headers={"Content-Disposition": f'attachment; filename="{stem}_highlighted_{mode}.tex"'},
    )


# --- Main Analysis Endpoint ---

@app.post("/api/analyze")
async def api_analyze(
    text: str = Form(default=""),
    file: UploadFile | None = File(default=None),
    aggressiveness: str = Form(default="ultra_aggressive"),
    research_paper_mode: bool = Form(default=True),
    check_ai: bool = Form(default=True),
    check_plagiarism_flag: bool = Form(default=True, alias="check_plagiarism"),
    check_citations: bool = Form(default=True),
    enable_web: bool = Form(default=True),
    enable_academic: bool = Form(default=True),
    enable_local: bool = Form(default=True),
    exclude_quotes: bool = Form(default=False),
    exclude_bibliography: bool = Form(default=True),
    min_match_words: int = Form(default=5),
) -> JSONResponse:
    t0 = time.perf_counter()
    raw_bytes: bytes | None = None
    filename = "pasted_submission.txt"

    if file is not None and file.filename:
        raw_bytes = await file.read()
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 35 MB limit")
        filename = Path(file.filename).name
        doc = extract_document(file_bytes=raw_bytes, filename=filename)
    elif text.strip():
        doc = extract_document(text=text, filename=filename)
    else:
        raise HTTPException(status_code=400, detail="Please paste text or upload a PDF, DOCX, TXT, or MD file.")

    if doc.word_count < 10:
        raise HTTPException(status_code=400, detail="Submission is too short (minimum 10 words required).")

    if aggressiveness not in ("ultra_aggressive", "strict", "balanced"):
        aggressiveness = "ultra_aggressive"
    min_match_words = max(3, min(25, int(min_match_words)))

    # Run AI detection (GPU thread), Plagiarism scan (async IO), and Citation Audit concurrently
    coros: dict[str, Any] = {}
    if check_ai:
        coros["ai"] = asyncio.to_thread(
            detect_ai,
            doc.clean_text,
            aggressiveness=aggressiveness,
            integrity_flag_count=len(doc.flags),
            ensure_models=True,
            research_paper_mode=research_paper_mode,
            use_robotics_calibration=True,
        )
    if check_plagiarism_flag:
        coros["plag"] = check_plagiarism(
            doc.clean_text,
            corpus_dir=CORPUS_DIR,
            aggressiveness=aggressiveness,
            enable_web=enable_web,
            enable_academic=enable_academic,
            enable_local=enable_local,
            exclude_quotes=exclude_quotes,
            exclude_bibliography=exclude_bibliography,
            min_match_words=min_match_words,
        )
    if check_citations and research_paper_mode:
        coros["citations"] = audit_references(doc.raw_text if doc.has_latex_preview else doc.clean_text)

    keys = list(coros.keys())
    vals = await asyncio.gather(*(coros[k] for k in keys)) if keys else []
    res_map = dict(zip(keys, vals))

    ai_result: dict[str, Any] | None = res_map.get("ai")
    plag_result: dict[str, Any] | None = res_map.get("plag")
    citations_result: dict[str, Any] | None = res_map.get("citations")

    # Attach exact normalized PDF bounding boxes OR original LaTeX source character ranges!
    if doc.has_pdf_preview and doc.token_boxes:
        if ai_result and ai_result.get("sentences"):
            for s in ai_result["sentences"]:
                s["boxes"] = resolve_span_boxes(s["start"], s["end"], doc.token_boxes)
        if plag_result and plag_result.get("spans"):
            for p in plag_result["spans"]:
                p["boxes"] = resolve_span_boxes(p["start"], p["end"], doc.token_boxes)

    if doc.has_latex_preview and doc.latex_segments:
        if ai_result and ai_result.get("sentences"):
            for s in ai_result["sentences"]:
                rr = resolve_latex_range(s["start"], s["end"], doc.latex_segments)
                if rr:
                    s["tex_range"] = [rr[0], rr[1]]
        if plag_result and plag_result.get("spans"):
            for p in plag_result["spans"]:
                rr = resolve_latex_range(p["start"], p["end"], doc.latex_segments)
                if rr:
                    p["tex_range"] = [rr[0], rr[1]]

    # Infer clean manuscript title (join multi-line title blocks at top of page 1 before Abstract/Authors)
    non_empty_blocks = [b.strip() for b in doc.clean_text.split("\n\n") if len(b.strip()) >= 6]
    title_parts: list[str] = []
    for blk in non_empty_blocks[:3]:
        low = blk.lower()
        if low.startswith(("abstract", "introduction", "keywords", "index terms")) or "@" in blk or len(blk) > 160:
            break
        if title_parts and len(" ".join(title_parts)) + len(blk) > 170:
            break
        title_parts.append(blk)
        if blk.endswith((".", "!", "?")):
            break
    joined_title = " ".join(title_parts).strip()
    paper_title = (
        joined_title
        if 10 <= len(joined_title) <= 185
        else Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    )

    scan_id = uuid.uuid4().hex[:12]
    fmt = doc.metadata.get("format")
    if fmt in ("pdf", "docx") and raw_bytes is not None:
        _store_session(scan_id, {
            "filename": filename,
            "paper_title": paper_title,
            "format": fmt,
            "file_bytes": raw_bytes,
            "document": doc.to_dict(),
            "ai": ai_result,
            "plagiarism": plag_result,
            "citations": citations_result,
        })
    elif doc.has_latex_preview:
        _store_session(scan_id, {
            "filename": doc.filename,
            "paper_title": paper_title,
            "format": "tex",
            "raw_text": doc.raw_text,
            "document": doc.to_dict(),
            "ai": ai_result,
            "plagiarism": plag_result,
            "citations": citations_result,
        })

    elapsed = round(time.perf_counter() - t0, 2)
    return JSONResponse({
        "scan_id": scan_id,
        "elapsed_seconds": elapsed,
        "document": doc.to_dict(),
        "clean_text": doc.clean_text,
        "raw_tex": doc.raw_text if doc.has_latex_preview else None,
        "ai": ai_result,
        "plagiarism": plag_result,
        "citations": citations_result,
        "engine": ENGINE.get_status(),
    })


def _render_highlighted_text_html(report: dict[str, Any]) -> str:
    text: str = report.get("clean_text") or ""
    plag_spans = (report.get("plagiarism") or {}).get("spans") or []
    ai_sents = (report.get("ai") or {}).get("sentences") or []
    plag_by_start = {p["start"]: p for p in plag_spans}

    if ai_sents:
        parts: list[str] = []
        cursor = 0
        for s in ai_sents:
            if s["start"] > cursor:
                parts.append(html.escape(text[cursor:s["start"]]).replace("\n", "<br>"))
            seg = html.escape(text[s["start"]:s["end"]]).replace("\n", "<br>")
            plag = plag_by_start.get(s["start"])
            lbl = s.get("label", "human")
            style_bits: list[str] = []
            badge = ""
            if plag:
                c = plag["color"]
                style_bits.append(f"border-bottom: 3px solid {c}; background: {c}1A;")
                badge = f'<span class="badge" style="background:{c}">{plag["rank"]}</span>'
            elif lbl == "ai_generated":
                style_bits.append("background: #CFFAFE; border-bottom: 2px solid #0891B2;")
            elif lbl == "ai_paraphrased":
                style_bits.append("background: #F3E8FF; border-bottom: 2px solid #9333EA;")
            elif lbl == "mixed":
                style_bits.append("background: #FEF3C7;")
            style_attr = f' style="{" ".join(style_bits)}"' if style_bits else ""
            parts.append(f"<span{style_attr}>{badge}{seg}</span>")
            cursor = s["end"]
        if cursor < len(text):
            parts.append(html.escape(text[cursor:]).replace("\n", "<br>"))
        return "".join(parts)

    parts = []
    cursor = 0
    for p in plag_spans:
        if p["start"] > cursor:
            parts.append(html.escape(text[cursor:p["start"]]).replace("\n", "<br>"))
        c = p["color"]
        seg = html.escape(text[p["start"]:p["end"]]).replace("\n", "<br>")
        parts.append(
            f'<span style="background:{c}20; border-bottom:3px solid {c};">'
            f'<span class="badge" style="background:{c}">{p["rank"]}</span>{seg}</span>'
        )
        cursor = p["end"]
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]).replace("\n", "<br>"))
    return "".join(parts)


@app.post("/api/export-html", response_class=HTMLResponse)
async def api_export_html(report: dict[str, Any]) -> HTMLResponse:
    """Export an official, neutral Originality & AI Assessment Report (HTML, printable to PDF)."""
    doc = report.get("document") or {}
    ai = report.get("ai") or {}
    plag = report.get("plagiarism") or {}
    cits = report.get("citations") or {}
    sim_pct = float(plag.get("overall_similarity_percent") or 0.0)
    ai_pct = float(ai.get("overall_ai_percent") or 0.0)
    ai_gen_pct = float(ai.get("ai_generated_percent") or 0.0)
    ai_para_pct = float(ai.get("ai_paraphrased_percent") or 0.0)
    mixed_pct = float(ai.get("mixed_percent") or 0.0)
    human_pct = float(ai.get("human_percent") if ai.get("human_percent") is not None else max(0.0, 100.0 - ai_pct - mixed_pct))
    wb = ai.get("word_breakdown") or {}
    flags = doc.get("flags") or []
    sources = plag.get("sources") or []
    signals = ai.get("signals") or {}
    scan_id = str(report.get("scan_id") or uuid.uuid4().hex[:8]).upper()
    report_id = f"AIR-{time.strftime('%Y%m%d')}-{scan_id[:8]}"
    now_str = time.strftime("%b %d, %Y, %I:%M %p")

    sources_rows = "".join(
        f"""<tr>
            <td><span class="badge" style="background:{html.escape(s['color'])}">{s['rank']}</span></td>
            <td><strong>{html.escape(s['title'])}</strong><br><small>{html.escape(s['category'])} · {html.escape(s['provider'])} · {html.escape(s['match_type'].replace('_', ' ').upper())}</small></td>
            <td style="text-align:right"><strong>{s['match_percent']}%</strong></td>
        </tr>"""
        for s in sources
    ) or '<tr><td colspan="3" style="color:#64748b">No overlapping sources exceeded the similarity threshold.</td></tr>'

    flags_html = "".join(
        f'<div class="flag"><strong>[{html.escape(f["severity"].upper())}] {html.escape(f["title"])} ({f["count"]})</strong> — {html.escape(f["description"])}</div>'
        for f in flags
    ) or '<p style="color:#64748b; font-size:13px;">No hidden characters, homoglyph substitutions, or formatting manipulation flags detected.</p>'

    cit_note = (
        f'<p style="font-size:13px; color:#334155;"><strong>Reference Verification:</strong> '
        f'{cits.get("verified", 0)} Verified · {cits.get("mismatch", 0)} Mismatch · {cits.get("unverified", 0)} Unverified (of {cits.get("found", 0)} references)</p>'
        if cits and cits.get("found", 0) > 0 else ""
    )

    body_html = _render_highlighted_text_html(report)
    fname = html.escape(doc.get("filename") or "Submitted_Manuscript")
    clean_title = html.escape(Path(doc.get("filename") or "Submitted Manuscript").stem.replace("_", " ").replace("-", " "))

    out = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Originality &amp; AI Assessment Report — {clean_title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 28px 20px; line-height: 1.65; }}
  .sheet {{ max-width: 920px; margin: 0 auto 24px; background: #fff; border: 1px solid #cbd5e1; border-top: 6px solid #162544; border-radius: 6px; padding: 36px 44px; box-shadow: 0 4px 18px rgba(15,23,42,0.06); }}
  .chrome {{ display: flex; justify-content: space-between; font-size: 11.5px; color: #64748b; border-bottom: 1px solid #e2e8f0; padding-bottom: 10px; margin-bottom: 24px; }}
  .kicker {{ font-size: 11px; font-weight: 800; letter-spacing: 0.08em; color: #0891b2; text-transform: uppercase; margin-bottom: 8px; }}
  h1 {{ font-size: 28px; margin: 0 0 8px; line-height: 1.2; color: #0f172a; }}
  h2 {{ font-size: 16px; margin: 24px 0 10px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; color: #0f172a; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 22px 0; }}
  .kpi {{ padding: 14px 16px; border-radius: 8px; border: 1px solid #e2e8f0; border-top-width: 4px; }}
  .kpi .lbl {{ font-size: 10.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.05em; color: #475569; }}
  .kpi .val {{ font-size: 28px; font-weight: 900; line-height: 1.15; margin: 4px 0 2px; }}
  .kpi .sub {{ font-size: 11.5px; color: #475569; }}
  .details-grid {{ display: grid; grid-template-columns: 1.6fr 1fr; gap: 24px; margin-top: 16px; }}
  .meta-item {{ margin-bottom: 11px; }}
  .meta-item small {{ display: block; color: #64748b; font-size: 11px; }}
  .meta-item strong {{ font-size: 13.5px; }}
  .stat-card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px 20px; }}
  .stat-card div {{ margin-bottom: 12px; }}
  .stat-card strong {{ display: block; font-size: 15px; }}
  .stat-card span {{ font-size: 11.5px; color: #64748b; }}
  .comp-bar {{ height: 12px; background: #e2e8f0; border-radius: 99px; overflow: hidden; display: flex; margin: 12px 0; }}
  .legend {{ display: flex; gap: 18px; flex-wrap: wrap; font-size: 12.5px; margin-bottom: 14px; }}
  .sw {{ display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }}
  .guidance {{ background: #eff6ff; border: 1px solid #bfdbfe; border-left: 4px solid #0891b2; border-radius: 6px; padding: 12px 15px; font-size: 12.5px; color: #1e3a8a; margin: 14px 0; }}
  .doc {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 24px 28px; font-size: 14.5px; line-height: 1.8; }}
  .badge {{ display: inline-block; color: #fff; font-size: 11px; font-weight: 800; padding: 1px 6px; border-radius: 4px; margin-right: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #e2e8f0; }}
  th {{ font-size: 11px; text-transform: uppercase; color: #64748b; }}
  .flag {{ padding: 10px 12px; background: #fff7ed; border-left: 4px solid #ea580c; margin-bottom: 8px; border-radius: 4px; font-size: 13px; }}
  .disclaimer {{ margin-top: 24px; padding-top: 12px; border-top: 1px solid #e2e8f0; font-size: 11.5px; color: #64748b; }}
  @media print {{ body {{ background: #fff; padding: 0; }} .sheet {{ box-shadow: none; border: none; page-break-after: always; }} }}
</style></head><body>
  <div class="sheet">
    <div class="chrome"><span>Originality &amp; AI Assessment Report  |  Executive Summary</span><span>Report ID: {report_id}</span></div>
    <div class="kicker">Originality &amp; AI Writing Assessment Report</div>
    <h1>{clean_title}</h1>
    <div style="font-size:13px; color:#475569;">Assessment Date: {now_str}  ·  Sensitivity: {html.escape(str(ai.get('aggressiveness', 'ultra_aggressive')).replace('_', ' ').title())}  ·  Zero-Retention Local Verification</div>

    <div class="kpi-grid">
      <div class="kpi" style="background:#fff1f2; border-top-color:#e11d48;"><div class="lbl">Similarity Index</div><div class="val" style="color:#be123c">{sim_pct:.1f}%</div><div class="sub">{len(sources)} matched source(s)</div></div>
      <div class="kpi" style="background:#ecfeff; border-top-color:#0891b2;"><div class="lbl">AI Detected</div><div class="val" style="color:#0e7490">{ai_pct:.1f}%</div><div class="sub">{ai_gen_pct:.0f}% gen / {ai_para_pct:.0f}% para</div></div>
      <div class="kpi" style="background:#ecfdf5; border-top-color:#059669;"><div class="lbl">Human Written</div><div class="val" style="color:#059669">{human_pct:.1f}%</div><div class="sub">{mixed_pct:.1f}% mixed / uncertain</div></div>
      <div class="kpi" style="background:#fffbeb; border-top-color:#d97706;"><div class="lbl">Integrity Flags</div><div class="val" style="color:#b45309">{len(flags)}</div><div class="sub">Formatting / Unicode</div></div>
    </div>

    <h2>Document Details</h2>
    <div class="details-grid">
      <div>
        <div class="meta-item"><small>Report ID</small><strong>{report_id}</strong></div>
        <div class="meta-item"><small>Original File Name</small><strong>{fname}</strong></div>
        <div class="meta-item"><small>Overall AI Verdict</small><strong>{html.escape(str(ai.get('verdict', 'N/A')))}</strong></div>
        <div class="meta-item"><small>Data Retention</small><strong>Zero-Retention Local Scan (Not Stored or Archived)</strong></div>
      </div>
      <div class="stat-card">
        <div><strong>{doc.get('word_count', 0):,} Words</strong><span>{wb.get('total_prose_words', doc.get('word_count', 0)):,} prose words scored</span></div>
        <div><strong>{doc.get('char_count', 0):,} Characters</strong><span>Normalized document length</span></div>
        <div><strong>{plag.get('sources_scanned', 0)} Sources Checked</strong><span>Web, Academic &amp; Local Corpus</span></div>
      </div>
    </div>

    <h2>Authorship Composition &amp; Detection Signals</h2>
    <div class="comp-bar">
      <div style="width:{human_pct}%; background:#10b981;"></div>
      <div style="width:{mixed_pct}%; background:#f59e0b;"></div>
      <div style="width:{ai_gen_pct}%; background:#06b6d4;"></div>
      <div style="width:{ai_para_pct}%; background:#9333ea;"></div>
    </div>
    <div class="legend">
      <span><i class="sw" style="background:#10b981"></i>Human-Written: <strong>{human_pct:.1f}%</strong></span>
      <span><i class="sw" style="background:#06b6d4"></i>AI-Generated: <strong>{ai_gen_pct:.1f}%</strong></span>
      <span><i class="sw" style="background:#9333ea"></i>AI-Paraphrased: <strong>{ai_para_pct:.1f}%</strong></span>
      <span><i class="sw" style="background:#f59e0b"></i>Mixed: <strong>{mixed_pct:.1f}%</strong></span>
    </div>
    <div class="guidance"><strong>Assessment Guidance:</strong> Automated AI and similarity indicators are statistical signals designed to assist editorial and peer review. Always evaluate highlighted passages in full scholarly context.</div>

    <table>
      <thead><tr><th>Detection Signal</th><th>Measured Score</th><th>Notes</th></tr></thead>
      <tbody>
        <tr><td><strong>DeBERTa-v3-large Neural Classifier</strong></td><td><strong>{round((signals.get('deberta_prob') or 0)*100,1)}%</strong></td><td>Primary supervised transformer</td></tr>
        <tr><td><strong>ModernBERT-8K Long-Context Classifier</strong></td><td><strong>{round((signals.get('modernbert_prob') or 0)*100,1)}%</strong></td><td>Full-document 8,192-token pass</td></tr>
        <tr><td><strong>Fast-DetectGPT &amp; Binoculars</strong></td><td><strong>z={signals.get('fast_detect_z','N/A')} | r={signals.get('binoculars_ratio','N/A')}</strong></td><td>Mean perplexity: {signals.get('avg_perplexity','N/A')}</td></tr>
        <tr><td><strong>Stylometry &amp; Humanizer Forensics</strong></td><td><strong>{round((signals.get('stylometry_prob') or 0)*100,1)}% | Humanizer {round((signals.get('humanizer_prob') or 0)*100,1)}%</strong></td><td>Burstiness CV: {signals.get('burstiness_cv','N/A')} | MTLD: {signals.get('mtld','N/A')}</td></tr>
      </tbody>
    </table>

    <h2>Matched Similarity Sources</h2>
    <table><thead><tr><th style="width:42px">#</th><th>Source</th><th style="width:80px; text-align:right">Match</th></tr></thead><tbody>{sources_rows}</tbody></table>
    {cit_note}

    <h2>Integrity &amp; Manipulation Flags</h2>
    {flags_html}

    <div class="disclaimer"><strong>Disclaimer:</strong> Automated assessments combine neural classifiers, statistical language-model curvature, stylometric forensics, and multi-source similarity matching. Probabilistic indicators may occasionally misclassify formal technical prose or heavily edited text and should not be used as the sole basis for academic decisions without human review.</div>
  </div>

  <div class="sheet">
    <div class="chrome"><span>Originality &amp; AI Assessment Report  |  Annotated Submission</span><span>Report ID: {report_id}</span></div>
    <div class="doc">{body_html}</div>
  </div>
</body></html>"""
    return HTMLResponse(
        content=out,
        headers={"Content-Disposition": f'attachment; filename="{Path(fname).stem}_Originality_AI_Report.html"'},
    )
