"""Document text extraction, 2-column PDF bounding-box alignment, integrity flags, and native PDF/DOCX highlighting."""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Common Cyrillic / Greek / Mathematical homoglyphs spoofed into Latin text
HOMOGLYPH_MAP: dict[str, str] = {
    "\u0430": "a", "\u0410": "A",
    "\u0435": "e", "\u0415": "E",
    "\u043e": "o", "\u041e": "O",
    "\u0440": "p", "\u0420": "P",
    "\u0441": "c", "\u0421": "C",
    "\u0443": "y", "\u0423": "Y",
    "\u0445": "x", "\u0425": "X",
    "\u0456": "i", "\u0406": "I",
    "\u0458": "j", "\u0408": "J",
    "\u0455": "s", "\u0405": "S",
    "\u043a": "k", "\u041a": "K",
    "\u041c": "M", "\u0422": "T", "\u041d": "H", "\u0412": "B",
    "\u0501": "d", "\u051b": "q", "\u051d": "w",
    "\u03b1": "a", "\u0391": "A",
    "\u03b5": "e", "\u0395": "E",
    "\u03bf": "o", "\u039f": "O",
    "\u03c1": "p", "\u03a1": "P",
    "\u03bd": "v", "\u039d": "N",
    "\u03ba": "k", "\u039a": "K",
    "\u03b9": "i", "\u0399": "I",
    "\u03c4": "t", "\u03a4": "T",
    "\u03c7": "x", "\u03a7": "X",
    "\u0392": "B", "\u0397": "H", "\u039c": "M", "\u0396": "Z",
    "\u0261": "g", "\u1d04": "c", "\u217c": "l",
}

INVISIBLE_CHARS: dict[str, str] = {
    "\u200b": "ZERO WIDTH SPACE",
    "\u200c": "ZERO WIDTH NON-JOINER",
    "\u200d": "ZERO WIDTH JOINER",
    "\u200e": "LEFT-TO-RIGHT MARK",
    "\u200f": "RIGHT-TO-LEFT MARK",
    "\ufeff": "BYTE ORDER MARK / ZWNBSP",
    "\u2060": "WORD JOINER",
    "\u2061": "FUNCTION APPLICATION",
    "\u2062": "INVISIBLE TIMES",
    "\u2063": "INVISIBLE SEPARATOR",
    "\u2064": "INVISIBLE PLUS",
    "\u00ad": "SOFT HYPHEN",
    "\u034f": "COMBINING GRAPHEME JOINER",
    "\u061c": "ARABIC LETTER MARK",
    "\u180e": "MONGOLIAN VOWEL SEPARATOR",
    "\u202a": "BIDI LRE", "\u202b": "BIDI RLE", "\u202c": "BIDI PDF",
    "\u202d": "BIDI LRO", "\u202e": "BIDI RLO",
    "\u2066": "BIDI LRI", "\u2067": "BIDI RLI", "\u2068": "BIDI FSI", "\u2069": "BIDI PDI",
}

UNUSUAL_SPACES = {
    "\u00a0", "\u2000", "\u2001", "\u2002", "\u2003", "\u2004", "\u2005", "\u2006",
    "\u2007", "\u2008", "\u2009", "\u200a", "\u202f", "\u205f", "\u3000",
}


@dataclass
class IntegrityFlag:
    kind: str
    severity: str
    title: str
    count: int
    description: str
    samples: list[str] = field(default_factory=list)


@dataclass
class TokenBox:
    """Maps a character slice [start, end) in clean_text to a normalized PDF rect [0..1]."""
    start: int
    end: int
    page: int
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class PageInfo:
    page: int
    width: float
    height: float


@dataclass
class LatexSegment:
    """Maps a slice [clean_start, clean_end) in clean_text back to [raw_start, raw_end) in original .tex."""
    clean_start: int
    clean_end: int
    raw_start: int
    raw_end: int


@dataclass
class ExtractedDocument:
    filename: str
    raw_text: str
    clean_text: str
    word_count: int
    char_count: int
    flags: list[IntegrityFlag] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    pages: list[PageInfo] = field(default_factory=list)
    token_boxes: list[TokenBox] = field(default_factory=list)
    latex_segments: list[LatexSegment] = field(default_factory=list)
    has_pdf_preview: bool = False
    has_latex_preview: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "has_pdf_preview": self.has_pdf_preview,
            "has_latex_preview": self.has_latex_preview,
            "pages": [{"page": p.page, "width": round(p.width, 1), "height": round(p.height, 1)} for p in self.pages],
            "flags": [
                {
                    "kind": f.kind,
                    "severity": f.severity,
                    "title": f.title,
                    "count": f.count,
                    "description": f.description,
                    "samples": f.samples[:12],
                }
                for f in self.flags
            ],
            "metadata": self.metadata,
        }


def _is_near_white_hex(hex_color: str) -> bool:
    c = hex_color.strip().lstrip("#").upper()
    if len(c) != 6:
        return False
    try:
        r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
        return r >= 235 and g >= 235 and b >= 235
    except ValueError:
        return False


def _is_near_white_int(color_int: int) -> bool:
    r = (color_int >> 16) & 255
    g = (color_int >> 8) & 255
    b = color_int & 255
    return r >= 238 and g >= 238 and b >= 238


def _sanitize_token(s: str) -> str:
    """Strip invisible chars & normalize homoglyphs for a single word token."""
    out: list[str] = []
    for ch in s:
        if ch in INVISIBLE_CHARS:
            continue
        if ch in HOMOGLYPH_MAP:
            out.append(HOMOGLYPH_MAP[ch])
        elif ch in UNUSUAL_SPACES:
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def _sort_blocks_two_column(blocks: list[dict[str, Any]], page_w: float) -> list[dict[str, Any]]:
    """Sort PDF text blocks in natural 2-column academic reading order (IEEE/ACM/arXiv).

    Full-width blocks (titles, wide tables, figure captions) partition the page into horizontal
    bands; within each band, left-column blocks precede right-column blocks top-to-bottom.
    """
    text_blocks = [b for b in blocks if b.get("type") == 0 and b.get("lines")]
    if not text_blocks:
        return []

    mid_x = page_w * 0.5
    gutter_pad = page_w * 0.055

    def classify(b: dict[str, Any]) -> str:
        x0, _, x1, _ = b["bbox"]
        if x0 < (mid_x - gutter_pad) and x1 > (mid_x + gutter_pad):
            return "full"
        cx = 0.5 * (x0 + x1)
        return "left" if cx < mid_x else "right"

    # Sort all blocks vertically first to detect full-width horizontal bands
    text_blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))

    # Check whether this page actually has a 2-column layout (both left and right blocks present)
    left_cnt = sum(1 for b in text_blocks if classify(b) == "left")
    right_cnt = sum(1 for b in text_blocks if classify(b) == "right")
    if left_cnt == 0 or right_cnt == 0:
        return text_blocks

    ordered: list[dict[str, Any]] = []
    band_left: list[dict[str, Any]] = []
    band_right: list[dict[str, Any]] = []

    def flush_band() -> None:
        if band_left:
            band_left.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
            ordered.extend(band_left)
            band_left.clear()
        if band_right:
            band_right.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
            ordered.extend(band_right)
            band_right.clear()

    for b in text_blocks:
        cls = classify(b)
        if cls == "full":
            flush_band()
            ordered.append(b)
        elif cls == "left":
            band_left.append(b)
        else:
            band_right.append(b)
    flush_band()
    return ordered


def _extract_pdf_pymupdf(data: bytes) -> tuple[str, str, list[IntegrityFlag], dict[str, Any], list[PageInfo], list[TokenBox]]:
    """Extract PDF in accurate 2-column reading order with normalized word bounding boxes."""
    import pymupdf as fitz

    doc = fitz.open(stream=data, filetype="pdf")
    raw_chunks: list[str] = []
    clean_parts: list[str] = []
    clean_len = 0
    token_boxes: list[TokenBox] = []
    pages_info: list[PageInfo] = []
    tiny_samples: list[str] = []
    white_samples: list[str] = []

    def append_text(s: str) -> None:
        nonlocal clean_len
        if s:
            clean_parts.append(s)
            clean_len += len(s)

    for pno in range(len(doc)):
        page = doc[pno]
        rect = page.rect
        pw, ph = max(float(rect.width), 1.0), max(float(rect.height), 1.0)
        pages_info.append(PageInfo(page=pno, width=pw, height=ph))

        pdict = page.get_text("dict")
        # Scan spans for white text & microscopic font evasion flags
        for b in pdict.get("blocks", []):
            if b.get("type") != 0:
                continue
            for line in b.get("lines", []):
                for sp in line.get("spans", []):
                    stxt = (sp.get("text") or "").strip()
                    if not stxt:
                        continue
                    sz = float(sp.get("size") or 10.0)
                    col = int(sp.get("color") or 0)
                    if 0 < sz <= 2.5 and len(tiny_samples) < 10:
                        tiny_samples.append(stxt[:70])
                    # Ignore white text sitting inside dark figure/table banners by checking page text size
                    if _is_near_white_int(col) and sz >= 4.0 and len(stxt) >= 8 and len(white_samples) < 10:
                        white_samples.append(stxt[:70])

        # Build word list via PyMuPDF words API (exact word boxes!) grouped by block_no & line_no
        raw_words = page.get_text("words")  # (x0, y0, x1, y1, word, block_no, line_no, word_no)
        words_by_block: dict[int, list[tuple[float, float, float, float, str, int, int]]] = {}
        for w in raw_words:
            x0, y0, x1, y1, word_txt, bno, lno, wno = w
            words_by_block.setdefault(bno, []).append((x0, y0, x1, y1, word_txt, lno, wno))

        ordered_blocks = _sort_blocks_two_column(pdict.get("blocks", []), pw)

        if pno > 0 and clean_len > 0:
            append_text("\n\n")

        for b_idx, b in enumerate(ordered_blocks):
            bno = b.get("number")
            b_words = words_by_block.get(bno, [])
            if not b_words:
                continue
            b_words.sort(key=lambda item: (item[5], item[6]))  # line_no, word_no

            if b_idx > 0 and clean_len > 0 and not clean_parts[-1].endswith("\n\n"):
                append_text("\n\n")

            # Group words by line_no to handle IEEE line-wrap hyphenation cleanly
            lines_map: list[list[tuple[float, float, float, float, str]]] = []
            cur_lno = None
            for x0, y0, x1, y1, wtxt, lno, _wno in b_words:
                if lno != cur_lno:
                    lines_map.append([])
                    cur_lno = lno
                lines_map[-1].append((x0, y0, x1, y1, wtxt))

            pending_hyphen_prefix: tuple[int, str] | None = None

            for li, line_words in enumerate(lines_map):
                for wi, (x0, y0, x1, y1, wtxt) in enumerate(line_words):
                    raw_chunks.append(wtxt)
                    sanitized = _sanitize_token(wtxt).strip()
                    if not sanitized:
                        continue

                    nx0, ny0 = max(0.0, x0 / pw), max(0.0, y0 / ph)
                    nx1, ny1 = min(1.0, x1 / pw), min(1.0, y1 / ph)

                    # De-hyphenate words split across two lines (e.g., "sim-" + "ulator" -> "simulator")
                    is_last_on_line = (wi == len(line_words) - 1) and (li < len(lines_map) - 1)
                    if pending_hyphen_prefix is not None:
                        start_idx = clean_len
                        append_text(sanitized)
                        token_boxes.append(TokenBox(start_idx, clean_len, pno, nx0, ny0, nx1, ny1))
                        pending_hyphen_prefix = None
                        continue

                    if clean_len > 0 and not clean_parts[-1].endswith(("\n", " ")):
                        append_text(" ")

                    if (
                        is_last_on_line
                        and len(sanitized) >= 3
                        and sanitized.endswith("-")
                        and not sanitized.endswith("--")
                        and sanitized[-2].isalpha()
                    ):
                        stem = sanitized[:-1]
                        start_idx = clean_len
                        append_text(stem)
                        token_boxes.append(TokenBox(start_idx, clean_len, pno, nx0, ny0, nx1, ny1))
                        pending_hyphen_prefix = (start_idx, stem)
                    else:
                        start_idx = clean_len
                        append_text(sanitized)
                        token_boxes.append(TokenBox(start_idx, clean_len, pno, nx0, ny0, nx1, ny1))

    doc.close()
    raw_text = " ".join(raw_chunks)
    clean_text = "".join(clean_parts)

    flags: list[IntegrityFlag] = []
    if tiny_samples:
        flags.append(IntegrityFlag(
            kind="tiny_font",
            severity="high",
            title="Microscopic PDF Font Size (<= 2.5pt)",
            count=len(tiny_samples),
            description="Microscopic text detected in PDF content stream, often used to inject hidden words against plagiarism/AI checkers.",
            samples=tiny_samples[:8],
        ))

    meta = {"format": "pdf", "pages": len(pages_info)}
    return raw_text, clean_text, flags, meta, pages_info, token_boxes


def resolve_span_boxes(
    start: int,
    end: int,
    token_boxes: list[TokenBox],
) -> list[dict[str, Any]]:
    """Resolve a character range [start, end) in clean_text into tight merged line highlight rects."""
    if not token_boxes or end <= start:
        return []

    # Binary search for first token with token.end > start
    lo, hi = 0, len(token_boxes)
    while lo < hi:
        mid = (lo + hi) // 2
        if token_boxes[mid].end <= start:
            lo = mid + 1
        else:
            hi = mid

    hits: list[TokenBox] = []
    for i in range(lo, len(token_boxes)):
        tb = token_boxes[i]
        if tb.start >= end:
            break
        if tb.end > start:
            hits.append(tb)

    if not hits:
        return []

    # Merge tokens on the same page and same visual line (never bridging across a 2-column gutter!)
    merged: list[dict[str, Any]] = []
    for tb in hits:
        if merged:
            prev = merged[-1]
            same_page = prev["page"] == tb.page
            line_h = max(prev["y1"] - prev["y0"], tb.y1 - tb.y0, 0.008)
            same_line = abs(prev["y0"] - tb.y0) <= line_h * 0.65 and abs(prev["y1"] - tb.y1) <= line_h * 0.65
            horiz_gap = tb.x0 - prev["x1"]
            if same_page and same_line and -0.02 <= horiz_gap <= 0.045:
                prev["x0"] = min(prev["x0"], tb.x0)
                prev["y0"] = min(prev["y0"], tb.y0)
                prev["x1"] = max(prev["x1"], tb.x1)
                prev["y1"] = max(prev["y1"], tb.y1)
                continue
        merged.append({
            "page": tb.page,
            "x0": round(tb.x0, 4),
            "y0": round(tb.y0, 4),
            "x1": round(tb.x1, 4),
            "y1": round(tb.y1, 4),
        })
    return merged


def render_pdf_page_png(pdf_bytes: bytes, page_num: int, dpi: int = 150) -> bytes:
    """Render a single PDF page to PNG bytes for crisp browser display."""
    import pymupdf as fitz

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if page_num < 0 or page_num >= len(doc):
            raise IndexError(f"Page {page_num} out of range (0..{len(doc) - 1})")
        page = doc[page_num]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    c = hex_color.strip().lstrip("#")
    if len(c) != 6:
        return (0.88, 0.11, 0.28)
    return (int(c[0:2], 16) / 255.0, int(c[2:4], 16) / 255.0, int(c[4:6], 16) / 255.0)


def _draw_running_chrome(
    page,
    *,
    page_num: int,
    total_pages: int,
    section_label: str,
    report_id: str,
    subtle: bool = False,
) -> None:
    """Draw clean, neutral academic header & footer chrome (zero brand watermarks)."""
    import pymupdf as fitz

    pw, ph = float(page.rect.width), float(page.rect.height)
    muted = (0.42, 0.48, 0.56)
    rule = (0.85, 0.88, 0.92)
    fs = 7.5 if subtle else 8.2
    margin_x = 42.0 if not subtle else 26.0

    # Top header
    y_top = 15.0 if subtle else 30.0
    left_txt = f"Page {page_num} of {total_pages}  |  {section_label}"
    right_txt = f"Report ID: {report_id}"
    page.insert_text(fitz.Point(margin_x, y_top), left_txt, fontsize=fs, fontname="helv", color=muted)
    rw = fitz.get_text_length(right_txt, fontname="helv", fontsize=fs)
    page.insert_text(fitz.Point(pw - margin_x - rw, y_top), right_txt, fontsize=fs, fontname="helv", color=muted)
    if not subtle:
        page.draw_line(fitz.Point(margin_x, y_top + 8), fitz.Point(pw - margin_x, y_top + 8), color=rule, width=0.6)

    # Bottom footer
    y_bot = ph - (10.0 if subtle else 24.0)
    if not subtle:
        page.draw_line(fitz.Point(margin_x, y_bot - 12), fitz.Point(pw - margin_x, y_bot - 12), color=rule, width=0.6)
    page.insert_text(fitz.Point(margin_x, y_bot), left_txt, fontsize=fs, fontname="helv", color=muted)
    page.insert_text(fitz.Point(pw - margin_x - rw, y_bot), right_txt, fontsize=fs, fontname="helv", color=muted)


def render_annotated_pdf(
    pdf_bytes: bytes,
    *,
    ai_sentences: list[dict[str, Any]],
    plag_spans: list[dict[str, Any]],
    mode: str = "combined",
    report_meta: dict[str, Any] | None = None,
) -> bytes:
    """Build an official multi-page Originality & AI Assessment PDF:
    - Page 1: Executive Cover Page (Document Details + Key Metrics)
    - Page 2: Assessment Overview (AI vs Human Breakdown + Similarity + Ensemble Signals + Matched Sources)
    - Pages 3..N: Original Uploaded Manuscript with Crisp Native Highlight Overlays & Numbered Source Badges
    """
    import datetime
    import pymupdf as fitz

    meta = report_meta or {}
    src_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    out_doc = fitz.open()
    try:
        orig_pages = len(src_doc)
        total_pages = orig_pages + 2
        pw, ph = 612.0, 792.0  # US Letter official report pages
        mx = 44.0

        # Palette (clean institutional slate/navy/emerald/cyan/purple/crimson)
        c_ink = (0.06, 0.09, 0.16)
        c_sub = (0.33, 0.40, 0.49)
        c_muted = (0.47, 0.53, 0.62)
        c_rule = (0.83, 0.87, 0.91)
        c_card = (0.97, 0.98, 0.99)
        c_navy = (0.09, 0.15, 0.27)
        c_crimson = (0.82, 0.11, 0.28)
        c_cyan = (0.03, 0.55, 0.68)
        c_purple = (0.55, 0.20, 0.88)
        c_green = (0.03, 0.54, 0.38)
        c_amber = (0.82, 0.48, 0.04)

        report_id = str(meta.get("report_id") or "AIR-LOCAL-0001")
        filename = str(meta.get("filename") or "Submitted_Manuscript.pdf")
        doc_title = str(meta.get("title") or Path(filename).stem.replace("_", " ").replace("-", " ").strip())
        now_str = datetime.datetime.now().strftime("%b %d, %Y, %I:%M %p")
        file_size_kb = float(meta.get("file_size_kb") or (len(pdf_bytes) / 1024.0))
        word_count = int(meta.get("word_count") or 0)
        char_count = int(meta.get("char_count") or 0)
        aggressiveness = str(meta.get("aggressiveness") or "ultra_aggressive").replace("_", " ").title()

        ai_data = meta.get("ai") or {}
        plag_data = meta.get("plagiarism") or {}
        flags_list = meta.get("flags") or []
        citations_data = meta.get("citations") or {}

        sim_pct = float(plag_data.get("overall_similarity_percent") or 0.0)
        ai_pct = float(ai_data.get("overall_ai_percent") or 0.0)
        ai_gen_pct = float(ai_data.get("ai_generated_percent") or 0.0)
        ai_para_pct = float(ai_data.get("ai_paraphrased_percent") or 0.0)
        mix_pct = float(ai_data.get("mixed_percent") or 0.0)
        hum_pct = float(ai_data.get("human_percent") if ai_data.get("human_percent") is not None else max(0.0, 100.0 - ai_pct - mix_pct))
        verdict = str(ai_data.get("verdict") or "Assessment Completed")
        wb = ai_data.get("word_breakdown") or {}
        prose_words = int(wb.get("total_prose_words") or word_count)

        # =====================================================================
        # PAGE 1: OFFICIAL COVER PAGE
        # =====================================================================
        p1 = out_doc.new_page(width=pw, height=ph)
        # Sleek top accent strip
        p1.draw_rect(fitz.Rect(0, 0, pw, 6), color=c_navy, fill=c_navy)
        _draw_running_chrome(p1, page_num=1, total_pages=total_pages, section_label="Cover Page", report_id=report_id)

        # Report category kicker
        p1.insert_text(fitz.Point(mx, 96), "ORIGINALITY & AI WRITING ASSESSMENT REPORT", fontsize=9.5, fontname="hebo", color=c_cyan)

        # Large bold document title (wrapped cleanly)
        p1.insert_textbox(
            fitz.Rect(mx, 114, pw - mx, 224),
            doc_title[:220],
            fontsize=22,
            fontname="hebo",
            color=c_ink,
            lineheight=1.22,
        )

        # Subtitle metadata line
        p1.insert_text(
            fitz.Point(mx, 238),
            f"Comprehensive Document Verification  ·  Mode: {mode.title()}  ·  Sensitivity: {aggressiveness}",
            fontsize=10.5,
            fontname="helv",
            color=c_sub,
        )
        p1.draw_line(fitz.Point(mx, 258), fitz.Point(pw - mx, 258), color=c_rule, width=1.0)

        # Executive Score Strip (4 clean institutional cards)
        y_cards = 278.0
        card_w = (pw - 2 * mx - 24) / 4.0
        card_h = 84.0
        kpi_cards = [
            ("SIMILARITY INDEX", f"{sim_pct:.1f}%", f"{len(plag_data.get('sources') or [])} matched source(s)", c_crimson, (0.996, 0.945, 0.953)),
            ("AI DETECTED", f"{ai_pct:.1f}%", f"{ai_gen_pct:.0f}% gen / {ai_para_pct:.0f}% para", c_cyan, (0.925, 0.992, 0.998)),
            ("HUMAN WRITTEN", f"{hum_pct:.1f}%", f"{mix_pct:.1f}% mixed / uncertain", c_green, (0.925, 0.992, 0.961)),
            ("INTEGRITY FLAGS", f"{len(flags_list)}", "Hidden chars / spoofing" if flags_list else "No manipulation flags", c_amber if flags_list else c_sub, (0.998, 0.976, 0.925) if flags_list else c_card),
        ]
        for idx_k, (klbl, kval, ksub, kcol, kbg) in enumerate(kpi_cards):
            cx0 = mx + idx_k * (card_w + 8.0)
            rect_c = fitz.Rect(cx0, y_cards, cx0 + card_w, y_cards + card_h)
            p1.draw_rect(rect_c, color=c_rule, fill=kbg, width=0.8)
            p1.draw_rect(fitz.Rect(cx0, y_cards, cx0 + card_w, y_cards + 3.5), color=kcol, fill=kcol)
            p1.insert_text(fitz.Point(cx0 + 10, y_cards + 18), klbl, fontsize=7.5, fontname="hebo", color=c_sub)
            p1.insert_text(fitz.Point(cx0 + 10, y_cards + 50), kval, fontsize=22, fontname="hebo", color=kcol)
            p1.insert_text(fitz.Point(cx0 + 10, y_cards + 70), ksub[:26], fontsize=7.5, fontname="helv", color=c_sub)

        # Document Details Section (2-column structured details + right statistics box)
        y_det = 398.0
        p1.insert_text(fitz.Point(mx, y_det), "Document Details", fontsize=13.5, fontname="hebo", color=c_ink)
        p1.draw_line(fitz.Point(mx, y_det + 8), fitz.Point(pw - mx, y_det + 8), color=c_rule, width=0.7)

        details_rows = [
            ("Report ID", report_id),
            ("Assessment Date", now_str),
            ("Original File Name", filename[:64]),
            ("File Size", f"{file_size_kb:.1f} KB" if file_size_kb < 1024 else f"{file_size_kb / 1024.0:.2f} MB"),
            ("Overall AI Verdict", verdict),
            ("Data Retention", "Zero-Retention Local Scan (Document not stored or archived)"),
        ]
        y_row = y_det + 30.0
        for dlbl, dval in details_rows:
            p1.insert_text(fitz.Point(mx, y_row), dlbl, fontsize=8.5, fontname="helv", color=c_muted)
            p1.insert_text(fitz.Point(mx, y_row + 13), dval, fontsize=10.0, fontname="hebo", color=c_ink)
            y_row += 34.0

        # Right-hand gray statistics card (inspired by clean cover summary box)
        stat_box = fitz.Rect(pw - mx - 175, y_det + 22, pw - mx, y_det + 178)
        p1.draw_rect(stat_box, color=c_rule, fill=c_card, width=0.8)
        stat_items = [
            (f"{orig_pages} Page{'s' if orig_pages != 1 else ''}", "Manuscript Length"),
            (f"{word_count:,} Words", f"{prose_words:,} prose words scored"),
            (f"{char_count:,} Characters", "Normalized text"),
            (f"{int(plag_data.get('sources_scanned') or 0)} Sources Checked", "Web, Academic & Local"),
        ]
        sy = stat_box.y0 + 24
        for big_s, sub_s in stat_items:
            p1.insert_text(fitz.Point(stat_box.x0 + 16, sy), big_s, fontsize=11.0, fontname="hebo", color=c_ink)
            p1.insert_text(fitz.Point(stat_box.x0 + 16, sy + 12), sub_s, fontsize=7.8, fontname="helv", color=c_muted)
            sy += 34

        # Report structure footer note on cover page (strict ASCII dashes for built-in Helvetica font!)
        ms_range = f"Page 3" if total_pages == 3 else f"Pages 3-{total_pages}"
        p1.draw_rect(fitz.Rect(mx, ph - 110, pw - mx, ph - 58), color=c_rule, fill=c_card, width=0.7)
        p1.insert_textbox(
            fitz.Rect(mx + 12, ph - 102, pw - mx - 12, ph - 62),
            f"Report Structure:  Page 1 - Executive Cover Page   |   Page 2 - AI Writing & Similarity Overview   |   {ms_range} - Original Manuscript with Inline Highlights",
            fontsize=8.5,
            fontname="helv",
            color=c_sub,
        )

        # =====================================================================
        # PAGE 2: AI WRITING & SIMILARITY ASSESSMENT OVERVIEW
        # =====================================================================
        p2 = out_doc.new_page(width=pw, height=ph)
        p2.draw_rect(fitz.Rect(0, 0, pw, 6), color=c_navy, fill=c_navy)
        _draw_running_chrome(p2, page_num=2, total_pages=total_pages, section_label="Assessment Overview", report_id=report_id)

        # Top Left Hero: AI vs Human headline + stacked composition bar
        y2 = 66.0
        p2.insert_text(fitz.Point(mx, y2 + 18), f"{ai_pct:.1f}% detected as AI", fontsize=21, fontname="hebo", color=c_ink)
        p2.insert_textbox(
            fitz.Rect(mx, y2 + 26, mx + 275, y2 + 64),
            f"Combined estimate of likely AI-generated ({ai_gen_pct:.1f}%) and AI-paraphrased ({ai_para_pct:.1f}%) prose. Estimated {hum_pct:.1f}% human-written and {mix_pct:.1f}% mixed.",
            fontsize=8.8,
            fontname="helv",
            color=c_sub,
            lineheight=1.3,
        )

        # Top Right Guidance Callout Box (soft institutional blue)
        guide_rect = fitz.Rect(pw - mx - 235, y2, pw - mx, y2 + 76)
        p2.draw_rect(guide_rect, color=(0.75, 0.86, 0.96), fill=(0.93, 0.97, 1.0), width=0.8)
        p2.draw_rect(fitz.Rect(guide_rect.x0, guide_rect.y0, guide_rect.x0 + 4, guide_rect.y1), color=c_cyan, fill=c_cyan)
        p2.insert_text(fitz.Point(guide_rect.x0 + 12, guide_rect.y0 + 18), "Assessment Guidance", fontsize=9.0, fontname="hebo", color=c_navy)
        p2.insert_textbox(
            fitz.Rect(guide_rect.x0 + 12, guide_rect.y0 + 25, guide_rect.x1 - 10, guide_rect.y1 - 6),
            "Automated AI and similarity indicators are statistical signals designed to assist editorial and peer review. Always evaluate highlighted passages in full scholarly context.",
            fontsize=7.8,
            fontname="helv",
            color=c_sub,
            lineheight=1.3,
        )

        # Stacked Authorship Composition Bar
        bar_y = y2 + 88.0
        bar_w = pw - 2 * mx
        bar_h = 12.0
        p2.draw_rect(fitz.Rect(mx, bar_y, mx + bar_w, bar_y + bar_h), color=c_rule, fill=(0.91, 0.93, 0.96), width=0.5)
        bx = mx
        for frac_pct, bcol in [(hum_pct, c_green), (mix_pct, c_amber), (ai_gen_pct, c_cyan), (ai_para_pct, c_purple)]:
            seg_w = bar_w * max(0.0, min(100.0, frac_pct)) / 100.0
            if seg_w > 0.5:
                p2.draw_rect(fitz.Rect(bx, bar_y, bx + seg_w, bar_y + bar_h), color=bcol, fill=bcol)
                bx += seg_w

        # Color-coded Authorship Legend Grid
        leg_y = bar_y + 24.0
        leg_items = [
            (c_green, f"Human-Written: {hum_pct:.1f}%", f"{int(wb.get('human_words') or 0):,} words"),
            (c_cyan, f"AI-Generated: {ai_gen_pct:.1f}%", f"{int(wb.get('ai_generated_words') or 0):,} words"),
            (c_purple, f"AI-Paraphrased: {ai_para_pct:.1f}%", f"{int(wb.get('ai_paraphrased_words') or 0):,} words"),
            (c_amber, f"Mixed / Uncertain: {mix_pct:.1f}%", f"{int(wb.get('mixed_words') or 0):,} words"),
        ]
        col_w = bar_w / 4.0
        for idx_l, (lcol, lmain, lsub) in enumerate(leg_items):
            lx = mx + idx_l * col_w
            p2.draw_rect(fitz.Rect(lx, leg_y - 7, lx + 8, leg_y + 1), color=lcol, fill=lcol)
            p2.insert_text(fitz.Point(lx + 12, leg_y), lmain, fontsize=8.3, fontname="hebo", color=c_ink)
            p2.insert_text(fitz.Point(lx + 12, leg_y + 11), lsub, fontsize=7.4, fontname="helv", color=c_muted)

        # Detection Ensemble Diagnostics Table
        y_sig = leg_y + 34.0
        p2.insert_text(fitz.Point(mx, y_sig), "Multi-Model Detection Signals", fontsize=11.5, fontname="hebo", color=c_ink)
        p2.draw_line(fitz.Point(mx, y_sig + 6), fitz.Point(pw - mx, y_sig + 6), color=c_rule, width=0.7)

        sigs = ai_data.get("signals") or {}
        sig_rows = [
            ("DeBERTa-v3-large Neural Classifier", f"{(sigs.get('deberta_prob') or 0) * 100:.1f}%" if sigs.get("deberta_prob") is not None else "N/A", "Primary supervised transformer"),
            ("ModernBERT-8K Long-Context Classifier", f"{(sigs.get('modernbert_prob') or 0) * 100:.1f}%" if sigs.get("modernbert_prob") is not None else "N/A", "Full-document 8,192-token pass"),
            ("Fast-DetectGPT & Binoculars Statistical", f"z={sigs.get('fast_detect_z', 'N/A')}  |  r={sigs.get('binoculars_ratio', 'N/A')}", f"Mean perplexity: {sigs.get('avg_perplexity', 'N/A')}"),
            ("Domain-Calibrated & Forensic Stylometry", f"{(sigs.get('stylometry_prob') or 0) * 100:.1f}%  |  Humanizer: {(sigs.get('humanizer_prob') or 0) * 100:.1f}%", f"Burstiness CV: {sigs.get('burstiness_cv', 'N/A')}  |  MTLD: {sigs.get('mtld', 'N/A')}"),
        ]
        sy2 = y_sig + 22.0
        for sname, sval, snote in sig_rows:
            p2.draw_rect(fitz.Rect(mx, sy2 - 11, pw - mx, sy2 + 7), color=c_card, fill=c_card)
            p2.insert_text(fitz.Point(mx + 6, sy2), sname, fontsize=8.5, fontname="hebo", color=c_ink)
            p2.insert_text(fitz.Point(mx + 225, sy2), sval, fontsize=8.5, fontname="hebo", color=c_navy)
            p2.insert_text(fitz.Point(mx + 375, sy2), snote[:36], fontsize=7.8, fontname="helv", color=c_muted)
            sy2 += 22.0

        # Similarity & Matched Sources Summary
        y_plag = sy2 + 14.0
        brk = plag_data.get("breakdown") or {}
        p2.insert_text(fitz.Point(mx, y_plag), f"Similarity Overview - {sim_pct:.1f}% Overall Match", fontsize=11.5, fontname="hebo", color=c_ink)
        p2.insert_text(
            fitz.Point(pw - mx - 235, y_plag),
            f"Internet: {brk.get('internet_percent', 0)}%   ·   Publications: {brk.get('publications_percent', 0)}%   ·   Local: {brk.get('local_corpus_percent', 0)}%",
            fontsize=8.0,
            fontname="hebo",
            color=c_crimson,
        )
        p2.draw_line(fitz.Point(mx, y_plag + 6), fitz.Point(pw - mx, y_plag + 6), color=c_rule, width=0.7)

        sources = (plag_data.get("sources") or [])[:8]
        ry = y_plag + 22.0
        if sources:
            for src in sources:
                srgb = _hex_to_rgb01(src.get("color", "#E11D48"))
                p2.draw_rect(fitz.Rect(mx, ry - 9, mx + 16, ry + 3), color=srgb, fill=srgb)
                p2.insert_text(fitz.Point(mx + 4.5, ry), str(src["rank"]), fontsize=7.5, fontname="hebo", color=(1, 1, 1))
                stitle = (src.get("title") or "Matched Source")[:68]
                smeta = f"{src.get('category', '')} · {src.get('provider', '')} · {src.get('match_type', '').replace('_', ' ').upper()}"
                p2.insert_text(fitz.Point(mx + 23, ry - 1), stitle, fontsize=8.3, fontname="hebo", color=c_ink)
                p2.insert_text(fitz.Point(mx + 23, ry + 9), smeta, fontsize=7.2, fontname="helv", color=c_muted)
                pct_str = f"{src.get('match_percent', 0)}%"
                pw_txt = fitz.get_text_length(pct_str, fontname="hebo", fontsize=9.0)
                p2.insert_text(fitz.Point(pw - mx - pw_txt, ry + 2), pct_str, fontsize=9.0, fontname="hebo", color=c_ink)
                p2.draw_line(fitz.Point(mx, ry + 14), fitz.Point(pw - mx, ry + 14), color=(0.92, 0.94, 0.96), width=0.5)
                ry += 24.0
        else:
            p2.insert_text(fitz.Point(mx, ry), "No overlapping external or corpus sources exceeded the similarity threshold.", fontsize=8.8, fontname="helv", color=c_muted)
            ry += 22.0

        # Citations & Integrity Summary line
        if citations_data and citations_data.get("found", 0) > 0 and ry < ph - 115:
            ry += 8.0
            p2.insert_text(
                fitz.Point(mx, ry),
                f"Reference Verification:  {citations_data.get('verified', 0)} Verified  ·  {citations_data.get('mismatch', 0)} Mismatch  ·  {citations_data.get('unverified', 0)} Unverified (of {citations_data.get('found', 0)} references)",
                fontsize=8.5,
                fontname="hebo",
                color=c_navy,
            )

        # Disclaimer at bottom of Page 2
        p2.draw_line(fitz.Point(mx, ph - 102), fitz.Point(pw - mx, ph - 102), color=c_rule, width=0.6)
        p2.insert_text(fitz.Point(mx, ph - 90), "Methodology & Interpretation Disclaimer", fontsize=8.2, fontname="hebo", color=c_sub)
        p2.insert_textbox(
            fitz.Rect(mx, ph - 84, pw - mx, ph - 38),
            "This report combines multi-architecture neural classifiers, statistical language-model curvature, stylometric forensics, and multi-source similarity matching. Automated assessments are probabilistic and may occasionally misclassify formal technical prose or heavily edited text. Results should not be used as the sole basis for academic decisions without human review.",
            fontsize=7.3,
            fontname="helv",
            color=c_muted,
            lineheight=1.32,
        )

        # =====================================================================
        # PAGES 3..N: ORIGINAL MANUSCRIPT PAGES WITH CRISP INLINE HIGHLIGHTS
        # =====================================================================
        out_doc.insert_pdf(src_doc)
        plag_starts = {p["start"] for p in plag_spans}

        # Add subtle margin chrome to each manuscript page (pages 2..total_pages-1 in 0-index)
        for idx_orig in range(orig_pages):
            mpage = out_doc[idx_orig + 2]
            _draw_running_chrome(
                mpage,
                page_num=idx_orig + 3,
                total_pages=total_pages,
                section_label="Annotated Manuscript",
                report_id=report_id,
                subtle=True,
            )

        # 1. AI Writing highlights (Cyan = AI-Generated, Purple = AI-Paraphrased, Amber = Mixed)
        if mode in ("combined", "ai"):
            for s in ai_sentences:
                if mode == "combined" and s["start"] in plag_starts:
                    continue
                lbl = s.get("label")
                if lbl == "ai_generated":
                    rgb = (0.18, 0.76, 0.88)
                elif lbl == "ai_paraphrased":
                    rgb = (0.74, 0.45, 0.95)
                elif lbl == "mixed":
                    rgb = (0.98, 0.80, 0.30)
                else:
                    continue
                for b in s.get("boxes") or []:
                    page = out_doc[b["page"] + 2]
                    mpw, mph = page.rect.width, page.rect.height
                    r = fitz.Rect(b["x0"] * mpw, b["y0"] * mph, b["x1"] * mpw, b["y1"] * mph)
                    annot = page.add_highlight_annot(r)
                    annot.set_colors(stroke=rgb)
                    annot.set_opacity(0.36 if lbl != "mixed" else 0.24)
                    annot.set_info(
                        title="AI Assessment",
                        content=f"{lbl.replace('_', ' ').title()} ({round(s.get('ai_prob', 0) * 100)}%)" + (
                            " — " + "; ".join(s.get("reasons") or []) if s.get("reasons") else ""
                        ),
                    )
                    annot.update()

        # 2. Plagiarism highlights + numbered rank pills
        if mode in ("combined", "similarity"):
            for p in plag_spans:
                rgb = _hex_to_rgb01(p.get("color", "#E11D48"))
                boxes = p.get("boxes") or []
                for idx_b, b in enumerate(boxes):
                    page = out_doc[b["page"] + 2]
                    mpw, mph = page.rect.width, page.rect.height
                    r = fitz.Rect(b["x0"] * mpw, b["y0"] * mph, b["x1"] * mpw, b["y1"] * mph)
                    annot = page.add_highlight_annot(r)
                    annot.set_colors(stroke=rgb)
                    annot.set_opacity(0.34)
                    annot.set_info(
                        title=f"Matched Source [{p['rank']}] ({p['match_type']})",
                        content=f"{p.get('source_title', '')} — {round(p.get('similarity', 0) * 100)}% match",
                    )
                    annot.update()
                    if idx_b == 0:
                        # Place badge cleanly in left gutter if near column start, else slightly above line start so it never covers adjacent text
                        near_col_edge = (b["x0"] < 0.14) or (0.48 <= b["x0"] <= 0.56)
                        if near_col_edge:
                            bx = max(2.0, r.x0 - 13.0)
                            by = r.y0
                        else:
                            bx = r.x0
                            by = max(2.0, r.y0 - 9.0)
                        badge_rect = fitz.Rect(bx, by, bx + 11.5, by + 9.0)
                        page.draw_rect(badge_rect, color=rgb, fill=rgb)
                        page.insert_text(
                            fitz.Point(bx + 2.4, by + 7.2),
                            str(p["rank"]),
                            fontsize=6.5,
                            fontname="hebo",
                            color=(1, 1, 1),
                        )

        return out_doc.tobytes(garbage=3, deflate=True)
    finally:
        src_doc.close()
        out_doc.close()


def _extract_docx(data: bytes) -> tuple[str, list[IntegrityFlag], dict[str, Any]]:
    import docx
    from docx.oxml.ns import qn

    doc = docx.Document(io.BytesIO(data))
    paragraphs: list[str] = []
    hidden_runs: list[str] = []
    white_runs: list[str] = []
    tiny_runs: list[str] = []

    def inspect_paragraph(p) -> str:
        text_parts: list[str] = []
        for run in p.runs:
            txt = run.text or ""
            if not txt.strip():
                text_parts.append(txt)
                continue
            rPr = run._r.find(qn("w:rPr"))
            is_hidden = False
            if rPr is not None:
                vanish = rPr.find(qn("w:vanish"))
                web_hidden = rPr.find(qn("w:webHidden"))
                if vanish is not None and vanish.get(qn("w:val"), "true").lower() not in ("false", "0"):
                    hidden_runs.append(txt.strip()[:80])
                    is_hidden = True
                elif web_hidden is not None:
                    hidden_runs.append(txt.strip()[:80])
                    is_hidden = True

                color_el = rPr.find(qn("w:color"))
                if color_el is not None:
                    val = color_el.get(qn("w:val"), "")
                    if val and _is_near_white_hex(val):
                        white_runs.append(txt.strip()[:80])

                sz_el = rPr.find(qn("w:sz"))
                if sz_el is not None:
                    try:
                        if int(sz_el.get(qn("w:val"), "20")) <= 6:
                            tiny_runs.append(txt.strip()[:80])
                    except ValueError:
                        pass
            if not is_hidden:
                text_parts.append(txt)
        return "".join(text_parts)

    for p in doc.paragraphs:
        t = inspect_paragraph(p)
        if t.strip():
            paragraphs.append(t)

    for table in doc.tables:
        for row in table.rows:
            row_cells = []
            for cell in row.cells:
                ct = " ".join(inspect_paragraph(p).strip() for p in cell.paragraphs if p.text.strip())
                if ct:
                    row_cells.append(ct)
            if row_cells:
                paragraphs.append(" | ".join(row_cells))

    flags: list[IntegrityFlag] = []
    if hidden_runs:
        flags.append(IntegrityFlag(
            kind="hidden_text",
            severity="critical",
            title="Hidden Text Runs Detected (DOCX vanish)",
            count=len(hidden_runs),
            description="Text marked invisible via Word's hidden/vanish attribute. Commonly used to poison AI detectors or inflate word counts.",
            samples=hidden_runs[:8],
        ))
    if white_runs:
        flags.append(IntegrityFlag(
            kind="white_text",
            severity="critical",
            title="White / Near-White Text Detected",
            count=len(white_runs),
            description="Text colored white/near-white (#EBEBEB-#FFFFFF) to hide characters from human readers while altering automated checks.",
            samples=white_runs[:8],
        ))
    if tiny_runs:
        flags.append(IntegrityFlag(
            kind="tiny_font",
            severity="high",
            title="Microscopic Font Size (<= 3pt) Detected",
            count=len(tiny_runs),
            description="Text rendered at 3pt or smaller, a known Turnitin evasion tactic for hiding dummy words or white punctuation.",
            samples=tiny_runs[:8],
        ))

    meta = {"format": "docx", "paragraphs": len(paragraphs)}
    return "\n\n".join(paragraphs), flags, meta


def render_annotated_docx(
    docx_bytes: bytes,
    *,
    ai_sentences: list[dict[str, Any]],
    plag_spans: list[dict[str, Any]],
) -> bytes:
    """Highlight detected AI and plagiarized sentences directly inside the original DOCX file."""
    import docx
    from docx.enum.text import WD_COLOR_INDEX

    doc = docx.Document(io.BytesIO(docx_bytes))
    plag_snippets = [p["matched_text"][:70].lower() for p in plag_spans if len(p.get("matched_text", "")) >= 18]
    ai_gen_snips = [s["text"][:70].lower() for s in ai_sentences if s.get("label") == "ai_generated" and len(s["text"]) >= 18]
    ai_para_snips = [s["text"][:70].lower() for s in ai_sentences if s.get("label") == "ai_paraphrased" and len(s["text"]) >= 18]

    for p in doc.paragraphs:
        ptxt = (p.text or "").lower()
        if len(ptxt) < 18:
            continue
        color = None
        if any(sn in ptxt for sn in plag_snippets):
            color = WD_COLOR_INDEX.PINK
        elif any(sn in ptxt for sn in ai_para_snips):
            color = WD_COLOR_INDEX.VIOLET
        elif any(sn in ptxt for sn in ai_gen_snips):
            color = WD_COLOR_INDEX.TURQUOISE
        if color is not None:
            for run in p.runs:
                if run.text and run.text.strip():
                    run.font.highlight_color = color

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def scan_text_integrity(raw_text: str) -> tuple[str, list[IntegrityFlag]]:
    """Detect Unicode spoofing, invisible characters, homoglyphs, and normalize text."""
    flags: list[IntegrityFlag] = []

    inv_hits: dict[str, int] = {}
    for ch in raw_text:
        if ch in INVISIBLE_CHARS:
            label = f"U+{ord(ch):04X} ({INVISIBLE_CHARS[ch]})"
            inv_hits[label] = inv_hits.get(label, 0) + 1

    if inv_hits:
        total_inv = sum(inv_hits.values())
        flags.append(IntegrityFlag(
            kind="invisible_chars",
            severity="critical" if total_inv >= 3 else "high",
            title="Hidden Zero-Width / Invisible Unicode Characters",
            count=total_inv,
            description="Invisible Unicode characters inserted inside text. Classic AI-detector and plagiarism bypass tactic (Turnitin Flags).",
            samples=[f"{k}: {v}x" for k, v in sorted(inv_hits.items(), key=lambda x: -x[1])[:8]],
        ))

    homoglyph_words: list[str] = []
    homoglyph_count = 0
    for match in re.finditer(r"\S+", raw_text):
        token = match.group(0)
        has_latin = any("LATIN" in unicodedata.name(c, "") for c in token if c.isalpha())
        bad_chars = [c for c in token if c in HOMOGLYPH_MAP]
        if bad_chars and (has_latin or len(bad_chars) <= 3):
            homoglyph_count += len(bad_chars)
            if len(homoglyph_words) < 10:
                codes = ",".join(f"U+{ord(c):04X}" for c in bad_chars[:3])
                homoglyph_words.append(f"'{token}' ({codes})")

    if homoglyph_count > 0:
        flags.append(IntegrityFlag(
            kind="homoglyph_spoofing",
            severity="critical",
            title="Replaced Characters / Homoglyph Spoofing Detected",
            count=homoglyph_count,
            description="Cyrillic or Greek lookalike characters substituted for Latin letters inside words (Turnitin 'Replaced Characters' flag). Normalized automatically before scanning.",
            samples=homoglyph_words,
        ))

    unusual_space_count = sum(1 for c in raw_text if c in UNUSUAL_SPACES)
    if unusual_space_count >= 5:
        flags.append(IntegrityFlag(
            kind="unusual_spaces",
            severity="medium",
            title="Unusual Non-ASCII Whitespace Characters",
            count=unusual_space_count,
            description="High count of non-breaking/narrow Unicode spaces (e.g., U+00A0, U+202F). Frequently introduced by LLM web interfaces or AI humanizer tools.",
            samples=[f"{unusual_space_count} non-standard space chars found"],
        ))

    out_chars: list[str] = []
    for ch in raw_text:
        if ch in INVISIBLE_CHARS:
            continue
        if ch in HOMOGLYPH_MAP:
            out_chars.append(HOMOGLYPH_MAP[ch])
        elif ch in UNUSUAL_SPACES:
            out_chars.append(" ")
        else:
            out_chars.append(ch)

    clean = "".join(out_chars)
    clean = clean.replace("\r\n", "\n").replace("\r", "\n")
    clean = re.sub(r"[ \t]+", " ", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()

    return clean, flags


def _is_latex_source(text: str) -> bool:
    return bool(re.search(r"\\(?:documentclass|begin\{document\}|section\{|begin\{abstract\}|cite\{)", text))


def _extract_latex(raw_tex: str) -> tuple[str, list[LatexSegment], dict[str, Any]]:
    """Extract readable prose from LaTeX while tracking exact character offsets back to raw_tex."""
    n = len(raw_tex)
    masked = bytearray(n)  # 1 = skip from prose extraction

    def mask_span(s: int, e: int) -> None:
        s = max(0, s)
        e = min(n, e)
        for idx in range(s, e):
            masked[idx] = 1

    # 1. Mask preamble before \begin{document} and anything after \end{document}
    m_begin = re.search(r"\\begin\{document\}", raw_tex)
    if m_begin:
        mask_span(0, m_begin.end())
    m_end = re.search(r"\\end\{document\}", raw_tex)
    if m_end:
        mask_span(m_end.start(), n)

    # 2. Mask % comments (not escaped \%)
    for m in re.finditer(r"(?<!\\)%[^\n]*", raw_tex):
        mask_span(m.start(), m.end())

    # 3. Mask non-prose environments (equations, align, tables, figures, tikz, listings, bibliography)
    skip_envs = (
        r"equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?|math|displaymath|"
        r"table\*?|tabular\*?|figure\*?|tikzpicture|lstlisting|verbatim|minted|"
        r"thebibliography|IEEEbiography|algorithm\*?|algorithmic"
    )
    for m in re.finditer(rf"\\begin\{{({skip_envs})\}}[\s\S]*?\\end\{{\1\}}", raw_tex):
        mask_span(m.start(), m.end())

    # 4. Mask display & inline math (\[...\], $$...$$, $...$)
    for pat in (r"\\\[[\s\S]*?\\\]", r"\$\$[\s\S]*?\$\$", r"(?<!\\)\$[^$\n]{1,400}(?<!\\)\$"):
        for m in re.finditer(pat, raw_tex):
            mask_span(m.start(), m.end())

    # 5. Mask commands whose arguments are metadata/keys (not prose)
    meta_cmds = (
        r"\\(?:cite[a-z]*|ref|eqref|autoref|cref|label|includegraphics|bibliography|"
        r"bibliographystyle|usepackage|documentclass|author|affil|email|IEEEauthorblock[A-Z]|"
        r"hspace|vspace|setlength|newcommand|renewcommand|def|pagestyle|thispagestyle|url|href)"
        r"(?:\[[^\]]*\])?(?:\{[^}]*\})?"
    )
    for m in re.finditer(meta_cmds, raw_tex):
        mask_span(m.start(), m.end())

    # 6. Mask structural command names & braces (\textbf{word} -> keeps "word" with exact offsets!)
    for m in re.finditer(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?", raw_tex):
        mask_span(m.start(), m.end())
    for m in re.finditer(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", raw_tex):
        mask_span(m.start(), m.end())
    for m in re.finditer(r"[{}~]", raw_tex):
        mask_span(m.start(), m.end())

    # Build clean_text & LatexSegment map from unmasked runs
    clean_parts: list[str] = []
    segments: list[LatexSegment] = []
    clean_len = 0
    i = 0
    while i < n:
        if masked[i]:
            i += 1
            continue
        start_raw = i
        while i < n and not masked[i]:
            i += 1
        chunk = raw_tex[start_raw:i]
        # Collapse spaces inside chunk while keeping exact mapping per non-whitespace token
        for tm in re.finditer(r"\S+|\n\s*\n", chunk):
            tok = tm.group(0)
            rs = start_raw + tm.start()
            re_ = start_raw + tm.end()
            if "\n" in tok:
                if clean_len > 0 and not clean_parts[-1].endswith("\n\n"):
                    clean_parts.append("\n\n")
                    clean_len += 2
                continue
            san = _sanitize_token(tok)
            if not san:
                continue
            if clean_len > 0 and not clean_parts[-1].endswith(("\n", " ")):
                clean_parts.append(" ")
                clean_len += 1
            cs = clean_len
            clean_parts.append(san)
            clean_len += len(san)
            segments.append(LatexSegment(cs, clean_len, rs, re_))

    clean_text = "".join(clean_parts).strip()
    meta = {"format": "tex", "lines": raw_tex.count("\n") + 1}
    return clean_text, segments, meta


def resolve_latex_range(start: int, end: int, segments: list[LatexSegment]) -> tuple[int, int] | None:
    """Map a clean_text span [start, end) back to its exact [raw_start, raw_end) span in the original .tex."""
    if not segments or end <= start:
        return None
    lo, hi = 0, len(segments)
    while lo < hi:
        mid = (lo + hi) // 2
        if segments[mid].clean_end <= start:
            lo = mid + 1
        else:
            hi = mid
    r_start = None
    r_end = None
    for i in range(lo, len(segments)):
        seg = segments[i]
        if seg.clean_start >= end:
            break
        if seg.clean_end > start:
            if r_start is None:
                r_start = seg.raw_start
            r_end = seg.raw_end
    if r_start is None or r_end is None or r_end <= r_start:
        return None
    return (r_start, r_end)


def render_annotated_latex(
    raw_tex: str,
    *,
    ai_sentences: list[dict[str, Any]],
    plag_spans: list[dict[str, Any]],
    mode: str = "combined",
) -> str:
    """Return the original .tex source with Overleaf-ready xcolor highlight macros & VeriCheck comments."""
    plag_starts = {p["start"] for p in plag_spans}
    ops: list[tuple[int, int, str, str]] = []  # (raw_start, raw_end, color_cmd, comment)

    if mode in ("combined", "similarity"):
        for p in plag_spans:
            rr = p.get("tex_range")
            if not rr:
                continue
            ops.append((
                rr[0],
                rr[1],
                "ncplag",
                f"% [Naqvi Check Plagiarism #{p['rank']}: {round(p.get('similarity', 0)*100)}% {p.get('match_type','')} - {p.get('source_title','')[:60]}]",
            ))

    if mode in ("combined", "ai"):
        for s in ai_sentences:
            if mode == "combined" and s["start"] in plag_starts:
                continue
            lbl = s.get("label")
            if lbl not in ("ai_generated", "ai_paraphrased", "mixed"):
                continue
            rr = s.get("tex_range")
            if not rr:
                continue
            cmd = "ncaigen" if lbl == "ai_generated" else ("ncaipara" if lbl == "ai_paraphrased" else "ncaimix")
            ops.append((
                rr[0],
                rr[1],
                cmd,
                f"% [Naqvi Check AI: {lbl} {round(s.get('ai_prob', 0)*100)}%]",
            ))

    # Sort non-overlapping ops from start to end
    ops.sort(key=lambda x: x[0])
    filtered: list[tuple[int, int, str, str]] = []
    last_end = -1
    for rs, re_, cmd, comment in ops:
        if rs >= last_end and re_ > rs:
            filtered.append((rs, re_, cmd, comment))
            last_end = re_

    # Apply replacements from end to start so offsets stay exact
    out = raw_tex
    for rs, re_, cmd, comment in reversed(filtered):
        inner = out[rs:re_]
        # Avoid breaking paragraph blank lines inside \hl / \colorbox
        if "\n\n" in inner:
            wrapped = f"\n{comment}\n{inner}\n"
        else:
            wrapped = f"\\{cmd}{{{inner}}} {comment}\n"
        out = out[:rs] + wrapped + out[re_:]

    # Inject lightweight helper macros right before \begin{document} (compiles cleanly in Overleaf / pdflatex)
    macro_block = (
        "\n% --- Naqvi Check Highlight Macros ---\n"
        "\\usepackage{xcolor}\n"
        "\\usepackage{soul}\n"
        "\\sethlcolor{cyan!25}\n"
        "\\newcommand{\\ncaigen}[1]{{\\sethlcolor{cyan!25}\\hl{#1}}}\n"
        "\\newcommand{\\ncaipara}[1]{{\\sethlcolor{purple!22}\\hl{#1}}}\n"
        "\\newcommand{\\ncaimix}[1]{{\\sethlcolor{yellow!35}\\hl{#1}}}\n"
        "\\newcommand{\\ncplag}[1]{{\\sethlcolor{red!22}\\hl{#1}}}\n"
        "% --- End Naqvi Check Macros ---\n"
    )
    m_doc = re.search(r"\\begin\{document\}", out)
    if m_doc and "\\newcommand{\\ncaigen}" not in out:
        out = out[:m_doc.start()] + macro_block + out[m_doc.start():]
    return out


def extract_document(
    *,
    text: str | None = None,
    file_bytes: bytes | None = None,
    filename: str = "submission.txt",
) -> ExtractedDocument:
    """Extract and sanitize text from raw string or uploaded file bytes (preserving PDF boxes & LaTeX offsets)."""
    flags: list[IntegrityFlag] = []
    meta: dict[str, Any] = {"format": "text"}
    pages: list[PageInfo] = []
    token_boxes: list[TokenBox] = []
    latex_segments: list[LatexSegment] = []
    has_pdf_preview = False
    has_latex_preview = False

    if file_bytes is not None:
        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            raw_text, clean_text, pdf_flags, meta, pages, token_boxes = _extract_pdf_pymupdf(file_bytes)
            _, text_flags = scan_text_integrity(raw_text)
            for tf in text_flags:
                if tf.kind == "invisible_chars" and all("SOFT HYPHEN" in s for s in tf.samples):
                    continue
                flags.append(tf)
            flags.extend(pdf_flags)
            has_pdf_preview = True
            words = re.findall(r"\b\w+\b", clean_text)
            return ExtractedDocument(
                filename=filename,
                raw_text=raw_text,
                clean_text=clean_text,
                word_count=len(words),
                char_count=len(clean_text),
                flags=flags,
                metadata=meta,
                pages=pages,
                token_boxes=token_boxes,
                has_pdf_preview=has_pdf_preview,
            )
        elif ext == ".docx":
            raw_text, doc_flags, meta = _extract_docx(file_bytes)
            flags.extend(doc_flags)
        elif ext in (".tex", ".latex"):
            raw_text = file_bytes.decode("utf-8", errors="replace")
            _, text_flags = scan_text_integrity(raw_text)
            flags.extend(text_flags)
            clean_text, latex_segments, meta = _extract_latex(raw_text)
            has_latex_preview = True
            words = re.findall(r"\b\w+\b", clean_text)
            return ExtractedDocument(
                filename=filename,
                raw_text=raw_text,
                clean_text=clean_text,
                word_count=len(words),
                char_count=len(clean_text),
                flags=flags,
                metadata=meta,
                latex_segments=latex_segments,
                has_latex_preview=has_latex_preview,
            )
        else:
            raw_text = file_bytes.decode("utf-8", errors="replace")
            meta = {"format": ext.lstrip(".") or "txt"}
    elif text is not None:
        raw_text = text
        if _is_latex_source(raw_text):
            _, text_flags = scan_text_integrity(raw_text)
            flags.extend(text_flags)
            clean_text, latex_segments, meta = _extract_latex(raw_text)
            has_latex_preview = True
            words = re.findall(r"\b\w+\b", clean_text)
            return ExtractedDocument(
                filename="pasted_paper.tex",
                raw_text=raw_text,
                clean_text=clean_text,
                word_count=len(words),
                char_count=len(clean_text),
                flags=flags,
                metadata=meta,
                latex_segments=latex_segments,
                has_latex_preview=has_latex_preview,
            )
    else:
        raise ValueError("Provide either text or file_bytes")

    clean_text, text_flags = scan_text_integrity(raw_text)
    flags.extend(text_flags)

    words = re.findall(r"\b\w+\b", clean_text)
    return ExtractedDocument(
        filename=filename,
        raw_text=raw_text,
        clean_text=clean_text,
        word_count=len(words),
        char_count=len(clean_text),
        flags=flags,
        metadata=meta,
        pages=pages,
        token_boxes=token_boxes,
        latex_segments=latex_segments,
        has_pdf_preview=has_pdf_preview,
        has_latex_preview=has_latex_preview,
    )
