"""Aggressive multi-layer 2026 AI text & humanizer detection ensemble.

Combines:
1. Fine-tuned DeBERTa-v3-large RAID leader (desklib/ai-text-detector-v1.01)
2. Zero-shot Fast-DetectGPT conditional probability curvature (Qwen2.5-0.5B-Instruct)
3. Zero-shot Binoculars PPL / Cross-PPL ratio (Qwen2.5-0.5B observer vs Instruct performer)
4. Aggressive 2025-2026 LLM stylometry, cliché forensics & AI-humanizer/paraphraser detector
"""

from __future__ import annotations

import math
import os
import re
import threading
from dataclasses import dataclass
from typing import Any

# Disable XetHub transport (prone to TLS/middleware errors on Windows) & symlink spam
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Common abbreviations that should not trigger sentence splits
_ABBREV = (
    r"(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Fig|Eq|No|Vol|pp|al|Inc|Ltd|Co|U\.S|U\.K|D\.C|e\.g|i\.e|Ph\.D|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|Sen|Rep|Gov|Pres|Gen|Col|Capt|Sgt)"
)

# High-signal 2024-2026 LLM lexical & phrase tells: (regex_pattern, weight, display_label)
LLM_LEXICON: list[tuple[str, float, str]] = [
    (r"\bdelv(?:e|es|ing|ed)\b", 2.4, "delve"),
    (r"\btapestry\b", 2.6, "tapestry"),
    (r"\btestament to\b", 2.2, "testament to"),
    (r"\bunderscor(?:e|es|ing|ed)\b", 1.9, "underscores"),
    (r"\bmultifaceted\b", 2.2, "multifaceted"),
    (r"\bpivotal\b", 1.8, "pivotal"),
    (r"\bever[- ]evolving\b", 2.4, "ever-evolving"),
    (r"\bintricat(?:e|ely|acies)\b", 1.7, "intricate"),
    (r"\brealm of\b", 2.0, "realm of"),
    (r"\bseamlessly\b", 1.9, "seamlessly"),
    (r"\bparamount\b", 1.7, "paramount"),
    (r"\bnuanced\b", 1.6, "nuanced"),
    (r"\bholistic(?:ally)?\b", 1.8, "holistic"),
    (r"\bfoster(?:s|ing|ed)?\b", 1.5, "foster"),
    (r"\bleverag(?:e|es|ing|ed)\b", 1.5, "leverage"),
    (r"\bmyriad\b", 1.8, "myriad"),
    (r"\bplethora\b", 1.8, "plethora"),
    (r"\bdouble[- ]edged sword\b", 2.3, "double-edged sword"),
    (r"\bgame[- ]changer\b", 1.9, "game-changer"),
    (r"\bnavigat(?:e|ing) the complexit(?:y|ies)\b", 2.5, "navigate the complexities"),
    (r"\bembark(?:ing)? on (?:a |this )?journey\b", 2.5, "embark on a journey"),
    (r"\bshed(?:s|ding)? light on\b", 1.9, "shed light on"),
    (r"\bpav(?:e|es|ing) the way\b", 1.9, "pave the way"),
    (r"\bbridg(?:e|es|ing) the gap\b", 1.9, "bridge the gap"),
    (r"\bin today'?s (?:fast[- ]paced|digital|modern|interconnected)\b", 2.6, "in today's fast-paced/digital..."),
    (r"\bit is (?:important|worth|crucial|essential|imperative) to note\b", 2.1, "it is important/worth to note"),
    (r"\bplays? a (?:crucial|pivotal|vital|key|significant) role\b", 2.0, "plays a crucial/pivotal role"),
    (r"\bnot only\b.{3,90}\bbut also\b", 1.8, "not only ... but also"),
    (r"\bserves? as a\b", 1.5, "serves as a"),
    (r"\brobust framework\b", 2.1, "robust framework"),
    (r"\bcomprehensive (?:understanding|overview|approach|framework)\b", 1.9, "comprehensive overview/approach"),
    (r"\blandscape of\b", 1.8, "landscape of"),
    (r"\btransformative (?:impact|potential|power|shift)\b", 2.0, "transformative impact/potential"),
    (r"\bfurthermore,\b", 1.4, "Furthermore,"),
    (r"\bmoreover,\b", 1.4, "Moreover,"),
    (r"\badditionally,\b", 1.2, "Additionally,"),
    (r"\bin conclusion,\b", 1.5, "In conclusion,"),
    (r"\bultimately,\b", 1.3, "Ultimately,"),
    (r"\bconsequently,\b", 1.2, "Consequently,"),
    (r"\bnotably,\b", 1.3, "Notably,"),
    (r"\bby (?:embracing|leveraging|fostering|harnessing|implementing)\b", 1.8, "by embracing/leveraging..."),
    (r"\bharness(?:ing|es|ed)? the (?:power|potential)\b", 2.1, "harness the power/potential"),
    (r"\bstands? as a\b", 1.8, "stands as a"),
    (r"\bcornerstone of\b", 1.7, "cornerstone of"),
    (r"\bparadigm shift\b", 1.8, "paradigm shift"),
    (r"\bcatalyst for\b", 1.6, "catalyst for"),
    (r"\bsynerg(?:y|ies|istic)\b", 1.8, "synergy"),
    (r"\bimperative\b", 1.4, "imperative"),
    (r"\bmeticulous(?:ly)?\b", 1.6, "meticulous"),
    (r"\bgroundbreaking\b", 1.6, "groundbreaking"),
    (r"\bcutting[- ]edge\b", 1.5, "cutting-edge"),
    (r"\breshap(?:e|es|ing|ed) the\b", 1.7, "reshaping the"),
    (r"\bpoised to\b", 1.6, "poised to"),
    (r"\bbolster(?:s|ing|ed)?\b", 1.5, "bolster"),
    (r"\bmitigat(?:e|es|ing|ed)\b", 1.2, "mitigate"),
    (r"\bstreamlin(?:e|es|ing|ed)\b", 1.4, "streamline"),
]

# Structural LLM patterns (trailing participial modifiers, em-dash bursts, etc.)
PARTICIPIAL_TAIL_RE = re.compile(
    r",\s+(?:highlighting|ensuring|fostering|underscoring|reflecting|emphasizing|"
    r"demonstrating|showcasing|enabling|allowing|creating|driving|shaping|"
    r"reinforcing|illustrating|paving|marking|solidifying|enhancing)\b",
    re.IGNORECASE,
)

# Common AI-humanizer / QuillBot awkward thesaurus-swap footprints
HUMANIZER_PATTERNS: list[tuple[str, float, str]] = [
    (r"\b(?:counterfeit|man[- ]made|fake) intelligence\b", 3.0, "thesaurus swap for AI"),
    (r"\bcomputerized (?:age|era|world|transformation)\b", 2.2, "thesaurus swap for digital"),
    (r"\bin expansion to\b", 2.8, "awkward 'in addition to' swap"),
    (r"\bfor the most part\b", 1.2, "humanizer filler"),
    (r"\bin any case,\b", 1.6, "awkward 'however' swap"),
    (r"\bas a result of the fact that\b", 2.2, "wordy paraphraser expansion"),
    (r"\bin the event that\b", 1.7, "wordy 'if' swap"),
    (r"\bwith the end goal of\b", 2.3, "wordy 'in order to' swap"),
    (r"\bmake strides (?:in|toward)\b", 1.8, "paraphraser idiom"),
    (r"\bvital (?:job|part|portion)\b", 2.2, "thesaurus swap for 'crucial role'"),
    (r"\b(?:enormous|gigantic|colossal) (?:measure|sum|portion) of\b", 2.2, "awkward quantifier swap"),
    (r"\b(?:utilize|employ|apply) the (?:force|capacity|strength) of\b", 2.3, "paraphrased 'harness power'"),
    (r"\b(?:not just|not merely)\b.{3,80}\b(?:yet additionally|yet also|however also)\b", 2.6, "paraphrased 'not only...but also'"),
    (r"\bmoreover,?\s+it is\b", 1.4, "formulaic transition"),
    (r"\bto sum it all up\b", 1.7, "humanizer conclusion"),
    (r"\ball things considered,\b", 1.5, "humanizer transition"),
    (r"\bwhen all is said and done,\b", 1.7, "humanizer cliché"),
]

_COMPILED_LEXICON = [(re.compile(p, re.IGNORECASE), w, lbl) for p, w, lbl in LLM_LEXICON]
_COMPILED_HUMANIZER = [(re.compile(p, re.IGNORECASE), w, lbl) for p, w, lbl in HUMANIZER_PATTERNS]


@dataclass
class SentenceSpan:
    index: int
    start: int
    end: int
    text: str
    word_count: int


def split_sentences_with_offsets(text: str) -> list[SentenceSpan]:
    """Split text into sentences while preserving exact character start/end offsets."""
    spans: list[SentenceSpan] = []
    if not text.strip():
        return spans

    # Split primarily on paragraph breaks, then sentence-ending punctuation
    para_pattern = re.compile(r"\n\s*\n")
    pos = 0
    idx = 0

    def emit(s: int, e: int) -> None:
        nonlocal idx
        raw = text[s:e]
        ltrim = len(raw) - len(raw.lstrip())
        rtrim = len(raw) - len(raw.rstrip())
        ns, ne = s + ltrim, e - rtrim
        if ne <= ns:
            return
        seg = text[ns:ne]
        wc = len(re.findall(r"\b\w+\b", seg))
        if wc == 0:
            return
        spans.append(SentenceSpan(index=idx, start=ns, end=ne, text=seg, word_count=wc))
        idx += 1

    boundaries: list[tuple[int, int]] = []
    for m in para_pattern.finditer(text):
        boundaries.append((pos, m.start()))
        pos = m.end()
    boundaries.append((pos, len(text)))

    sent_end_re = re.compile(r"([.!?]+)(?:[\"'\)\]]*)(\s+|$)")

    for p_start, p_end in boundaries:
        chunk = text[p_start:p_end]
        if not chunk.strip():
            continue
        cur = 0
        for m in sent_end_re.finditer(chunk):
            end_pos = m.end(1)
            # Check for abbreviation right before period (allow split after 'et al.' if next word starts uppercase)
            before = chunk[max(0, m.start() - 12):m.start()]
            if m.group(1) == "." and re.search(rf"\b{_ABBREV}$", before):
                next_slice = chunk[m.end():m.end() + 2]
                if not (before.endswith("al") and next_slice and next_slice[0].isupper()):
                    continue
            # Check for decimal number like 3.14
            if m.group(1) == "." and m.start() > 0 and chunk[m.start() - 1].isdigit():
                after_char = chunk[m.end(1):m.end(1) + 1]
                if after_char.isdigit():
                    continue
            # Include closing quote/paren attached to punctuation
            actual_end = m.start(2)
            emit(p_start + cur, p_start + actual_end)
            cur = m.end()
        if cur < len(chunk):
            emit(p_start + cur, p_end)

    return spans


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _compute_mtld(words: list[str], ttr_threshold: float = 0.72) -> float:
    """Measure of Textual Lexical Diversity (higher = richer vocabulary)."""
    if len(words) < 10:
        return 50.0

    def _pass(seq: list[str]) -> float:
        factors = 0.0
        seen: set[str] = set()
        token_count = 0
        for w in seq:
            seen.add(w)
            token_count += 1
            if (len(seen) / token_count) <= ttr_threshold:
                factors += 1.0
                seen.clear()
                token_count = 0
        if token_count > 0:
            ttr = len(seen) / token_count
            if ttr < 1.0:
                factors += (1.0 - ttr) / max(1e-6, 1.0 - ttr_threshold)
        return len(seq) / max(factors, 1.0)

    return 0.5 * (_pass(words) + _pass(list(reversed(words))))


def analyze_stylometry_and_humanizer(
    text: str,
    sentences: list[SentenceSpan],
) -> dict[str, Any]:
    """Aggressive forensic stylometry, LLM cliché scan, and humanizer detection."""
    words = [w.lower() for w in re.findall(r"\b[a-zA-Z']+\b", text)]
    n_words = max(len(words), 1)

    # 1. Burstiness (sentence length variation)
    sent_lens = [s.word_count for s in sentences if s.word_count >= 3]
    if len(sent_lens) >= 3:
        mean_len = sum(sent_lens) / len(sent_lens)
        std_len = math.sqrt(sum((x - mean_len) ** 2 for x in sent_lens) / len(sent_lens))
        burstiness_cv = std_len / max(mean_len, 1.0)
        adj_diffs = [abs(sent_lens[i + 1] - sent_lens[i]) for i in range(len(sent_lens) - 1)]
        adj_ratio = (sum(adj_diffs) / len(adj_diffs)) / max(mean_len, 1.0)
    else:
        burstiness_cv = 0.45
        adj_ratio = 0.45

    # Low burstiness CV (< 0.38) is strongly AI-like
    burst_ai = max(0.0, min(1.0, (0.52 - burstiness_cv) / 0.34))
    adj_ai = max(0.0, min(1.0, (0.50 - adj_ratio) / 0.32))

    # 2. Lexical diversity
    mtld = _compute_mtld(words)
    freq: dict[str, int] = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    hapax_ratio = sum(1 for c in freq.values() if c == 1) / max(len(freq), 1)

    # 3. Document-wide LLM cliché & structural scan
    cliche_hits: list[dict[str, Any]] = []
    total_cliche_weight = 0.0
    for pat, weight, label in _COMPILED_LEXICON:
        matches = pat.findall(text)
        if matches:
            cnt = len(matches)
            total_cliche_weight += weight * (1.0 + 0.55 * (cnt - 1))
            cliche_hits.append({"phrase": label, "count": cnt, "weight": weight})

    participle_matches = PARTICIPIAL_TAIL_RE.findall(text)
    if participle_matches:
        cnt = len(participle_matches)
        total_cliche_weight += 1.45 * cnt
        cliche_hits.append({"phrase": "trailing participial clause (', highlighting/ensuring...')", "count": cnt, "weight": 1.45})

    em_dash_count = text.count("\u2014") + text.count(" -- ")
    em_dash_rate = (em_dash_count / n_words) * 100.0
    if em_dash_count >= 2 and em_dash_rate >= 0.6:
        w_em = min(4.5, em_dash_rate * 1.4)
        total_cliche_weight += w_em
        cliche_hits.append({"phrase": "high em-dash (—) frequency", "count": em_dash_count, "weight": round(w_em, 2)})

    # Normalize cliché density per 150 words
    cliche_density = total_cliche_weight / max(n_words / 150.0, 0.75)
    cliche_ai = _sigmoid((cliche_density - 2.6) * 0.72)

    # 4. Paragraph symmetry & starter uniformity
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.split()) >= 15]
    para_ai = 0.25
    if len(paragraphs) >= 3:
        p_lens = [len(p.split()) for p in paragraphs]
        p_mean = sum(p_lens) / len(p_lens)
        p_cv = math.sqrt(sum((x - p_mean) ** 2 for x in p_lens) / len(p_lens)) / max(p_mean, 1.0)
        para_ai = max(0.0, min(1.0, (0.36 - p_cv) / 0.28))

    # 5. Humanizer / paraphraser footprints
    humanizer_hits: list[dict[str, Any]] = []
    humanizer_weight = 0.0
    for pat, weight, label in _COMPILED_HUMANIZER:
        matches = pat.findall(text)
        if matches:
            cnt = len(matches)
            humanizer_weight += weight * cnt
            humanizer_hits.append({"pattern": label, "count": cnt})

    humanizer_lex_prob = _sigmoid((humanizer_weight - 2.0) * 0.85) if humanizer_weight > 0 else 0.05

    # 6. Per-sentence stylometric scoring
    sent_stylo: list[tuple[float, list[str]]] = []
    for s in sentences:
        reasons: list[str] = []
        sw = 0.0
        for pat, weight, label in _COMPILED_LEXICON:
            if pat.search(s.text):
                sw += weight
                if len(reasons) < 4:
                    reasons.append(f"LLM phrasing: '{label}'")
        if PARTICIPIAL_TAIL_RE.search(s.text):
            sw += 1.6
            reasons.append("Trailing participial summary clause")
        if s.text.count("\u2014") >= 2:
            sw += 1.3
            reasons.append("Paired em-dash clause")
        for pat, weight, label in _COMPILED_HUMANIZER:
            if pat.search(s.text):
                sw += weight * 1.1
                reasons.append(f"Humanizer artifact: {label}")

        # Combine sentence tells with document rhythm baseline
        s_prob = _sigmoid((sw - 1.55) * 0.95) * 0.72 + (0.5 * burst_ai + 0.5 * adj_ai) * 0.28
        sent_stylo.append((max(0.02, min(0.99, s_prob)), reasons))

    stylometry_prob = (
        0.46 * cliche_ai
        + 0.24 * burst_ai
        + 0.16 * adj_ai
        + 0.14 * para_ai
    )
    cliche_hits.sort(key=lambda x: -(x["weight"] * x["count"]))

    return {
        "stylometry_prob": round(max(0.0, min(1.0, stylometry_prob)), 4),
        "humanizer_lex_prob": round(humanizer_lex_prob, 4),
        "burstiness_cv": round(burstiness_cv, 3),
        "mtld": round(mtld, 1),
        "hapax_ratio": round(hapax_ratio, 3),
        "cliche_density": round(cliche_density, 2),
        "cliche_hits": cliche_hits[:18],
        "humanizer_hits": humanizer_hits[:10],
        "sent_stylo": sent_stylo,
    }


class NeuralEnsemble:
    """Fast 4-Model GPU Ensemble (~3.1 GB VRAM total, zero swapping):
    1. Desklib DeBERTa-v3-large (RAID #1, ~0.87 GB VRAM)
    2. ModernBERT-base RAID+MAGE (8,192-token full-paper context, ~0.30 GB VRAM)
    3. Qwen2.5-0.5B Observer + Qwen2.5-0.5B-Instruct Performer (Full-doc chunked Fast-DetectGPT + Binoculars, ~1.9 GB VRAM)
    """

    DESKLIB_ID = "desklib/ai-text-detector-v1.01"
    MODERNBERT_ID = "GeorgeDrayson/modernbert-ai-detection-raid-mage"
    OBSERVER_ID = "Qwen/Qwen2.5-0.5B"
    PERFORMER_ID = "Qwen/Qwen2.5-0.5B-Instruct"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self.status: str = "idle"  # idle | loading | ready | partial | error
        self.status_detail: str = "Models not loaded yet"
        self.device_name: str = "cpu"
        self.cuda_available: bool = False
        self._dtype: Any = None

        self.desklib_model: Any = None
        self.desklib_tok: Any = None
        self.modernbert_model: Any = None
        self.modernbert_tok: Any = None
        self.obs_model: Any = None
        self.perf_model: Any = None
        self.qwen_tok: Any = None
        self.extra_model: Any = None
        self.extra_tok: Any = None
        self.extra_model_id: str | None = None
        self.models_loaded: dict[str, bool] = {
            "desklib_deberta": False,
            "modernbert_raid_mage": False,
            "qwen_fast_detect_binoculars": False,
            "extra_hf_detector": False,
        }

    def get_status(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "detail": self.status_detail,
            "device": self.device_name,
            "cuda_available": self.cuda_available,
            "extra_model_id": self.extra_model_id,
            "statistical_backbone": self.PERFORMER_ID,
            "models_loaded": dict(self.models_loaded),
        }

    def load_extra_detector(self, model_id: str) -> dict[str, Any]:
        """Hot-load an additional Hugging Face text-classification AI detector onto GPU."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        with self._lock:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            dtype = (
                torch.bfloat16
                if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
                else (torch.float16 if torch.cuda.is_available() else torch.float32)
            )
            tok = AutoTokenizer.from_pretrained(model_id)
            mdl = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=dtype).to(device)
            mdl.eval()
            self.extra_tok = tok
            self.extra_model = mdl
            self.extra_model_id = model_id
            self.models_loaded["extra_hf_detector"] = True
            return self.get_status()

    def score_extra_texts(self, texts: list[str], max_len: int = 512, batch_size: int = 8) -> list[float]:
        """Run batched inference on any hot-loaded secondary HF classifier."""
        if not self.models_loaded["extra_hf_detector"] or not texts:
            return []
        import torch

        device = next(self.extra_model.parameters()).device
        id2label = getattr(self.extra_model.config, "id2label", {}) or {}
        ai_idx = 1
        for k, v in id2label.items():
            vl = str(v).lower()
            if any(tag in vl for tag in ("ai", "fake", "generated", "machine", "chatgpt", "llm")):
                ai_idx = int(k)
                break

        probs: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                enc = self.extra_tok(
                    batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
                ).to(device)
                logits = self.extra_model(**enc).logits.float()
                if logits.shape[-1] == 1:
                    p = torch.sigmoid(logits).view(-1).cpu().tolist()
                else:
                    idx = min(ai_idx, logits.shape[-1] - 1)
                    p = torch.softmax(logits, dim=-1)[:, idx].cpu().tolist()
                probs.extend(float(v) for v in p)
        return probs

    def load_models(self) -> None:
        """Load neural detectors onto RTX GPU (thread-safe, idempotent)."""
        with self._lock:
            if self.status == "ready":
                return
            self.status = "loading"
            self.status_detail = "Initializing PyTorch & checking CUDA..."

            try:
                import torch
                import torch.nn as nn
                from transformers import (
                    AutoConfig,
                    AutoModel,
                    AutoModelForCausalLM,
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                    PreTrainedModel,
                )

                self.cuda_available = torch.cuda.is_available()
                device = torch.device("cuda" if self.cuda_available else "cpu")
                self.device_name = (
                    torch.cuda.get_device_name(0) if self.cuda_available else "CPU"
                )
                dtype = (
                    torch.bfloat16
                    if (self.cuda_available and torch.cuda.is_bf16_supported())
                    else (torch.float16 if self.cuda_available else torch.float32)
                )
                self._dtype = dtype

                # --- 1. Desklib DeBERTa-v3-large RAID #1 AI Detector (~0.87 GB VRAM resident) ---
                warnings_list: list[str] = []
                self.status_detail = f"Loading {self.DESKLIB_ID} on {self.device_name}..."
                try:
                    class DesklibAIDetectionModel(PreTrainedModel):
                        config_class = AutoConfig
                        _tied_weights_keys = {}

                        def __init__(self, config):
                            super().__init__(config)
                            self.model = AutoModel.from_config(config)
                            self.classifier = nn.Linear(config.hidden_size, 1)
                            self.post_init()

                        def forward(self, input_ids, attention_mask=None):
                            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                            last_hidden_state = outputs[0]
                            mask_exp = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
                            sum_emb = torch.sum(last_hidden_state.float() * mask_exp, dim=1)
                            sum_mask = torch.clamp(mask_exp.sum(dim=1), min=1e-9)
                            pooled = sum_emb / sum_mask
                            logits = self.classifier(pooled.to(self.classifier.weight.dtype))
                            return logits

                    self.desklib_tok = AutoTokenizer.from_pretrained(self.DESKLIB_ID)
                    self.desklib_model = DesklibAIDetectionModel.from_pretrained(self.DESKLIB_ID)
                    self.desklib_model.to(device=device, dtype=dtype)
                    self.desklib_model.eval()
                    self.models_loaded["desklib_deberta"] = True
                except Exception as exc:
                    warnings_list.append(f"Desklib: {exc}")

                # --- 2. ModernBERT-base RAID+MAGE (8192-token full-paper detector, ~0.30 GB VRAM resident) ---
                self.status_detail = f"Loading {self.MODERNBERT_ID} (8K context) on {self.device_name}..."
                try:
                    self.modernbert_tok = AutoTokenizer.from_pretrained(self.MODERNBERT_ID)
                    self.modernbert_model = AutoModelForSequenceClassification.from_pretrained(
                        self.MODERNBERT_ID,
                        dtype=dtype,
                    ).to(device)
                    self.modernbert_model.eval()
                    self.models_loaded["modernbert_raid_mage"] = True
                except Exception as exc:
                    warnings_list.append(f"ModernBERT: {exc}")

                # --- 3. Qwen2.5-0.5B Observer + Qwen2.5-0.5B-Instruct Performer (GPU resident, ~1.9 GB total) ---
                self.status_detail = f"Loading {self.OBSERVER_ID} & {self.PERFORMER_ID} (Fast-DetectGPT + Binoculars)..."
                try:
                    self.qwen_tok = AutoTokenizer.from_pretrained(self.PERFORMER_ID)
                    self.obs_model = AutoModelForCausalLM.from_pretrained(
                        self.OBSERVER_ID,
                        dtype=dtype,
                    ).to(device)
                    self.obs_model.eval()

                    self.perf_model = AutoModelForCausalLM.from_pretrained(
                        self.PERFORMER_ID,
                        dtype=dtype,
                    ).to(device)
                    self.perf_model.eval()
                    self.models_loaded["qwen_fast_detect_binoculars"] = True
                except Exception as exc:
                    warnings_list.append(f"Qwen: {exc}")

                core_ok = (
                    self.models_loaded["desklib_deberta"]
                    and self.models_loaded["modernbert_raid_mage"]
                    and self.models_loaded["qwen_fast_detect_binoculars"]
                )
                if core_ok:
                    self.status = "ready"
                    self.status_detail = f"Full 4-Model Ensemble Ready on {self.device_name}"
                elif any(self.models_loaded.values()):
                    self.status = "partial"
                    self.status_detail = f"Partial neural ensemble ready ({'; '.join(warnings_list)})"
                else:
                    self.status = "error"
                    self.status_detail = "; ".join(warnings_list) or "Failed to load neural models"
            except Exception as exc:
                self.status = "error"
                self.status_detail = f"Model init failed: {exc}"

    def score_desklib_texts(self, texts: list[str], max_len: int = 512, batch_size: int = 8) -> list[float]:
        """Run batched DeBERTa-v3-large inference on GPU."""
        if not self.models_loaded["desklib_deberta"] or not texts:
            return []
        import torch

        device = next(self.desklib_model.parameters()).device
        probs: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                enc = self.desklib_tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)
                logits = self.desklib_model(input_ids=input_ids, attention_mask=attention_mask)
                p = torch.sigmoid(logits.float()).view(-1).cpu().tolist()
                probs.extend(float(v) for v in p)
        return probs

    def score_modernbert_texts(self, texts: list[str], max_len: int = 2048, batch_size: int = 8) -> list[float]:
        """Run batched ModernBERT (RAID+MAGE, 8K context) inference on GPU."""
        if not self.models_loaded["modernbert_raid_mage"] or not texts:
            return []
        import torch

        device = next(self.modernbert_model.parameters()).device
        probs: list[float] = []
        with self._gpu_lock, torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                enc = self.modernbert_tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                ).to(device)
                logits = self.modernbert_model(**enc).logits.float()
                p = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
                probs.extend(float(v) for v in p)
        return probs

    def score_statistical_curvature_and_binoculars(
        self,
        text: str,
        sentences: list[SentenceSpan],
        chunk_tokens: int = 1024,
        max_chunks: int = 8,
    ) -> dict[str, Any] | None:
        """Full-document chunked Fast-DetectGPT + Binoculars via Qwen2.5-1.5B (sequential GPU offload)."""
        if not self.models_loaded["qwen_fast_detect_binoculars"]:
            return None
        import torch

        device = torch.device("cuda" if self.cuda_available else "cpu")
        enc = self.qwen_tok(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=chunk_tokens * max_chunks,
            return_offsets_mapping=True,
        )
        full_ids = enc["input_ids"][0]
        full_offsets = enc["offset_mapping"][0].tolist()
        total_len = int(full_ids.shape[0])
        if total_len < 12:
            return None

        # Partition full document into sequential chunks (no truncation on 6-12 page research papers!)
        chunk_slices: list[tuple[int, int]] = []
        pos = 0
        while pos < total_len:
            end_pos = min(total_len, pos + chunk_tokens)
            if end_pos - pos >= 12:
                chunk_slices.append((pos, end_pos))
            if end_pos >= total_len:
                break
            pos = end_pos

        if not chunk_slices:
            return None

        all_diff: list[float] = []
        all_var: list[float] = []
        all_nll: list[float] = []
        all_xppl: list[float] = []
        all_tok_offsets: list[list[int]] = []

        with self._gpu_lock, torch.inference_mode():
            for cs, ce in chunk_slices:
                ids_c = full_ids[cs:ce].unsqueeze(0).to(device)
                targets = ids_c[0, 1:]
                logits_p = self.perf_model(input_ids=ids_c).logits[0, :-1, :].float()
                logits_o = self.obs_model(input_ids=ids_c).logits[0, :-1, :].float()

                logp_p = torch.log_softmax(logits_p, dim=-1)
                probs_o = torch.softmax(logits_o, dim=-1)

                ll_p = logp_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                mean_cross = (probs_o * logp_p).sum(dim=-1)
                var_cross = (probs_o * (logp_p - mean_cross.unsqueeze(-1)).pow(2)).sum(dim=-1)
                diff_p = ll_p - mean_cross
                xppl_tok = -(probs_o * logp_p).sum(dim=-1)

                all_diff.extend(diff_p.cpu().tolist())
                all_var.extend(var_cross.cpu().tolist())
                all_nll.extend((-ll_p).cpu().tolist())
                all_xppl.extend(xppl_tok.cpu().tolist())
                all_tok_offsets.extend(full_offsets[cs + 1:ce])
                del ids_c, targets, logits_p, logits_o, logp_p, probs_o, ll_p, mean_cross, var_cross, diff_p, xppl_tok

        if not all_diff:
            return None

        doc_curvature_z = sum(all_diff) / math.sqrt(max(sum(all_var), 1e-8))
        ppl_perf = sum(all_nll) / len(all_nll)
        xppl_obs_perf = sum(all_xppl) / len(all_xppl)
        binoculars_ratio = ppl_perf / max(xppl_obs_perf, 1e-6)
        avg_ppl = math.exp(min(12.0, ppl_perf))

        # Map shifted tokens across ALL chunks back to every sentence in the document!
        sent_stats: list[dict[str, float]] = []
        tok_n = len(all_tok_offsets)
        tok_cursor = 0
        for s in sentences:
            while tok_cursor < tok_n and all_tok_offsets[tok_cursor][1] <= s.start:
                tok_cursor += 1
            s_diffs: list[float] = []
            s_vars: list[float] = []
            s_nlls: list[float] = []
            s_xppls: list[float] = []
            j = tok_cursor
            while j < tok_n and all_tok_offsets[j][0] < s.end:
                if all_tok_offsets[j][1] > s.start:
                    s_diffs.append(all_diff[j])
                    s_vars.append(all_var[j])
                    s_nlls.append(all_nll[j])
                    s_xppls.append(all_xppl[j])
                j += 1

            if len(s_diffs) >= 4:
                sz = sum(s_diffs) / math.sqrt(max(sum(s_vars), 1e-8))
                s_mean_nll = sum(s_nlls) / len(s_nlls)
                sppl = math.exp(min(12.0, s_mean_nll))
                sbin = s_mean_nll / max(sum(s_xppls) / len(s_xppls), 1e-6)
            else:
                sz = doc_curvature_z
                sppl = avg_ppl
                sbin = binoculars_ratio

            sent_stats.append({
                "curvature_z": round(sz, 3),
                "perplexity": round(sppl, 2),
                "binoculars_ratio": round(sbin, 4),
            })

        # Calibrated probability mappings for Qwen2.5-1.5B (Observer) / Qwen2.5-1.5B-Instruct (Performer)
        ppl_ai = _sigmoid((22.0 - avg_ppl) * 0.16)
        curv_ai = _sigmoid((doc_curvature_z + 0.6) * 0.72)
        fast_detect_prob = 0.55 * ppl_ai + 0.45 * curv_ai
        binoculars_prob = _sigmoid((0.91 - binoculars_ratio) * 14.0)

        return {
            "fast_detect_z": round(doc_curvature_z, 3),
            "fast_detect_prob": round(fast_detect_prob, 4),
            "binoculars_ratio": round(binoculars_ratio, 4),
            "binoculars_prob": round(binoculars_prob, 4),
            "avg_perplexity": round(avg_ppl, 2),
            "chunks_scored": len(chunk_slices),
            "sent_stats": sent_stats,
        }


# Global singleton loaded once per server process
ENGINE = NeuralEnsemble()


def _build_sentence_windows(sentences: list[SentenceSpan], radius: int = 2) -> list[str]:
    """Build overlapping multi-sentence context windows (~80-160 words) for accurate neural scoring."""
    windows: list[str] = []
    n = len(sentences)
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        win = " ".join(sentences[j].text for j in range(lo, hi))
        # Expand if window is still short (short sentences/headlines cause neural false positives)
        while len(win.split()) < 65 and (lo > 0 or hi < n):
            if lo > 0:
                lo -= 1
            if hi < n:
                hi += 1
            win = " ".join(sentences[j].text for j in range(lo, hi))
        windows.append(win)
    return windows


def _dual_neural_consensus(deb_p: float | None, mb_p: float | None) -> float | None:
    """Fuse orthogonal DeBERTa-v3-large & ModernBERT-8K via geometric consensus.

    Why this works:
    - Real AI (even subtle news/robotics AI) triggers BOTH models (>0.95), keeping consensus >0.96.
    - Formal human journalism/academic prose often triggers a single-model false positive on DeBERTa
      while ModernBERT-8K (trained on MAGE+RAID news/wiki/papers) stays <0.15; geometric consensus
      immediately suppresses the single-model false positive.
    """
    if deb_p is not None and mb_p is not None:
        geo = math.sqrt(max(deb_p, 1e-6) * max(mb_p, 1e-6))
        # ModernBERT-8K has dramatically lower false-positive rate on formal human news & papers
        return 0.48 * geo + 0.34 * mb_p + 0.18 * deb_p
    if mb_p is not None:
        return mb_p
    return deb_p


def _chunk_document(text: str, words_per_chunk: int = 340, stride: int = 240) -> list[str]:
    words = text.split()
    if len(words) <= words_per_chunk:
        return [text]
    chunks: list[str] = []
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + words_per_chunk]))
        if i + words_per_chunk >= len(words):
            break
        i += stride
    return chunks


# Actionable plain-English replacement hints for common LLM phrases
CLICHE_REPLACEMENTS: dict[str, str] = {
    "delve": "examine / analyze / test",
    "tapestry": "mix / range / set",
    "testament to": "evidence of / proof that",
    "underscores": "shows / confirms",
    "multifaceted": "multi-part / complex",
    "pivotal": "key / central",
    "ever-evolving": "changing / active",
    "intricate": "detailed / complex",
    "realm of": "field of / area of",
    "seamlessly": "directly / cleanly",
    "paramount": "critical / essential",
    "nuanced": "detailed / specific",
    "holistic": "full / end-to-end",
    "foster": "support / improve",
    "leverage": "use / apply",
    "myriad": "many / several",
    "plethora": "many / a wide range of",
    "double-edged sword": "trade-off",
    "game-changer": "major advance",
    "navigate the complexities": "handle / solve",
    "embark on a journey": "start / build",
    "shed light on": "explain / clarify",
    "pave the way": "enable / support",
    "bridge the gap": "connect / close the gap",
    "in today's fast-paced/digital...": "cut generic opener and start with the concrete technical problem",
    "it is important/worth to note": "cut filler phrase and state the fact directly",
    "plays a crucial/pivotal role": "directly controls / drives / determines",
    "not only ... but also": "split into two direct clauses or use simple 'and'",
    "serves as a": "acts as / is a",
    "robust framework": "tested pipeline / system (cite exact metrics)",
    "comprehensive overview/approach": "full evaluation / system",
    "landscape of": "field of / existing work in",
    "transformative impact/potential": "measurable gain / effect (state exact %)",
    "Furthermore,": "drop filler transition or link directly to the next finding",
    "Moreover,": "drop filler transition and start with the subject",
    "Additionally,": "use 'Also' or merge concisely",
    "In conclusion,": "start directly with your main measured finding",
    "Ultimately,": "cut filler adverb",
    "Consequently,": "use 'As a result,' or 'So,'",
    "Notably,": "cut filler adverb and state the result directly",
    "by embracing/leveraging...": "by using <specific method/algorithm>",
    "harness the power/potential": "use / apply",
    "stands as a": "is a",
    "cornerstone of": "core part of",
    "paradigm shift": "major change",
    "catalyst for": "driver of",
    "synergy": "combined effect",
    "imperative": "necessary / required",
    "meticulous": "careful / systematic",
    "groundbreaking": "new / proposed (avoid hype in IEEE papers)",
    "cutting-edge": "recent / current",
    "reshaping the": "changing / updating",
    "poised to": "expected to / can",
    "bolster": "improve / strengthen",
    "mitigate": "reduce / limit",
    "streamline": "simplify / speed up",
}


def build_sentence_revision_hints(
    sentence_text: str,
    label: str,
    neural_prob: float | None,
    perplexity: float | None,
    word_count: int,
) -> list[str]:
    """Generate concrete, sentence-specific editorial hints for removing AI signals."""
    if label in ("human", "skipped"):
        return []
    hints: list[str] = []

    # 1. Exact phrase replacements for detected LLM clichés
    for pat, _w, lbl in _COMPILED_LEXICON:
        if pat.search(sentence_text):
            repl = CLICHE_REPLACEMENTS.get(lbl, "replace with plain technical wording")
            hints.append(f"Replace '{lbl}' → {repl}.")
            if len(hints) >= 3:
                break

    # 2. Structural AI patterns
    if PARTICIPIAL_TAIL_RE.search(sentence_text):
        hints.append("Split the trailing ', highlighting/ensuring/fostering...' clause into a separate concrete sentence with specific data or mechanism.")
    if "\u2014" in sentence_text or " -- " in sentence_text:
        hints.append("Remove em-dash (—) clauses; use plain commas or split into two crisp sentences.")
    for pat, _w, lbl in _COMPILED_HUMANIZER:
        if pat.search(sentence_text):
            hints.append(f"Fix paraphraser phrasing ({lbl}) by rewriting the idea from scratch in natural engineering terms.")
            break

    # 3. Statistical / voice hints
    if label == "ai_paraphrased":
        hints.append("Sentence shows synonym-swapped AI patterns: rewrite directly in your own voice instead of using a paraphraser.")
    elif perplexity is not None and perplexity <= 20.0:
        hints.append("Very predictable token phrasing: add concrete numbers, hardware/sensor specs, or switch passive phrasing to active voice ('We tested...').")

    if word_count >= 26:
        hints.append("Long uniform sentence: break into two shorter sentences with varied length (e.g., 10 words + 16 words) to raise human burstiness.")
    elif not hints and neural_prob is not None and neural_prob >= 0.55:
        hints.append("Rewrite in direct, concrete IEEE voice: state the exact component, parameter, or experimental observation instead of high-level summary phrasing.")

    return hints[:5]


def generate_human_alternatives(sentence_text: str, hints: list[str] | None = None) -> dict[str, Any]:
    """Generate 2 concise human-academic alternative rewrites locally on RTX GPU & re-score with DeBERTa."""
    import torch

    if ENGINE.status == "idle":
        ENGINE.load_models()

    # Score original first for honest Before -> After comparison
    orig_deb = ENGINE.score_desklib_texts([sentence_text], max_len=384, batch_size=1)
    orig_score = round(orig_deb[0] * 100.0, 1) if orig_deb else None

    # Deterministic rule-based cleanup fallback (instant, zero hallucination)
    cleaned = sentence_text
    quick_subs = [
        (r"(?i)\b(?:moreover|furthermore|additionally|notably|ultimately|consequently),\s*", ""),
        (r"(?i)\bit is (?:important|worth|crucial|essential|imperative) to note that\s+", ""),
        (r"(?i)\bplays? a (?:crucial|pivotal|vital|key|significant) role in\b", "directly supports"),
        (r"(?i)\bdelv(?:e|es|ing) into\b", "examine"),
        (r"(?i)\bunderscor(?:e|es|ing)\b", "shows"),
        (r"(?i)\btransformative (?:force|impact|potential)\b", "practical effect"),
        (r"(?i)\bparamount importance\b", "importance"),
        (r"(?i)\bintricate landscape of\b", "field of"),
        (r"(?i)\bmultifaceted\b", "multi-part"),
        (r"(?i)\bcomprehensive\b", "full"),
        (r"(?i)\bseamlessly\b", "directly"),
        (r"(?i)\bfoster(?:s|ing)?\b", "supports"),
        (r"(?i)\bleverag(?:e|es|ing)\b", "use"),
        (r"(?i)\bserves? as a\b", "is a"),
        (r"\s*\u2014\s*", ", "),
    ]
    for pat, rep in quick_subs:
        cleaned = re.sub(pat, rep, cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]

    candidates: list[dict[str, Any]] = []

    # Local RTX GPU generation using Qwen2.5-0.5B-Instruct (100% private, never sent to external APIs)
    if ENGINE.models_loaded.get("qwen_fast_detect_binoculars") and ENGINE.perf_model is not None:
        tok = ENGINE.qwen_tok
        mdl = ENGINE.perf_model
        dev = next(mdl.parameters()).device
        prompts = [
            (
                "Direct IEEE Academic Style",
                "Rewrite the following research-paper sentence so it sounds plainly written by a human robotics engineer. "
                "Use short, direct active-voice wording, preserve all technical facts/numbers, avoid buzzwords (like pivotal, "
                "transformative, underscores, moreover, delve, landscape, holistic, robust framework), and avoid trailing '-ing' clauses. "
                "Output ONLY the rewritten sentence(s), nothing else.",
            ),
            (
                "Concise Plain-Spoken Style",
                "Simplify and split the following academic sentence into 1 or 2 crisp, natural human-written sentences with varied length. "
                "Keep the exact technical meaning, cut filler transitions, and write plainly like an ICRA/IROS methods section. "
                "Output ONLY the rewritten sentence(s), nothing else.",
            ),
        ]
        with ENGINE._gpu_lock, torch.inference_mode():
            for style_name, sys_prompt in prompts:
                try:
                    msgs = [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": f"Original sentence:\n{sentence_text}\n\nRewrite:"},
                    ]
                    prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    enc = tok(prompt_str, return_tensors="pt").to(dev)
                    out = mdl.generate(
                        **enc,
                        max_new_tokens=min(140, max(45, int(len(sentence_text.split()) * 2.2))),
                        do_sample=True,
                        temperature=0.82,
                        top_p=0.92,
                        repetition_penalty=1.12,
                        pad_token_id=tok.eos_token_id,
                    )
                    gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                    gen = gen.strip('"\' \n')
                    # Strip any accidental lead-in label like "Rewrite:"
                    gen = re.sub(r"^(?:Rewrite|Alternative|Option\s*\d+)\s*:\s*", "", gen, flags=re.IGNORECASE).strip()
                    if len(gen.split()) >= 5 and gen.lower() != sentence_text.lower():
                        candidates.append({"style": style_name, "text": gen})
                except Exception:
                    pass

    if cleaned.lower() != sentence_text.lower() and not any(c["text"].lower() == cleaned.lower() for c in candidates):
        candidates.append({"style": "De-Clichéd Direct Edit", "text": cleaned})

    # Re-score every alternative live through DeBERTa-v3-large so user sees the real AI% drop!
    if candidates and ENGINE.models_loaded.get("desklib_deberta"):
        scores = ENGINE.score_desklib_texts([c["text"] for c in candidates], max_len=384, batch_size=4)
        for c, sc in zip(candidates, scores):
            c["new_ai_percent"] = round(sc * 100.0, 1)
        candidates.sort(key=lambda x: x.get("new_ai_percent", 100.0))

    return {
        "original_text": sentence_text,
        "original_ai_percent": orig_score,
        "hints": hints or build_sentence_revision_hints(sentence_text, "ai_generated", (orig_score or 70) / 100.0, None, len(sentence_text.split())),
        "alternatives": candidates[:3],
    }


def _find_references_offset(text: str) -> int | None:
    if len(text) < 300:
        return None
    search_from = int(len(text) * 0.35)
    m = re.search(r"(?im)^\s*(?:references|bibliography|works cited)\s*:?\s*$", text[search_from:])
    if not m:
        m = re.search(r"(?i)\bREFERENCES\b\s*(?=\[1\])", text[search_from:])
    return (search_from + m.start()) if m else None


def _is_non_prose_academic(sent: SentenceSpan, refs_start: int | None) -> bool:
    """Detect non-prose research-paper elements (references, equations, tables, headers, emails).
    Preserves real short human sentences (e.g., quotes or punchy statements ending in . ! ?)!
    """
    if refs_start is not None and sent.start >= refs_start:
        return True
    t = sent.text.strip()
    if sent.word_count < 3:
        return True
    # Paper titles / standalone headings with no terminal sentence punctuation
    if sent.word_count <= 22 and not re.search(r"[.!?][\"'\u201d\u2019\)\]]*$", t):
        return True
    if "@" in t and ("edu" in t.lower() or "gmail" in t.lower() or "dept" in t.lower()):
        return True
    if re.match(r"^(?:TABLE\s+[IVX0-9]+|Fig\.\s*\d+|Index Terms\b|Keywords\b)", t):
        return True
    # High math/equation or numeric table density
    non_space = max(len(re.sub(r"\s+", "", t)), 1)
    math_chars = len(re.findall(r"[=±≤≥∑∆αβγδεθλµπρσφω∈∀×÷√⌊⌋ˆ\*|]", t))
    digit_chars = len(re.findall(r"[0-9]", t))
    if (math_chars / non_space) >= 0.06:
        return True
    if (digit_chars / non_space) >= 0.24 and sent.word_count < 35:
        return True
    # All-caps table titles / headings
    alpha_chars = [c for c in t if c.isalpha()]
    if alpha_chars and (sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)) >= 0.65:
        return True
    return False


def detect_ai(
    text: str,
    *,
    aggressiveness: str = "ultra_aggressive",
    integrity_flag_count: int = 0,
    ensure_models: bool = True,
    research_paper_mode: bool = True,
    use_robotics_calibration: bool = True,
) -> dict[str, Any]:
    """Run full aggressive multi-layer AI & humanizer analysis on clean text."""
    all_sentences = split_sentences_with_offsets(text)
    if not all_sentences:
        return {
            "overall_ai_percent": 0.0,
            "ai_generated_percent": 0.0,
            "ai_paraphrased_percent": 0.0,
            "document_probability": 0.0,
            "verdict": "Insufficient Text",
            "aggressiveness": aggressiveness,
            "models_used": [],
            "signals": {},
            "sentences": [],
        }

    if ensure_models and ENGINE.status == "idle":
        ENGINE.load_models()

    # In Research Paper Mode, filter out references, equations, tables, and author headers from AI scoring
    refs_start = _find_references_offset(text) if research_paper_mode else None
    prose_indices: list[int] = []
    if research_paper_mode and len(all_sentences) >= 8:
        for idx, s in enumerate(all_sentences):
            if not _is_non_prose_academic(s, refs_start):
                prose_indices.append(idx)
    if len(prose_indices) < 2:
        prose_indices = list(range(len(all_sentences)))

    prose_set = set(prose_indices)
    sentences = [all_sentences[i] for i in prose_indices]
    # Reconstruct prose preserving ONLY genuine paragraph breaks (never injecting \n\n after every sentence,
    # which tricks long-context transformers like ModernBERT-8K into thinking normal prose is AI bullet formatting!)
    prose_parts: list[str] = []
    for k, s in enumerate(sentences):
        cleaned_s = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", s.text)
        if k > 0:
            gap = text[sentences[k - 1].end:s.start]
            prose_parts.append("\n\n" if "\n\n" in gap else " ")
        prose_parts.append(cleaned_s)
    prose_text = "".join(prose_parts)

    # Layer 3: Always runs instantly on prose
    stylo = analyze_stylometry_and_humanizer(prose_text, sentences)

    models_used: list[str] = ["Forensic Stylometry + 2026 LLM Lexicon + Humanizer Detector"]

    # Layer 1A: Desklib DeBERTa-v3-large (document chunks + per-sentence 3-sent windows)
    deberta_doc_prob: float | None = None
    deberta_sent_probs: list[float] = []
    win_texts = _build_sentence_windows(sentences)
    if ENGINE.models_loaded["desklib_deberta"]:
        models_used.insert(0, "desklib/ai-text-detector-v1.01 (DeBERTa-v3-large GPU)")
        doc_chunks = _chunk_document(prose_text)
        chunk_probs = ENGINE.score_desklib_texts(doc_chunks, max_len=512, batch_size=6)
        if chunk_probs:
            mean_c = sum(chunk_probs) / len(chunk_probs)
            max_c = max(chunk_probs)
            deberta_doc_prob = 0.60 * mean_c + 0.40 * max_c if aggressiveness == "ultra_aggressive" else 0.78 * mean_c + 0.22 * max_c
        deberta_sent_probs = ENGINE.score_desklib_texts(win_texts, max_len=384, batch_size=12)

    # Layer 1B: ModernBERT-base RAID+MAGE (native 8,192-token full-paper context + per-sentence windows!)
    modernbert_doc_prob: float | None = None
    modernbert_sent_probs: list[float] = []
    if ENGINE.models_loaded["modernbert_raid_mage"]:
        models_used.insert(1, "ModernBERT-8K RAID+MAGE (Full-Paper GPU Detector)")
        # Normalize blank-line formatting for ModernBERT so pasted Word/Wikipedia paragraph gaps don't mimic AI lists
        mb_prose = re.sub(r"\n{2,}", "\n", prose_text)
        mb_full = ENGINE.score_modernbert_texts([mb_prose], max_len=4096, batch_size=1)
        if mb_full:
            modernbert_doc_prob = mb_full[0]
        modernbert_sent_probs = ENGINE.score_modernbert_texts(win_texts, max_len=384, batch_size=16)

    # Optional hot-loaded secondary HF neural detector
    extra_doc_prob: float | None = None
    extra_sent_probs: list[float] = []
    if ENGINE.models_loaded.get("extra_hf_detector") and ENGINE.extra_model_id:
        models_used.insert(2, f"{ENGINE.extra_model_id} (Hot-Loaded GPU Detector)")
        doc_chunks = _chunk_document(prose_text)
        ep = ENGINE.score_extra_texts(doc_chunks, max_len=512, batch_size=6)
        if ep:
            extra_doc_prob = 0.65 * (sum(ep) / len(ep)) + 0.35 * max(ep)
        extra_sent_probs = ENGINE.score_extra_texts(win_texts, max_len=384, batch_size=12)

    # Layer 2: Full-Document Chunked Fast-DetectGPT + Binoculars via Qwen2.5-0.5B / 0.5B-Instruct
    stat_res = ENGINE.score_statistical_curvature_and_binoculars(text, sentences)
    if stat_res is not None:
        models_used.append("Fast-DetectGPT Curvature + Binoculars (Qwen2.5 Full-Doc GPU)")

    # Calibration presets (Consensus-gated: aggressive on real/subtle AI without false-flagging human journalism)
    presets = {
        "ultra_aggressive": {
            "sent_ai_thresh": 0.56,
            "sent_mixed_thresh": 0.42,
            "flag_penalty": 0.08,
            "doc_anchor": 0.14,
        },
        "strict": {
            "sent_ai_thresh": 0.66,
            "sent_mixed_thresh": 0.50,
            "flag_penalty": 0.05,
            "doc_anchor": 0.10,
        },
        "balanced": {
            "sent_ai_thresh": 0.76,
            "sent_mixed_thresh": 0.58,
            "flag_penalty": 0.03,
            "doc_anchor": 0.08,
        },
    }
    cfg = presets.get(aggressiveness, presets["ultra_aggressive"])

    # Compute document-level humanizer probability:
    humanizer_prob = stylo["humanizer_lex_prob"]
    doc_neural = _dual_neural_consensus(deberta_doc_prob, modernbert_doc_prob)
    if doc_neural is not None and stat_res is not None:
        if doc_neural >= 0.62 and stat_res["avg_perplexity"] >= 34.0:
            humanizer_prob = max(humanizer_prob, min(0.95, doc_neural * 0.90))
        elif doc_neural >= 0.72 and stat_res["binoculars_ratio"] >= 0.96:
            humanizer_prob = max(humanizer_prob, min(0.90, doc_neural * 0.82))
    if integrity_flag_count > 0:
        humanizer_prob = min(0.98, humanizer_prob + min(0.28, integrity_flag_count * 0.12))

    # Only apply Robotics cs.RO calibration when the document is actually robotics/engineering prose
    is_robotics_doc = bool(re.search(
        r"\b(?:robot|robots|robotic|lidar|slam|odometry|kinematics|actuator|manipulator|autonomous mobile|sensor fusion|trajectory|path planning)\b",
        prose_text,
        re.IGNORECASE,
    ))
    robotics_cal_prob: float | None = None
    if use_robotics_calibration and research_paper_mode and is_robotics_doc:
        try:
            from robotics_lab import load_robotics_calibration, predict_robotics_calibrated_prob
            cal = load_robotics_calibration()
            if cal is not None:
                raw_sig = {
                    "deberta_prob": deberta_doc_prob,
                    "modernbert_prob": modernbert_doc_prob,
                    "fast_detect_z": stat_res["fast_detect_z"] if stat_res else None,
                    "binoculars_ratio": stat_res["binoculars_ratio"] if stat_res else None,
                    "avg_perplexity": stat_res["avg_perplexity"] if stat_res else None,
                    "stylometry_prob": stylo["stylometry_prob"],
                    "burstiness_cv": stylo["burstiness_cv"],
                    "mtld": stylo["mtld"],
                }
                robotics_cal_prob = predict_robotics_calibrated_prob(raw_sig, cal)
                if robotics_cal_prob is not None:
                    models_used.append(f"Robotics cs.RO Calibration (AUC {cal.get('cv_roc_auc', 0):.2f})")
        except Exception:
            pass

    # Document-level fused probability (Consensus-gated: no single-model max() hijack!)
    doc_components: list[tuple[float, float]] = []
    if doc_neural is not None:
        doc_components.append((doc_neural, 0.70))
    if extra_doc_prob is not None:
        doc_components.append((extra_doc_prob, 0.16))
    if stat_res is not None:
        doc_components.append((stat_res["fast_detect_prob"], 0.08))
        doc_components.append((stat_res["binoculars_prob"], 0.06))
    doc_components.append((stylo["stylometry_prob"], 0.12))
    if robotics_cal_prob is not None:
        doc_components.append((robotics_cal_prob, 0.16))

    w_sum = sum(w for _, w in doc_components)
    doc_prob = sum(p * w for p, w in doc_components) / max(w_sum, 1e-6)
    # Humanizer / spoofing override: strong evasion flags or explicit humanizer phrases still push score up
    if stylo["humanizer_lex_prob"] >= 0.65:
        doc_prob = max(doc_prob, 0.72)
    if integrity_flag_count > 0:
        doc_prob = min(0.99, doc_prob + min(0.22, integrity_flag_count * cfg["flag_penalty"]))

    # Per-sentence ensemble scoring & classification (mapping prose back into full sentence list)
    sent_results: list[dict[str, Any]] = []
    total_words = 0
    ai_gen_words = 0
    ai_para_words = 0
    mixed_words = 0
    human_words = 0
    prose_pos_map = {orig_i: p_i for p_i, orig_i in enumerate(prose_indices)}

    for orig_i, s in enumerate(all_sentences):
        if orig_i not in prose_set:
            sent_results.append({
                "index": s.index,
                "start": s.start,
                "end": s.end,
                "text": s.text,
                "word_count": s.word_count,
                "ai_prob": 0.0,
                "label": "skipped",
                "neural_prob": None,
                "modernbert_prob": None,
                "curvature_z": None,
                "perplexity": None,
                "binoculars_ratio": None,
                "stylometry_prob": 0.0,
                "reasons": ["Excluded non-prose academic element (equation/table/header/references)"],
                "hints": [],
            })
            continue

        i = prose_pos_map[orig_i]
        stylo_p, reasons = stylo["sent_stylo"][i]
        reasons = list(reasons)

        deb_p = deberta_sent_probs[i] if i < len(deberta_sent_probs) else None
        mb_p = modernbert_sent_probs[i] if i < len(modernbert_sent_probs) else None
        ext_p = extra_sent_probs[i] if i < len(extra_sent_probs) else None
        st = stat_res["sent_stats"][i] if (stat_res and i < len(stat_res["sent_stats"])) else None

        s_neural = _dual_neural_consensus(deb_p, mb_p)
        comps: list[tuple[float, float]] = []
        if s_neural is not None:
            comps.append((s_neural, 0.72))
        if ext_p is not None:
            comps.append((ext_p, 0.16))
        if st is not None:
            fz_p = 0.55 * _sigmoid((22.0 - st["perplexity"]) * 0.16) + 0.45 * _sigmoid((st["curvature_z"] + 0.6) * 0.72)
            bin_p = _sigmoid((0.91 - st["binoculars_ratio"]) * 14.0)
            comps.append((fz_p, 0.08))
            comps.append((bin_p, 0.06))
        comps.append((stylo_p, 0.12))

        sw_sum = sum(w for _, w in comps)
        s_weighted = sum(p * w for p, w in comps) / max(sw_sum, 1e-6)
        # When full-document long-context ModernBERT-8K & stylometry clearly indicate human prose,
        # anchor sentence windows more firmly to doc_prob so isolated window-edge noise doesn't false-flag
        anchor = cfg["doc_anchor"]
        if modernbert_doc_prob is not None and modernbert_doc_prob < 0.35 and stylo["stylometry_prob"] < 0.30:
            anchor = max(anchor, 0.36)
        s_fused = s_weighted * (1.0 - anchor) + doc_prob * anchor
        if any("Humanizer artifact" in r for r in reasons):
            s_fused = max(s_fused, 0.70)
        if integrity_flag_count > 0:
            s_fused = min(0.99, s_fused + min(0.18, integrity_flag_count * cfg["flag_penalty"]))
        s_fused = max(0.01, min(0.99, s_fused))

        is_paraphrased = False
        if s_fused >= cfg["sent_ai_thresh"]:
            if s_neural is not None and st is not None:
                if s_neural >= 0.58 and st["perplexity"] >= 35.0:
                    is_paraphrased = True
                    reasons.insert(0, f"Neural AI match + elevated perplexity ({st['perplexity']:.1f}) — AI-paraphrased / humanized")
            if any("Humanizer artifact" in r for r in reasons) or (integrity_flag_count >= 2 and humanizer_prob >= 0.60):
                is_paraphrased = True

            if is_paraphrased:
                label = "ai_paraphrased"
                ai_para_words += s.word_count
            else:
                label = "ai_generated"
                ai_gen_words += s.word_count
                if deb_p is not None and deb_p >= 0.70:
                    reasons.insert(0, f"DeBERTa-v3 AI classifier: {deb_p * 100:.0f}%")
                if mb_p is not None and mb_p >= 0.65:
                    reasons.append(f"ModernBERT-8K RAID+MAGE: {mb_p * 100:.0f}%")
                if ext_p is not None and ext_p >= 0.65:
                    reasons.append(f"Secondary detector: {ext_p * 100:.0f}%")
                if st is not None and st["perplexity"] <= 20.0:
                    reasons.append(f"Low LLM perplexity ({st['perplexity']:.1f})")
                if st is not None and st["binoculars_ratio"] <= 0.89:
                    reasons.append(f"Low Binoculars ratio ({st['binoculars_ratio']:.3f})")
        elif s_fused >= cfg["sent_mixed_thresh"]:
            label = "mixed"
            mixed_words += s.word_count
            if deb_p is not None and deb_p >= 0.50:
                reasons.insert(0, f"Moderate neural AI signal ({deb_p * 100:.0f}%)")
        else:
            label = "human"
            human_words += s.word_count

        sent_hints = build_sentence_revision_hints(
            s.text,
            label,
            deb_p,
            st["perplexity"] if st is not None else None,
            s.word_count,
        )

        total_words += s.word_count
        sent_results.append({
            "index": s.index,
            "start": s.start,
            "end": s.end,
            "text": s.text,
            "word_count": s.word_count,
            "ai_prob": round(s_fused, 4),
            "label": label,
            "neural_prob": round(deb_p, 4) if deb_p is not None else None,
            "modernbert_prob": round(mb_p, 4) if mb_p is not None else None,
            "curvature_z": st["curvature_z"] if st is not None else None,
            "perplexity": st["perplexity"] if st is not None else None,
            "binoculars_ratio": st["binoculars_ratio"] if st is not None else None,
            "stylometry_prob": round(stylo_p, 4),
            "reasons": reasons[:4],
            "hints": sent_hints,
        })

    denom = max(total_words, 1)
    ai_gen_pct = round((ai_gen_words / denom) * 100.0, 1)
    ai_para_pct = round((ai_para_words / denom) * 100.0, 1)
    mixed_pct = round((mixed_words / denom) * 100.0, 1)
    overall_ai_pct = round(min(100.0, ai_gen_pct + ai_para_pct), 1)
    human_pct = round(max(0.0, 100.0 - overall_ai_pct - mixed_pct), 1)

    if overall_ai_pct >= 65.0 or (overall_ai_pct >= 40.0 and doc_prob >= 0.78):
        verdict = (
            "Likely AI-Generated & Paraphrased"
            if ai_para_pct >= ai_gen_pct and ai_para_pct >= 20.0
            else "Likely AI-Generated"
        )
    elif overall_ai_pct >= 20.0 or (overall_ai_pct >= 10.0 and doc_prob >= 0.62):
        verdict = "Mixed / AI-Assisted"
    else:
        verdict = "Likely Human-Written"

    return {
        "overall_ai_percent": overall_ai_pct,
        "human_percent": human_pct,
        "mixed_percent": mixed_pct,
        "ai_generated_percent": ai_gen_pct,
        "ai_paraphrased_percent": ai_para_pct,
        "word_breakdown": {
            "total_prose_words": total_words,
            "human_words": human_words,
            "mixed_words": mixed_words,
            "ai_generated_words": ai_gen_words,
            "ai_paraphrased_words": ai_para_words,
        },
        "document_probability": round(doc_prob, 4),
        "verdict": verdict,
        "aggressiveness": aggressiveness,
        "research_paper_mode": research_paper_mode,
        "prose_sentences_scored": len(prose_indices),
        "non_prose_skipped": len(all_sentences) - len(prose_indices),
        "models_used": models_used,
        "signals": {
            "deberta_prob": round(deberta_doc_prob, 4) if deberta_doc_prob is not None else None,
            "modernbert_prob": round(modernbert_doc_prob, 4) if modernbert_doc_prob is not None else None,
            "extra_detector_prob": round(extra_doc_prob, 4) if extra_doc_prob is not None else None,
            "robotics_calibrated_prob": round(robotics_cal_prob, 4) if robotics_cal_prob is not None else None,
            "fast_detect_z": stat_res["fast_detect_z"] if stat_res else None,
            "fast_detect_prob": stat_res["fast_detect_prob"] if stat_res else None,
            "binoculars_ratio": stat_res["binoculars_ratio"] if stat_res else None,
            "binoculars_prob": stat_res["binoculars_prob"] if stat_res else None,
            "avg_perplexity": stat_res["avg_perplexity"] if stat_res else None,
            "stylometry_prob": stylo["stylometry_prob"],
            "humanizer_prob": round(humanizer_prob, 4),
            "burstiness_cv": stylo["burstiness_cv"],
            "mtld": stylo["mtld"],
            "cliche_density": stylo["cliche_density"],
            "cliche_hits": stylo["cliche_hits"],
            "humanizer_hits": stylo["humanizer_hits"],
        },
        "sentences": sent_results,
    }
