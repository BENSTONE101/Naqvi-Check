# NAQVI Check — AI & Plagiarism Integrity Checker

A local-first, aggressive **AI content detection & plagiarism analysis** web application built for research papers and technical documents (PDF, LaTeX, DOCX, and plain text).

**Author:** BENSTONE101 (SYED ALI RAZA NAQVI)

---

## Features

- **Multi-Signal AI Detection** (`ai_detector.py`): Combines transformer-based AI classifiers, statistical stylometry, burstiness/perplexity features, and domain calibration (`robotics_calibration.json`) to reduce false positives on technical robotics & engineering prose.
- **Plagiarism & Similarity Engine** (`plagiarism.py`): Checks documents against both a local reference corpus (`corpus/`) and live scholarly literature (CrossRef, OpenAlex, arXiv) with sentence-level attribution.
- **Native Document Extraction & Annotation** (`extractor.py`): Parses PDF, `.tex` (LaTeX), and `.docx` files while preserving structure and generating annotated LaTeX highlight outputs.
- **Robotics Research Calibration Lab** (`robotics_lab.py`): Domain-specific calibration against peer-reviewed robotics literature (`cs.RO`) and custom human baseline samples (`human_baseline/`).
- **Web Interface** (`app.py`, `static/index.html`): FastAPI backend with an interactive browser UI.

## Quick Start

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser (or double-click `start.bat` on Windows).

## Project Structure

- `app.py` — FastAPI server and REST endpoints
- `ai_detector.py` — Ensemble AI-text detection pipeline
- `plagiarism.py` — Local corpus + scholarly web plagiarism checker
- `extractor.py` — PDF / LaTeX / DOCX parser and highlighter
- `robotics_lab.py` — Robotics-domain calibration utilities
- `static/index.html` — Web dashboard frontend
- `corpus/` — Drop local reference documents here for local similarity checking
- `human_baseline/` — Optional human-written baseline samples for calibration

## License

MIT License — see [LICENSE](LICENSE).
