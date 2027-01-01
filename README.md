# Dark Pattern Auditor

An end-to-end system that scrapes rendered web pages with Playwright, stores DOM/CSS layout telemetry and UI text in SQLite, engineers page-relative visual and linguistic features in SQL + Python, trains an explainable classifier (Logistic Regression vs. XGBoost + SHAP), and serves live or historical audits with clickable bounding-box overlays in a custom FastAPI web UI (`server.py` + `web/index.html`) alongside a Streamlit dashboard (`app.py`).

## Problem Statement

Most automated dark-pattern detectors look only at text. In practice, deceptive UX is usually a combination of wording and visual hierarchy: an opt-out link written in neutral text ("Manage preferences") becomes misdirection when it is rendered at 10px in low-contrast gray next to a 220px high-contrast "Accept All" button.

This project pairs UI text with rendered browser telemetry (font size, computed foreground/background RGB, bounding-box area, and clickability) so the model scores both *what* an element says and *how* it is styled relative to the rest of the page.

## Architecture Flow

```text
Live URL / Seed Script
        |
        v
Playwright Chromium Scraper (src/scraper.py)
- Rendered text, computed CSS (fontSize, color, backgroundColor), bounding box (x, y, w, h)
- Captures viewport screenshot (1366x900) for visual audit overlay
        |
        v
SQLite Database (data/dark_patterns.db via src/database.py)
- pages (with is_seed flag and screenshot_path) -> ui_elements -> audit_scores
        |
        v
Feature Engineering (src/features.sql + src/feature_engineering.py)
- SQL CTEs & window functions: page median font, max CTA area, area rank
- Python: WCAG 2.1 contrast ratio, size/area ratios, punctuation & lexicon cues
        |
        v
Model Training, Ablation & Explainability (src/train.py, src/ablation.py)
- ColumnTransformer (TF-IDF + StandardScaler)
- Domain-grouped split (GroupShuffleSplit + 5-fold GroupKFold)
- Logistic Regression vs. XGBoost + SHAP feature attributions
        |
        v
Forensic Web UI (server.py + web/index.html) & Streamlit Dashboard (app.py)
- Inspect saved SQLite audits, click X-Ray bounding boxes for live SHAP & WCAG contrast,
  run live Playwright scans, and review 5-fold domain ablation benchmarks
```

## Dataset & Real-World Scrape

The database tracks synthetic seed records (`is_seed = 1`) separately from live-scraped web pages (`is_seed = 0`).

- **Total labeled dataset**: 420 UI elements across 28 distinct domains (20 synthetic seed domains + 8 live-scraped websites).
- **Live scrape pool**: 1,566 real interactive DOM nodes scraped across `amazon.in`, `booking.com`, `canva.com`, `coursera.org`, `notion.so`, `nytimes.com`, `spotify.com`, and `theguardian.com`.
- **Manual labeling**: 120 real scraped elements triaged via `src/label_helper.py` and manually labeled (`104 neutral`, `7 urgency_scarcity`, `5 hidden_costs`, `4 misdirection`).

## Model Evaluation & Ablation Results

All splits use `GroupShuffleSplit` and 5-fold `GroupKFold` grouped by `domain` so elements from the same website never leak across train and test folds.

### Model Comparison (`models/metrics.json`)

| Model | 5-Fold GroupKFold Macro F1 | Holdout Domain Macro F1 | Status |
| :--- | :---: | :---: | :--- |
| Logistic Regression | `0.8499` | `0.9189` | Selected |
| XGBoost | `0.8206` | `0.9673` | Benchmark |

### 5-Fold Domain Ablation Study (`src/ablation.py`)

| Feature Set | 5-Fold Macro F1 | Misdirection F1 | Hidden Costs F1 | Urgency/Scarcity F1 |
| :--- | :---: | :---: | :---: | :---: |
| Text Only (TF-IDF) | `0.9458` | `0.9655` | `0.9545` | `0.9362` |
| Visual/DOM Only (CSS + Geometry) | `0.8137` | `0.8000` | `0.8632` | `0.7257` |
| Hybrid (Text + Visual/DOM) | `0.9316` | `0.9663` | `0.8889` | `0.9111` |

Visual/DOM geometry alone reaches `0.8137` Macro F1 without reading any text, and the hybrid model edges ahead on `misdirection` (`0.9663`), where visual asymmetry matters most.

## Known Limitations & Error Analysis

- **Metadata badges**: Small, low-contrast pills (such as the `1 PERSON` badge on `nytimes.com/subscription`) share geometry with buried opt-out links and can trigger false-positive `misdirection` predictions.
- **Editorial quotes**: News copy containing urgency phrases (for example, `"Act now"` inside a `theguardian.com` headline) requires broader page context beyond element-level text.
- **CSS gradients and background images**: Computed `backgroundColor` falls back to solid ancestor colors when text sits over gradients or images, occasionally producing a noisy `contrast_ratio = 1.000`.

## Project Structure

```text
dark-pattern-auditor/
├── server.py                  # FastAPI backend serving live audits, screenshots, and SHAP endpoints
├── web/
│   └── index.html             # Dark forensic studio web UI (Audit Deck, Live Scan, Ablation Lab)
├── app.py                     # Original Streamlit dashboard
├── src/
│   ├── database.py            # Normalized 3-table SQLite schema and query helpers
│   ├── scraper.py             # Playwright Chromium DOM + CSS + bounding-box + screenshot scraper
│   ├── seed_data.py           # Synthetic seed data generator (is_seed = 1)
│   ├── features.sql           # SQL CTEs and window functions for page-relative telemetry
│   ├── feature_engineering.py # WCAG 2.1 contrast ratio, size/area ratios, and text cues
│   ├── label_helper.py        # Heuristic triage exporter/importer for manual labeling
│   ├── train.py               # Domain-grouped model training, evaluation, and SHAP explainer
│   └── ablation.py            # 5-fold GroupKFold ablation study (Text vs. DOM vs. Hybrid)
├── requirements.txt
├── DECISIONS.md
└── README.md
```

## Quickstart

### 1. Environment setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
playwright install chromium
```

### 2. Build the database and train models

```bash
python -m src.seed_data
python -m src.train
python -m src.ablation
```

### 3. Launch the Forensic Web UI (FastAPI)

```bash
uvicorn server:app --reload
```

Open `http://127.0.0.1:8000` in your browser to inspect audited pages, click bounding boxes on captured screenshots for live SHAP attribution and WCAG contrast checks, run new live Playwright scans, and review the 5-fold ablation results.

*(Alternatively, run the Streamlit dashboard with `streamlit run app.py`.)*