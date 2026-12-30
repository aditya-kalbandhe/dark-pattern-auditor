# Dark Pattern Auditor

An end-to-end system that scrapes rendered web pages with Playwright, stores DOM/CSS layout telemetry and UI text in SQLite, engineers page-relative visual and linguistic features in SQL + Python, trains an explainable classifier (Logistic Regression vs. XGBoost + SHAP), and serves live or historical audits in a Streamlit app.

## Problem Statement

Most automated dark-pattern detectors look only at text. In practice, deceptive UX is usually a combination of wording and visual hierarchy: an opt-out link written in neutral text ("Manage preferences") becomes misdirection when it is rendered at 10px in low-contrast gray next to a 220px high-contrast "Accept All" button.

This project pairs UI text with rendered browser telemetry (font size, computed foreground/background RGB, bounding-box area, and clickability) so the model scores both *what* an element says and *how* it is styled relative to the rest of the page.

## Architecture Flow

```text
Live URL / Seed Script
        |
        v
Playwright Chromium Scraper (src/scraper.py)
  - Rendered text, computed CSS (fontSize, color, backgroundColor), bounding box
        |
        v
SQLite Database (data/dark_patterns.db via src/database.py)
  - pages (with is_seed flag) -> ui_elements -> audit_scores
        |
        v
Feature Engineering (src/features.sql + src/feature_engineering.py)
  - SQL CTEs & window functions: page median font, max CTA area, area rank
  - Python: WCAG 2.1 contrast ratio, size/area ratios, punctuation & lexicon cues
        |
        v
Model Training & Explainability (src/train.py)
  - ColumnTransformer (TF-IDF + StandardScaler)
  - Domain-grouped split (GroupShuffleSplit + 5-fold GroupKFold)
  - Logistic Regression vs. XGBoost + SHAP feature attributions
        |
        v
Streamlit Dashboard (app.py)
  - Inspect saved SQLite audits or audit a live URL on the fly
```

## Project Structure

```text
dark-pattern-auditor/
|-- app.py                     # Streamlit dashboard
|-- requirements.txt           # Pinned Python dependencies
|-- README.md
|-- DECISIONS.md               # Architecture and modeling trade-offs
|-- data/
|   |-- dark_patterns.db       # Created locally by init_db / seed_data
|   |-- seed_elements.csv      # Exported copy of synthetic starter rows
|-- models/
|   |-- model_bundle.joblib    # Saved preprocessor, winning model, label encoder
|   |-- metrics.json           # Local evaluation metrics from src/train.py
|-- src/
    |-- database.py            # SQLite schema (PRAGMA foreign_keys = ON) and CRUD helpers
    |-- scraper.py             # Playwright Chromium DOM/CSS extractor
    |-- seed_data.py           # Labeled starter dataset (marked is_seed = 1)
    |-- features.sql           # Page-relative SQL CTEs and window functions
    |-- feature_engineering.py # Runs features.sql + WCAG contrast + text cues
    |-- train.py               # Domain-grouped training, evaluation, and SHAP helpers
```

## Local Setup (Windows / VS Code / Python 3.10+)

Open PowerShell in VS Code inside the `dark-pattern-auditor` folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
```

If PowerShell blocks script activation on your machine, run this once for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Running the Pipeline in Order

1. Initialize SQLite tables:
```powershell
python -m src.database
```

2. Load the labeled starter dataset (`is_seed = 1` on `.example` domains so it never mixes with live scrapes):
```powershell
python -m src.seed_data
```

3. Verify SQL + Python feature engineering:
```powershell
python -m src.feature_engineering
```

4. Train and compare Logistic Regression vs. XGBoost (writes `models/model_bundle.joblib`, `models/metrics.json`, and initial `audit_scores`):
```powershell
python -m src.train
```

5. Optional: scrape one or more live public URLs into SQLite (`is_seed = 0`):
```powershell
python -m src.scraper --urls https://example.com
```

6. Launch the Streamlit dashboard:
```powershell
streamlit run app.py
```

## Local Evaluation Metrics

Run `python -m src.train` on your machine and copy the numbers from `models/metrics.json` here. Do not treat seed-only metrics as real-world accuracy.

| Model | 5-Fold GroupKFold Macro F1 | Holdout Domain Macro F1 | Dataset Source |
| :--- | :--- | :--- | :--- |
| Logistic Regression | [TBD after local run] | [TBD after local run] | Seed starter (`is_seed = 1`) |
| XGBoost | [TBD after local run] | [TBD after local run] | Seed starter (`is_seed = 1`) |

## Honest Limitations

- **Starter data is synthetic:** `src/seed_data.py` exists to verify the pipeline end-to-end. A model trained only on seed rows will overfit to template phrasing until you scrape and manually label real websites (e.g., 30 to 50+ distinct domains).
- **Single-state DOM capture:** The scraper inspects the page as rendered right after load. Dark patterns that only appear deep inside a checkout funnel, behind login walls, or after clicking "Cancel Subscription" are not captured automatically.
- **Background color approximation:** When an element sits over a CSS gradient or background image, walking up `backgroundColor` falls back to white or an ancestor's solid color, which can distort WCAG contrast ratios.
- **Bot protection:** Sites behind strict WAFs or CAPTCHAs will time out or return block pages instead of real UI elements.

## Next Steps

- Scrape a batch of 30+ real e-commerce, SaaS, and news domains with `src/scraper.py`, export unlabeled elements from SQLite, and label them manually before retraining.
- Add multi-step Playwright scripts for common flows (cookie banner -> product page -> cart).
- Capture element screenshots alongside DOM telemetry so the dashboard can highlight flagged components visually.
