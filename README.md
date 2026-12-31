# Dark Pattern Auditor

An end-to-end system that scrapes rendered web pages with Playwright, stores DOM/CSS layout telemetry and UI text in SQLite, engineers page-relative visual and linguistic features in SQL + Python, trains an explainable classifier (Logistic Regression vs. XGBoost + SHAP), and serves live or historical audits with bounding-box overlays in a Streamlit app.

[assets/nytimes-audit-overlay.png]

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
Streamlit Dashboard (app.py)
- Inspect saved SQLite audits or audit a live URL with bounding-box overlays and SHAP charts