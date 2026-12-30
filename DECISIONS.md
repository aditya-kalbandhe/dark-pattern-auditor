# Engineering Decisions Log

This document records the main technical trade-offs made while building Dark Pattern Auditor, why each option was chosen, and what would justify changing it later.

## 1. SQLite vs. PostgreSQL

**Decision:** Use local SQLite (`data/dark_patterns.db`) with `PRAGMA foreign_keys = ON;`.

**Why:**
- Zero infrastructure setup for local runs and portfolio review. Anyone cloning the repo can run the full pipeline on Windows without installing Docker or managing a Postgres service.
- SQLite supports CTEs and window functions (`ROW_NUMBER()`, `RANK()`, `PERCENT_RANK()`, `OVER (PARTITION BY ...)`), which covers all page-relative feature engineering in `src/features.sql`.

**Trade-off / When to revisit:**
- SQLite does not handle high-concurrency writes well and lacks native `MEDIAN()` or `PERCENTILE_CONT()`. If this ever scaled into a multi-worker crawler scraping thousands of pages in parallel, moving to PostgreSQL would be the first change.

## 2. Playwright vs. BeautifulSoup (requests)

**Decision:** Use headless Chromium via Playwright (`src/scraper.py`).

**Why:**
- Dark patterns rarely live in static HTML. Cookie consent banners, exit-intent modals, countdown timers, and opt-out links are usually injected by client-side JavaScript after load.
- Detecting visual misdirection requires computed layout telemetry (`getComputedStyle` for `fontSize`, `color`, `backgroundColor` and `getBoundingClientRect` for pixel width and height). BeautifulSoup only parses raw markup and cannot tell you whether a "Reject All" button is rendered in 10px light gray next to a 240px bright blue "Accept All" button.

**Trade-off / When to revisit:**
- Playwright is slower (~3 to 8 seconds per page) and heavier on RAM than `requests + BeautifulSoup`. It can also be blocked by strict anti-bot systems (Cloudflare Turnstile, DataDome) or login walls.

## 3. Domain-Grouped Splits vs. Random Train/Test Splits

**Decision:** Split train/test with `GroupShuffleSplit` and cross-validate with `GroupKFold`, both grouped by `domain`.

**Why:**
- Pages from the same website share identical navigation bars, cookie banners, button styles, and footer links. A random row-level split puts nearly identical elements from the same site into both train and test, which inflates F1 scores because the model memorizes site templates instead of deceptive UX patterns.
- Grouping by `domain` forces the model to generalize to unseen websites.

**Trade-off / When to revisit:**
- Grouped splits produce lower, noisier validation scores when the number of distinct labeled domains is small. The fix is labeling more domains, not switching back to random splits.

## 4. TF-IDF + Tabular DOM Features (XGBoost / Logistic Regression) vs. Fine-Tuning a Transformer

**Decision:** Combine TF-IDF n-grams on UI copy with scaled DOM layout features inside a scikit-learn `ColumnTransformer`, comparing Logistic Regression against XGBoost.

**Why:**
- UI elements are very short (often 2 to 12 words) and half the signal is geometric/visual (contrast ratio, relative button area, relative font size), not just text.
- A hybrid TF-IDF + tabular model trains in seconds on a laptop CPU, works cleanly on a few hundred to a few thousand labeled elements, and pairs directly with SHAP (`TreeExplainer` / `LinearExplainer`) so every flagged element gets a clear per-feature breakdown.
- Fine-tuning a transformer (like DeBERTa or RoBERTa) on a small starter dataset adds heavy GPU/packaging overhead and makes combining tabular CSS signals and explaining individual flags harder without clear accuracy gains at this dataset size.

**Trade-off / When to revisit:**
- TF-IDF misses subtle paraphrasing and sarcasm when exact n-grams were not seen during training. Once the dataset grows past ~3,000+ manually labeled real-world elements, replacing TF-IDF with compact sentence embeddings (or a fine-tuned small encoder concatenated with DOM features) would be worth benchmarking against this baseline.

## 5. Strict Separation of Seed Data vs. Live Scraped Data

**Decision:** Add an `is_seed` flag (`0` or `1`) on the `pages` table and use RFC 2606 `.example` domains for starter rows in `src/seed_data.py`.

**Why:**
- A fresh clone needs labeled data so the SQL feature pipeline, ML training script, and Streamlit app can run end-to-end immediately.
- At the same time, synthetic starter data must never be passed off as real-world scraped audit results. Storing `is_seed` in SQLite lets `src/seed_data.py` reset starter rows without deleting live scrapes, and lets the Streamlit dashboard filter seed pages out cleanly.
