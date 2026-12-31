import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from src.database import (
    DEFAULT_DB_PATH,
    PROJECT_ROOT,
    fetch_audited_pages,
    get_connection,
    init_db,
    save_audit_score,
)
from src.feature_engineering import load_feature_table
from src.scraper import scrape_url
from src.train import (
    METRICS_PATH,
    NEUTRAL_CLASS,
    explain_element,
    load_model_bundle,
    score_page_df,
)

ABLATION_PATH = PROJECT_ROOT / "models" / "ablation_results.json"

st.set_page_config(page_title="Dark Pattern Auditor", layout="wide")


@st.cache_resource
def get_bundle():
    return load_model_bundle()


def render_annotated_screenshot(screenshot_rel_path: str, flagged_df: pd.DataFrame) -> None:
    if not screenshot_rel_path:
        return
    shot_path = PROJECT_ROOT / screenshot_rel_path
    if not shot_path.exists():
        return

    img = Image.open(shot_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    img_w, img_h = img.size

    drawn = 0
    for row in flagged_df.itertuples():
        x = getattr(row, "box_x_px", None)
        y = getattr(row, "box_y_px", None)
        w = getattr(row, "box_width_px", None)
        h = getattr(row, "box_height_px", None)
        if pd.isna(x) or pd.isna(y) or pd.isna(w) or pd.isna(h):
            continue
        if w <= 2 or h <= 2 or y + h < 0 or y > img_h or x + w < 0 or x > img_w:
            continue

        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(img_w - 1, int(x + w)), min(img_h - 1, int(y + h))
        draw.rectangle([x0, y0, x1, y1], outline="#dc2626", width=3)

        label = f"{row.predicted_pattern} ({row.confidence:.2f})"
        tag_y0 = max(0, y0 - 16)
        tag_x1 = min(img_w - 1, x0 + len(label) * 7 + 8)
        draw.rectangle([x0, tag_y0, tag_x1, tag_y0 + 16], fill="#dc2626")
        draw.text((x0 + 4, tag_y0 + 2), label, fill="#ffffff")
        drawn += 1

    st.subheader("Visual Bounding-Box Overlay (Viewport)")
    st.image(img, use_container_width=True)
    if drawn == 0:
        st.caption("Flagged elements on this page were below the initial fold (outside the top viewport).")
    else:
        st.caption(f"Highlighted {drawn} flagged element(s) visible in the initial 1366x900 viewport.")


def render_shap_chart(contrib_df: pd.DataFrame, element_text: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    colors = ["#b91c1c" if val > 0 else "#1d4ed8" for val in contrib_df["shap_value"]]
    ax.barh(contrib_df["feature"], contrib_df["shap_value"], color=colors)
    ax.axvline(0.0, color="#334155", linewidth=0.9)
    ax.set_xlabel("SHAP contribution to predicted class")
    short_text = element_text if len(element_text) <= 55 else element_text[:52] + "..."
    ax.set_title(f"Top feature drivers: \"{short_text}\"", fontsize=10.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_audit_view(
    scored_df: pd.DataFrame,
    summary: dict,
    bundle: dict,
    source_label: str,
    screenshot_path: str | None = None,
) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Manipulation Score", f"{summary['manipulation_score']:.1f} / 100")
    c2.metric("Top Pattern", summary["top_pattern"].replace("_", " "))
    c3.metric("Flagged Elements", str(summary["flagged_elements_count"]))
    c4.metric("Data Source", source_label)

    flagged_df = scored_df[scored_df["predicted_pattern"] != NEUTRAL_CLASS].sort_values(
        "risk_score", ascending=False
    )

    if screenshot_path:
        render_annotated_screenshot(screenshot_path, flagged_df)

    st.subheader("Flagged UI Elements")
    if flagged_df.empty:
        st.info("No elements crossed the dark pattern threshold on this page.")
        return

    display_cols = [
        "tag_name",
        "text_content",
        "predicted_pattern",
        "confidence",
        "risk_score",
        "contrast_ratio",
        "font_vs_primary_btn_ratio",
        "area_vs_max_cta_ratio",
    ]
    st.dataframe(
        flagged_df[display_cols].rename(
            columns={
                "tag_name": "Tag",
                "text_content": "UI Text",
                "predicted_pattern": "Predicted Pattern",
                "confidence": "Confidence",
                "risk_score": "Risk (0-100)",
                "contrast_ratio": "WCAG Contrast",
                "font_vs_primary_btn_ratio": "Font / Primary CTA",
                "area_vs_max_cta_ratio": "Area / Max CTA",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Why Was This Element Flagged?")
    options = [
        f"[{row.predicted_pattern} | {row.confidence:.2f}] {row.text_content[:70]}"
        for row in flagged_df.itertuples()
    ]
    selected_idx = st.selectbox(
        "Select a flagged element to inspect its SHAP feature drivers:",
        options=range(len(options)),
        format_func=lambda i: options[i],
    )

    chosen_row = flagged_df.iloc[[selected_idx]]
    contrib_df = explain_element(chosen_row, bundle, top_k=8)

    left, right = st.columns([1.4, 1.0])
    with left:
        render_shap_chart(contrib_df, str(chosen_row["text_content"].iloc[0]))
    with right:
        st.markdown("**Element Telemetry**")
        row = chosen_row.iloc[0]
        st.write(
            {
                "Tag": row["tag_name"],
                "Font size (px)": float(row["font_size_px"]),
                "WCAG contrast": float(row["contrast_ratio"]),
                "Font / Primary CTA": round(float(row["font_vs_primary_btn_ratio"]), 2),
                "Area / Max CTA": round(float(row["area_vs_max_cta_ratio"]), 3),
                "Urgency cue": int(row["has_urgency_cue"]),
                "Guilt cue": int(row["has_guilt_cue"]),
                "Hidden cost cue": int(row["has_cost_cue"]),
            }
        )
        st.caption(
            "Positive bars (red) push the model toward the predicted dark pattern; "
            "negative bars (blue) pull against it."
        )


def main() -> None:
    init_db(DEFAULT_DB_PATH)
    st.title("Dark Pattern Auditor")
    st.caption("Automated DOM telemetry + UI copy analysis for deceptive UX patterns.")

    try:
        bundle = get_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    with st.sidebar:
        st.header("Model Status")
        if METRICS_PATH.exists():
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            sel = metrics["selected_model"]
            st.write(f"Active model: **{sel}**")
            st.write(f"Labeled elements: {metrics['total_labeled_elements']}")
            st.write(f"Distinct domains: {metrics['total_domains']}")
            st.write(
                f"Holdout Macro F1: **{metrics['models'][sel]['holdout_macro_f1']:.4f}**"
            )
            with st.expander("Model comparison (local run)"):
                for m_name, m_info in metrics["models"].items():
                    st.write(
                        f"- `{m_name}`: CV F1 = {m_info['cv_macro_f1']:.4f}, "
                        f"Holdout F1 = {m_info['holdout_macro_f1']:.4f}"
                    )
        else:
            st.info("Run `python -m src.train` to generate local evaluation metrics.")

        if ABLATION_PATH.exists():
            ablation = json.loads(ABLATION_PATH.read_text(encoding="utf-8"))
            with st.expander("Ablation study (5-fold CV)"):
                for mode, vals in ablation.items():
                    st.write(f"- `{mode}`: Macro F1 = {vals['cv_macro_f1']:.4f}")

    tab_saved, tab_live = st.tabs(["Inspect Audited Pages", "Audit Live URL"])

    with tab_saved:
        include_seed = st.checkbox("Include synthetic seed pages (is_seed = 1)", value=False)
        pages = fetch_audited_pages(DEFAULT_DB_PATH, include_seed=include_seed)

        if not pages:
            st.warning("No pages found in SQLite. Toggle synthetic seed pages or audit a live URL.")
        else:
            page_labels = [
                f"#{p['page_id']} | {p['domain']} | Score: {p['manipulation_score'] if p['manipulation_score'] is not None else 'N/A'} "
                f"({'seed' if p['is_seed'] else 'live'})"
                for p in pages
            ]
            chosen_i = st.selectbox("Select an audited page:", range(len(pages)), format_func=lambda i: page_labels[i])
            chosen_page = pages[chosen_i]
            st.caption(f"URL: {chosen_page['url']}")

            page_df = load_feature_table(DEFAULT_DB_PATH, page_id=int(chosen_page["page_id"]))
            scored_df, summary = score_page_df(page_df, bundle)
            source_label = "Seed (synthetic)" if chosen_page["is_seed"] else "Live scrape"
            render_audit_view(
                scored_df,
                summary,
                bundle,
                source_label=source_label,
                screenshot_path=chosen_page.get("screenshot_path"),
            )

    with tab_live:
        st.write("Enter a public URL to scrape rendered interactive elements with Playwright and score them live.")
        url_input = st.text_input("Target URL", placeholder="https://example.com")
        run_btn = st.button("Run Live Audit", type="primary")

        if run_btn:
            if not url_input.strip():
                st.warning("Enter a valid URL first.")
            else:
                with st.spinner("Scraping page with headless Chromium and running model..."):
                    scrape_res = scrape_url(url_input.strip(), category="live_audit", db_path=DEFAULT_DB_PATH)

                if scrape_res["error"]:
                    st.error(f"Scrape failed: {scrape_res['error']}")
                elif scrape_res["elements_count"] == 0:
                    st.warning("Page loaded, but no visible interactive text elements were extracted.")
                else:
                    page_id = int(scrape_res["page_id"])
                    page_df = load_feature_table(DEFAULT_DB_PATH, page_id=page_id)
                    scored_df, summary = score_page_df(page_df, bundle)
                    with get_connection(DEFAULT_DB_PATH) as conn:
                        save_audit_score(
                            conn,
                            page_id=page_id,
                            manipulation_score=summary["manipulation_score"],
                            top_pattern=summary["top_pattern"],
                            flagged_elements_count=summary["flagged_elements_count"],
                        )
                    st.success(
                        f"Scraped {scrape_res['elements_count']} elements (HTTP {scrape_res['http_status']})."
                    )
                    render_audit_view(
                        scored_df,
                        summary,
                        bundle,
                        source_label="Live scrape",
                        screenshot_path=scrape_res.get("screenshot_path"),
                    )


if __name__ == "__main__":
    main()