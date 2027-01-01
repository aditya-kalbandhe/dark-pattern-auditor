import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.database import (
    DEFAULT_DB_PATH,
    PROJECT_ROOT,
    fetch_audited_pages,
    get_connection,
    init_db,
    save_audit_score,
)
from src.feature_engineering import load_feature_table
from src.scraper import SCREENSHOTS_DIR, scrape_url
from src.train import (
    METRICS_PATH,
    NEUTRAL_CLASS,
    explain_element,
    load_model_bundle,
    score_page_df,
)

ABLATION_PATH = PROJECT_ROOT / "models" / "ablation_results.json"
WEB_DIR = PROJECT_ROOT / "web"

app = FastAPI(title="Dark Pattern Auditor API")

SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/screenshots", StaticFiles(directory=str(SCREENSHOTS_DIR)), name="screenshots")

_MODEL_BUNDLE: dict[str, Any] | None = None


def _get_bundle() -> dict[str, Any]:
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is None:
        _MODEL_BUNDLE = load_model_bundle()
    return _MODEL_BUNDLE


class AuditRequest(BaseModel):
    url: str


@app.on_event("startup")
def _startup() -> None:
    init_db(DEFAULT_DB_PATH)


@app.get("/")
def serve_index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/meta")
def get_meta() -> dict[str, Any]:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None
    ablation = json.loads(ABLATION_PATH.read_text(encoding="utf-8")) if ABLATION_PATH.exists() else None
    return {"metrics": metrics, "ablation": ablation}


@app.get("/api/pages")
def list_pages(include_seed: bool = False) -> list[dict[str, Any]]:
    return fetch_audited_pages(DEFAULT_DB_PATH, include_seed=include_seed)


@app.get("/api/pages/{page_id}")
def get_page_audit(page_id: int) -> dict[str, Any]:
    bundle = _get_bundle()
    page_df = load_feature_table(DEFAULT_DB_PATH, page_id=page_id)
    if page_df.empty:
        raise HTTPException(status_code=404, detail=f"No elements found for page_id={page_id}")

    scored_df, summary = score_page_df(page_df, bundle)
    flagged_df = scored_df[scored_df["predicted_pattern"] != NEUTRAL_CLASS].sort_values(
        "risk_score", ascending=False
    )

    first = scored_df.iloc[0]
    shot_rel = first.get("screenshot_path")
    shot_url = None
    if isinstance(shot_rel, str) and shot_rel.strip():
        shot_file = PROJECT_ROOT / shot_rel
        if shot_file.exists():
            shot_url = f"/screenshots/{shot_file.name}"

    elements = []
    for row in flagged_df.itertuples():
        elements.append(
            {
                "element_id": int(row.element_id),
                "tag_name": str(row.tag_name),
                "text_content": str(row.text_content),
                "predicted_pattern": str(row.predicted_pattern),
                "confidence": round(float(row.confidence), 3),
                "risk_score": round(float(row.risk_score), 1),
                "font_size_px": round(float(row.font_size_px), 2),
                "text_color_rgb": str(row.text_color_rgb),
                "bg_color_rgb": str(row.bg_color_rgb),
                "contrast_ratio": round(float(row.contrast_ratio), 3),
                "font_vs_primary_btn_ratio": round(float(row.font_vs_primary_btn_ratio), 3),
                "area_vs_max_cta_ratio": round(float(row.area_vs_max_cta_ratio), 4),
                "box_x_px": None if pd.isna(getattr(row, "box_x_px", None)) else float(row.box_x_px),
                "box_y_px": None if pd.isna(getattr(row, "box_y_px", None)) else float(row.box_y_px),
                "box_width_px": None if pd.isna(getattr(row, "box_width_px", None)) else float(row.box_width_px),
                "box_height_px": None if pd.isna(getattr(row, "box_height_px", None)) else float(row.box_height_px),
            }
        )

    return {
        "page_id": int(page_id),
        "url": str(first["url"]),
        "domain": str(first["domain"]),
        "is_seed": int(first["is_seed"]),
        "total_nodes": int(len(scored_df)),
        "screenshot_url": shot_url,
        "summary": summary,
        "elements": elements,
    }


@app.get("/api/pages/{page_id}/explain/{element_id}")
def get_element_shap(page_id: int, element_id: int) -> dict[str, Any]:
    bundle = _get_bundle()
    page_df = load_feature_table(DEFAULT_DB_PATH, page_id=page_id)
    row_df = page_df[page_df["element_id"] == element_id]
    if row_df.empty:
        raise HTTPException(status_code=404, detail=f"element_id={element_id} not found on page_id={page_id}")

    contrib_df = explain_element(row_df, bundle, top_k=8)
    drivers = [
        {"feature": str(r.feature), "val": round(float(r.shap_value), 4)}
        for r in contrib_df.itertuples()
    ]
    return {"element_id": element_id, "drivers": drivers}


@app.post("/api/audit")
def run_live_audit(req: AuditRequest) -> dict[str, Any]:
    url = req.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL is required.")

    scrape_res = scrape_url(url, category="live_audit", db_path=DEFAULT_DB_PATH)
    if scrape_res["error"]:
        raise HTTPException(status_code=502, detail=f"Scrape failed: {scrape_res['error']}")
    if scrape_res["elements_count"] == 0:
        raise HTTPException(status_code=422, detail="Page loaded, but no visible interactive elements were extracted.")

    page_id = int(scrape_res["page_id"])
    bundle = _get_bundle()
    page_df = load_feature_table(DEFAULT_DB_PATH, page_id=page_id)
    _, summary = score_page_df(page_df, bundle)

    with get_connection(DEFAULT_DB_PATH) as conn:
        save_audit_score(
            conn,
            page_id=page_id,
            manipulation_score=summary["manipulation_score"],
            top_pattern=summary["top_pattern"],
            flagged_elements_count=summary["flagged_elements_count"],
        )

    return {
        "page_id": page_id,
        "domain": scrape_res["domain"],
        "http_status": scrape_res["http_status"],
        "elements_count": scrape_res["elements_count"],
        "summary": summary,
    }

if __name__ == "__main__":
    import threading
    import webbrowser
    import uvicorn

    threading.Timer(3.5, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)