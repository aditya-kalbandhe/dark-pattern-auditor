import argparse
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from src.database import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection, init_db, insert_elements, insert_page

SCREENSHOTS_DIR = PROJECT_ROOT / "data" / "screenshots"

EXTRACT_ELEMENTS_JS = """
() => {
    const selectors = [
        "button",
        "a",
        "input[type='submit']",
        "input[type='button']",
        "[role='button']",
        "[role='dialog'] *",
        "[class*='cookie' i] *",
        "[class*='modal' i] *",
        "[class*='banner' i] *",
        "[class*='popup' i] *",
        "[class*='promo' i] *",
        "[class*='checkout' i] *",
        "label",
        "small",
        "span"
    ];

    function getEffectiveBgColor(el) {
        let curr = el;
        while (curr && curr.nodeType === 1) {
            const bg = window.getComputedStyle(curr).backgroundColor;
            if (bg && bg !== "rgba(0, 0, 0, 0)" && bg !== "transparent") {
                return bg;
            }
            curr = curr.parentElement;
        }
        return "rgb(255, 255, 255)";
    }

    function isClickable(el, style) {
        const tag = el.tagName.toLowerCase();
        if (["button", "a", "input", "select", "summary"].includes(tag)) return 1;
        if (el.getAttribute("role") === "button" || el.getAttribute("role") === "link") return 1;
        if (el.onclick || style.cursor === "pointer") return 1;
        return 0;
    }

    const seen = new Set();
    const results = [];
    const nodes = document.querySelectorAll(selectors.join(","));

    for (const el of nodes) {
        if (seen.has(el)) continue;
        seen.add(el);

        const rect = el.getBoundingClientRect();
        if (rect.width < 4 || rect.height < 4) continue;

        const style = window.getComputedStyle(el);
        if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity) === 0) {
            continue;
        }

        const rawText = (el.innerText || el.value || el.getAttribute("aria-label") || "").trim();
        const text = rawText.replace(/\\s+/g, " ");
        if (!text || text.length < 2 || text.length > 260) continue;

        if (el.children.length > 3 && !["button", "a"].includes(el.tagName.toLowerCase())) {
            continue;
        }

        const fontSize = parseFloat(style.fontSize) || 14.0;
        results.push({
            tag_name: el.tagName.toLowerCase(),
            text_content: text,
            font_size_px: Math.round(fontSize * 100) / 100,
            text_color_rgb: style.color || "rgb(0, 0, 0)",
            bg_color_rgb: getEffectiveBgColor(el),
            box_x_px: Math.round(rect.left * 100) / 100,
            box_y_px: Math.round(rect.top * 100) / 100,
            box_width_px: Math.round(rect.width * 100) / 100,
            box_height_px: Math.round(rect.height * 100) / 100,
            is_clickable: isClickable(el, style),
            dark_pattern_label: null
        });
    }

    const unique = [];
    const keys = new Set();
    for (const item of results) {
        const key = `${item.text_content}|${Math.round(item.box_width_px)}|${Math.round(item.box_height_px)}`;
        if (!keys.has(key)) {
            keys.add(key);
            unique.push(item);
        }
    }
    return unique.slice(0, 250);
}
"""


def extract_domain(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    return host[4:] if host.startswith("www.") else host


def scrape_url(
    url: str,
    category: str = "live_audit",
    db_path: Path = DEFAULT_DB_PATH,
    timeout_ms: int = 20000,
    save_to_db: bool = True,
) -> dict[str, Any]:
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    domain = extract_domain(url)
    http_status = None
    elements: list[dict[str, Any]] = []
    screenshot_rel_path = None
    error_msg = None

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1366, "height": 900},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
        )
        page = context.new_page()
        page.on("dialog", lambda dialog: dialog.dismiss())

        try:
            response = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            http_status = response.status if response else None

            try:
                page.wait_for_load_state("networkidle", timeout=6000)
            except PlaywrightTimeoutError:
                pass

            page.wait_for_timeout(1200)
            elements = page.evaluate(EXTRACT_ELEMENTS_JS)

            SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
            safe_domain = re.sub(r"[^a-zA-Z0-9._-]", "_", domain)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            shot_file = SCREENSHOTS_DIR / f"{safe_domain}_{ts}.png"
            # Viewport screenshot aligns directly with getBoundingClientRect() top/left coordinates.
            page.screenshot(path=str(shot_file), full_page=False)
            screenshot_rel_path = str(shot_file.relative_to(PROJECT_ROOT))
        except Exception as exc:
            error_msg = str(exc)
        finally:
            context.close()
            browser.close()

    page_id = None
    if save_to_db and not error_msg:
        init_db(db_path)
        with get_connection(db_path) as conn:
            page_id = insert_page(
                conn,
                url=url,
                domain=domain,
                category=category,
                http_status=http_status,
                is_seed=0,
                screenshot_path=screenshot_rel_path,
            )
            insert_elements(conn, page_id, elements)

    return {
        "page_id": page_id,
        "url": url,
        "domain": domain,
        "http_status": http_status,
        "screenshot_path": screenshot_rel_path,
        "elements_count": len(elements),
        "elements": elements,
        "error": error_msg,
    }


def scrape_batch(urls: list[str], category: str = "batch_scrape", db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    results = []
    for raw_url in urls:
        url = raw_url.strip()
        if not url or url.startswith("#"):
            continue
        print(f"Scraping {url} ...")
        res = scrape_url(url, category=category, db_path=db_path, save_to_db=True)
        if res["error"]:
            print(f"  Skipped ({res['error']})")
        else:
            print(f"  Saved page_id={res['page_id']} with {res['elements_count']} elements (HTTP {res['http_status']})")
        results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape live web pages into SQLite for Dark Pattern Auditor.")
    parser.add_argument("--urls", nargs="+", help="One or more URLs to scrape.")
    parser.add_argument("--file", type=str, help="Path to a text file with one URL per line.")
    parser.add_argument("--category", type=str, default="live_scrape", help="Category tag for scraped pages.")
    args = parser.parse_args()

    urls: list[str] = []
    if args.urls:
        urls.extend(args.urls)
    if args.file:
        urls.extend(Path(args.file).read_text(encoding="utf-8").splitlines())

    if not urls:
        print("Provide --urls or --file. Example: python -m src.scraper --urls https://example.com")
        return

    scrape_batch(urls, category=args.category)


if __name__ == "__main__":
    main()