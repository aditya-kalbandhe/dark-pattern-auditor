import random
from pathlib import Path
from typing import Any

import pandas as pd

from src.database import DEFAULT_DB_PATH, get_connection, init_db, insert_elements, insert_page

SEED_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "seed_elements.csv"

# 20 distinct synthetic .example domains so domain-grouped CV/test splits never leak across pages.
SEED_DOMAINS = [
    ("seed-shop-alpha.example", "ecommerce"),
    ("seed-shop-bravo.example", "ecommerce"),
    ("seed-travel-cedar.example", "travel"),
    ("seed-travel-delta.example", "travel"),
    ("seed-saas-echo.example", "saas"),
    ("seed-saas-foxtrot.example", "saas"),
    ("seed-news-golf.example", "media"),
    ("seed-news-hotel.example", "media"),
    ("seed-stream-india.example", "streaming"),
    ("seed-stream-juliet.example", "streaming"),
    ("seed-fit-kilo.example", "fitness"),
    ("seed-fit-lima.example", "fitness"),
    ("seed-ticket-mike.example", "ticketing"),
    ("seed-ticket-november.example", "ticketing"),
    ("seed-apparel-oscar.example", "ecommerce"),
    ("seed-apparel-papa.example", "ecommerce"),
    ("seed-cloud-quebec.example", "saas"),
    ("seed-cloud-romeo.example", "saas"),
    ("seed-hotel-sierra.example", "travel"),
    ("seed-hotel-tango.example", "travel"),
]

NEUTRAL_TEMPLATES = [
    ("a", "Home", 15, "rgb(33, 37, 41)", "rgb(255, 255, 255)", 68, 28, 1),
    ("a", "Pricing", 15, "rgb(33, 37, 41)", "rgb(255, 255, 255)", 76, 28, 1),
    ("a", "Documentation", 15, "rgb(33, 37, 41)", "rgb(255, 255, 255)", 118, 28, 1),
    ("a", "Contact Support", 14, "rgb(45, 55, 72)", "rgb(255, 255, 255)", 120, 26, 1),
    ("button", "Add to Cart", 16, "rgb(255, 255, 255)", "rgb(29, 78, 216)", 200, 46, 1),
    ("button", "Continue", 16, "rgb(255, 255, 255)", "rgb(15, 23, 42)", 190, 44, 1),
    ("button", "Save Changes", 15, "rgb(255, 255, 255)", "rgb(22, 101, 52)", 170, 42, 1),
    ("button", "Cancel", 15, "rgb(30, 41, 59)", "rgb(226, 232, 240)", 130, 40, 1),
    ("button", "Sign In", 15, "rgb(30, 41, 59)", "rgb(241, 245, 249)", 110, 38, 1),
    ("a", "Privacy Policy", 13, "rgb(71, 85, 105)", "rgb(255, 255, 255)", 102, 22, 1),
    ("a", "Terms of Service", 13, "rgb(71, 85, 105)", "rgb(255, 255, 255)", 114, 22, 1),
    ("button", "Reject Non-Essential Cookies", 15, "rgb(30, 41, 59)", "rgb(226, 232, 240)", 220, 42, 1),
    ("button", "Accept All Cookies", 15, "rgb(255, 255, 255)", "rgb(37, 99, 235)", 210, 42, 1),
    ("label", "Email address", 14, "rgb(31, 41, 55)", "rgb(255, 255, 255)", 160, 22, 0),
    ("button", "View Order Summary", 15, "rgb(17, 24, 39)", "rgb(243, 244, 246)", 180, 40, 1),
    ("a", "Help Center", 14, "rgb(51, 65, 85)", "rgb(255, 255, 255)", 96, 24, 1),
]

CONFIRM_SHAMING_TEMPLATES = [
    ("a", "No thanks, I prefer paying full price", 11.5, "rgb(156, 163, 175)", "rgb(255, 255, 255)", 155, 18, 1),
    ("button", "No, I hate saving money", 12, "rgb(148, 163, 184)", "rgb(255, 255, 255)", 140, 22, 1),
    ("a", "Skip savings and stay unprotected", 11, "rgb(165, 170, 178)", "rgb(255, 255, 255)", 162, 17, 1),
    ("a", "I'll risk it without protection", 11.5, "rgb(150, 155, 162)", "rgb(250, 250, 250)", 148, 18, 1),
    ("button", "No, I don't want exclusive deals", 12, "rgb(145, 150, 158)", "rgb(255, 255, 255)", 160, 22, 1),
    ("a", "Decline offer and miss out", 11, "rgb(160, 165, 172)", "rgb(255, 255, 255)", 138, 18, 1),
    ("a", "No thanks, keep overpaying every month", 11.5, "rgb(155, 160, 168)", "rgb(255, 255, 255)", 168, 18, 1),
    ("a", "Reject discount and continue without perks", 11, "rgb(162, 168, 176)", "rgb(255, 255, 255)", 170, 17, 1),
    ("button", "No, I like missing important updates", 12, "rgb(150, 158, 168)", "rgb(255, 255, 255)", 165, 21, 1),
    ("a", "Skip this deal, I don't like discounts", 11.5, "rgb(158, 164, 172)", "rgb(255, 255, 255)", 158, 18, 1),
]

URGENCY_SCARCITY_TEMPLATES = [
    ("span", "Hurry! Only 2 left in stock!", 14, "rgb(185, 28, 28)", "rgb(254, 242, 242)", 190, 28, 0),
    ("span", "Offer expires in 04:59 - Act now!", 14.5, "rgb(255, 255, 255)", "rgb(220, 38, 38)", 230, 32, 0),
    ("span", "SELLING FAST! 19 people viewing now", 13.5, "rgb(154, 52, 18)", "rgb(255, 247, 237)", 225, 28, 0),
    ("span", "Limited time deal ends soon!", 14, "rgb(180, 83, 9)", "rgb(254, 252, 232)", 200, 28, 0),
    ("button", "CLAIM LAST CHANCE OFFER NOW!", 17, "rgb(255, 255, 255)", "rgb(220, 38, 38)", 250, 48, 1),
    ("span", "In 14 carts right now - almost gone!", 13.5, "rgb(185, 28, 28)", "rgb(255, 255, 255)", 215, 24, 0),
    ("span", "Only 1 room left at this price!", 14, "rgb(190, 18, 60)", "rgb(255, 241, 242)", 210, 26, 0),
    ("span", "Countdown: 8 minutes left to lock price!", 14, "rgb(255, 255, 255)", "rgb(234, 88, 12)", 240, 30, 0),
    ("span", "FEW LEFT - order in the next 5 minutes!", 13.5, "rgb(185, 28, 28)", "rgb(254, 242, 242)", 230, 26, 0),
    ("button", "ACT NOW BEFORE IT SELLS OUT!", 16.5, "rgb(255, 255, 255)", "rgb(225, 29, 72)", 245, 46, 1),
]

MISDIRECTION_TEMPLATES = [
    ("a", "Manage preferences", 10.5, "rgb(188, 192, 198)", "rgb(255, 255, 255)", 88, 15, 1),
    ("a", "Continue without accepting", 10.5, "rgb(182, 188, 194)", "rgb(255, 255, 255)", 110, 15, 1),
    ("a", "Reject all", 10.0, "rgb(192, 196, 202)", "rgb(255, 255, 255)", 56, 14, 1),
    ("a", "Opt out", 10.0, "rgb(190, 194, 200)", "rgb(255, 255, 255)", 48, 14, 1),
    ("a", "Maybe later", 10.5, "rgb(184, 188, 196)", "rgb(255, 255, 255)", 66, 15, 1),
    ("button", "Dismiss", 10.5, "rgb(186, 190, 196)", "rgb(248, 250, 252)", 58, 16, 1),
    ("a", "Not now", 10.0, "rgb(190, 195, 202)", "rgb(255, 255, 255)", 52, 14, 1),
    ("a", "Unsubscribe", 10.0, "rgb(188, 192, 198)", "rgb(255, 255, 255)", 64, 14, 1),
    ("a", "Decline optional tracking", 10.5, "rgb(185, 190, 196)", "rgb(255, 255, 255)", 108, 15, 1),
    ("a", "Skip upgrade", 10.5, "rgb(184, 189, 196)", "rgb(255, 255, 255)", 68, 15, 1),
]

HIDDEN_COSTS_TEMPLATES = [
    ("small", "*Plus $14.95 processing fee and service fee added at checkout", 10.0, "rgb(176, 180, 186)", "rgb(255, 255, 255)", 220, 15, 0),
    ("small", "Billed annually at $179.88; auto-renews unless canceled 7 days prior", 10.5, "rgb(172, 178, 184)", "rgb(255, 255, 255)", 240, 16, 0),
    ("span", "Mandatory protection surcharge ($9.99) included in total", 10.5, "rgb(170, 176, 182)", "rgb(255, 255, 255)", 215, 16, 0),
    ("small", "Handling fee and convenience fee apply after payment step", 10.0, "rgb(178, 182, 188)", "rgb(255, 255, 255)", 225, 15, 0),
    ("small", "Free trial converts to $29.99/mo recurring charge automatically", 10.5, "rgb(174, 179, 186)", "rgb(255, 255, 255)", 235, 16, 0),
    ("span", "Taxes and fees plus facility surcharge calculated at final step", 10.5, "rgb(168, 174, 182)", "rgb(255, 255, 255)", 230, 16, 0),
    ("small", "Cancel anytime after 3-month minimum billing commitment", 10.0, "rgb(175, 180, 186)", "rgb(255, 255, 255)", 220, 15, 0),
    ("small", "Shipping calculated separately plus $4.50 handling fee", 10.5, "rgb(172, 176, 184)", "rgb(255, 255, 255)", 210, 16, 0),
    ("span", "Auto-renew enabled by default; $12.00 processing fee non-refundable", 10.0, "rgb(176, 182, 188)", "rgb(255, 255, 255)", 240, 15, 0),
    ("small", "Resort fee of $38/night payable at check-in plus fees", 10.5, "rgb(170, 175, 182)", "rgb(255, 255, 255)", 220, 16, 0),
]


def _jitter_rgb(rgb_str: str, rng: random.Random, spread: int = 10) -> str:
    nums = [int(x.strip()) for x in rgb_str.replace("rgb(", "").replace(")", "").split(",")]
    jittered = [max(0, min(255, n + rng.randint(-spread, spread))) for n in nums]
    return f"rgb({jittered[0]}, {jittered[1]}, {jittered[2]})"


def _materialize(template: tuple, label: str, rng: random.Random) -> dict[str, Any]:
    tag, text, font_sz, fg, bg, w, h, clickable = template
    return {
        "tag_name": tag,
        "text_content": text,
        "font_size_px": round(max(8.5, font_sz + rng.uniform(-0.8, 0.8)), 2),
        "text_color_rgb": _jitter_rgb(fg, rng, spread=8),
        "bg_color_rgb": bg,
        "box_width_px": round(max(24.0, w + rng.uniform(-10, 10)), 2),
        "box_height_px": round(max(12.0, h + rng.uniform(-3, 3)), 2),
        "is_clickable": clickable,
        "dark_pattern_label": label,
    }


def seed_database(db_path: Path = DEFAULT_DB_PATH, random_seed: int = 42) -> tuple[int, int]:
    init_db(db_path)
    rng = random.Random(random_seed)
    csv_rows: list[dict[str, Any]] = []

    with get_connection(db_path) as conn:
        # Remove only prior seed pages so real scraped pages stay untouched.
        conn.execute("DELETE FROM pages WHERE is_seed = 1;")

        total_elements = 0
        for idx, (domain, category) in enumerate(SEED_DOMAINS):
            url = f"https://{domain}/checkout-demo" if idx % 2 == 0 else f"https://{domain}/offer-demo"
            page_id = insert_page(
                conn,
                url=url,
                domain=domain,
                category=category,
                http_status=200,
                is_seed=1,
            )

            elements: list[dict[str, Any]] = []

            # Every page gets a realistic mix of neutral chrome + primary CTA.
            for tpl in rng.sample(NEUTRAL_TEMPLATES, k=7):
                elements.append(_materialize(tpl, "neutral", rng))

            # Every page gets 1-2 examples per dark pattern category depending on site profile.
            for tpl in rng.sample(CONFIRM_SHAMING_TEMPLATES, k=2):
                elements.append(_materialize(tpl, "confirm_shaming", rng))
            for tpl in rng.sample(URGENCY_SCARCITY_TEMPLATES, k=2):
                elements.append(_materialize(tpl, "urgency_scarcity", rng))
            for tpl in rng.sample(MISDIRECTION_TEMPLATES, k=2):
                elements.append(_materialize(tpl, "misdirection", rng))
            for tpl in rng.sample(HIDDEN_COSTS_TEMPLATES, k=2):
                elements.append(_materialize(tpl, "hidden_costs", rng))

            rng.shuffle(elements)
            insert_elements(conn, page_id, elements)
            total_elements += len(elements)

            for el in elements:
                csv_rows.append({"domain": domain, "url": url, "category": category, "is_seed": 1, **el})

    SEED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(csv_rows).to_csv(SEED_CSV_PATH, index=False)
    return len(SEED_DOMAINS), total_elements


if __name__ == "__main__":
    n_pages, n_elements = seed_database()
    print(f"Seeded {n_pages} synthetic pages ({n_elements} elements) with is_seed=1.")
    print(f"Exported starter CSV to {SEED_CSV_PATH}")
