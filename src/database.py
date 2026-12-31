import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "dark_patterns.db"

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS pages (
    page_id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT NOT NULL,
    domain TEXT NOT NULL,
    category TEXT DEFAULT 'uncategorized',
    http_status INTEGER,
    is_seed INTEGER NOT NULL DEFAULT 0 CHECK (is_seed IN (0, 1)),
    screenshot_path TEXT,
    scraped_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ui_elements (
    element_id INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id INTEGER NOT NULL,
    tag_name TEXT NOT NULL,
    text_content TEXT NOT NULL,
    font_size_px REAL,
    text_color_rgb TEXT,
    bg_color_rgb TEXT,
    box_x_px REAL,
    box_y_px REAL,
    box_width_px REAL,
    box_height_px REAL,
    is_clickable INTEGER NOT NULL DEFAULT 0 CHECK (is_clickable IN (0, 1)),
    dark_pattern_label TEXT,
    FOREIGN KEY (page_id) REFERENCES pages(page_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS audit_scores (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id INTEGER NOT NULL,
    manipulation_score REAL NOT NULL,
    top_pattern TEXT NOT NULL,
    flagged_elements_count INTEGER NOT NULL DEFAULT 0,
    scored_at TEXT NOT NULL,
    FOREIGN KEY (page_id) REFERENCES pages(page_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_pages_domain ON pages(domain);
CREATE INDEX IF NOT EXISTS idx_elements_page_id ON ui_elements(page_id);
CREATE INDEX IF NOT EXISTS idx_elements_label ON ui_elements(dark_pattern_label);
CREATE INDEX IF NOT EXISTS idx_audit_page_id ON audit_scores(page_id);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        # Safe in-place migrations for existing local databases.
        migrations = [
            "ALTER TABLE pages ADD COLUMN screenshot_path TEXT;",
            "ALTER TABLE ui_elements ADD COLUMN box_x_px REAL;",
            "ALTER TABLE ui_elements ADD COLUMN box_y_px REAL;",
        ]
        for stmt in migrations:
            try:
                conn.execute(stmt)
            except sqlite3.OperationalError:
                pass


def insert_page(
    conn: sqlite3.Connection,
    url: str,
    domain: str,
    category: str = "uncategorized",
    http_status: Optional[int] = None,
    is_seed: int = 0,
    screenshot_path: Optional[str] = None,
    scraped_at: Optional[str] = None,
) -> int:
    ts = scraped_at or utc_now_iso()
    cur = conn.execute(
        """
        INSERT INTO pages (url, domain, category, http_status, is_seed, screenshot_path, scraped_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (url, domain, category, http_status, int(bool(is_seed)), screenshot_path, ts),
    )
    return int(cur.lastrowid)


def insert_elements(
    conn: sqlite3.Connection,
    page_id: int,
    elements: Iterable[dict[str, Any]],
) -> int:
    rows = [
        (
            page_id,
            el.get("tag_name", "unknown"),
            el.get("text_content", "").strip(),
            el.get("font_size_px"),
            el.get("text_color_rgb"),
            el.get("bg_color_rgb"),
            el.get("box_x_px"),
            el.get("box_y_px"),
            el.get("box_width_px"),
            el.get("box_height_px"),
            int(bool(el.get("is_clickable", 0))),
            el.get("dark_pattern_label"),
        )
        for el in elements
    ]
    if not rows:
        return 0
    conn.executemany(
        """
        INSERT INTO ui_elements (
            page_id, tag_name, text_content, font_size_px,
            text_color_rgb, bg_color_rgb, box_x_px, box_y_px,
            box_width_px, box_height_px, is_clickable, dark_pattern_label
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    return len(rows)


def save_audit_score(
    conn: sqlite3.Connection,
    page_id: int,
    manipulation_score: float,
    top_pattern: str,
    flagged_elements_count: int,
    scored_at: Optional[str] = None,
) -> int:
    ts = scored_at or utc_now_iso()
    cur = conn.execute(
        """
        INSERT INTO audit_scores (
            page_id, manipulation_score, top_pattern, flagged_elements_count, scored_at
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        (page_id, round(float(manipulation_score), 2), top_pattern, int(flagged_elements_count), ts),
    )
    return int(cur.lastrowid)


def fetch_audited_pages(
    db_path: Path = DEFAULT_DB_PATH,
    include_seed: bool = True,
) -> list[dict[str, Any]]:
    where_clause = "" if include_seed else "WHERE p.is_seed = 0"
    query = f"""
    SELECT
        p.page_id,
        p.url,
        p.domain,
        p.category,
        p.http_status,
        p.is_seed,
        p.screenshot_path,
        p.scraped_at,
        a.manipulation_score,
        a.top_pattern,
        a.flagged_elements_count,
        a.scored_at
    FROM pages p
    LEFT JOIN audit_scores a
        ON a.audit_id = (
            SELECT a2.audit_id
            FROM audit_scores a2
            WHERE a2.page_id = p.page_id
            ORDER BY a2.scored_at DESC, a2.audit_id DESC
            LIMIT 1
        )
    {where_clause}
    ORDER BY p.scraped_at DESC, p.page_id DESC
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query).fetchall()
    return [dict(row) for row in rows]


def fetch_page_elements(page_id: int, db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    query = """
    SELECT
        e.*,
        p.url,
        p.domain,
        p.category,
        p.is_seed,
        p.screenshot_path
    FROM ui_elements e
    JOIN pages p ON p.page_id = e.page_id
    WHERE e.page_id = ?
    ORDER BY e.element_id ASC
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query, (page_id,)).fetchall()
    return [dict(row) for row in rows]


if __name__ == "__main__":
    init_db()
    print(f"Database initialized/migrated at {DEFAULT_DB_PATH}")