WITH base_elements AS (
    SELECT
        e.element_id,
        e.page_id,
        p.url,
        p.domain,
        p.category,
        p.is_seed,
        p.screenshot_path,
        e.tag_name,
        e.text_content,
        COALESCE(e.font_size_px, 14.0) AS font_size_px,
        COALESCE(e.text_color_rgb, 'rgb(0, 0, 0)') AS text_color_rgb,
        COALESCE(e.bg_color_rgb, 'rgb(255, 255, 255)') AS bg_color_rgb,
        e.box_x_px,
        e.box_y_px,
        COALESCE(e.box_width_px, 0.0) AS box_width_px,
        COALESCE(e.box_height_px, 0.0) AS box_height_px,
        COALESCE(e.box_width_px, 0.0) * COALESCE(e.box_height_px, 0.0) AS box_area_px,
        e.is_clickable,
        e.dark_pattern_label
    FROM ui_elements e
    JOIN pages p ON p.page_id = e.page_id
),
font_ordered AS (
    SELECT
        page_id,
        font_size_px,
        ROW_NUMBER() OVER (PARTITION BY page_id ORDER BY font_size_px) AS rn,
        COUNT(*) OVER (PARTITION BY page_id) AS cnt
    FROM base_elements
),
page_medians AS (
    SELECT
        page_id,
        AVG(font_size_px) AS page_median_font_px
    FROM font_ordered
    WHERE rn IN ((cnt + 1) / 2, (cnt + 2) / 2)
    GROUP BY page_id
),
page_cta_stats AS (
    SELECT
        page_id,
        MAX(CASE WHEN is_clickable = 1 THEN box_area_px ELSE 0.0 END) AS max_cta_area_px,
        MAX(CASE WHEN is_clickable = 1 THEN font_size_px ELSE NULL END) AS primary_btn_font_px,
        COUNT(*) AS page_element_count
    FROM base_elements
    GROUP BY page_id
)
SELECT
    b.element_id,
    b.page_id,
    b.url,
    b.domain,
    b.category,
    b.is_seed,
    b.screenshot_path,
    b.tag_name,
    b.text_content,
    b.font_size_px,
    b.text_color_rgb,
    b.bg_color_rgb,
    b.box_x_px,
    b.box_y_px,
    b.box_width_px,
    b.box_height_px,
    b.box_area_px,
    b.is_clickable,
    b.dark_pattern_label,
    m.page_median_font_px,
    COALESCE(c.primary_btn_font_px, m.page_median_font_px, 16.0) AS primary_btn_font_px,
    COALESCE(NULLIF(c.max_cta_area_px, 0.0), 1.0) AS max_cta_area_px,
    c.page_element_count,
    RANK() OVER (PARTITION BY b.page_id ORDER BY b.box_area_px DESC) AS area_rank_on_page,
    PERCENT_RANK() OVER (PARTITION BY b.page_id ORDER BY b.font_size_px ASC) AS font_pct_rank_on_page
FROM base_elements b
JOIN page_medians m ON m.page_id = b.page_id
JOIN page_cta_stats c ON c.page_id = b.page_id
ORDER BY b.page_id ASC, b.element_id ASC;