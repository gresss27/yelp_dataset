
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import duckdb
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
WORKSPACE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = WORKSPACE_DIR / "eda_outputs"
DUCKDB_TEMP_DIR = OUTPUT_DIR / "duckdb_tmp"

RAW_FILES = {
    "business": WORKSPACE_DIR / "yelp_academic_dataset_business.json",
    "review": WORKSPACE_DIR / "yelp_academic_dataset_review.json",
    "checkin": WORKSPACE_DIR / "yelp_academic_dataset_checkin.json",
    "tip": WORKSPACE_DIR / "yelp_academic_dataset_tip.json",
    "user": WORKSPACE_DIR / "yelp_academic_dataset_user.json",
}

SAMPLE_PARQUET_PATH = OUTPUT_DIR / "yelp_merged_sample_200k.parquet"
SAMPLE_SIZE = 200_000
RANDOM_SEED = 42

# Plot styling
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

PALETTE_MAIN = "#2B5B84"
PALETTE_ACCENT = "#E06D53"
PALETTE_TEAL = "#2A9D8F"


def sql_path(p: Path) -> str:
    """Convert Windows Path to forward-slash string safe for DuckDB SQL literals."""
    return str(p.resolve()).replace("\\", "/")


def read_parquet_df(con: duckdb.DuckDBPyConnection, path: Path, columns: List[str] | None = None) -> pd.DataFrame:
    """Read Parquet into a Pandas DataFrame natively via DuckDB (no pyarrow required)."""
    col_expr = ", ".join(columns) if columns else "*"
    return con.execute(f"SELECT {col_expr} FROM read_parquet('{sql_path(path)}');").df()


def print_banner(title: str) -> None:
    line = "=" * 88
    print(f"\n{line}\n{title}\n{line}")


def init_duckdb() -> duckdb.DuckDBPyConnection:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DUCKDB_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit = '6GB';")
    con.execute(f"SET temp_directory = '{sql_path(DUCKDB_TEMP_DIR)}';")
    con.execute("SET preserve_insertion_order = false;")
    return con


# ---------------------------------------------------------------------------
# STEP 1: Initial Schema Inspection & Core Data Merge
# ---------------------------------------------------------------------------
def step1_schema_and_merge(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    print_banner("STEP 1: INITIAL SCHEMA INSPECTION & CORE DATA MERGE (DuckDB)")

    # Fast single-column count specs to avoid parsing huge nested strings (e.g., user.friends) just for row count
    fast_count_cols = {
        "business": "{'business_id': 'VARCHAR'}",
        "review": "{'review_id': 'VARCHAR'}",
        "checkin": "{'business_id': 'VARCHAR'}",
        "tip": "{'business_id': 'VARCHAR'}",
        "user": "{'user_id': 'VARCHAR'}",
    }

    schema_records = []
    for name, fpath in RAW_FILES.items():
        if not fpath.exists():
            raise FileNotFoundError(f"Missing raw file: {fpath}")
        t0 = time.perf_counter()
        size_mb = fpath.stat().st_size / (1024 ** 2)

        # Inspect schema using a 200-row sample with generous max object size
        desc_df = con.execute(f"""
            DESCRIBE SELECT *
            FROM read_json_auto(
                '{sql_path(fpath)}',
                format='newline_delimited',
                sample_size=200,
                maximum_object_size=134217728
            );
        """).df()
        col_list = desc_df["column_name"].tolist()
        col_types = [f"{r.column_name} ({r.column_type})" for _, r in desc_df.iterrows()]

        # Exact row count
        row_count = con.execute(f"""
            SELECT COUNT(*)
            FROM read_json(
                '{sql_path(fpath)}',
                format='newline_delimited',
                maximum_object_size=134217728,
                columns={fast_count_cols[name]}
            );
        """).fetchone()[0]

        elapsed = time.perf_counter() - t0
        schema_records.append({
            "dataset": name,
            "file_name": fpath.name,
            "size_mb": round(size_mb, 2),
            "row_count": row_count,
            "num_columns": len(col_list),
            "columns": ", ".join(col_list),
            "typed_schema": ", ".join(col_types),
        })
        print(
            f"[{name.upper():8s}] {row_count:>10,} rows | {len(col_list):>2d} cols | "
            f"{size_mb:>8.1f} MB | ({elapsed:.1f}s)\n"
            f"           Columns: {', '.join(col_list)}"
        )

    schema_summary_df = pd.DataFrame(schema_records)
    schema_summary_df.to_csv(OUTPUT_DIR / "step1_raw_files_schema_summary.csv", index=False)

    print("\n--- Why `checkin`, `tip`, and `user` are EXCLUDED from the Core Merge ---")
    print("1. `checkin`: Business-level timestamp strings only; cannot link to `review_id` and carries no aspect sentiment.")
    print("2. `tip`    : Short micro-tips with NO `stars` rating (missing Target Y for supervised XGBoost modeling).")
    print("3. `user`   : `user.average_stars` introduces reviewer-leniency target leakage/confounding that overshadows")
    print("              text-based ABSA features in SHAP explanations (`user_id` in `review` is sufficient for dedup).")

    # Materialize `business` table in memory (150k rows, ~30 MB) with clean explicit types
    print("\nLoading `business` table into DuckDB memory and defining streaming `review` & `merged_reviews` views...")
    con.execute(f"""
        CREATE OR REPLACE TABLE business AS
        SELECT
            business_id,
            name AS business_name,
            address,
            city,
            state,
            postal_code,
            latitude,
            longitude,
            stars AS business_stars,
            review_count,
            is_open,
            CAST(attributes AS VARCHAR) AS attributes,
            categories,
            CAST(hours AS VARCHAR) AS hours
        FROM read_json(
            '{sql_path(RAW_FILES["business"])}',
            format='newline_delimited',
            maximum_object_size=67108864,
            columns={{
                'business_id': 'VARCHAR',
                'name': 'VARCHAR',
                'address': 'VARCHAR',
                'city': 'VARCHAR',
                'state': 'VARCHAR',
                'postal_code': 'VARCHAR',
                'latitude': 'DOUBLE',
                'longitude': 'DOUBLE',
                'stars': 'DOUBLE',
                'review_count': 'BIGINT',
                'is_open': 'BIGINT',
                'attributes': 'JSON',
                'categories': 'VARCHAR',
                'hours': 'JSON'
            }}
        );
    """)

    # Create streaming view over raw review.json
    con.execute(f"""
        CREATE OR REPLACE VIEW reviews_raw AS
        SELECT *
        FROM read_json(
            '{sql_path(RAW_FILES["review"])}',
            format='newline_delimited',
            maximum_object_size=67108864,
            columns={{
                'review_id': 'VARCHAR',
                'user_id': 'VARCHAR',
                'business_id': 'VARCHAR',
                'stars': 'DOUBLE',
                'useful': 'BIGINT',
                'funny': 'BIGINT',
                'cool': 'BIGINT',
                'text': 'VARCHAR',
                'date': 'VARCHAR'
            }}
        );
    """)

    # Core LEFT JOIN view: review LEFT JOIN business ON business_id
    con.execute("""
        CREATE OR REPLACE VIEW merged_reviews AS
        SELECT
            r.review_id,
            r.user_id,
            r.business_id,
            r.stars,
            r.useful,
            r.funny,
            r.cool,
            r.text,
            r.date,
            b.business_name,
            b.address,
            b.city,
            b.state,
            b.postal_code,
            b.latitude,
            b.longitude,
            b.business_stars,
            b.review_count,
            b.is_open,
            b.attributes,
            b.categories,
            b.hours
        FROM reviews_raw r
        LEFT JOIN business b
            ON r.business_id = b.business_id;
    """)

    # Export reproducible 200,000-row random sample via reservoir sampling to Parquet
    t0 = time.perf_counter()
    print(f"\nExporting deterministic {SAMPLE_SIZE:,}-row random sample to `{SAMPLE_PARQUET_PATH.name}`...")
    con.execute(f"""
        COPY (
            SELECT
                *,
                LENGTH(COALESCE(text, '')) AS char_length,
                COALESCE(
                    LEN(
                        LIST_FILTER(
                            STRING_SPLIT(
                                TRANSLATE(COALESCE(text, ''), CHR(10) || CHR(13) || CHR(9), '   '),
                                ' '
                            ),
                            x -> x <> ''
                        )
                    ),
                    0
                ) AS word_count
            FROM merged_reviews
            USING SAMPLE reservoir({SAMPLE_SIZE} ROWS) REPEATABLE ({RANDOM_SEED})
        ) TO '{sql_path(SAMPLE_PARQUET_PATH)}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    sample_mb = SAMPLE_PARQUET_PATH.stat().st_size / (1024 ** 2)
    print(f"Sample exported in {time.perf_counter() - t0:.1f}s ({sample_mb:.2f} MB).")

    return schema_summary_df


# ---------------------------------------------------------------------------
# STEP 2: Data Overview & Quality Check (on the Full Merged Data)
# ---------------------------------------------------------------------------
def step2_data_quality_check(con: duckdb.DuckDBPyConnection) -> Tuple[pd.DataFrame, Dict]:
    print_banner("STEP 2: DATA OVERVIEW & QUALITY CHECK (FULL MERGED DATASET)")
    t0 = time.perf_counter()

    merged_schema_df = con.execute("DESCRIBE SELECT * FROM merged_reviews;").df()

    # Single-pass full-dataset quality, missingness (both NULL and empty string), text stats, and star counts
    # Computes fast C++ non-regex `wc` once per row in a CTE to avoid regex & repeated split overhead
    quality_row = con.execute("""
        WITH base AS (
            SELECT
                *,
                LENGTH(COALESCE(text, '')) AS char_len,
                COALESCE(
                    LEN(
                        LIST_FILTER(
                            STRING_SPLIT(
                                TRANSLATE(COALESCE(text, ''), CHR(10) || CHR(13) || CHR(9), '   '),
                                ' '
                            ),
                            x -> x <> ''
                        )
                    ),
                    0
                ) AS wc
            FROM merged_reviews
        )
        SELECT
            COUNT(*) AS total_rows,
            SUM(CASE WHEN business_name IS NULL THEN 1 ELSE 0 END) AS orphan_reviews_no_business,

            -- NULL or Empty checks for every column
            SUM(CASE WHEN review_id IS NULL OR TRIM(review_id) = '' THEN 1 ELSE 0 END) AS miss_review_id,
            SUM(CASE WHEN user_id IS NULL OR TRIM(user_id) = '' THEN 1 ELSE 0 END) AS miss_user_id,
            SUM(CASE WHEN business_id IS NULL OR TRIM(business_id) = '' THEN 1 ELSE 0 END) AS miss_business_id,
            SUM(CASE WHEN stars IS NULL THEN 1 ELSE 0 END) AS miss_stars,
            SUM(CASE WHEN useful IS NULL THEN 1 ELSE 0 END) AS miss_useful,
            SUM(CASE WHEN funny IS NULL THEN 1 ELSE 0 END) AS miss_funny,
            SUM(CASE WHEN cool IS NULL THEN 1 ELSE 0 END) AS miss_cool,
            SUM(CASE WHEN wc = 0 THEN 1 ELSE 0 END) AS miss_text,
            SUM(CASE WHEN date IS NULL OR TRIM(date) = '' THEN 1 ELSE 0 END) AS miss_date,
            SUM(CASE WHEN business_name IS NULL OR TRIM(business_name) = '' THEN 1 ELSE 0 END) AS miss_business_name,
            SUM(CASE WHEN address IS NULL OR TRIM(address) = '' THEN 1 ELSE 0 END) AS miss_address,
            SUM(CASE WHEN city IS NULL OR TRIM(city) = '' THEN 1 ELSE 0 END) AS miss_city,
            SUM(CASE WHEN state IS NULL OR TRIM(state) = '' THEN 1 ELSE 0 END) AS miss_state,
            SUM(CASE WHEN postal_code IS NULL OR TRIM(postal_code) = '' THEN 1 ELSE 0 END) AS miss_postal_code,
            SUM(CASE WHEN latitude IS NULL THEN 1 ELSE 0 END) AS miss_latitude,
            SUM(CASE WHEN longitude IS NULL THEN 1 ELSE 0 END) AS miss_longitude,
            SUM(CASE WHEN business_stars IS NULL THEN 1 ELSE 0 END) AS miss_business_stars,
            SUM(CASE WHEN review_count IS NULL THEN 1 ELSE 0 END) AS miss_review_count,
            SUM(CASE WHEN is_open IS NULL THEN 1 ELSE 0 END) AS miss_is_open,
            SUM(CASE WHEN attributes IS NULL OR TRIM(attributes) IN ('', 'null', 'None', '{}') THEN 1 ELSE 0 END) AS miss_attributes,
            SUM(CASE WHEN categories IS NULL OR TRIM(categories) = '' THEN 1 ELSE 0 END) AS miss_categories,
            SUM(CASE WHEN hours IS NULL OR TRIM(hours) IN ('', 'null', 'None', '{}') THEN 1 ELSE 0 END) AS miss_hours,

            -- Star distribution (Full Dataset)
            SUM(CASE WHEN stars = 1 THEN 1 ELSE 0 END) AS stars_1,
            SUM(CASE WHEN stars = 2 THEN 1 ELSE 0 END) AS stars_2,
            SUM(CASE WHEN stars = 3 THEN 1 ELSE 0 END) AS stars_3,
            SUM(CASE WHEN stars = 4 THEN 1 ELSE 0 END) AS stars_4,
            SUM(CASE WHEN stars = 5 THEN 1 ELSE 0 END) AS stars_5,
            SUM(CASE WHEN stars NOT IN (1, 2, 3, 4, 5) OR stars IS NULL THEN 1 ELSE 0 END) AS stars_invalid,

            -- Full-dataset review text length & short/long noise counts
            AVG(char_len) AS avg_char_len,
            MIN(char_len) AS min_char_len,
            MAX(char_len) AS max_char_len,
            SUM(CASE WHEN wc = 0 THEN 1 ELSE 0 END) AS empty_text_cnt,
            SUM(CASE WHEN wc > 0 AND wc < 5 THEN 1 ELSE 0 END) AS under_5_words_cnt,
            SUM(CASE WHEN wc > 0 AND wc < 10 THEN 1 ELSE 0 END) AS under_10_words_cnt,
            SUM(CASE WHEN wc > 380 THEN 1 ELSE 0 END) AS over_380_words_cnt
        FROM base;
    """).df().iloc[0].to_dict()

    total_rows = int(quality_row["total_rows"])

    # Duplicate checks: project only narrow columns and use 128-bit MD5 -> UNHEX (16-byte BLOB) / 64-bit HASH
    # in two lightweight in-memory passes to prevent multi-hash-table disk spilling
    id_dup_stats = con.execute(f"""
        SELECT
            COUNT(DISTINCT review_id) AS distinct_review_id,
            COUNT(DISTINCT business_id) AS distinct_business_id_in_reviews,
            COUNT(DISTINCT user_id) AS distinct_user_id,
            COUNT(DISTINCT HASH(user_id, business_id)) AS distinct_user_biz_pairs
        FROM read_json(
            '{sql_path(RAW_FILES["review"])}',
            format='newline_delimited',
            maximum_object_size=67108864,
            columns={{'review_id': 'VARCHAR', 'user_id': 'VARCHAR', 'business_id': 'VARCHAR'}}
        );
    """).df().iloc[0].to_dict()

    text_dup_stats = con.execute(f"""
        SELECT
            COUNT(DISTINCT UNHEX(MD5(COALESCE(text, '')))) AS distinct_exact_text,
            COUNT(DISTINCT UNHEX(MD5(LOWER(TRIM(COALESCE(text, '')))))) AS distinct_norm_text
        FROM read_json(
            '{sql_path(RAW_FILES["review"])}',
            format='newline_delimited',
            maximum_object_size=67108864,
            columns={{'text': 'VARCHAR'}}
        );
    """).df().iloc[0].to_dict()

    dup_stats = {**id_dup_stats, **text_dup_stats}

    biz_dup_check = con.execute("""
        SELECT COUNT(*) AS biz_rows, COUNT(DISTINCT business_id) AS distinct_biz_id
        FROM business;
    """).df().iloc[0].to_dict()

    # Build clean column overview table
    col_names = merged_schema_df["column_name"].tolist()
    overview_rows = []
    for _, r in merged_schema_df.iterrows():
        col = r["column_name"]
        miss_cnt = int(quality_row[f"miss_{col}"])
        overview_rows.append({
            "column_name": col,
            "duckdb_type": r["column_type"],
            "source_table": "review" if col in {
                "review_id", "user_id", "business_id", "stars", "useful", "funny", "cool", "text", "date"
            } else "business",
            "missing_or_empty_count": miss_cnt,
            "missing_or_empty_pct": round(100.0 * miss_cnt / total_rows, 4),
        })
    overview_df = pd.DataFrame(overview_rows)
    overview_df.to_csv(OUTPUT_DIR / "step2_merged_columns_quality.csv", index=False)

    dup_review_id = total_rows - int(dup_stats["distinct_review_id"])
    dup_biz_table = int(biz_dup_check["biz_rows"]) - int(biz_dup_check["distinct_biz_id"])
    dup_exact_text = total_rows - int(dup_stats["distinct_exact_text"])
    dup_norm_text = total_rows - int(dup_stats["distinct_norm_text"])
    repeat_user_biz = total_rows - int(dup_stats["distinct_user_biz_pairs"])

    quality_row.update({
        "distinct_review_id": int(dup_stats["distinct_review_id"]),
        "dup_review_id": dup_review_id,
        "biz_table_rows": int(biz_dup_check["biz_rows"]),
        "dup_business_id_in_business_table": dup_biz_table,
        "distinct_business_id_in_reviews": int(dup_stats["distinct_business_id_in_reviews"]),
        "distinct_user_id": int(dup_stats["distinct_user_id"]),
        "repeat_user_biz_reviews": repeat_user_biz,
        "dup_exact_text": dup_exact_text,
        "dup_norm_text": dup_norm_text,
    })

    print(f"Completed full-dataset scan in {time.perf_counter() - t0:.1f}s")
    print(f"Total Merged Rows                 : {total_rows:,}")
    print(f"Total Merged Columns              : {len(col_names)}")
    print(f"Orphan Reviews (unmatched biz_id) : {int(quality_row['orphan_reviews_no_business']):,}")
    print("\n--- Column Schema & Missing/Empty Value Check ---")
    print(overview_df.to_string(index=False))

    print("\n--- Duplicate & Multiplicity Analysis (Full Dataset) ---")
    print(f"- Duplicate `review_id`                   : {dup_review_id:,} ({100*dup_review_id/total_rows:.4f}%)")
    print(f"- Duplicate `business_id` in business.json: {dup_biz_table:,} (Unique businesses: {int(biz_dup_check['distinct_biz_id']):,})")
    print(f"- Unique `business_id` in merged reviews  : {int(dup_stats['distinct_business_id_in_reviews']):,} "
          f"(Avg {total_rows / int(dup_stats['distinct_business_id_in_reviews']):.1f} reviews/business)")
    print(f"- Same (user_id, business_id) re-reviews  : {repeat_user_biz:,} ({100*repeat_user_biz/total_rows:.2f}%)")
    print(f"- Duplicate exact `text`                  : {dup_exact_text:,} ({100*dup_exact_text/total_rows:.3f}%)")
    print(f"- Duplicate case/trim-normalized `text`   : {dup_norm_text:,} ({100*dup_norm_text/total_rows:.3f}%)")

    return overview_df, quality_row


# ---------------------------------------------------------------------------
# Materialize Business-Level Review Summary (Enables Exact 7M Category/Geo Stats in <0.1s)
# ---------------------------------------------------------------------------
def build_business_review_agg(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE OR REPLACE TABLE biz_review_agg AS
        SELECT
            b.*,
            COALESCE(r_agg.actual_review_rows, 0) AS actual_review_rows,
            r_agg.actual_mean_review_stars,
            COALESCE(r_agg.s1, 0) AS s1,
            COALESCE(r_agg.s2, 0) AS s2,
            COALESCE(r_agg.s3, 0) AS s3,
            COALESCE(r_agg.s4, 0) AS s4,
            COALESCE(r_agg.s5, 0) AS s5,
            CASE
                WHEN b.categories IS NOT NULL
                     AND (
                         b.categories ILIKE '%Restaurants%'
                         OR b.categories ILIKE '%Food%'
                     )
                THEN 1 ELSE 0
            END AS is_fnb
        FROM business b
        LEFT JOIN (
            SELECT
                business_id,
                COUNT(*) AS actual_review_rows,
                AVG(stars) AS actual_mean_review_stars,
                SUM(CASE WHEN stars = 1 THEN 1 ELSE 0 END) AS s1,
                SUM(CASE WHEN stars = 2 THEN 1 ELSE 0 END) AS s2,
                SUM(CASE WHEN stars = 3 THEN 1 ELSE 0 END) AS s3,
                SUM(CASE WHEN stars = 4 THEN 1 ELSE 0 END) AS s4,
                SUM(CASE WHEN stars = 5 THEN 1 ELSE 0 END) AS s5
            FROM reviews_raw
            GROUP BY business_id
        ) r_agg
            ON b.business_id = r_agg.business_id;
    """)


# ---------------------------------------------------------------------------
# STEP 3: Target Variable Analysis (Y = `stars`)
# ---------------------------------------------------------------------------
def step3_target_analysis(con: duckdb.DuckDBPyConnection, quality_row: Dict) -> pd.DataFrame:
    print_banner("STEP 3: TARGET VARIABLE ANALYSIS (Y = `stars`)")

    fnb_stars = con.execute("""
        SELECT
            SUM(s1) AS s1, SUM(s2) AS s2, SUM(s3) AS s3, SUM(s4) AS s4, SUM(s5) AS s5,
            SUM(actual_review_rows) AS total_fnb_reviews
        FROM biz_review_agg
        WHERE is_fnb = 1;
    """).df().iloc[0].to_dict()

    total_all = int(quality_row["total_rows"])
    total_fnb = int(fnb_stars["total_fnb_reviews"])

    rows = []
    for s in [1, 2, 3, 4, 5]:
        c_all = int(quality_row[f"stars_{s}"])
        c_fnb = int(fnb_stars[f"s{s}"])
        rows.append({
            "stars": s,
            "all_reviews_count": c_all,
            "all_reviews_pct": round(100.0 * c_all / total_all, 2),
            "fnb_reviews_count": c_fnb,
            "fnb_reviews_pct": round(100.0 * c_fnb / total_fnb, 2),
        })

    stars_df = pd.DataFrame(rows)
    stars_df.to_csv(OUTPUT_DIR / "step3_target_stars_distribution.csv", index=False)
    print(stars_df.to_string(index=False))

    max_cls = stars_df.loc[stars_df["all_reviews_count"].idxmax()]
    min_cls = stars_df.loc[stars_df["all_reviews_count"].idxmin()]
    imbalance_ratio = max_cls["all_reviews_count"] / min_cls["all_reviews_count"]

    max_fnb = stars_df.loc[stars_df["fnb_reviews_count"].idxmax()]
    min_fnb = stars_df.loc[stars_df["fnb_reviews_count"].idxmin()]
    fnb_imbalance_ratio = max_fnb["fnb_reviews_count"] / min_fnb["fnb_reviews_count"]

    print(f"\nInvalid / Out-of-range Star Values: {int(quality_row['stars_invalid']):,}")
    print(
        f"Overall Imbalance Ratio (Max/Min) : {imbalance_ratio:.2f}x "
        f"({int(max_cls['stars'])}-star: {max_cls['all_reviews_pct']:.2f}% vs "
        f"{int(min_cls['stars'])}-star: {min_cls['all_reviews_pct']:.2f}%)"
    )
    print(
        f"F&B Imbalance Ratio (Max/Min)     : {fnb_imbalance_ratio:.2f}x "
        f"({int(max_fnb['stars'])}-star: {max_fnb['fnb_reviews_pct']:.2f}% vs "
        f"{int(min_fnb['stars'])}-star: {min_fnb['fnb_reviews_pct']:.2f}%)"
    )

    # Visualization: Side-by-side All Merged Reviews vs F&B Subset
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    star_colors = ["#D64550", "#E88D67", "#F2C14E", "#7FB069", "#2B5B84"]

    # Panel A: All Reviews
    bars1 = axes[0].bar(
        stars_df["stars"].astype(str),
        stars_df["all_reviews_pct"],
        color=star_colors,
        edgecolor="black",
        linewidth=0.6,
    )
    axes[0].set_title(f"All Merged Reviews (N = {total_all:,})")
    axes[0].set_xlabel("Customer Review Rating (`stars` - Target Y)")
    axes[0].set_ylabel("Percentage of Reviews (%)")
    axes[0].set_ylim(0, max(stars_df["all_reviews_pct"].max(), stars_df["fnb_reviews_pct"].max()) * 1.18)
    for bar, (_, r) in zip(bars1, stars_df.iterrows()):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{r['all_reviews_pct']:.1f}%\n({int(r['all_reviews_count'])/1e6:.2f}M)",
            ha="center", va="bottom", fontsize=9.5, fontweight="semibold"
        )

    # Panel B: F&B Subset
    bars2 = axes[1].bar(
        stars_df["stars"].astype(str),
        stars_df["fnb_reviews_pct"],
        color=star_colors,
        edgecolor="black",
        linewidth=0.6,
    )
    axes[1].set_title(f"F&B Subset: Restaurants / Food (N = {total_fnb:,})")
    axes[1].set_xlabel("Customer Review Rating (`stars` - Target Y)")
    for bar, (_, r) in zip(bars2, stars_df.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{r['fnb_reviews_pct']:.1f}%\n({int(r['fnb_reviews_count'])/1e6:.2f}M)",
            ha="center", va="bottom", fontsize=9.5, fontweight="semibold"
        )

    fig.suptitle(
        "Target Variable Distribution (`stars` 1–5): J-Shaped Positive Skew & Class Imbalance",
        fontsize=14, fontweight="bold", y=1.03
    )
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_target_stars_distribution.png")
    plt.close(fig)
    print("Saved chart -> eda_outputs/01_target_stars_distribution.png")

    return stars_df


# ---------------------------------------------------------------------------
# STEP 4: Correlation Analysis & Heatmap (Numerical Features & Leakage Check)
# ---------------------------------------------------------------------------
def step4_correlation_analysis(con: duckdb.DuckDBPyConnection) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print_banner("STEP 4: CORRELATION ANALYSIS, HEATMAP & DATA LEAKAGE AUDIT")

    num_cols = [
        "stars",
        "business_stars",
        "useful",
        "funny",
        "cool",
        "review_count",
        "is_open",
        "latitude",
        "longitude",
        "word_count",
        "char_length",
    ]

    rename_labels = {
        "stars": "review_stars (Y)",
        "business_stars": "business_stars",
        "useful": "useful",
        "funny": "funny",
        "cool": "cool",
        "review_count": "review_count",
        "is_open": "is_open",
        "latitude": "latitude",
        "longitude": "longitude",
        "word_count": "word_count",
        "char_length": "char_length",
    }
    ordered_labels = [rename_labels[c] for c in num_cols]

    merged_full_parquet_path = OUTPUT_DIR / "yelp_merged_full.parquet"
    numeric_parquet_path = OUTPUT_DIR / "yelp_numeric_full.parquet"
    numeric_parquet_sql = sql_path(numeric_parquet_path)

    existing_objs = set(
        con.execute("SELECT table_name FROM information_schema.tables;").df()["table_name"].tolist()
    )

    def ensure_core_views() -> None:
        if "business" not in existing_objs:
            con.execute(f"""
                CREATE OR REPLACE TABLE business AS
                SELECT
                    business_id,
                    name AS business_name,
                    address,
                    city,
                    state,
                    postal_code,
                    latitude,
                    longitude,
                    stars AS business_stars,
                    review_count,
                    is_open,
                    CAST(attributes AS VARCHAR) AS attributes,
                    categories,
                    CAST(hours AS VARCHAR) AS hours
                FROM read_json(
                    '{sql_path(RAW_FILES["business"])}',
                    format='newline_delimited',
                    maximum_object_size=67108864,
                    columns={{
                        'business_id': 'VARCHAR',
                        'name': 'VARCHAR',
                        'address': 'VARCHAR',
                        'city': 'VARCHAR',
                        'state': 'VARCHAR',
                        'postal_code': 'VARCHAR',
                        'latitude': 'DOUBLE',
                        'longitude': 'DOUBLE',
                        'stars': 'DOUBLE',
                        'review_count': 'BIGINT',
                        'is_open': 'BIGINT',
                        'attributes': 'JSON',
                        'categories': 'VARCHAR',
                        'hours': 'JSON'
                    }}
                );
            """)
            existing_objs.add("business")

        if "reviews_raw" not in existing_objs:
            con.execute(f"""
                CREATE OR REPLACE VIEW reviews_raw AS
                SELECT *
                FROM read_json(
                    '{sql_path(RAW_FILES["review"])}',
                    format='newline_delimited',
                    maximum_object_size=67108864,
                    columns={{
                        'review_id': 'VARCHAR',
                        'user_id': 'VARCHAR',
                        'business_id': 'VARCHAR',
                        'stars': 'DOUBLE',
                        'useful': 'BIGINT',
                        'funny': 'BIGINT',
                        'cool': 'BIGINT',
                        'text': 'VARCHAR',
                        'date': 'VARCHAR'
                    }}
                );
            """)
            existing_objs.add("reviews_raw")

        if "merged_reviews" not in existing_objs:
            con.execute("""
                CREATE OR REPLACE VIEW merged_reviews AS
                SELECT
                    r.review_id,
                    r.user_id,
                    r.business_id,
                    r.stars,
                    r.useful,
                    r.funny,
                    r.cool,
                    r.text,
                    r.date,
                    b.business_name,
                    b.address,
                    b.city,
                    b.state,
                    b.postal_code,
                    b.latitude,
                    b.longitude,
                    b.business_stars,
                    b.review_count,
                    b.is_open,
                    b.attributes,
                    b.categories,
                    b.hours
                FROM reviews_raw r
                LEFT JOIN business b
                    ON r.business_id = b.business_id;
            """)
            existing_objs.add("merged_reviews")

    # Materialize only the 11 numeric columns to `yelp_numeric_full.parquet` (ZSTD) if not already cached
    if not numeric_parquet_path.exists():
        t_mat = time.perf_counter()
        if merged_full_parquet_path.exists():
            source_rel = f"read_parquet('{sql_path(merged_full_parquet_path)}')"
            source_desc = merged_full_parquet_path.name
        else:
            ensure_core_views()
            source_rel = "merged_reviews"
            source_desc = "merged_reviews view"

        source_cols = set(
            con.execute(f"DESCRIBE SELECT * FROM {source_rel};").df()["column_name"].tolist()
        )
        biz_stars_expr = (
            "CAST(business_stars AS DOUBLE)"
            if "business_stars" in source_cols
            else "CAST(stars_1 AS DOUBLE)"
        )
        word_count_expr = (
            "CAST(word_count AS BIGINT)"
            if "word_count" in source_cols
            else """COALESCE(
                LEN(
                    LIST_FILTER(
                        STRING_SPLIT(
                            TRANSLATE(COALESCE(text, ''), CHR(10) || CHR(13) || CHR(9), '   '),
                            ' '
                        ),
                        x -> x <> ''
                    )
                ),
                0
            )"""
        )
        char_length_expr = (
            "CAST(char_length AS BIGINT)"
            if "char_length" in source_cols
            else "LENGTH(COALESCE(text, ''))"
        )

        print(
            f"Materializing 11 full-dataset numeric columns from `{source_desc}` "
            f"to `{numeric_parquet_path.name}` (ZSTD)..."
        )
        tmp_numeric_path = OUTPUT_DIR / "yelp_numeric_full.tmp.parquet"
        if tmp_numeric_path.exists():
            tmp_numeric_path.unlink()

        con.execute(f"""
            COPY (
                SELECT
                    CAST(stars AS DOUBLE) AS stars,
                    {biz_stars_expr} AS business_stars,
                    CAST(useful AS BIGINT) AS useful,
                    CAST(funny AS BIGINT) AS funny,
                    CAST(cool AS BIGINT) AS cool,
                    CAST(review_count AS BIGINT) AS review_count,
                    CAST(is_open AS BIGINT) AS is_open,
                    CAST(latitude AS DOUBLE) AS latitude,
                    CAST(longitude AS DOUBLE) AS longitude,
                    {word_count_expr} AS word_count,
                    {char_length_expr} AS char_length
                FROM {source_rel}
            ) TO '{sql_path(tmp_numeric_path)}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
        tmp_numeric_path.replace(numeric_parquet_path)
        num_mb = numeric_parquet_path.stat().st_size / (1024 ** 2)
        print(f"Materialized `{numeric_parquet_path.name}` in {time.perf_counter() - t_mat:.1f}s ({num_mb:.2f} MB).")
    else:
        num_mb = numeric_parquet_path.stat().st_size / (1024 ** 2)
        print(f"Using cached `{numeric_parquet_path.name}` ({num_mb:.2f} MB).")

    # All 55 unique upper-triangle feature pairs for the 11x11 matrices
    n_feats = len(num_cols)
    pairs = [(i, j) for i in range(n_feats) for j in range(i + 1, n_feats)]
    t_corr = time.perf_counter()

    # 1) Full-dataset Pearson correlations in a single streaming pass via DuckDB CORR()
    pearson_selects = ["COUNT(*) AS total_rows"] + [
        f"CORR(CAST({num_cols[i]} AS DOUBLE), CAST({num_cols[j]} AS DOUBLE)) AS p_{i}_{j}"
        for i, j in pairs
    ]
    pearson_row = con.execute(f"""
        SELECT {', '.join(pearson_selects)}
        FROM read_parquet('{numeric_parquet_sql}');
    """).fetchone()

    total_rows = int(pearson_row[0])
    pearson_vals = pearson_row[1:]

    # 2) Full-dataset Spearman correlations via frequency-based mid-ranks (GROUP BY + CumSum) + CORR()
    rank_ctes = []
    rank_joins = []
    for idx, col in enumerate(num_cols):
        rank_ctes.append(f"""
            rk_{idx} AS (
                SELECT
                    {col} AS val,
                    CAST(
                        SUM(cnt) OVER (ORDER BY {col} ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
                        AS DOUBLE
                    ) - (CAST(cnt AS DOUBLE) - 1.0) / 2.0 AS mid_rk
                FROM (
                    SELECT {col}, COUNT(*) AS cnt
                    FROM read_parquet('{numeric_parquet_sql}')
                    WHERE {col} IS NOT NULL
                    GROUP BY {col}
                )
            )
        """)
        rank_joins.append(f"LEFT JOIN rk_{idx} r{idx} ON b.{col} = r{idx}.val")

    spearman_selects = [f"CORR(r{i}.mid_rk, r{j}.mid_rk) AS s_{i}_{j}" for i, j in pairs]
    spearman_vals = con.execute(f"""
        WITH {', '.join(rank_ctes)}
        SELECT {', '.join(spearman_selects)}
        FROM read_parquet('{numeric_parquet_sql}') b
        {' '.join(rank_joins)};
    """).fetchone()

    pearson_mat = np.eye(n_feats, dtype=np.float64)
    spearman_mat = np.eye(n_feats, dtype=np.float64)
    for p_val, s_val, (i, j) in zip(pearson_vals, spearman_vals, pairs):
        pearson_mat[i, j] = pearson_mat[j, i] = float(p_val)
        spearman_mat[i, j] = spearman_mat[j, i] = float(s_val)

    pearson_corr = pd.DataFrame(pearson_mat, index=ordered_labels, columns=ordered_labels)
    spearman_corr = pd.DataFrame(spearman_mat, index=ordered_labels, columns=ordered_labels)

    pearson_corr.to_csv(OUTPUT_DIR / "step4_pearson_correlation_matrix.csv")
    spearman_corr.to_csv(OUTPUT_DIR / "step4_spearman_correlation_matrix.csv")

    target_corr_df = pd.DataFrame({
        "feature": pearson_corr.index,
        "pearson_r_with_target": pearson_corr["review_stars (Y)"].values,
        "spearman_rho_with_target": spearman_corr["review_stars (Y)"].values,
    }).query("feature != 'review_stars (Y)'").sort_values(
        by="pearson_r_with_target", key=lambda s: s.abs(), ascending=False
    )
    target_corr_df.to_csv(OUTPUT_DIR / "step4_target_correlations.csv", index=False)

    print(
        f"Computed Pearson & Spearman correlations across {total_rows:,} full-dataset rows "
        f"in {time.perf_counter() - t_corr:.1f}s:"
    )
    print(target_corr_df.to_string(index=False))

    # Empirical proof of target leakage across all reviewed businesses in `biz_review_agg`
    if "biz_review_agg" not in existing_objs:
        ensure_core_views()
        build_business_review_agg(con)
        existing_objs.add("biz_review_agg")

    leak_check = con.execute("""
        SELECT
            COUNT(*) AS biz_count,
            CORR(business_stars, actual_mean_review_stars) AS corr_biz_stars_vs_mean_review_stars,
            CORR(review_count, actual_review_rows) AS corr_biz_revcount_vs_actual_rows
        FROM biz_review_agg
        WHERE actual_review_rows > 0;
    """).df().iloc[0]
    biz_count = int(leak_check["biz_count"])

    print("\n--- DATA LEAKAGE & CONFOUNDING FINDINGS ---")
    print(
        f"1. [SEVERE TARGET LEAKAGE] `business_stars` (Pearson r = "
        f"{pearson_corr.loc['business_stars', 'review_stars (Y)']:.3f}, "
        f"Spearman rho = {spearman_corr.loc['business_stars', 'review_stars (Y)']:.3f}):\n"
        f"   Across all {biz_count:,} businesses, `business_stars` correlates at r = "
        f"{leak_check['corr_biz_stars_vs_mean_review_stars']:.4f} with the mean of `review.stars`.\n"
        f"   Because each review's `stars` directly forms `business_stars` (especially for low-review businesses),\n"
        f"   keeping `business_stars` causes severe target leakage and dominates XGBoost + SHAP attributions."
    )
    print(
        f"2. [POST-HOC / FUTURE LEAKAGE] `useful` (Pearson r = "
        f"{pearson_corr.loc['useful', 'review_stars (Y)']:.3f}, "
        f"Spearman rho = {spearman_corr.loc['useful', 'review_stars (Y)']:.3f}), `funny`, `cool`:\n"
        f"   Community votes accumulate AFTER a review is published. 1-star complaints receive disproportionately\n"
        f"   more `useful` votes, leaking post-publication reader reactions unavailable at inference time."
    )
    print(
        f"3. [SNAPSHOT TEMPORAL LEAKAGE] `is_open` & `review_count`:\n"
        f"   Recorded at the 2022 dataset dump snapshot (`review_count` vs total dumped rows r = "
        f"{leak_check['corr_biz_revcount_vs_actual_rows']:.4f}),\n"
        f"   leaking future business survival/popularity into historical reviews from 2005–2021."
    )
    print(
        f"4. [TEXT LENGTH NEGATIVE CORRELATION] `word_count` (Spearman rho = "
        f"{spearman_corr.loc['word_count', 'review_stars (Y)']:.3f}) & `char_length`:\n"
        f"   Dissatisfied customers write longer narrative explanations than satisfied customers. Note also high\n"
        f"   collinearity between `word_count` and `char_length` (r = "
        f"{pearson_corr.loc['word_count', 'char_length']:.3f})."
    )

    # Chart 2: Side-by-side Pearson & Spearman Correlation Heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.8))
    mask = np.triu(np.ones_like(pearson_corr, dtype=bool), k=1)

    sns.heatmap(
        pearson_corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        vmin=-1, vmax=1, center=0, square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.8}, ax=axes[0], annot_kws={"size": 8.5}
    )
    axes[0].set_title("Pearson Correlation Matrix (Linear)")

    sns.heatmap(
        spearman_corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        vmin=-1, vmax=1, center=0, square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.8}, ax=axes[1], annot_kws={"size": 8.5}
    )
    axes[1].set_title("Spearman Rank Correlation Matrix (Monotonic)")

    fig.suptitle(
        f"Numerical Feature Correlation Matrices (Full Dataset: {total_rows:,} Reviews)",
        fontsize=15, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_correlation_heatmap.png")
    plt.close(fig)

    # Chart 3: Focused Bar Plot of Correlations with Target Y (`review_stars`) + Leakage Annotations
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    plot_df = target_corr_df.sort_values("spearman_rho_with_target", ascending=True)
    y_pos = np.arange(len(plot_df))
    height = 0.36

    ax.barh(y_pos - height / 2, plot_df["pearson_r_with_target"], height=height,
            label="Pearson r", color=PALETTE_MAIN, edgecolor="black", linewidth=0.5)
    ax.barh(y_pos + height / 2, plot_df["spearman_rho_with_target"], height=height,
            label="Spearman ρ", color=PALETTE_ACCENT, edgecolor="black", linewidth=0.5)

    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["feature"])
    ax.set_xlabel("Correlation Coefficient with Target `review_stars (Y)`")
    ax.set_title(
        f"Feature Correlations Against Target `stars` (Full Dataset: {total_rows:,} Reviews)"
    )

    min_corr = float(
        min(plot_df["pearson_r_with_target"].min(), plot_df["spearman_rho_with_target"].min(), 0.0)
    )
    max_corr = float(
        max(plot_df["pearson_r_with_target"].max(), plot_df["spearman_rho_with_target"].max(), 0.0)
    )
    corr_span = max(max_corr - min_corr, 0.2)
    ax.set_xlim(min_corr - 0.14 * corr_span, max_corr + 0.18 * corr_span)
    ax.legend(loc="lower right")

    # Annotate business_stars leakage
    bs_idx = list(plot_df["feature"]).index("business_stars")
    bs_val = float(
        plot_df.loc[plot_df["feature"] == "business_stars", "pearson_r_with_target"].iloc[0]
    )
    ax.annotate(
        "TARGET LEAKAGE!\nAggregates review `stars` -> DROP",
        xy=(bs_val, bs_idx),
        xytext=(max(0.12, bs_val * 0.50), bs_idx - 1.3),
        arrowprops=dict(arrowstyle="->", color="#B00020", lw=1.5),
        fontsize=9.5, fontweight="bold", color="#B00020",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFEAEA", edgecolor="#B00020")
    )

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_target_correlations_leakage.png")
    plt.close(fig)
    print("Saved charts -> eda_outputs/02_correlation_heatmap.png & 03_target_correlations_leakage.png")

    return pearson_corr, spearman_corr


# ---------------------------------------------------------------------------
# STEP 5: Review Text Analysis (`text`)
# ---------------------------------------------------------------------------
def step5_review_text_analysis(
    con: duckdb.DuckDBPyConnection, quality_row: Dict | None = None
) -> pd.DataFrame:
    print_banner("STEP 5: REVIEW TEXT ANALYSIS (`text` LENGTH, NOISE & TOKEN TRUNCATION)")

    numeric_parquet_path = OUTPUT_DIR / "yelp_numeric_full.parquet"
    merged_full_parquet_path = OUTPUT_DIR / "yelp_merged_full.parquet"

    existing_objs = set(
        con.execute("SELECT table_name FROM information_schema.tables;").df()["table_name"].tolist()
    )

    # 1. Resolve full-dataset numeric source in DuckDB without loading raw rows into Pandas
    if numeric_parquet_path.exists():
        num_src_sql = f"read_parquet('{sql_path(numeric_parquet_path)}')"
        src_label = numeric_parquet_path.name
    elif merged_full_parquet_path.exists():
        mf_sql = f"read_parquet('{sql_path(merged_full_parquet_path)}')"
        mf_cols = set(
            con.execute(f"DESCRIBE SELECT * FROM {mf_sql};").df()["column_name"].tolist()
        )
        wc_expr = (
            "CAST(word_count AS BIGINT)"
            if "word_count" in mf_cols
            else """COALESCE(
                LEN(
                    LIST_FILTER(
                        STRING_SPLIT(
                            TRANSLATE(COALESCE(text, ''), CHR(10) || CHR(13) || CHR(9), '   '),
                            ' '
                        ),
                        x -> x <> ''
                    )
                ),
                0
            )"""
        )
        cl_expr = (
            "CAST(char_length AS BIGINT)"
            if "char_length" in mf_cols
            else "LENGTH(COALESCE(text, ''))"
        )
        num_src_sql = f"(SELECT CAST(stars AS DOUBLE) AS stars, {wc_expr} AS word_count, {cl_expr} AS char_length FROM {mf_sql})"
        src_label = merged_full_parquet_path.name
    else:
        if "merged_reviews" not in existing_objs:
            if "business" not in existing_objs:
                con.execute(f"""
                    CREATE OR REPLACE TABLE business AS
                    SELECT
                        business_id,
                        name AS business_name,
                        address,
                        city,
                        state,
                        postal_code,
                        latitude,
                        longitude,
                        stars AS business_stars,
                        review_count,
                        is_open,
                        CAST(attributes AS VARCHAR) AS attributes,
                        categories,
                        CAST(hours AS VARCHAR) AS hours
                    FROM read_json(
                        '{sql_path(RAW_FILES["business"])}',
                        format='newline_delimited',
                        maximum_object_size=67108864,
                        columns={{
                            'business_id': 'VARCHAR',
                            'name': 'VARCHAR',
                            'address': 'VARCHAR',
                            'city': 'VARCHAR',
                            'state': 'VARCHAR',
                            'postal_code': 'VARCHAR',
                            'latitude': 'DOUBLE',
                            'longitude': 'DOUBLE',
                            'stars': 'DOUBLE',
                            'review_count': 'BIGINT',
                            'is_open': 'BIGINT',
                            'attributes': 'JSON',
                            'categories': 'VARCHAR',
                            'hours': 'JSON'
                        }}
                    );
                """)
            if "reviews_raw" not in existing_objs:
                con.execute(f"""
                    CREATE OR REPLACE VIEW reviews_raw AS
                    SELECT *
                    FROM read_json(
                        '{sql_path(RAW_FILES["review"])}',
                        format='newline_delimited',
                        maximum_object_size=67108864,
                        columns={{
                            'review_id': 'VARCHAR',
                            'user_id': 'VARCHAR',
                            'business_id': 'VARCHAR',
                            'stars': 'DOUBLE',
                            'useful': 'BIGINT',
                            'funny': 'BIGINT',
                            'cool': 'BIGINT',
                            'text': 'VARCHAR',
                            'date': 'VARCHAR'
                        }}
                    );
                """)
            con.execute("""
                CREATE OR REPLACE VIEW merged_reviews AS
                SELECT
                    r.review_id,
                    r.user_id,
                    r.business_id,
                    r.stars,
                    r.useful,
                    r.funny,
                    r.cool,
                    r.text,
                    r.date,
                    b.business_name,
                    b.address,
                    b.city,
                    b.state,
                    b.postal_code,
                    b.latitude,
                    b.longitude,
                    b.business_stars,
                    b.review_count,
                    b.is_open,
                    b.attributes,
                    b.categories,
                    b.hours
                FROM reviews_raw r
                LEFT JOIN business b
                    ON r.business_id = b.business_id;
            """)
        num_src_sql = """(
            SELECT
                CAST(stars AS DOUBLE) AS stars,
                COALESCE(
                    LEN(
                        LIST_FILTER(
                            STRING_SPLIT(
                                TRANSLATE(COALESCE(text, ''), CHR(10) || CHR(13) || CHR(9), '   '),
                                ' '
                            ),
                            x -> x <> ''
                        )
                    ),
                    0
                ) AS word_count,
                LENGTH(COALESCE(text, '')) AS char_length
            FROM merged_reviews
        )"""
        src_label = "merged_reviews view"

    t0 = time.perf_counter()
    quantiles = [0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
    q_list_sql = "[" + ", ".join(str(q) for q in quantiles) + "]"

    # 2A. Exact full-dataset summary statistics & quantiles via QUANTILE_CONT (fallback to APPROX_QUANTILE only on OOM)
    used_approx = False
    try:
        agg_row = con.execute(f"""
            SELECT
                COUNT(*) AS full_rows,
                AVG(CAST(word_count AS DOUBLE)) AS wc_mean,
                STDDEV_SAMP(CAST(word_count AS DOUBLE)) AS wc_std,
                QUANTILE_CONT(CAST(word_count AS DOUBLE), {q_list_sql}) AS wc_quants,
                AVG(CAST(char_length AS DOUBLE)) AS cl_mean,
                STDDEV_SAMP(CAST(char_length AS DOUBLE)) AS cl_std,
                QUANTILE_CONT(CAST(char_length AS DOUBLE), {q_list_sql}) AS cl_quants,
                SUM(CASE WHEN word_count = 0 THEN 1 ELSE 0 END) AS empty_cnt,
                SUM(CASE WHEN word_count > 0 AND word_count < 5 THEN 1 ELSE 0 END) AS u5_cnt,
                SUM(CASE WHEN word_count > 0 AND word_count < 10 THEN 1 ELSE 0 END) AS u10_cnt,
                SUM(CASE WHEN word_count > 380 THEN 1 ELSE 0 END) AS o380_cnt
            FROM {num_src_sql};
        """).fetchone()
    except duckdb.OutOfMemoryException:
        used_approx = True
        agg_row = con.execute(f"""
            SELECT
                COUNT(*) AS full_rows,
                AVG(CAST(word_count AS DOUBLE)) AS wc_mean,
                STDDEV_SAMP(CAST(word_count AS DOUBLE)) AS wc_std,
                APPROX_QUANTILE(CAST(word_count AS DOUBLE), {q_list_sql}) AS wc_quants,
                AVG(CAST(char_length AS DOUBLE)) AS cl_mean,
                STDDEV_SAMP(CAST(char_length AS DOUBLE)) AS cl_std,
                APPROX_QUANTILE(CAST(char_length AS DOUBLE), {q_list_sql}) AS cl_quants,
                SUM(CASE WHEN word_count = 0 THEN 1 ELSE 0 END) AS empty_cnt,
                SUM(CASE WHEN word_count > 0 AND word_count < 5 THEN 1 ELSE 0 END) AS u5_cnt,
                SUM(CASE WHEN word_count > 0 AND word_count < 10 THEN 1 ELSE 0 END) AS u10_cnt,
                SUM(CASE WHEN word_count > 380 THEN 1 ELSE 0 END) AS o380_cnt
            FROM {num_src_sql};
        """).fetchone()

    queried_rows = int(agg_row[0])
    wc_mean, wc_std, wc_quants = float(agg_row[1]), float(agg_row[2]), [float(x) for x in agg_row[3]]
    cl_mean, cl_std, cl_quants = float(agg_row[4]), float(agg_row[5]), [float(x) for x in agg_row[6]]

    if quality_row and "total_rows" in quality_row:
        total_rows = int(quality_row["total_rows"])
        if queried_rows != total_rows:
            raise ValueError(
                f"Row count mismatch in Step 5: `{src_label}` has {queried_rows:,} rows vs "
                f"quality_row['total_rows'] = {total_rows:,}."
            )
        empty_cnt = int(quality_row.get("empty_text_cnt", agg_row[7]))
        u5_cnt = int(quality_row.get("under_5_words_cnt", agg_row[8]))
        u10_cnt = int(quality_row.get("under_10_words_cnt", agg_row[9]))
        o380_cnt = int(quality_row.get("over_380_words_cnt", agg_row[10]))
    else:
        total_rows = queried_rows
        empty_cnt, u5_cnt, u10_cnt, o380_cnt = (
            int(agg_row[7]), int(agg_row[8]), int(agg_row[9]), int(agg_row[10])
        )

    stats_df = pd.DataFrame({
        "metric": ["mean", "std"] + [f"p{int(q * 100):02d}" for q in quantiles],
        "word_count": [wc_mean, wc_std, *wc_quants],
        "char_length": [cl_mean, cl_std, *cl_quants],
    }).round(2)
    stats_df.to_csv(OUTPUT_DIR / "step5_text_length_quantiles.csv", index=False)

    # 2B. Exact full-dataset Review Length by Star Rating (mean, median, plus quartiles & Tukey whiskers for ax.bxp)
    q_fn = "APPROX_QUANTILE" if used_approx else "QUANTILE_CONT"
    by_star_raw = con.execute(f"""
        WITH src AS (
            SELECT CAST(stars AS DOUBLE) AS stars,
                   CAST(word_count AS DOUBLE) AS word_count,
                   CAST(char_length AS DOUBLE) AS char_length
            FROM {num_src_sql}
            WHERE stars IN (1, 2, 3, 4, 5)
        ),
        quants AS (
            SELECT
                stars,
                AVG(word_count) AS wc_mean,
                {q_fn}(word_count, [0.25, 0.50, 0.75]) AS wc_q,
                AVG(char_length) AS cl_mean,
                {q_fn}(char_length, 0.50) AS cl_median
            FROM src
            GROUP BY stars
        )
        SELECT
            q.stars,
            q.wc_mean,
            q.wc_q[1] AS wc_q1,
            q.wc_q[2] AS wc_median,
            q.wc_q[3] AS wc_q3,
            MIN(s.word_count) FILTER (
                WHERE s.word_count >= q.wc_q[1] - 1.5 * (q.wc_q[3] - q.wc_q[1])
            ) AS wc_whislo,
            MAX(s.word_count) FILTER (
                WHERE s.word_count <= q.wc_q[3] + 1.5 * (q.wc_q[3] - q.wc_q[1])
            ) AS wc_whishi,
            q.cl_mean,
            q.cl_median
        FROM quants q
        JOIN src s
            ON s.stars = q.stars
        GROUP BY q.stars, q.wc_mean, q.wc_q, q.cl_mean, q.cl_median
        ORDER BY q.stars ASC;
    """).df()

    by_star_df = pd.DataFrame(
        {
            ("word_count", "mean"): by_star_raw["wc_mean"].values,
            ("word_count", "median"): by_star_raw["wc_median"].values,
            ("char_length", "mean"): by_star_raw["cl_mean"].values,
            ("char_length", "median"): by_star_raw["cl_median"].values,
        },
        index=pd.Index(by_star_raw["stars"].values, name="stars"),
    ).round(1)

    quant_mode_note = "APPROX_QUANTILE fallback" if used_approx else "exact QUANTILE_CONT"
    print(
        f"Source: `{src_label}` | Verified rows: {queried_rows:,} == {total_rows:,} "
        f"| Quantiles: {quant_mode_note} ({time.perf_counter() - t0:.1f}s)"
    )
    print(f"\n--- Text Length Distribution Summary (Full Dataset: {total_rows:,} Reviews) ---")
    print(stats_df.to_string(index=False))

    print(f"\n--- Review Length by Star Rating (Full Dataset: {total_rows:,} Reviews) ---")
    print(by_star_df.to_string())

    print(f"\n--- ABSA Noise & Transformer Token Limit Audit (Exact Full {total_rows:,} Dataset Counts) ---")
    print(f"- Empty / whitespace-only reviews (0 words) : {empty_cnt:>9,} ({100*empty_cnt/total_rows:.4f}%)")
    print(f"- Ultra-short reviews (< 5 words)           : {u5_cnt:>9,} ({100*u5_cnt/total_rows:.4f}%) -> High ABSA noise (often no explicit aspect)")
    print(f"- Very short reviews (< 10 words)           : {u10_cnt:>9,} ({100*u10_cnt/total_rows:.4f}%)")
    print(f"- Long reviews (> 380 words / ~512 tokens)  : {o380_cnt:>9,} ({100*o380_cnt/total_rows:.2f}%) -> Truncated by BERT/DeBERTa unless sentence-split!")

    # 3. Sample ultra-short (< 5 words) review snippets strictly for display
    if SAMPLE_PARQUET_PATH.exists():
        short_examples = con.execute(f"""
            SELECT stars, word_count, text
            FROM read_parquet('{sql_path(SAMPLE_PARQUET_PATH)}')
            WHERE word_count < 5
            LIMIT 8;
        """).df()
        example_src_note = "Sample Display Examples from 200k Sample Parquet"
    else:
        short_examples = con.execute(f"""
            SELECT
                stars,
                COALESCE(
                    LEN(
                        LIST_FILTER(
                            STRING_SPLIT(
                                TRANSLATE(COALESCE(text, ''), CHR(10) || CHR(13) || CHR(9), '   '),
                                ' '
                            ),
                            x -> x <> ''
                        )
                    ),
                    0
                ) AS word_count,
                text
            FROM read_json(
                '{sql_path(RAW_FILES["review"])}',
                format='newline_delimited',
                maximum_object_size=67108864,
                columns={{'stars': 'DOUBLE', 'text': 'VARCHAR'}}
            )
            WHERE LENGTH(COALESCE(text, '')) < 250
              AND COALESCE(
                  LEN(
                      LIST_FILTER(
                          STRING_SPLIT(
                              TRANSLATE(COALESCE(text, ''), CHR(10) || CHR(13) || CHR(9), '   '),
                              ' '
                          ),
                          x -> x <> ''
                      )
                  ),
                  0
              ) < 5
            LIMIT 8;
        """).df()
        example_src_note = "Sample Display Examples (LIMIT 8)"

    if not short_examples.empty:
        print(f"\nUltra-Short Reviews (< 5 words) — {example_src_note}:")
        for _, r in short_examples.iterrows():
            clean_txt = str(r["text"]).replace("\n", " ").strip()
            print(f"  [stars={int(r['stars'])}, words={int(r['word_count'])}] \"{clean_txt}\"")

    # 4. Pre-aggregate histogram bins in DuckDB (<= 99th percentile) + render exact boxplot via ax.bxp()
    wc_p50, wc_p99 = wc_quants[4], wc_quants[8]
    cl_p50, cl_p99 = cl_quants[4], cl_quants[8]

    n_target_bins = 55
    wc_step = max(1, int(np.ceil((wc_p99 + 1.0) / n_target_bins)))
    cl_step = max(1, int(np.ceil((cl_p99 + 1.0) / n_target_bins)))

    wc_hist_df = con.execute(f"""
        SELECT
            CAST(FLOOR(CAST(word_count AS DOUBLE) / {wc_step}) AS BIGINT) * {wc_step} AS bin_left,
            COUNT(*) AS review_cnt
        FROM {num_src_sql}
        WHERE word_count IS NOT NULL AND word_count <= {wc_p99}
        GROUP BY 1
        ORDER BY 1 ASC;
    """).df()

    cl_hist_df = con.execute(f"""
        SELECT
            CAST(FLOOR(CAST(char_length AS DOUBLE) / {cl_step}) AS BIGINT) * {cl_step} AS bin_left,
            COUNT(*) AS review_cnt
        FROM {num_src_sql}
        WHERE char_length IS NOT NULL AND char_length <= {cl_p99}
        GROUP BY 1
        ORDER BY 1 ASC;
    """).df()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Panel A: Full-dataset pre-binned Word Count Histogram (<= 99th Pct)
    axes[0].bar(
        wc_hist_df["bin_left"] + wc_step / 2.0,
        wc_hist_df["review_cnt"],
        width=wc_step * 0.92,
        color=PALETTE_MAIN,
        alpha=0.82,
        edgecolor="white",
        linewidth=0.4,
    )
    axes[0].axvline(
        wc_p50, color="#B00020", linestyle="--", lw=1.6, label=f"Median: {wc_p50:.0f} words"
    )
    axes[0].axvline(
        380, color="#E06D53", linestyle=":", lw=1.8, label="~512 Subword Limit (~380w)"
    )
    axes[0].set_title("Word Count Distribution (≤ 99th Pct)")
    axes[0].set_xlabel("Word Count per Review")
    axes[0].set_ylabel("Review Count")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    axes[0].legend(fontsize=8.5)

    # Panel B: Full-dataset pre-binned Character Length Histogram (<= 99th Pct)
    axes[1].bar(
        cl_hist_df["bin_left"] + cl_step / 2.0,
        cl_hist_df["review_cnt"],
        width=cl_step * 0.92,
        color=PALETTE_TEAL,
        alpha=0.82,
        edgecolor="white",
        linewidth=0.4,
    )
    axes[1].axvline(
        cl_p50, color="#B00020", linestyle="--", lw=1.6, label=f"Median: {cl_p50:.0f} chars"
    )
    axes[1].set_title("Character Length Distribution (≤ 99th Pct)")
    axes[1].set_xlabel("Character Length per Review")
    axes[1].set_ylabel("Review Count")
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    axes[1].legend(fontsize=8.5)

    # Panel C: Full-dataset exact Tukey Boxplot of Word Count by Star Rating via ax.bxp()
    bxp_stats = []
    for _, r in by_star_raw.iterrows():
        bxp_stats.append({
            "label": f"{r['stars']:.1f}",
            "whislo": float(r["wc_whislo"]),
            "q1": float(r["wc_q1"]),
            "med": float(r["wc_median"]),
            "q3": float(r["wc_q3"]),
            "whishi": float(r["wc_whishi"]),
            "fliers": [],
        })

    star_palette = ["#D64550", "#E88D67", "#F2C14E", "#7FB069", "#2B5B84"]
    bxp_artists = axes[2].bxp(
        bxp_stats,
        showfliers=False,
        patch_artist=True,
        widths=0.55,
        medianprops={"color": "#1F1F1F", "linewidth": 1.6},
        whiskerprops={"color": "#333333", "linewidth": 1.1},
        capprops={"color": "#333333", "linewidth": 1.1},
    )
    for box_patch, color in zip(bxp_artists["boxes"], star_palette):
        box_patch.set_facecolor(color)
        box_patch.set_edgecolor("#333333")
        box_patch.set_linewidth(1.1)

    axes[2].set_title("Word Count by Star Rating (Outliers Hidden)")
    axes[2].set_xlabel("Customer Review Rating (`stars`)")
    axes[2].set_ylabel("Word Count")

    fig.suptitle(
        f"Review Text Length Distributions & Rating-Length Relationship (Full Dataset: {total_rows:,} Reviews)",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_review_text_length_distribution.png")
    plt.close(fig)
    print("Saved chart -> eda_outputs/04_review_text_length_distribution.png")

    return stats_df


# ---------------------------------------------------------------------------
# STEP 6: Category & Geographic Analysis (F&B Curation & Regional Splits)
# ---------------------------------------------------------------------------
def step6_category_and_geo_analysis(con: duckdb.DuckDBPyConnection) -> None:
    print_banner("STEP 6: CATEGORY & GEOGRAPHIC ANALYSIS (F&B CURATION & SPLITS)")

    # 6A. Top 20 Individual Business Categories (both by Business Count & Review Volume)
    top20_cat_df = con.execute("""
        WITH exploded AS (
            SELECT
                business_id,
                actual_review_rows,
                TRIM(unnest(STRING_SPLIT(categories, ','))) AS category
            FROM biz_review_agg
            WHERE categories IS NOT NULL AND TRIM(categories) <> ''
        )
        SELECT
            category,
            COUNT(*) AS business_count,
            ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM business), 2) AS pct_of_businesses,
            SUM(actual_review_rows) AS review_volume,
            ROUND(100.0 * SUM(actual_review_rows) / (SELECT SUM(actual_review_rows) FROM biz_review_agg), 2) AS pct_of_reviews
        FROM exploded
        WHERE category <> ''
        GROUP BY category
        ORDER BY business_count DESC
        LIMIT 20;
    """).df()
    top20_cat_df.to_csv(OUTPUT_DIR / "step6_top20_business_categories.csv", index=False)

    # 6B. Proportion of F&B vs Non-F&B (Substring `Restaurants`/`Food` + Audit of Exact Token vs Substring Edge Cases)
    fnb_prop_df = con.execute("""
        SELECT
            CASE
                WHEN categories IS NULL OR TRIM(categories) = '' THEN 'Missing Categories'
                WHEN is_fnb = 1 THEN 'F&B (Contains Restaurants / Food)'
                ELSE 'Non-F&B'
            END AS segment,
            COUNT(*) AS business_count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS business_pct,
            SUM(actual_review_rows) AS review_count,
            ROUND(100.0 * SUM(actual_review_rows) / SUM(SUM(actual_review_rows)) OVER (), 2) AS review_pct
        FROM biz_review_agg
        GROUP BY 1
        ORDER BY review_count DESC;
    """).df()
    fnb_prop_df.to_csv(OUTPUT_DIR / "step6_fnb_vs_non_fnb_proportion.csv", index=False)

    # Check false-positive substring matches (e.g., "Food" matching non-dining categories like "Food Banks" or "Seafood Markets" without Restaurants/Food tag)
    substring_edge_df = con.execute("""
        WITH cat_lists AS (
            SELECT
                business_id,
                actual_review_rows,
                categories,
                LIST_TRANSFORM(STRING_SPLIT(categories, ','), x -> TRIM(x)) AS cat_arr
            FROM biz_review_agg
            WHERE is_fnb = 1
        )
        SELECT
            COUNT(*) AS fnb_substring_businesses,
            SUM(CASE WHEN LIST_CONTAINS(cat_arr, 'Restaurants') OR LIST_CONTAINS(cat_arr, 'Food') THEN 1 ELSE 0 END) AS exact_tag_businesses,
            SUM(CASE WHEN NOT (LIST_CONTAINS(cat_arr, 'Restaurants') OR LIST_CONTAINS(cat_arr, 'Food')) THEN 1 ELSE 0 END) AS substring_only_businesses,
            SUM(CASE WHEN NOT (LIST_CONTAINS(cat_arr, 'Restaurants') OR LIST_CONTAINS(cat_arr, 'Food')) THEN actual_review_rows ELSE 0 END) AS substring_only_reviews
        FROM cat_lists;
    """).df().iloc[0]

    print("--- Top 20 Most Frequent Business Categories ---")
    print(top20_cat_df.to_string(index=False))

    print("\n--- F&B vs. Non-F&B Proportion (Business Level & Review Level) ---")
    print(fnb_prop_df.to_string(index=False))
    print(
        f"\n[Data-Centric Curation Note on Category Matching]:\n"
        f"  Businesses matching `ILIKE '%Restaurants%' OR ILIKE '%Food%'`: {int(substring_edge_df['fnb_substring_businesses']):,}\n"
        f"  -> Exact tag `'Restaurants'` or `'Food'` in comma-split list : {int(substring_edge_df['exact_tag_businesses']):,}\n"
        f"  -> Substring-only (e.g., 'Fast Food', 'Seafood', 'Food Trucks' without parent tag): "
        f"{int(substring_edge_df['substring_only_businesses']):,} businesses ({int(substring_edge_df['substring_only_reviews']):,} reviews).\n"
        f"  Also check for non-dining tags under 'Food' (e.g., Grocery, Convenience Stores, Pharmacies, Food Banks) during F&B filtering!"
    )

    # 6C. Top 15 Cities and Top 15 States by F&B Review Volume
    top15_cities_df = con.execute("""
        SELECT
            TRIM(city) AS city,
            state,
            COUNT(*) AS fnb_businesses,
            SUM(actual_review_rows) AS fnb_reviews,
            ROUND(100.0 * SUM(actual_review_rows) / (SELECT SUM(actual_review_rows) FROM biz_review_agg WHERE is_fnb = 1), 2) AS pct_of_fnb_reviews,
            ROUND(SUM(actual_mean_review_stars * actual_review_rows) / NULLIF(SUM(actual_review_rows), 0), 3) AS avg_review_stars
        FROM biz_review_agg
        WHERE is_fnb = 1
        GROUP BY TRIM(city), state
        ORDER BY fnb_reviews DESC
        LIMIT 15;
    """).df()
    top15_cities_df.to_csv(OUTPUT_DIR / "step6_top15_fnb_cities.csv", index=False)

    top15_states_df = con.execute("""
        SELECT
            state,
            COUNT(*) AS fnb_businesses,
            SUM(actual_review_rows) AS fnb_reviews,
            ROUND(100.0 * SUM(actual_review_rows) / (SELECT SUM(actual_review_rows) FROM biz_review_agg WHERE is_fnb = 1), 2) AS pct_of_fnb_reviews,
            ROUND(SUM(actual_mean_review_stars * actual_review_rows) / NULLIF(SUM(actual_review_rows), 0), 3) AS avg_review_stars
        FROM biz_review_agg
        WHERE is_fnb = 1
        GROUP BY state
        ORDER BY fnb_reviews DESC
        LIMIT 15;
    """).df()
    top15_states_df.to_csv(OUTPUT_DIR / "step6_top15_fnb_states.csv", index=False)

    # Check Saint Louis vs St. Louis naming variation
    st_louis_variants = con.execute("""
        SELECT city, state, COUNT(*) AS fnb_businesses, SUM(actual_review_rows) AS fnb_reviews
        FROM biz_review_agg
        WHERE is_fnb = 1 AND (city ILIKE 'st%louis%' OR city ILIKE 'saint%louis%')
        GROUP BY city, state
        ORDER BY fnb_reviews DESC;
    """).df()

    print("\n--- Top 15 Cities by F&B Review Volume ---")
    print(top15_cities_df.to_string(index=False))

    print("\n--- Top 15 States by F&B Review Volume ---")
    print(top15_states_df.to_string(index=False))

    if len(st_louis_variants) > 1:
        print("\n[Geographic Entity Normalization Alert - St. Louis Variants Detected]:")
        print(st_louis_variants.to_string(index=False))

    # Chart 5: Top 20 Categories + F&B Share Comparison
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), gridspec_kw={"width_ratios": [1.65, 1.0]})

    cat_plot = top20_cat_df.iloc[::-1]
    cat_colors = [
        PALETTE_ACCENT if ("Restaurant" in c or "Food" in c or c in {
            "Bars", "Nightlife", "Coffee & Tea", "Sandwiches", "American (Traditional)",
            "Pizza", "Breakfast & Brunch", "American (New)", "Fast Food", "Burgers", "Mexican", "Italian"
        }) else PALETTE_MAIN
        for c in cat_plot["category"]
    ]
    axes[0].barh(cat_plot["category"], cat_plot["business_count"], color=cat_colors, edgecolor="black", linewidth=0.5)
    axes[0].set_title("Top 20 Most Frequent Business Categories (Orange = F&B-Related)")
    axes[0].set_xlabel("Number of Businesses")
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    # Grouped bar: F&B vs Non-F&B share at Business level vs Review level
    seg_order = ["F&B (Contains Restaurants / Food)", "Non-F&B"]
    seg_sub = fnb_prop_df[fnb_prop_df["segment"].isin(seg_order)].set_index("segment").reindex(seg_order)
    x = np.arange(len(seg_order))
    w = 0.35
    b1 = axes[1].bar(x - w/2, seg_sub["business_pct"], width=w, label="% of Businesses", color=PALETTE_MAIN, edgecolor="black")
    b2 = axes[1].bar(x + w/2, seg_sub["review_pct"], width=w, label="% of Reviews", color=PALETTE_ACCENT, edgecolor="black")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["F&B\n(Restaurants / Food)", "Non-F&B"])
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 82)
    axes[1].set_title("F&B Share: Businesses vs. Review Volume")
    axes[1].legend()

    for bars in [b1, b2]:
        for bar in bars:
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.0,
                f"{bar.get_height():.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold"
            )

    fig.suptitle("Yelp Category Landscape & F&B Dominance in Review Volume", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_top20_categories_and_fnb_share.png")
    plt.close(fig)

    # Chart 6: Top 15 F&B Cities & Top 15 F&B States
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8))

    city_plot = top15_cities_df.iloc[::-1].copy()
    city_labels = [f"{r.city}, {r.state}" for _, r in city_plot.iterrows()]
    axes[0].barh(city_labels, city_plot["fnb_reviews"] / 1e3, color=PALETTE_TEAL, edgecolor="black", linewidth=0.5)
    axes[0].set_title("Top 15 Cities by F&B Review Volume")
    axes[0].set_xlabel("F&B Reviews (Thousands)")
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}K"))

    state_plot = top15_states_df.iloc[::-1].copy()
    axes[1].barh(state_plot["state"], state_plot["fnb_reviews"] / 1e3, color=PALETTE_MAIN, edgecolor="black", linewidth=0.5)
    axes[1].set_title("Top 15 States/Provinces by F&B Review Volume")
    axes[1].set_xlabel("F&B Reviews (Thousands)")
    axes[1].xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}K"))

    fig.suptitle("Geographic Concentration of F&B Reviews (Global vs. Localized Split Planning)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "06_fnb_top_cities_and_states.png")
    plt.close(fig)
    print("Saved charts -> eda_outputs/05_top20_categories_and_fnb_share.png & 06_fnb_top_cities_and_states.png")


# ---------------------------------------------------------------------------
# STEP 7: Feature Selection & Data Cleaning Recommendations
# ---------------------------------------------------------------------------
def step7_recommendations() -> None:
    print_banner("STEP 7: STRUCTURED FEATURE SELECTION & DATA-CENTRIC CLEANING RECOMMENDATIONS")

    recommendations_md = """# Feature Selection & Data-Centric Cleaning Recommendations (Pre-ABSA Stage)

## 1. Column-by-Column Decision Matrix (22 Merged Columns)

| Column | Source | Decision | Role / Justification |
| :--- | :--- | :--- | :--- |
| `stars` | `review` | **KEEP (Target Y)** | Ground-truth customer rating (1–5). Consider testing both ordinal/regression (`reg:squarederror` / ordinal objective) and multi-class (`multi:softprob`) in XGBoost, using class weights for 2★/3★ imbalance. |
| `text` | `review` | **KEEP (ABSA Input)** | Primary raw input for Step 2 ABSA aspect-sentiment extraction (e.g., Food Quality, Service, Price/Value, Ambiance, Wait Time). Drop raw text only when passing numerical matrix `X` to XGBoost. |
| `review_id` | `review` | **KEEP (ID Metadata Only)** | Unique primary key for row tracking, train/test auditability, and joining Step 2 ABSA features back to labels. **Exclude from XGBoost features.** |
| `business_id` | `review`/`business` | **KEEP (Split Grouping Key)** | Essential for **`GroupKFold` / business-grouped train-test splitting** so reviews of the same restaurant do not leak across train and test sets. **Exclude from XGBoost features.** |
| `categories` | `business` | **KEEP (Curation Filter Only)** | Required in Step 1 to filter strictly to F&B dining establishments and optionally stratify by cuisine/venue type. **Exclude raw string from XGBoost.** |
| `city`, `state` | `business` | **KEEP (Cohort / Split Metadata)** | Needed if comparing **Localized** (e.g., Philadelphia PA vs. New Orleans LA vs. Tampa FL) vs. **Global** XGBoost+SHAP aspect drivers. Normalize city variants (`Saint Louis` / `St. Louis`) first. **Exclude from `X` in global ABSA-only models.** |
| `date` | `review` | **KEEP (Temporal Split / Filter)** | Useful if doing temporal train/test split or filtering COVID-era (2020–2021) delivery/takeout shifts. **Exclude raw timestamp from XGBoost.** |
| `user_id` | `review` | **DROP after Dedup** | Use during Step 1 cleaning to deduplicate repeat `(user_id, business_id)` reviews, then drop (high-cardinality ID, not an F&B aspect). |
| `business_stars` | `business` | **DROP (Severe Target Leakage)** | **Direct Target Leakage:** Mathematically aggregates `review.stars` (`r = 0.99+` against mean review stars). Keeping it artificially inflates accuracy and hijacks SHAP importance away from ABSA features. |
| `useful`, `funny`, `cool` | `review` | **DROP (Post-Hoc Leakage)** | **Future/Post-Publication Leakage:** Community votes accumulate *after* the review is posted (1★ rants attract higher `useful` votes) and are unavailable at inference time for a new review. |
| `review_count`, `is_open` | `business` | **DROP (Temporal Snapshot Leakage)** | Static 2022 dump-time aggregates that leak future business survival and cumulative popularity into historical reviews (2005–2021). |
| `latitude`, `longitude`, `address`, `postal_code` | `business` | **DROP (Spatial Confounding)** | High spatial granularity enables tree models (XGBoost) to memorize specific restaurant locations/neighborhoods as a proxy for `business_stars`, confounding pure ABSA aspect attribution. |
| `business_name` | `business` | **DROP (Entity Memorization)** | High-cardinality identifier; not generalizable and unnecessary once `business_id` is retained as metadata. |
| `attributes`, `hours` | `business` | **DROP (High Missingness & Scope)** | Nested JSON with significant missingness (`hours` ~15%+ missing, `attributes` sparse/inconsistent nested strings) and outside review-text ABSA scope. |

---

## 2. Recommended Data-Centric AI Cleaning Pipeline Before Step 2 (ABSA)

1. **Strict F&B Domain Curation (Avoid `Food` Substring False Positives):**
   - Filter to businesses containing dining F&B categories (`Restaurants`, `Cafes`, `Coffee & Tea`, `Bakeries`, `Food Trucks`, `Diners`, `Bars`/`Pubs` serving food) while **explicitly excluding non-dining retail/services** that carry the umbrella `'Food'` tag (e.g., `Grocery`, `Convenience Stores`, `Pharmacies`, `Department Stores`, `Gas Stations`, `Food Banks`, `Pet Stores`, `Vitamins & Supplements`).
2. **Text Noise & Ultra-Short Review Filtering:**
   - Remove empty/null reviews and **filter out ultra-short reviews with `< 5 words`** (e.g., *"Good!"*, *"Great place"*), which frequently lack explicit aspect terms and inject zero-vector / neutral-default noise into ABSA + SHAP.
3. **Deduplication (Data-Centric Hygiene):**
   - Deduplicate normalized identical review texts (`LOWER(TRIM(text))`) to remove copy-pasted spam/template reviews.
   - For multiple reviews by the same `(user_id, business_id)`, either keep the most recent review or ensure all reviews of a `business_id` stay in the same fold via `GroupShuffleSplit` / `GroupKFold(groups=business_id)`.
4. **Handle Transformer Token Truncation (> 380 Words / 512 Subwords):**
   - ~2–3% of Yelp reviews exceed 380 words (~512 BERT/DeBERTa subword tokens), disproportionately concentrated in 1★–2★ detailed complaints.
   - **Do NOT blindly truncate at 512 tokens** in Step 2 ABSA (customers often summarize final verdicts at the end of a long review); instead, split reviews into **sentences** for ABSA inference and aggregate aspect sentiment scores per `review_id`.
5. **Geographic Normalization (for Localized vs. Global Analysis):**
   - Standardize city aliases (e.g., `St. Louis`, `St Louis`, `Saint Louis` -> `St. Louis`) and filter anomalous/tiny-sample state codes before creating regional cohorts.
6. **Class Imbalance Strategy for Step 3 (XGBoost + SHAP):**
   - Because 5★ reviews dominate (~44–46%) while 2★ (~8–9%) and 3★ (~10–11%) are underrepresented, apply `compute_sample_weight('balanced', y_train)` during XGBoost training (or evaluate macro-F1 / MAE alongside RMSE) while keeping the natural test distribution for unbiased SHAP value interpretation.
"""
    print(recommendations_md)
    (OUTPUT_DIR / "step7_feature_selection_and_cleaning_recommendations.md").write_text(
        recommendations_md, encoding="utf-8"
    )
    print("Saved report -> eda_outputs/step7_feature_selection_and_cleaning_recommendations.md")


def main() -> None:
    t_start = time.perf_counter()
    con = init_duckdb()
    try:
        step1_schema_and_merge(con)
        _, quality_row = step2_data_quality_check(con)
        build_business_review_agg(con)
        step3_target_analysis(con, quality_row)
        step4_correlation_analysis(con)
        step5_review_text_analysis(con, quality_row)
        step6_category_and_geo_analysis(con)
        step7_recommendations()
    finally:
        con.close()

    print_banner(f"ALL EDA STEPS COMPLETED SUCCESSFULLY IN {time.perf_counter() - t_start:.1f}s")
    print(f"All charts, Parquet sample, and CSV/Markdown tables saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
