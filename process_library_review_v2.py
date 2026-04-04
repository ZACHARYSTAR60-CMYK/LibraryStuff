"""
Library Review Processing Script v2
=====================================
Matches titles from a Langsam (or other branch) review spreadsheet
against a WorldShare/OCLC monograph export (CSV or XLSX) to populate:
  - Local library location(s) for each title
  - OhioLINK copy count
  - US Holdings count (fallback when OhioLINK = 0)

USAGE:
  python process_library_review_v2.py \
      --review   2023_LangsamOversizedReview.xlsx \
      --monograph Univ_Cincinnati_2026-04-03_Monographs.csv \
      --output   output_review.xlsx

SCALABILITY:
  - Accepts .csv or .xlsx for the monograph file (auto-detected)
  - Fast two-pass matching: exact lookup first, then fuzzy only for remainders
  - TF-IDF candidate pre-filtering keeps fuzzy matching fast on large CSVs
"""

import argparse
import os
import re
import time

import pandas as pd
from difflib import SequenceMatcher
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ── Configuration ─────────────────────────────────────────────────────────────

# Fuzzy match threshold (0–1).  Lower = more permissive matches.
FUZZY_THRESHOLD = 0.72

# When fuzzy-scanning, only consider the top-N candidates from a fast
# token-overlap pre-filter.  Keeps runtime acceptable on large CSVs.
TOP_N_CANDIDATES = 20

# Column names in the REVIEW file (.xlsx)
REVIEW_COLS = {
    "call_number": "CALL #(ITEM)",
    "title":       "TITLE",
    "location":    "LOCATION",
}

# Column names in the MONOGRAPH file (CSV or XLSX)
MONO_COLS = {
    "call_number":  "Display Call Number",
    "title":        "Title",
    "collection":   "Collection Name",
    "ohiolink":     "OhioLINK - Same Edition",
    "ohiolink_any": "OhioLINK - Any Edition",
    "us_holdings":  "US Holdings - Same Edition",
    "us_any":       "US Holdings - Any Edition",
}

# Output column names (appended to the review sheet)
OUT_COLS = {
    "local_libs":     "Local Library Location(s)",
    "ohiolink_count": "OhioLINK Copies Available",
    "us_count":       "US Copies (if not in OhioLINK)",
    "match_quality":  "Match Quality",
}

# Cell colours
FILL_LOCAL    = PatternFill("solid", fgColor="D9EAD3")  # green
FILL_OHIO     = PatternFill("solid", fgColor="CFE2F3")  # blue
FILL_US       = PatternFill("solid", fgColor="FCE5CD")  # orange
FILL_HEADER   = PatternFill("solid", fgColor="434343")
FONT_HEADER   = Font(bold=True, color="FFFFFF", name="Arial", size=10)
FONT_BODY     = Font(name="Arial", size=10)
FONT_NO_MATCH = Font(name="Arial", size=10, color="999999", italic=True)


# ── Text helpers ──────────────────────────────────────────────────────────────

def normalise(text) -> str:
    """Lowercase and strip punctuation/extra whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def core_title(text) -> str:
    """Strip statement of responsibility (everything after ' / ')."""
    return normalise(text).split(" / ")[0].strip()


def token_set(text: str) -> set:
    return set(text.split())


# ── Fast candidate pre-filter ─────────────────────────────────────────────────

def build_inverted_index(norm_titles: list[str]) -> dict[str, list[int]]:
    """Map each word → list of row indices that contain it."""
    idx: dict[str, list[int]] = {}
    for i, title in enumerate(norm_titles):
        for word in token_set(title):
            idx.setdefault(word, []).append(i)
    return idx


def top_candidates(query: str, inv_idx: dict, top_n: int) -> list[int]:
    """Return up to top_n row indices with highest word-overlap with query."""
    counts: dict[int, int] = {}
    for word in token_set(query):
        for row_i in inv_idx.get(word, []):
            counts[row_i] = counts.get(row_i, 0) + 1
    ranked = sorted(counts, key=lambda k: counts[k], reverse=True)
    return ranked[:top_n]


# ── Fuzzy matching ────────────────────────────────────────────────────────────

def fuzzy_score(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def best_fuzzy_match(
    query: str,
    norm_titles: list[str],
    inv_idx: dict,
) -> tuple[int | None, float]:
    """Fast fuzzy match: pre-filter via token overlap, then score top candidates."""
    candidates = top_candidates(query, inv_idx, TOP_N_CANDIDATES)
    if not candidates:
        return None, 0.0

    best_idx, best_score = None, 0.0
    for i in candidates:
        score = fuzzy_score(query, norm_titles[i])
        if score > best_score:
            best_score = score
            best_idx = i

    if best_score < FUZZY_THRESHOLD:
        return None, best_score
    return best_idx, best_score


def score_label(score: float) -> str:
    if score >= 0.95:
        return "Exact"
    if score >= 0.85:
        return "High"
    if score >= FUZZY_THRESHOLD:
        return "Partial"
    return "No match"


# ── Load monograph (CSV or XLSX, auto-detected) ───────────────────────────────

def load_monograph(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        print("  Detected CSV — loading with pandas read_csv …")
        return pd.read_csv(path, low_memory=False, dtype=str)
    else:
        print("  Detected Excel — loading with pandas read_excel …")
        return pd.read_excel(path, dtype=str)


# ── Core processing ───────────────────────────────────────────────────────────

def process(review_path: str, mono_path: str, output_path: str) -> None:
    t0 = time.time()

    print(f"\nLoading review file:    {review_path}")
    review_df = pd.read_excel(review_path)

    print(f"Loading monograph file: {mono_path}")
    mono_df = load_monograph(mono_path)

    # Coerce numeric columns (may be strings after dtype=str read)
    for col_key in ("ohiolink", "ohiolink_any", "us_holdings", "us_any"):
        col = MONO_COLS[col_key]
        if col in mono_df.columns:
            mono_df[col] = pd.to_numeric(mono_df[col], errors="coerce").fillna(0)

    print(f"  Monograph rows loaded : {len(mono_df):,}")

    # ── Aggregate monograph: one row per unique title ─────────────────────────
    # For each title collect: libraries that hold it, max OhioLINK, max US count
    print("  Aggregating monograph by title …")

    def agg_mono(group):
        libs = sorted(group[MONO_COLS["collection"]].dropna().unique().tolist())
        ohio     = int(group[MONO_COLS["ohiolink"]].max()     or 0)
        ohio_any = int(group[MONO_COLS["ohiolink_any"]].max() or 0)
        us       = int(group[MONO_COLS["us_holdings"]].max()  or 0)
        us_any   = int(group[MONO_COLS["us_any"]].max()       or 0)
        return pd.Series({
            "_libs": ", ".join(libs) if libs else "",
            "_ohio": max(ohio, ohio_any),
            "_us":   max(us, us_any),
        })

    mono_agg = (
        mono_df
        .groupby(MONO_COLS["title"], as_index=True, sort=False)
        .apply(agg_mono)
        .reset_index()
    )
    print(f"  Unique monograph titles: {len(mono_agg):,}")

    # Pre-compute normalised titles and build inverted index for speed
    norm_titles = [core_title(t) for t in mono_agg[MONO_COLS["title"]]]
    mono_agg["_norm_title"] = norm_titles

    # Fast exact-lookup dict: normalised title → row index in mono_agg
    exact_lookup: dict[str, int] = {t: i for i, t in enumerate(norm_titles) if t}

    print("  Building inverted index for fast fuzzy pre-filter …")
    inv_idx = build_inverted_index(norm_titles)

    # ── Match each review title ───────────────────────────────────────────────
    n = len(review_df)
    print(f"\nMatching {n} review titles …")

    results_local, results_ohio, results_us, results_quality = [], [], [], []

    for i, row in review_df.iterrows():
        title = row.get(REVIEW_COLS["title"], "")
        q_norm = core_title(str(title))

        # 1. Exact normalised match (O(1) dict lookup)
        if q_norm and q_norm in exact_lookup:
            m = mono_agg.iloc[exact_lookup[q_norm]]
            score = 1.0
        elif q_norm:
            # 2. Fast fuzzy (token pre-filter + SequenceMatcher on top-N)
            best_idx, score = best_fuzzy_match(q_norm, norm_titles, inv_idx)
            m = mono_agg.iloc[best_idx] if best_idx is not None else None
        else:
            m, score = None, 0.0

        if m is not None:
            ohio_val = int(m["_ohio"])
            results_local.append(m["_libs"])
            results_ohio.append(ohio_val)
            results_us.append(int(m["_us"]) if ohio_val == 0 else "")
            results_quality.append(score_label(score))
        else:
            results_local.append("Not found in monograph data")
            results_ohio.append("")
            results_us.append("")
            results_quality.append("No match")

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            pct = (i + 1) / n * 100
            print(f"  {i + 1:>5}/{n}  ({pct:.0f}%)  —  {elapsed:.0f}s elapsed")

    # ── Build output dataframe ────────────────────────────────────────────────
    out_data = {
        OUT_COLS["local_libs"]:     results_local,
        OUT_COLS["ohiolink_count"]: results_ohio,
        OUT_COLS["us_count"]:       results_us,
        OUT_COLS["match_quality"]:  results_quality,
    }

    keep_cols = [c for c in [
        REVIEW_COLS["call_number"],
        REVIEW_COLS["title"],
        REVIEW_COLS["location"],
    ] if c in review_df.columns]

    output_df = review_df[keep_cols].copy()
    for col, vals in out_data.items():
        output_df[col] = vals

    output_df.to_excel(output_path, index=False)

    # ── Formatting ────────────────────────────────────────────────────────────
    print("\nApplying formatting …")
    wb = load_workbook(output_path)
    ws = wb.active

    thin   = Side(style="thin", color="CCCCCC")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    col_map = {ws.cell(1, c).value: c for c in range(1, ws.max_column + 1)}

    def col_idx(name):
        return col_map.get(name)

    for cell in ws[1]:
        cell.fill      = FILL_HEADER
        cell.font      = FONT_HEADER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border    = border
    ws.row_dimensions[1].height = 30

    local_col = col_idx(OUT_COLS["local_libs"])
    ohio_col  = col_idx(OUT_COLS["ohiolink_count"])
    us_col    = col_idx(OUT_COLS["us_count"])
    qual_col  = col_idx(OUT_COLS["match_quality"])

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        r = row[0].row
        for cell in row:
            cell.font      = FONT_BODY
            cell.border    = border
            cell.alignment = Alignment(vertical="top", wrap_text=True)

        if local_col: ws.cell(r, local_col).fill = FILL_LOCAL
        if ohio_col:  ws.cell(r, ohio_col).fill  = FILL_OHIO
        if us_col:    ws.cell(r, us_col).fill     = FILL_US

        if qual_col and ws.cell(r, qual_col).value == "No match":
            for cell in row:
                cell.font = FONT_NO_MATCH

    widths = {
        REVIEW_COLS["call_number"]:   20,
        REVIEW_COLS["title"]:         55,
        REVIEW_COLS["location"]:      12,
        OUT_COLS["local_libs"]:       28,
        OUT_COLS["ohiolink_count"]:   18,
        OUT_COLS["us_count"]:         22,
        OUT_COLS["match_quality"]:    14,
    }
    for col_name, width in widths.items():
        idx = col_idx(col_name)
        if idx:
            ws.column_dimensions[get_column_letter(idx)].width = width

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(output_path)

    # ── Summary ───────────────────────────────────────────────────────────────
    matched  = sum(1 for q in results_quality if q != "No match")
    no_match = sum(1 for q in results_quality if q == "No match")
    in_ohio  = sum(1 for v in results_ohio if isinstance(v, int) and v > 0)
    us_only  = sum(1 for v in results_us  if isinstance(v, int) and v > 0)
    total_s  = time.time() - t0

    print(f"\n{'─' * 50}")
    print(f"  Total titles processed  : {n:,}")
    print(f"  Matched in monograph    : {matched:,}")
    print(f"  No match found          : {no_match:,}")
    print(f"  Available in OhioLINK   : {in_ohio:,}")
    print(f"  US-only (OhioLINK = 0)  : {us_only:,}")
    print(f"  Total runtime           : {total_s:.1f}s")
    print(f"{'─' * 50}")
    print(f"  Output saved to: {output_path}")


# (everything above remains EXACTLY the same — unchanged)

# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Library Review Processor v2")
    parser.add_argument("--review",
                        help="Path to the branch review .xlsx")
    parser.add_argument("--monograph",
                        help="Path to the WorldShare monograph export (.csv or .xlsx)")
    parser.add_argument("--output",
                        help="Path for the output .xlsx")
    args = parser.parse_args()

    # ── Default files (your requested ones) ──
    review_path = args.review or "2023_LangsamOversizedReview.xlsx"
    mono_path   = args.monograph or "Monographs.xlsx"
    output_path = args.output or "output_review.xlsx"

    print("\nUsing files:")
    print(f"  Review:    {review_path}")
    print(f"  Monograph: {mono_path}")
    print(f"  Output:    {output_path}")

    process(review_path, mono_path, output_path)