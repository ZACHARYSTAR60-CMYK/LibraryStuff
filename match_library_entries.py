"""Match each book in the source review file against Monographs and Serials,
producing the 7-column output CSV used downstream.

Output schema:
    CALL #(ITEM)
    TITLE
    LOCATION
    Local Library Location(s)
    OhioLINK Copies Available
    US Copies (if not in OhioLINK)
    Match Quality           # Exact | Partial | No match
"""
import argparse
import csv
import pickle
import re
import sys
import time
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

from preprocess_library_data import (
    DATA_DIR,
    MAIN_PICKLE,
    MONO_INDEX_PICKLE,
    SERIALS_INDEX_PICKLE,
    normalize_call,
    normalize_title,
    to_int,
)

FUZZY_THRESHOLD = 80  # rapidfuzz token_sort_ratio; below this -> "No match"
EXACT_FUZZY_THRESHOLD = 95  # fuzzy scores at/above this count as "Exact" quality

OUTPUT_CSV = DATA_DIR / "oversize_review_results.csv"
OUTPUT_COLUMNS = [
    "CALL #(ITEM)",
    "TITLE",
    "LOCATION",
    "Local Library Location(s)",
    "OhioLINK Copies Available",
    "US Copies (if not in OhioLINK)",
    "Match Quality",
]

# Volume parsing.
# Source CALL #s use lowercase "v.", "no.", "vol.", "pt." for genuine volume markers
# (uppercase forms like "V5" are LC cutters and must NOT match).
SOURCE_VOL_RE = re.compile(r"(?:vol|v|no|pt)\.\s*(\d+)")
# Catalog Enumeration values are metadata, mixed case, with a literal trailing "*".
ENUM_VOL_RE = re.compile(r"(?:vol|v|no|pt|bd|suppl)\.?\s*(\d+)", re.IGNORECASE)


def parse_source_volume(call_num):
    if not call_num or pd.isna(call_num):
        return None
    m = SOURCE_VOL_RE.search(str(call_num))
    return int(m.group(1)) if m else None


def parse_enumeration_volume(enumeration):
    if not enumeration or pd.isna(enumeration):
        return None
    s = str(enumeration).rstrip("*").strip()
    if not s:
        return None
    m = ENUM_VOL_RE.search(s)
    return int(m.group(1)) if m else None


def load_indexes():
    print("Loading pickles...", end="", flush=True)
    t0 = time.time()
    with open(MAIN_PICKLE, "rb") as f:
        main_df = pickle.load(f)
    with open(MONO_INDEX_PICKLE, "rb") as f:
        mono_index = pickle.load(f)
    with open(SERIALS_INDEX_PICKLE, "rb") as f:
        serials_index = pickle.load(f)
    print(f" done ({time.time()-t0:.1f}s)")
    return main_df, mono_index, serials_index


def _try_catalog(src_call, src_title, src_vol, index, is_serials):
    """Search one catalog for matches.

    Returns either None (no hit) or a tuple
        (matched_row_indices, quality)  with quality in {"Exact", "Partial"}.
    """
    by_call = index["by_call"]
    by_title = index["by_title"]
    titles = index["titles"]

    # Stage 1: exact call number match.
    if src_call and src_call in by_call:
        return by_call[src_call], "Exact"

    # Stage 2: exact normalized-title match.
    if src_title and src_title in by_title:
        return by_title[src_title], "Exact"

    # Stage 3: fuzzy title match using rapidfuzz (C-vectorized).
    # A high-confidence fuzzy match (>= EXACT_FUZZY_THRESHOLD) still counts as
    # "Exact" — the catalog often has UTF-8 mojibake or a longer subtitle that
    # blocks pure string equality but should not demote the match to Partial.
    if src_title:
        result = process.extractOne(
            src_title,
            titles,
            scorer=fuzz.token_sort_ratio,
            score_cutoff=FUZZY_THRESHOLD,
        )
        if result is not None:
            best_title, score, hit_idx = result
            # Pull all rows that share the winning normalized title so the
            # aggregation step sees every copy/edition, not just one row.
            indices = by_title.get(best_title, [hit_idx])
            quality = "Exact" if score >= EXACT_FUZZY_THRESHOLD else "Partial"
            return indices, quality

    return None


def _filter_by_volume(indices, rows, src_vol):
    """If the source has a volume, keep candidates whose Enumeration matches.

    If filtering would remove every candidate, fall back to the full list —
    better to aggregate too much than to drop a real match because the catalog
    omitted volume metadata.
    """
    if src_vol is None:
        return indices
    filtered = [
        i for i in indices
        if parse_enumeration_volume(rows[i].get("Enumeration")) == src_vol
    ]
    return filtered if filtered else indices


def _aggregate(indices, rows, quality, is_serials):
    matched = [rows[i] for i in indices]

    if is_serials:
        local_locations = ""  # per spec: serials matches do not populate this
    else:
        names = sorted({
            (r.get("Collection Name") or "").strip()
            for r in matched
            if (r.get("Collection Name") or "").strip()
        })
        local_locations = ", ".join(names)

    # Holdings counts always come from "Any Edition" columns (matches sample
    # behavior). Match Quality is reported separately as an informational field.
    ohio_col = "OhioLINK - Any Edition"
    us_col = "US Holdings - Any Edition"

    ohio_count = max((to_int(r.get(ohio_col)) for r in matched), default=0)

    if ohio_count > 0:
        us_count = ""  # blank when OhioLINK has copies
    else:
        us_count = max((to_int(r.get(us_col)) for r in matched), default=0)

    return {
        "Local Library Location(s)": local_locations,
        "OhioLINK Copies Available": ohio_count,
        "US Copies (if not in OhioLINK)": us_count,
        "Match Quality": quality,
    }


def match_book(call_num, title, mono_index, serials_index):
    src_call = normalize_call(call_num)
    src_title = normalize_title(title)
    src_vol = parse_source_volume(call_num)

    # Try Monographs.
    hit = _try_catalog(src_call, src_title, src_vol, mono_index, is_serials=False)
    if hit is not None:
        indices, quality = hit
        indices = _filter_by_volume(indices, mono_index["rows"], src_vol)
        return _aggregate(indices, mono_index["rows"], quality, is_serials=False)

    # Try Serials.
    hit = _try_catalog(src_call, src_title, src_vol, serials_index, is_serials=True)
    if hit is not None:
        indices, quality = hit
        # Serials index has no Enumeration column, so volume filtering is a no-op.
        return _aggregate(indices, serials_index["rows"], quality, is_serials=True)

    return {
        "Local Library Location(s)": "Not found in monograph data",
        "OhioLINK Copies Available": "",
        "US Copies (if not in OhioLINK)": "",
        "Match Quality": "No match",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-repeat-checks",
        action="store_true",
        help="Reprocess every row even if the output CSV already has results.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N source rows (for testing).",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("Library Entry Matcher")
    print("=" * 70)

    main_df, mono_index, serials_index = load_indexes()
    total = len(main_df)
    if args.limit:
        total = min(total, args.limit)

    # Resume support: skip rows already in the output CSV unless --allow-repeat-checks.
    existing_rows = 0
    if OUTPUT_CSV.exists() and not args.allow_repeat_checks:
        try:
            existing_df = pd.read_csv(OUTPUT_CSV, dtype=str)
            existing_rows = min(len(existing_df), total)
            print(f"Resume: skipping {existing_rows} rows already in {OUTPUT_CSV.name}")
        except Exception as exc:
            print(f"Could not read existing output ({exc}); starting fresh.")
            existing_rows = 0

    mode = "a" if (existing_rows > 0 and not args.allow_repeat_checks) else "w"
    csv_file = open(OUTPUT_CSV, mode, newline="", encoding="utf-8")
    writer = csv.writer(csv_file, quoting=csv.QUOTE_ALL)
    if mode == "w":
        writer.writerow(OUTPUT_COLUMNS)
        csv_file.flush()

    print(f"Processing {total} rows (threshold={FUZZY_THRESHOLD})...")
    t0 = time.time()
    counts = {"Exact": 0, "Partial": 0, "No match": 0}

    for idx in range(total):
        if idx < existing_rows:
            continue
        row = main_df.iloc[idx]
        call_num = row.get("CALL #(ITEM)")
        title = row.get("TITLE")
        location = row.get("LOCATION")

        result = match_book(call_num, title, mono_index, serials_index)
        counts[result["Match Quality"]] += 1

        writer.writerow([
            call_num if not pd.isna(call_num) else "",
            title if not pd.isna(title) else "",
            location if not pd.isna(location) else "",
            result["Local Library Location(s)"],
            result["OhioLINK Copies Available"],
            result["US Copies (if not in OhioLINK)"],
            result["Match Quality"],
        ])
        csv_file.flush()

        if (idx + 1) % 50 == 0 or idx + 1 == total:
            elapsed = time.time() - t0
            done = idx + 1 - existing_rows
            rate = done / elapsed if elapsed else 0
            remaining = (total - idx - 1) / rate if rate else 0
            print(
                f"  [{idx+1:4d}/{total}] "
                f"Exact={counts['Exact']} Partial={counts['Partial']} NoMatch={counts['No match']} | "
                f"{rate:.1f} rows/s, ~{remaining:.0f}s left"
            )

    csv_file.close()

    elapsed = time.time() - t0
    print()
    print(f"Done in {elapsed:.1f}s")
    print(f"  Exact:    {counts['Exact']}")
    print(f"  Partial:  {counts['Partial']}")
    print(f"  No match: {counts['No match']}")
    print(f"  Output:   {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
