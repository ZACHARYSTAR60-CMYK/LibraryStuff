"""Load CSV source files and build pickled lookup indexes for the matcher.

Run this once after the source CSVs change. The matcher script
(`match_library_entries.py`) loads the resulting pickles for fast startup.
"""
import pandas as pd
import pickle
import re
import time
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

MAIN_CSV = DATA_DIR / "2023_LangsamOversizedReview.csv"
MONO_CSV = DATA_DIR / "Monographs.csv"
SERIALS_CSV = DATA_DIR / "Serials.csv"

MAIN_PICKLE = DATA_DIR / "main_data.pkl"
MONO_INDEX_PICKLE = DATA_DIR / "monographs_index.pkl"
SERIALS_INDEX_PICKLE = DATA_DIR / "serials_index.pkl"

# Columns we keep from each source. Anything else is dropped to keep memory down.
MAIN_COLS = ["CALL #(ITEM)", "TITLE", "LOCATION"]
MONO_COLS = [
    "Display Call Number",
    "Title",
    "Author",
    "Collection Name",
    "Location Name",
    "Enumeration",
    "OhioLINK - Same Edition",
    "OhioLINK - Any Edition",
    "US Holdings - Same Edition",
    "US Holdings - Any Edition",
]
SERIALS_COLS = [
    "Display Call Number",
    "Title",
    "Author",
    "OhioLINK - Same Edition",
    "OhioLINK - Any Edition",
    "US Holdings - Same Edition",
    "US Holdings - Any Edition",
]

# Department prefixes that appear in source call numbers but not in catalog call numbers.
# Discovered by scanning 2023_LangsamOversizedReview.csv for lowercase leading tokens.
DEPT_PREFIXES = ("biol", "geo", "sci", "ceas", "engr", "chem", "phys", "math", "ulao")
DEPT_PREFIX_RE = re.compile(
    r"^\s*(?:" + "|".join(DEPT_PREFIXES) + r")\s*", re.IGNORECASE
)
TRAILING_TAG_RE = re.compile(
    r"\s*(?:rarebooks|collection|oversize|suppl)\s*$", re.IGNORECASE
)
WS_RE = re.compile(r"\s+")


def normalize_call(value):
    """Lowercase, strip dept prefix, strip trailing tags, collapse whitespace."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    s = str(value).strip()
    if not s:
        return ""
    s = DEPT_PREFIX_RE.sub("", s)
    s = TRAILING_TAG_RE.sub("", s)
    s = WS_RE.sub(" ", s)
    return s.lower().strip()


def normalize_title(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return WS_RE.sub(" ", str(value)).strip().lower()


def to_int(value):
    """Coerce a holdings count to int. Treat blanks/NaN as 0."""
    if value is None:
        return 0
    if isinstance(value, float) and pd.isna(value):
        return 0
    s = str(value).strip()
    if not s:
        return 0
    try:
        return int(float(s))
    except ValueError:
        return 0


def preprocess_main():
    print(f"Loading {MAIN_CSV.name}...", end="", flush=True)
    t0 = time.time()
    df = pd.read_csv(MAIN_CSV, dtype=str, low_memory=False)
    # Drop any phantom Unnamed: N columns that survived the xlsx->csv conversion.
    df = df[[c for c in df.columns if not str(c).startswith("Unnamed:")]]
    df = df[MAIN_COLS].copy()
    print(f" done ({len(df):,} rows, {time.time()-t0:.1f}s)")

    print(f"Saving {MAIN_PICKLE.name}...", end="", flush=True)
    t0 = time.time()
    with open(MAIN_PICKLE, "wb") as f:
        pickle.dump(df, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f" done ({time.time()-t0:.1f}s)")
    return df


def _build_catalog_index(csv_path, columns, label):
    """Read a catalog CSV and build a lookup index.

    Returns a dict with:
      rows         -- list of row dicts in stable order
      by_call      -- normalized call # -> [row indices]
      by_title     -- normalized title  -> [row indices]
      titles       -- list of normalized titles aligned with rows (for fuzzy scan)
    """
    print(f"Loading {csv_path.name}...", end="", flush=True)
    t0 = time.time()
    df = pd.read_csv(csv_path, dtype=str, low_memory=False, usecols=columns)
    print(f" done ({len(df):,} rows, {time.time()-t0:.1f}s)")

    print(f"Indexing {label}...", end="", flush=True)
    t0 = time.time()

    rows = []
    titles = []
    by_call = {}
    by_title = {}

    # Pull each column as a list once, then zip — fastest pure-Python iteration
    # over a DataFrame and avoids the itertuples attribute-name minefield.
    col_arrays = [df[c].tolist() for c in columns]
    for idx, vals in enumerate(zip(*col_arrays)):
        rec = dict(zip(columns, vals))
        rows.append(rec)

        call_n = normalize_call(rec.get("Display Call Number"))
        title_n = normalize_title(rec.get("Title"))
        titles.append(title_n)

        if call_n:
            by_call.setdefault(call_n, []).append(idx)
        if title_n:
            by_title.setdefault(title_n, []).append(idx)

    print(f" done ({time.time()-t0:.1f}s; {len(by_call):,} call keys, {len(by_title):,} title keys)")

    return {
        "rows": rows,
        "by_call": by_call,
        "by_title": by_title,
        "titles": titles,
    }


def preprocess_monographs():
    index = _build_catalog_index(MONO_CSV, MONO_COLS, "Monographs")
    print(f"Saving {MONO_INDEX_PICKLE.name}...", end="", flush=True)
    t0 = time.time()
    with open(MONO_INDEX_PICKLE, "wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f" done ({time.time()-t0:.1f}s)")
    return index


def preprocess_serials():
    index = _build_catalog_index(SERIALS_CSV, SERIALS_COLS, "Serials")
    print(f"Saving {SERIALS_INDEX_PICKLE.name}...", end="", flush=True)
    t0 = time.time()
    with open(SERIALS_INDEX_PICKLE, "wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f" done ({time.time()-t0:.1f}s)")
    return index


def main():
    print("=" * 70)
    print("Library Data Preprocessing")
    print("=" * 70)
    total_start = time.time()
    preprocess_main()
    print()
    preprocess_monographs()
    print()
    preprocess_serials()
    print()
    print("=" * 70)
    print(f"Done in {time.time()-total_start:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
