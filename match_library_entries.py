import pandas as pd
import openpyxl
from rapidfuzz import fuzz
import os
import sys
from pathlib import Path
import pickle
import subprocess
import csv
import argparse

# Configuration
FUZZY_THRESHOLD = 90  # 90% similarity threshold (0-100 for rapidfuzz)
MAIN_FILE = "2023_LangsamOversizedReview.xlsx"
MONOGRAPHS_FILE = "Monographs.xlsx"
SERIALS_FILE = "Serials.xlsx"

# Preprocessed pickle files
MAIN_PICKLE = "main_data.pkl"
MONOGRAPHS_INDEX_PICKLE = "monographs_index.pkl"
SERIALS_INDEX_PICKLE = "serials_index.pkl"

def normalize_string(s):
    """Normalize string for comparison: lowercase, strip whitespace."""
    if pd.isna(s):
        return ""
    return str(s).lower().strip()

def fuzzy_match(s1, s2, threshold=FUZZY_THRESHOLD):
    """Check if two strings match with fuzzy matching above threshold (token_sort_ratio for better matching)."""
    if not s1 or not s2:
        return False
    ratio = fuzz.token_sort_ratio(s1, s2)
    return ratio >= threshold

def find_best_match(query, candidates_list):
    """Find the best matching entry from candidates.
    
    Args:
        query: The string to search for
        candidates_list: List of tuples (display_text, search_string) to match against
    
    Returns:
        Tuple of (best_match_text, best_ratio) or (None, 0) if no candidates
    """
    if not query or not candidates_list:
        return None, 0
    
    best_match = None
    best_ratio = 0
    
    for display_text, search_string in candidates_list:
        if not search_string:
            continue
        ratio = fuzz.token_sort_ratio(query, search_string)
        if ratio > best_ratio:
            best_ratio = ratio
            best_match = display_text
    
    return best_match, best_ratio

def load_files():
    """Load data from pickle files if available, otherwise from Excel."""
    script_dir = Path(__file__).parent
    
    # Check if all pickle files exist
    pickle_files_exist = (
        (script_dir / MAIN_PICKLE).exists() and
        (script_dir / MONOGRAPHS_INDEX_PICKLE).exists() and
        (script_dir / SERIALS_INDEX_PICKLE).exists()
    )
    
    if pickle_files_exist:
        print("Loading from preprocessed pickle files...")
        try:
            print(f"  Loading {MAIN_PICKLE}...", end="", flush=True)
            with open(script_dir / MAIN_PICKLE, 'rb') as f:
                main_df = pickle.load(f)
            print(f" ✓ {len(main_df)} rows")
            
            print(f"  Loading {MONOGRAPHS_INDEX_PICKLE}...", end="", flush=True)
            with open(script_dir / MONOGRAPHS_INDEX_PICKLE, 'rb') as f:
                monographs_index = pickle.load(f)
            print(f" ✓ Loaded")
            
            print(f"  Loading {SERIALS_INDEX_PICKLE}...", end="", flush=True)
            with open(script_dir / SERIALS_INDEX_PICKLE, 'rb') as f:
                serials_by_title = pickle.load(f)
            print(f" ✓ {len(serials_by_title)} entries")
            
            return main_df, monographs_index, serials_by_title
        except Exception as e:
            print(f"\n✗ Error loading pickle files: {e}")
            print("Falling back to Excel files...")
    
    # Fallback: load from Excel
    print("Loading from Excel files...")
    
    try:
        print(f"  Loading {MAIN_FILE}...", end="", flush=True)
        main_df = pd.read_excel(script_dir / MAIN_FILE, usecols=["CALL #(ITEM)", "TITLE"], engine='calamine')
        print(f" ✓ {len(main_df)} rows")
    except FileNotFoundError:
        print(f" ✗ Error: {MAIN_FILE} not found")
        sys.exit(1)
    
    try:
        print(f"  Loading {MONOGRAPHS_FILE}...", end="", flush=True)
        monographs_df = pd.read_excel(script_dir / MONOGRAPHS_FILE, usecols=["Display Call Number", "Title"], engine='calamine')
        print(f" ✓ {len(monographs_df)} rows")
    except FileNotFoundError:
        print(f" ✗ Error: {MONOGRAPHS_FILE} not found")
        sys.exit(1)
    
    try:
        print(f"  Loading {SERIALS_FILE}...", end="", flush=True)
        serials_df = pd.read_excel(script_dir / SERIALS_FILE, usecols=["Title"], engine='calamine')
        print(f" ✓ {len(serials_df)} rows")
    except FileNotFoundError:
        print(f" ✗ Error: {SERIALS_FILE} not found")
        sys.exit(1)
    
    # Build indexes on the fly
    print("\nBuilding search indexes (this happens once)...")
    monographs_by_call, monographs_by_title, all_monographs = build_monographs_index(monographs_df)
    serials_by_title_list = build_serials_index(serials_df)
    
    monographs_index = {
        'by_call': monographs_by_call,
        'by_title': monographs_by_title,
        'all': all_monographs
    }
    
    return main_df, monographs_index, serials_by_title_list

def build_monographs_index(monographs_df):
    """Build indexed structures for fast lookup in Monographs."""
    # List of (normalized_call_num, original_call_num, title, full_display)
    monographs_by_call = []
    # List of (normalized_title, original_call_num, title, full_display)
    monographs_by_title = []
    # All candidates for closest match fallback
    all_monographs = []
    
    for idx, row in monographs_df.iterrows():
        call_num = row.get("Display Call Number", "")
        title = row.get("Title", "")
        
        call_norm = normalize_string(call_num)
        title_norm = normalize_string(title)
        full_display = f"{call_num} | {title}"
        
        if call_norm:
            monographs_by_call.append((call_norm, full_display))
        if title_norm:
            monographs_by_title.append((title_norm, full_display))
        
        # For closest match fallback
        all_monographs.append((full_display, call_norm if call_norm else title_norm))
    
    return monographs_by_call, monographs_by_title, all_monographs

def build_serials_index(serials_df):
    """Build indexed structure for fast lookup in Serials."""
    # List of (normalized_title, full_display)
    serials_by_title = []
    
    for idx, row in serials_df.iterrows():
        title = row.get("Title", "")
        title_norm = normalize_string(title)
        
        if title_norm:
            serials_by_title.append((title_norm, title))
    
    return serials_by_title

def match_entry(call_num, title, monographs_index, serials_by_title, verbose=False, log_file=None):
    """
    Match a single entry against Monographs then Serials using pre-indexed data.
    Returns: (match_status, matched_entry_details, monographs_alternative, serials_alternative)
    """
    call_num_norm = normalize_string(call_num)
    title_norm = normalize_string(title)
    
    monographs_by_call = monographs_index['by_call']
    monographs_by_title = monographs_index['by_title']
    all_monographs = monographs_index['all']
    
    def log_output(msg):
        """Print and optionally write to log file with immediate flush."""
        print(msg, flush=True)
        if log_file:
            log_file.write(msg + '\n')
            log_file.flush()  # Force immediate write to disk
    
    if verbose:
        log_output(f"\n  Entry: Call# = '{call_num}' | Title = '{title}'")
    
    # Stage 1: Check Monographs by Call Number
    if call_num_norm:
        if verbose:
            log_output(f"    [1] Checking Monographs for matching Call Number: '{call_num_norm}'")
        for search_str, full_display in monographs_by_call:
            if fuzzy_match(call_num_norm, search_str, FUZZY_THRESHOLD):
                if verbose:
                    log_output(f"    ✓ MATCH FOUND (Monographs - Call #): {full_display}")
                return (
                    f"Match (Monographs - Call #)",
                    full_display,
                    None,
                    None
                )
    
    # Stage 2: Check Monographs by Title
    if title_norm:
        if verbose:
            log_output(f"    [2] Checking Monographs for matching Title: '{title_norm}'")
        for search_str, full_display in monographs_by_title:
            if fuzzy_match(title_norm, search_str, FUZZY_THRESHOLD):
                if verbose:
                    log_output(f"    ✓ MATCH FOUND (Monographs - Title): {full_display}")
                return (
                    f"Match (Monographs - Title)",
                    full_display,
                    None,
                    None
                )
    
    # Stage 3: Check Serials by Title
    if title_norm:
        if verbose:
            log_output(f"    [3] Checking Serials for matching Title: '{title_norm}'")
        for search_str, full_display in serials_by_title:
            if fuzzy_match(title_norm, search_str, FUZZY_THRESHOLD):
                if verbose:
                    log_output(f"    ✓ MATCH FOUND (Serials - Title): {full_display}")
                return (
                    f"Match (Serials - Title)",
                    full_display,
                    None,
                    None
                )
    
    # Stage 4: No match found - find closest alternatives
    if verbose:
        log_output(f"    [4] No match found. Finding closest alternatives...")
    mono_alt, _ = find_best_match(call_num_norm if call_num_norm else title_norm, all_monographs)
    serial_alt, _ = find_best_match(title_norm, serials_by_title)
    
    if verbose:
        log_output(f"    ✗ NO MATCH")
        if mono_alt:
            log_output(f"      Closest (Monographs): {mono_alt}")
        if serial_alt:
            log_output(f"      Closest (Serials): {serial_alt}")
    
    return (
        "no match",
        None,
        mono_alt,
        serial_alt
    )

def main():
    import time

    parser = argparse.ArgumentParser(description="Match library entries against Monographs and Serials.")
    parser.add_argument(
        "--allow-repeat-checks",
        action="store_true",
        help="Re-run all checks even if output CSV already contains processed rows.",
    )
    args = parser.parse_args()
    
    print("=" * 70)
    print("Library Entry Matching Script (Optimized)")
    print("=" * 70)
    print()
    
    # Create log file
    script_dir = Path(__file__).parent
    log_path = script_dir / "match_library_entries.log"
    log_file = open(log_path, 'w', encoding='utf-8', buffering=1)
    
    def log_output(msg):
        """Print and write to log file with immediate flush."""
        print(msg, flush=True)
        log_file.write(msg + '\n')
        log_file.flush()  # Force immediate write to disk
    
    log_output("=" * 70)
    log_output("Library Entry Matching Script (Optimized)")
    log_output("=" * 70)
    log_output("")
    
    # Load files (from pickle or Excel, with indexes)
    start_time = time.time()
    main_df, monographs_index, serials_by_title = load_files()
    load_time = time.time() - start_time
    log_output(f"[DONE] Data loaded in {load_time:.2f}s")
    log_output("")
    
    # Process each entry
    total_entries = len(main_df)
    log_output(f"Processing {total_entries} entries...")
    log_output(f"(Verbose output: showing first 5 entries and all no-match entries)")
    log_output(f"(Log saved to: {log_path})")
    log_output("")

    # Prepare CSV output with resume support
    output_file = script_dir / f"{Path(MAIN_FILE).stem}_RESULTS.csv"

    csv_header = [
        "CALL #(ITEM)",
        "TITLE",
        "Match Status",
        "Matched Entry",
        "Closest Match (Monographs)",
        "Closest Match (Serials)",
    ]

    existing_rows = 0
    existing_df = None
    if output_file.exists() and not args.allow_repeat_checks:
        try:
            existing_df = pd.read_csv(output_file, dtype=str)
            # Limit resume to source size in case output is larger than current input.
            existing_rows = min(len(existing_df), total_entries)
            log_output(f"Resume mode: found {existing_rows} existing output rows. Skipping those checks.")
        except Exception as exc:
            log_output(f"Could not read existing output CSV ({exc}). Starting fresh.")
            existing_rows = 0

    if args.allow_repeat_checks:
        log_output("Repeat-check mode enabled: reprocessing all rows from scratch.")

    if existing_rows > 0 and not args.allow_repeat_checks:
        csv_file = open(output_file, 'a', newline='', encoding='utf-8')
        csv_writer = csv.writer(csv_file, quoting=csv.QUOTE_ALL)
    else:
        csv_file = open(output_file, 'w', newline='', encoding='utf-8')
        csv_writer = csv.writer(csv_file, quoting=csv.QUOTE_ALL)
        csv_writer.writerow(csv_header)
        csv_file.flush()
    
    results = []
    process_start = time.time()
    
    for idx, row in main_df.iterrows():
        if idx < existing_rows and not args.allow_repeat_checks:
            continue

        call_num = row.get("CALL #(ITEM)", "")
        title = row.get("TITLE", "")
        
        # Enable verbose output for first 5 entries or if debugging
        verbose = (idx < 5)
        
        match_status, matched_entry, mono_alt, serial_alt = match_entry(
            call_num, title, monographs_index, serials_by_title, verbose=verbose, log_file=log_file
        )
        
        result_row = {
            "CALL #(ITEM)": call_num,
            "TITLE": title,
            "Match Status": match_status,
            "Matched Entry": matched_entry if matched_entry else "",
            "Closest Match (Monographs)": mono_alt if mono_alt else "",
            "Closest Match (Serials)": serial_alt if serial_alt else ""
        }
        
        results.append(result_row)
        
        # Write row to CSV immediately
        csv_writer.writerow([
            call_num,
            title,
            match_status,
            matched_entry if matched_entry else "",
            mono_alt if mono_alt else "",
            serial_alt if serial_alt else ""
        ])
        csv_file.flush()  # Flush to disk after each row
        
        current_num = idx + 1
        
        # Log every row for progress tracking
        if match_status == "no match":
            log_output(f"[{current_num:4d}] NO MATCH - Call# '{call_num}' | Title '{title}'")
            if mono_alt:
                log_output(f"        Closest (Monographs): {mono_alt}")
            if serial_alt:
                log_output(f"        Closest (Serials): {serial_alt}")
        else:
            log_output(f"[{current_num:4d}] {match_status}")
        
        # Progress updates: every 20 entries
        if current_num % 20 == 0:
            elapsed = time.time() - process_start
            rate = current_num / elapsed
            remaining = (total_entries - current_num) / rate if rate > 0 else 0
            pct = 100 * current_num / total_entries
            msg = f"  {current_num:5d}/{total_entries} ({pct:5.1f}%) | {elapsed:7.1f}s | {remaining:7.1f}s remaining | {rate:6.1f} entries/sec"
            log_output(msg)
    
    # Close CSV file
    csv_file.close()
    
    process_time = time.time() - process_start
    processed_now = total_entries if args.allow_repeat_checks else (total_entries - existing_rows)
    rate = (processed_now / process_time) if process_time > 0 else 0
    log_output(f"[DONE] Processed {processed_now} entries in {process_time:.2f}s ({rate:.1f} entries/sec)")
    log_output("")

    # Count statistics from complete output file (includes resumed rows)
    try:
        results_df = pd.read_csv(output_file, dtype=str)
    except Exception:
        results_df = pd.DataFrame(results)

    matched_count = len(results_df[results_df["Match Status"].fillna("").str.contains("Match", na=False)])
    no_match_count = len(results_df[results_df["Match Status"].fillna("") == "no match"])
    
    log_output("Results Summary:")
    log_output(f"  Total entries: {len(results_df)}")
    log_output(f"  Matched: {matched_count} ({100*matched_count/len(results_df):.1f}%)")
    log_output(f"  No match: {no_match_count} ({100*no_match_count/len(results_df):.1f}%)")
    log_output("")
    
    # CSV file is already written incrementally
    log_output(f"✓ Results saved to: {output_file}")
    log_output("")
    
    total_time = time.time() - start_time
    log_output("=" * 70)
    log_output(f"Complete! Total time: {total_time:.2f}s")
    log_output("=" * 70)
    
    # Close log file
    log_file.close()
    print(f"\n✓ Detailed log saved to: {log_path}")

if __name__ == "__main__":
    main()
