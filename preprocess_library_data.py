import pandas as pd
import pickle
import sys
from pathlib import Path
import time

# Configuration
MAIN_FILE = "2023_LangsamOversizedReview.xlsx"
MONOGRAPHS_FILE = "Monographs.xlsx"
SERIALS_FILE = "Serials.xlsx"

# Output pickle files
MAIN_PICKLE = "main_data.pkl"
MONOGRAPHS_INDEX_PICKLE = "monographs_index.pkl"
SERIALS_INDEX_PICKLE = "serials_index.pkl"

def normalize_string(s):
    """Normalize string for comparison: lowercase, strip whitespace."""
    if pd.isna(s):
        return ""
    return str(s).lower().strip()

def preprocess_main_file():
    """Load and preprocess the main review file."""
    script_dir = Path(__file__).parent
    file_path = script_dir / MAIN_FILE
    
    print(f"Loading {MAIN_FILE}...", end="", flush=True)
    start = time.time()
    df = pd.read_excel(file_path, usecols=["CALL #(ITEM)", "TITLE"], engine='calamine')
    print(f" ✓ {len(df)} rows in {time.time() - start:.2f}s")
    
    # Save as pickle
    output_path = script_dir / MAIN_PICKLE
    print(f"Saving to {MAIN_PICKLE}...", end="", flush=True)
    start = time.time()
    with open(output_path, 'wb') as f:
        pickle.dump(df, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f" ✓ ({time.time() - start:.2f}s)")
    
    return df

def preprocess_monographs_file():
    """Load and preprocess Monographs file into indexed structures."""
    script_dir = Path(__file__).parent
    file_path = script_dir / MONOGRAPHS_FILE
    
    print(f"Loading {MONOGRAPHS_FILE}...", end="", flush=True)
    start = time.time()
    df = pd.read_excel(file_path, usecols=["Display Call Number", "Title"], engine='calamine')
    print(f" ✓ {len(df)} rows in {time.time() - start:.2f}s")
    
    # Build indexed structures
    print("Building Monographs indexes...", end="", flush=True)
    start = time.time()
    
    monographs_by_call = []
    monographs_by_title = []
    all_monographs = []
    
    for idx, row in df.iterrows():
        call_num = row.get("Display Call Number", "")
        title = row.get("Title", "")
        
        call_norm = normalize_string(call_num)
        title_norm = normalize_string(title)
        full_display = f"{call_num} | {title}"
        
        if call_norm:
            monographs_by_call.append((call_norm, full_display))
        if title_norm:
            monographs_by_title.append((title_norm, full_display))
        
        all_monographs.append((full_display, call_norm if call_norm else title_norm))
        
        if (idx + 1) % 50000 == 0:
            print(f"\n  Processed {idx + 1}/{len(df)} rows...", end="", flush=True)
    
    print(f" ✓ ({time.time() - start:.2f}s)")
    
    # Save as pickle
    mono_index = {
        'by_call': monographs_by_call,
        'by_title': monographs_by_title,
        'all': all_monographs
    }
    
    output_path = script_dir / MONOGRAPHS_INDEX_PICKLE
    print(f"Saving to {MONOGRAPHS_INDEX_PICKLE}...", end="", flush=True)
    start = time.time()
    with open(output_path, 'wb') as f:
        pickle.dump(mono_index, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f" ✓ ({time.time() - start:.2f}s)")
    
    return mono_index

def preprocess_serials_file():
    """Load and preprocess Serials file into indexed structure."""
    script_dir = Path(__file__).parent
    file_path = script_dir / SERIALS_FILE
    
    print(f"Loading {SERIALS_FILE}...", end="", flush=True)
    start = time.time()
    df = pd.read_excel(file_path, usecols=["Title"], engine='calamine')
    print(f" ✓ {len(df)} rows in {time.time() - start:.2f}s")
    
    # Build indexed structure
    print("Building Serials index...", end="", flush=True)
    start = time.time()
    
    serials_by_title = []
    for idx, row in df.iterrows():
        title = row.get("Title", "")
        title_norm = normalize_string(title)
        
        if title_norm:
            serials_by_title.append((title_norm, title))
        
        if (idx + 1) % 10000 == 0:
            print(f"\n  Processed {idx + 1}/{len(df)} rows...", end="", flush=True)
    
    print(f" ✓ ({time.time() - start:.2f}s)")
    
    # Save as pickle
    output_path = script_dir / SERIALS_INDEX_PICKLE
    print(f"Saving to {SERIALS_INDEX_PICKLE}...", end="", flush=True)
    start = time.time()
    with open(output_path, 'wb') as f:
        pickle.dump(serials_by_title, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f" ✓ ({time.time() - start:.2f}s)")
    
    return serials_by_title

def main():
    print("=" * 70)
    print("Library Data Preprocessing")
    print("=" * 70)
    print()
    
    total_start = time.time()
    
    preprocess_main_file()
    print()
    
    preprocess_monographs_file()
    print()
    
    preprocess_serials_file()
    print()
    
    total_time = time.time() - total_start
    print("=" * 70)
    print(f"Preprocessing complete! Total time: {total_time:.2f}s")
    print("=" * 70)

if __name__ == "__main__":
    main()
