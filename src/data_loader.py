import os
import glob
import pyarrow as pa
import pandas as pd

# Path configuration relative to your testAudioDataset directory
BASE_DATA_DIR = "./data"
OUTPUT_DIR = "./data"

LABEL_MAP = {
    0: "Quiet", 1: "Non-Wearer", 2: "Bruxism", 3: "Swallow", 
    4: "Somniloquy", 5: "Breathe", 6: "Cough", 7: "Snore", 8: "Movements"
}

def extract_balanced_subset(split_name, max_samples_per_class=100):
    """
    Scans an arrow dataset split directory recursively and saves a balanced pandas parquet file.
    """
    input_path = os.path.join(BASE_DATA_DIR, split_name)
    output_file = os.path.join(OUTPUT_DIR, f"balanced_{split_name}.parquet")
    
    print(f"\n--- Processing {split_name.upper()} Split ---")
    
    # UPDATED: Search recursively inside all subfolders
    search_pattern = os.path.join(input_path, "**", "*.arrow")
    arrow_files = glob.glob(search_pattern, recursive=True)
    arrow_files = [f for f in arrow_files if "cache-" not in os.path.basename(f)]
    
    if not arrow_files:
        print(f"⚠ No .arrow files found anywhere inside {input_path}. Skipping.")
        return

    print(f"Found {len(arrow_files)} .arrow files. Extracting data...")
    collected_chunks = []
    class_counts = {i: 0 for i in LABEL_MAP.keys()}

    for fpath in arrow_files:
        if all(count >= max_samples_per_class for count in class_counts.values()):
            break

        try:
            with pa.memory_map(fpath, 'r') as source:
                try:
                    reader = pa.ipc.open_stream(source)
                except Exception:
                    source.seek(0)
                    reader = pa.ipc.open_file(source)

                while True:
                    try:
                        batch = reader.read_next_batch()
                        df = batch.to_pandas()
                    except (StopIteration, Exception):
                        break

                    keep_rows = []
                    for idx, row in df.iterrows():
                        lbl = int(row['label'])
                        if class_counts[lbl] < max_samples_per_class:
                            keep_rows.append(row)
                            class_counts[lbl] += 1
                    
                    if keep_rows:
                        collected_chunks.append(pd.DataFrame(keep_rows))
        except Exception as e:
            print(f"Skipping file {os.path.basename(fpath)}: {e}")

    if collected_chunks:
        final_df = pd.concat(collected_chunks, ignore_index=True)
        final_df.to_parquet(output_file, index=False)
        print(f"✓ Saved processed dataset to: {output_file}")
        print("Final Class Counts:")
        for cid, count in class_counts.items():
            print(f"  {LABEL_MAP[cid]:15}: {count} samples")
    else:
        print(f"❌ Failed to extract data for {split_name}")

if __name__ == "__main__":
    # Create balanced subsets
    extract_balanced_subset("train", max_samples_per_class=100)
    extract_balanced_subset("validation", max_samples_per_class=30)
    extract_balanced_subset("test", max_samples_per_class=30)