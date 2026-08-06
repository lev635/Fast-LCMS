import os
import sys
import numpy as np
import glob
from tqdm import tqdm


def process_file(input_file, output_dir_txt):
    os.makedirs(output_dir_txt, exist_ok=True)

    print(f"[INFO] Reading {input_file} and splitting by year into {output_dir_txt}")
    file_handles = {}
    parse_error_count = 0

    # We use a large buffer for the input file to speed up reading
    with open(
        input_file, "r", encoding="utf-8", errors="ignore", buffering=10 * 1024 * 1024
    ) as f:
        for i, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) < 2:
                continue

            word = parts[0]

            for ngram_stat in parts[1:]:
                # format: year,count,volume
                try:
                    comma_idx = ngram_stat.find(",")
                    if comma_idx == -1:
                        continue
                    second_comma_idx = ngram_stat.find(",", comma_idx + 1)
                    if second_comma_idx == -1:
                        continue

                    year_str = ngram_stat[:comma_idx]
                    count_str = ngram_stat[comma_idx + 1 : second_comma_idx]

                    year = int(year_str)

                    if year not in file_handles:
                        file_handles[year] = open(
                            os.path.join(output_dir_txt, f"{year}.txt"),
                            "w",
                            encoding="utf-8",
                            buffering=1024 * 1024,
                        )

                    file_handles[year].write(f"{word}\t{count_str}\n")
                except (ValueError, TypeError):
                    parse_error_count += 1
                    continue

            if i % 1000000 == 0:
                print(f"[INFO] Processed {i} lines...", end="\r")
                sys.stdout.flush()

    for fh in file_handles.values():
        fh.close()
    print("[INFO] Splitting by year completed")
    if parse_error_count > 0:
        print(f"[INFO] Skipped {parse_error_count} malformed year/count records")


def txt_to_npz(txt_dir, npz_dir):
    os.makedirs(npz_dir, exist_ok=True)
    txt_files = sorted(glob.glob(os.path.join(txt_dir, "*.txt")))

    print(f"[INFO] Converting {len(txt_files)} text files to NPZ format in {npz_dir}")
    for txt_file in tqdm(txt_files):
        year = os.path.basename(txt_file).split(".")[0]
        npz_path = os.path.join(npz_dir, f"{year}.npz")

        # If NPZ already exists, skip processing and remove the TXT file to save space
        if os.path.exists(npz_path):
            try:
                os.remove(txt_file)
            except OSError:
                pass
            continue

        words = []
        counts = []
        with open(txt_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    word = parts[0]
                    # Filter out excessively long words (anomalies) to prevent OOM
                    # Use 64 chars limit as suggested by user
                    if len(word) <= 64:
                        words.append(word)
                        counts.append(int(parts[1]))

        if words:
            # Use dtype=object to avoid massive memory allocation for fixed-length Unicode strings (UTF-32)
            # This is critical for large files (e.g., year 2000+) to prevent OOM.
            np.savez_compressed(
                npz_path,
                queries=np.array(words, dtype=object),
                counts=np.array(counts, dtype=np.int64),
            )

        os.remove(txt_file)
        # Explicitly clear lists to help garbage collection
        del words
        del counts


if __name__ == "__main__":
    base_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
    input_file = os.path.join(
        base_dir, "datasets_raw", "google_ngram_raw", "1-of-00024"
    )
    txt_dir = os.path.join(base_dir, "datasets_raw", "google_ngram_by_year_txt")
    npz_dir = os.path.join(base_dir, "datasets", "google_ngram_npz")

    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    if len(sys.argv) > 2:
        npz_dir = sys.argv[2]

    # Only split if the directory is empty or doesn't exist
    if not os.path.exists(txt_dir) or not os.listdir(txt_dir):
        process_file(input_file, txt_dir)
    else:
        print(
            "[INFO] "
            f"Directory {txt_dir} already exists and is not empty. Skipping splitting phase."
        )

    txt_to_npz(txt_dir, npz_dir)

    try:
        if os.path.exists(txt_dir) and not os.listdir(txt_dir):
            os.rmdir(txt_dir)
    except OSError:
        pass
    print("[INFO] Done")
