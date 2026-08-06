import os
import gzip
import glob
import re
import numpy as np
import argparse
from tqdm import tqdm


def detect_latest_year_month(raw_root):
    if not os.path.isdir(raw_root):
        return None

    candidates = []
    for name in os.listdir(raw_root):
        if not re.match(r"^\d{4}-\d{2}$", name):
            continue
        path = os.path.join(raw_root, name)
        if os.path.isdir(path):
            candidates.append(name)

    if not candidates:
        return None
    return sorted(candidates)[-1]


def process_file(file_path, output_dir):
    file_name = os.path.basename(file_path).replace(".gz", ".npz")
    output_path = os.path.join(output_dir, file_name)

    titles = []
    views = []

    # Process line by line to save memory
    with gzip.open(file_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue

            domain = parts[0]
            if domain == "en":
                title = parts[1]
                try:
                    view_count = int(parts[2])
                except ValueError:
                    continue

                if not title or not title.isascii():
                    continue

                titles.append(title)
                views.append(view_count)

    if titles:
        np.savez_compressed(
            output_path,
            queries=np.array(titles, dtype=object),
            counts=np.array(views, dtype=np.int32),
        )
        return len(titles)
    return 0


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "../../.."))
    raw_root = os.path.join(repo_root, "datasets_raw", "wikipedia")
    npz_root = os.path.join(repo_root, "datasets", "wikipedia_npz")

    parser = argparse.ArgumentParser(
        description="Convert Wikipedia GZ pageviews to filtered NPZ"
    )
    parser.add_argument(
        "--year_month",
        type=str,
        default=None,
        help="Target year-month (e.g., 2020-01). Used when input/output paths are omitted.",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="Directory containing raw .gz files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save converted .npz files",
    )
    args = parser.parse_args()

    year_month = args.year_month or detect_latest_year_month(raw_root)
    if (args.input_dir is None or args.output_dir is None) and year_month is None:
        raise ValueError(
            "No year-month directory found under datasets_raw/wikipedia. "
            "Specify --year_month or explicit --input_dir/--output_dir."
        )

    input_dir = args.input_dir or os.path.join(raw_root, year_month)
    output_dir = args.output_dir or os.path.join(npz_root, year_month)

    os.makedirs(output_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(input_dir, "*.gz")))
    print(f"[INFO] Found {len(files)} files to process")

    total_records = 0
    for f in tqdm(files):
        count = process_file(f, output_dir)
        total_records += count

    print(f"[INFO] Completed conversion. Total 'en' records processed: {total_records}")
    print(f"[INFO] Saved NPZ files to: {output_dir}")


if __name__ == "__main__":
    main()
