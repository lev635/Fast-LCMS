import numpy as np
import os
import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Analyze time.npz (ternary vs brute force)."
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Directory containing time.npz",
    )
    args = parser.parse_args()

    file_path = os.path.join(args.results_dir, "time.npz")

    if not os.path.exists(file_path):
        print(f"[ERROR] File not found: {file_path}")
        return

    data = np.load(file_path)

    spaces = data["spaces"]
    brute_force_times = data["brute_force_times"]
    ternary_times = data["ternary_times"]

    print(f"[INFO] Analysis target: {file_path}")
    print("-" * 60)
    print(
        f"{'Space':>10} | {'Ternary (s)':>12} | {'Brute Force (s)':>15} | {'Ratio (BF/T)':>10}"
    )
    print("-" * 60)

    ratios = []
    for s, t_t, t_bf in zip(spaces, ternary_times, brute_force_times):
        ratio = t_bf / t_t if t_t > 0 else float("inf")
        ratios.append(ratio)
        print(f"{s:10d} | {t_t:12.6f} | {t_bf:15.6f} | {ratio:10.2f}x")

    print("-" * 60)
    avg_ratio = np.mean(ratios)
    print(f"[INFO] Average speedup/ratio: {avg_ratio:.2f}x")
    print(f"[INFO] Total ternary time: {np.sum(ternary_times):.4f}s")
    print(f"[INFO] Total brute-force time: {np.sum(brute_force_times):.4f}s")


if __name__ == "__main__":
    main()
