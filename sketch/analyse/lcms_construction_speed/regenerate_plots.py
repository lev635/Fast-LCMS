import argparse
import os
import sys

import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from utils.plot_utils import plot_time_comparison, plot_weighted_error_comparison


def _load_ternary_times(data):
    if "ternary_times" in data.files:
        return np.asarray(data["ternary_times"], dtype=float)

    if "ternary_search_times" not in data.files:
        raise KeyError("time.npz must contain 'ternary_times' or 'ternary_search_times'")

    ternary_search_times = np.asarray(data["ternary_search_times"], dtype=float)

    if "cumulative_sum_times" in data.files:
        cumulative_sum_times = np.asarray(data["cumulative_sum_times"], dtype=float)
    elif "cumulative_sum_time" in data.files:
        cumulative_sum_time = float(np.asarray(data["cumulative_sum_time"]))
        cumulative_sum_times = np.full(
            len(ternary_search_times),
            cumulative_sum_time,
            dtype=float,
        )
    else:
        cumulative_sum_times = np.zeros(len(ternary_search_times), dtype=float)

    return ternary_search_times + cumulative_sum_times


def regenerate_accuracy_plots(results_dir, fig_ext):
    accuracy_path = os.path.join(results_dir, "accuracy.npz")
    if not os.path.exists(accuracy_path):
        print(f"[WARN] File not found. Skip accuracy plots: {accuracy_path}")
        return False

    data = np.load(accuracy_path)

    spaces = np.asarray(data["spaces"], dtype=int)
    spaces_test = np.asarray(data["spaces_test"], dtype=int)
    valid_weighted_errors_ternary = np.asarray(
        data["valid_weighted_errors_ternary"],
        dtype=float,
    )
    valid_weighted_errors_brute_force = np.asarray(
        data["valid_weighted_errors_brute_force"],
        dtype=float,
    )
    test_weighted_errors_ternary = np.asarray(
        data["test_weighted_errors_ternary"],
        dtype=float,
    )
    test_weighted_errors_brute_force = np.asarray(
        data["test_weighted_errors_brute_force"],
        dtype=float,
    )

    valid_plot_path = os.path.join(results_dir, f"valid_weighted_error.{fig_ext}")
    test_plot_path = os.path.join(results_dir, f"test_weighted_error.{fig_ext}")

    plot_weighted_error_comparison(
        spaces,
        valid_weighted_errors_ternary,
        valid_weighted_errors_brute_force,
        valid_plot_path,
        ternary_label="Validation Weighted Error (Ternary)",
        brute_force_label="Validation Weighted Error (Brute-force)",
        ylabel="Minimum Weighted Error",
    )

    plot_weighted_error_comparison(
        spaces_test,
        test_weighted_errors_ternary,
        test_weighted_errors_brute_force,
        test_plot_path,
        ternary_label="Ternary Search",
        brute_force_label="Brute-force Search",
        ylabel="Weighted Error",
    )

    print(f"[INFO] Re-generated plot: {valid_plot_path}")
    print(f"[INFO] Re-generated plot: {test_plot_path}")
    return True


def regenerate_time_plot(results_dir, fig_ext):
    time_path = os.path.join(results_dir, "time.npz")
    if not os.path.exists(time_path):
        print(f"[WARN] File not found. Skip time plot: {time_path}")
        return False

    data = np.load(time_path)

    spaces = np.asarray(data["spaces"], dtype=int)
    brute_force_times = np.asarray(data["brute_force_times"], dtype=float)
    ternary_times = _load_ternary_times(data)

    time_plot_path = os.path.join(results_dir, f"time.{fig_ext}")
    plot_time_comparison(
        spaces,
        ternary_times,
        brute_force_times,
        time_plot_path,
    )
    print(f"[INFO] Re-generated plot: {time_plot_path}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Re-generate plots from accuracy.npz and time.npz"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Directory containing analysis result .npz files",
    )
    parser.add_argument(
        "--fig_ext",
        type=str,
        default="pdf",
        choices=["pdf", "png"],
        help="Output image format",
    )
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    if not os.path.isdir(results_dir):
        print(f"[ERROR] Directory not found: {results_dir}")
        return

    print(f"[INFO] Re-plot target directory: {results_dir}")
    has_accuracy = regenerate_accuracy_plots(results_dir, args.fig_ext)
    has_time = regenerate_time_plot(results_dir, args.fig_ext)

    if not has_accuracy and not has_time:
        print(
            "[WARN] No plots were generated because both accuracy.npz and time.npz were missing."
        )


if __name__ == "__main__":
    main()
