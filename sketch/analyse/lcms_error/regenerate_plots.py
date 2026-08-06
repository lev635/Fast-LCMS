import argparse
import os
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from utils.plot_utils import load_grouped_results, plot_per_space


def regenerate_plots(results_dir: str, output_dir: str, fig_ext: str) -> bool:
    data_path = os.path.join(results_dir, "results_data.npz")
    if not os.path.exists(data_path):
        print(f"[ERROR] File not found: {data_path}")
        return False

    grouped, file_labels, axis_mode = load_grouped_results(data_path, n_unique=None)
    if not grouped:
        print(f"[ERROR] No plottable entries found in: {data_path}")
        return False

    plot_per_space(
        grouped,
        file_labels,
        output_dir,
        fig_ext,
        axis_mode,
        with_theory=False,
        theory_inputs=None,
        collect_summary=False,
    )

    print(f"[INFO] Re-generated plots in: {output_dir}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Re-generate LCMS error sweep plots from results_data.npz"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Directory containing results_data.npz",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save plots (default: results_dir)",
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
    output_dir = os.path.abspath(args.output_dir) if args.output_dir else results_dir

    if not os.path.isdir(results_dir):
        print(f"[ERROR] Directory not found: {results_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)
    regenerate_plots(results_dir, output_dir, args.fig_ext)


if __name__ == "__main__":
    main()
