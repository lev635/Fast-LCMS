import argparse
import os
import numpy as np
import json
import datetime

from multiprocessing import Pool
from utils.plot_utils import (
    load_grouped_results,
    plot_per_space,
)
from utils.utils import get_query_data, get_prediction_scores
from utils.sketch_utils import derive_seed, evaluate_params_brute_force_unit

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SAVE_DIR = os.path.join(SCRIPT_DIR, "results", "unique_buckets_ratio")


def main():
    parser = argparse.ArgumentParser(
        description="Learned Count-Min Sketch: Unique Buckets Ratio vs Weighted Error"
    )
    parser.add_argument("--data", type=str, help="input .npy/npz data", required=True)
    parser.add_argument(
        "--prediction", type=str, help="input prediction .npy/npz file", default=None
    )
    parser.add_argument(
        "--space_min", type=float, help="Minimum space ratio to N", required=True
    )
    parser.add_argument(
        "--space_max", type=float, help="Maximum space ratio to N", required=True
    )
    parser.add_argument(
        "--space_steps", type=int, help="Number of space steps", required=True
    )
    parser.add_argument(
        "--ratio_min", type=float, default=0.0, help="Minimum Unique Buckets ratio"
    )
    parser.add_argument(
        "--ratio_max", type=float, default=1.0, help="Maximum Unique Buckets ratio"
    )
    parser.add_argument(
        "--ratio_steps",
        type=int,
        default=11,
        help="Number of steps for ratio iteration",
    )
    parser.add_argument(
        "--n_hashes_list",
        type=int,
        nargs="+",
        help="List of number of hashes",
        required=True,
    )
    parser.add_argument(
        "--n_workers", type=int, default=1, help="Number of worker processes"
    )
    parser.add_argument(
        "--n_simulations",
        type=int,
        default=1,
        help="Number of simulation trials per parameter to average",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=DEFAULT_SAVE_DIR,
        help="base directory to save the figures",
    )
    parser.add_argument(
        "--fig_ext",
        type=str,
        default="pdf",
        choices=["pdf", "png"],
        help="Output image format",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for CMS simulation",
    )

    args = parser.parse_args()
    if args.n_simulations < 1:
        raise ValueError("--n_simulations must be >= 1")

    model_type = "general_model" if args.prediction else "ideal_model"
    save_base_dir = args.save_dir
    print(f"[INFO] Evaluation mode: {model_type}")
    print(f"[INFO] Random seed: {args.seed}")

    # Load data
    _, y = get_query_data(args.data)
    y_sum = np.sum(y)
    n_unique = len(y)

    # Sort data based on prediction or ground truth
    if args.prediction:
        print(f"[INFO] Loading prediction from {args.prediction}")
        preds = get_prediction_scores(args.prediction)
        if len(preds) != len(y):
            raise ValueError(
                f"Prediction length ({len(preds)}) must match "
                f"data length ({len(y)})"
            )
        sorted_indices = np.argsort(preds)[::-1]
        y_ordered = y[sorted_indices]
    else:
        y_ordered = np.sort(y)[::-1]

    # Create a timestamped directory
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(save_base_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)

    # Save experiment configuration
    config_path = os.path.join(output_dir, "experiment_config.json")
    config = vars(args).copy()
    config["model_type"] = model_type
    config["output_base_dir"] = save_base_dir
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

    space_ratios = np.linspace(args.space_min, args.space_max, args.space_steps)
    ratios = np.linspace(args.ratio_min, args.ratio_max, args.ratio_steps)

    results_by_space = {}

    for space_ratio in space_ratios:
        space = int(space_ratio * n_unique)
        if space <= 0:
            continue

        print(f"[INFO] Evaluating space_ratio={space_ratio:.4f} (space={space})")

        space_results = {}
        for n_hash in args.n_hashes_list:
            starmap_args = []
            for ratio_index, ratio in enumerate(ratios):
                for simulation_index in range(args.n_simulations):
                    run_seed = derive_seed(
                        args.seed,
                        space,
                        n_hash,
                        ratio_index,
                        simulation_index,
                    )
                    starmap_args.append(
                        (y_ordered, space, y_sum, n_hash, ratio, run_seed)
                    )

            with Pool(args.n_workers) as pool:
                results = pool.starmap(evaluate_params_brute_force_unit, starmap_args)

            valid_ratios = []
            weighted_errors = []
            for i, ratio in enumerate(ratios):
                chunk_start = i * args.n_simulations
                chunk_end = chunk_start + args.n_simulations
                ratio_results = results[chunk_start:chunk_end]
                ratio_weighted_errors = [
                    weighted_error_val
                    for weighted_error_val, _ in ratio_results
                    if weighted_error_val != float("inf")
                ]
                if ratio_weighted_errors:
                    valid_ratios.append(ratio)
                    weighted_errors.append(float(np.mean(ratio_weighted_errors)))

            if weighted_errors:
                space_results[str(n_hash)] = {
                    "ratios": np.array(valid_ratios),
                    "weighted_errors": np.array(weighted_errors),
                }

        if space_results:
            results_by_space[f"{space_ratio:.4f}"] = space_results

    # Save all results to a single .npz file
    data_save_path = os.path.join(output_dir, "results_data.npz")
    # Flatten the results for np.savez
    flattened_results = {}
    for space_ratio_key, space_data in results_by_space.items():
        for n_hash, result_data in space_data.items():
            flattened_results[f"space_{space_ratio_key}_nhash_{n_hash}_ratios"] = (
                result_data["ratios"]
            )
            flattened_results[f"space_{space_ratio_key}_nhash_{n_hash}_weighted_errors"] = (
                result_data["weighted_errors"]
            )

    np.savez(data_save_path, **flattened_results)
    print(f"[INFO] Saved results data: {data_save_path}")

    grouped, file_labels, axis_mode = load_grouped_results(
        data_save_path, n_unique=None
    )
    if not grouped:
        raise ValueError(f"No plottable entries found in: {data_save_path}")

    plot_per_space(
        grouped,
        file_labels,
        output_dir,
        args.fig_ext,
        axis_mode,
        with_theory=False,
        theory_inputs=None,
        collect_summary=False,
    )
    print(f"[INFO] Saved plots to: {output_dir}")


if __name__ == "__main__":
    main()
