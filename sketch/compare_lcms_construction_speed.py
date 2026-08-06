import argparse
import numpy as np
import os
import json
import datetime
import time
from multiprocessing import Pool

from utils.utils import calculate_cumulative_sums, get_query_counts, get_prediction_scores
from utils.sketch_utils import (
    compare_optimization_methods,
    derive_seed,
    evaluate_weighted_error_with_cutoff,
)
from utils.plot_utils import (
    plot_weighted_error_comparison,
    plot_time_comparison,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SAVE_DIR = os.path.join(SCRIPT_DIR, "results")

_VALIDATION_WORKER_CTX = {}
_TEST_CUTOFF_WORKER_CTX = {}


def _init_validation_worker(
    y_valid_sorted,
    y_valid_cumsum,
    y_valid_squared_cumsum,
    ratio_min,
    ratio_max,
    ratio_steps,
    n_hashes_list,
    seed,
):
    global _VALIDATION_WORKER_CTX
    _VALIDATION_WORKER_CTX = {
        "y_valid_sorted": y_valid_sorted,
        "y_valid_cumsum": y_valid_cumsum,
        "y_valid_squared_cumsum": y_valid_squared_cumsum,
        "ratio_min": ratio_min,
        "ratio_max": ratio_max,
        "ratio_steps": ratio_steps,
        "n_hashes_list": n_hashes_list,
        "seed": seed,
    }


def _init_test_cutoff_worker(y_test_sorted, y_test_sum, seed):
    global _TEST_CUTOFF_WORKER_CTX
    _TEST_CUTOFF_WORKER_CTX = {
        "y_test_sorted": y_test_sorted,
        "y_test_sum": y_test_sum,
        "seed": seed,
    }


def _run_compare_task(task):
    idx, space = task
    ctx = _VALIDATION_WORKER_CTX

    # Keep backward-compatible shape with a placeholder best_n_hash=1.
    weighted_error_ternary, weighted_error_brute_force, t_t, t_bf, b_t, p_bf = compare_optimization_methods(
        space,
        ctx["y_valid_sorted"],
        ctx["y_valid_cumsum"],
        ctx["y_valid_squared_cumsum"],
        ctx["ratio_min"],
        ctx["ratio_max"],
        ctx["ratio_steps"],
        ctx["n_hashes_list"],
        random_seed=derive_seed(ctx["seed"], 0, idx),
    )

    return idx, (
        weighted_error_ternary,
        weighted_error_brute_force,
        t_t,
        t_bf,
        b_t,
        1,
        p_bf,
    )


def _run_test_cutoff_task(task):
    idx, args = task
    ctx = _TEST_CUTOFF_WORKER_CTX
    space, b_cutoff, n_hash = args

    weighted_error = evaluate_weighted_error_with_cutoff(
        ctx["y_test_sorted"],
        ctx["y_test_sum"],
        space,
        b_cutoff,
        n_hash,
        random_seed=derive_seed(ctx["seed"], 1, idx),
    )
    return idx, weighted_error


def run_pool_with_progress(pool, worker_fn, args_list, phase_name):
    total = len(args_list)
    if total == 0:
        return []

    indexed_tasks = [(i, args) for i, args in enumerate(args_list)]
    ordered_results = [None] * total
    completed = 0
    start_time = time.time()
    report_every = max(1, total // 20)
    n_workers = max(1, getattr(pool, "_processes", 1))
    chunksize = max(1, total // (n_workers * 8))

    for idx, result in pool.imap_unordered(worker_fn, indexed_tasks, chunksize=chunksize):
        ordered_results[idx] = result
        completed += 1
        if completed == 1 or completed % report_every == 0 or completed == total:
            elapsed = time.time() - start_time
            progress = (completed / total) * 100.0
            print(
                f"[INFO][{phase_name}] {completed}/{total} "
                f"({progress:.1f}%) elapsed={elapsed:.1f}s"
            )

    return ordered_results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate prediction-based sketch with theoretical comparison"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        help="Base directory to save the results",
        default=DEFAULT_SAVE_DIR,
    )
    parser.add_argument(
        "--valid_data", type=str, help="path to validation data", required=True
    )
    parser.add_argument(
        "--test_data", type=str, help="path to testing data", required=True
    )
    parser.add_argument(
        "--valid_score",
        type=str,
        help="path to scores for validation data",
        required=False,
    )
    parser.add_argument(
        "--test_score", type=str, help="path to scores for testing data", required=False
    )
    parser.add_argument(
        "--space_ratio_min", type=float, help="Minimum space ratio", required=True
    )
    parser.add_argument(
        "--space_ratio_max", type=float, help="Maximum space ratio", required=True
    )
    parser.add_argument(
        "--space_steps",
        type=int,
        help="Number of steps for space iteration",
        required=True,
    )
    parser.add_argument(
        "--ratio_min",
        type=float,
        help="Minimum ratio for brute-force search",
        required=True,
    )
    parser.add_argument(
        "--ratio_max",
        type=float,
        help="Maximum ratio for brute-force search",
        required=True,
    )
    parser.add_argument(
        "--ratio_steps",
        type=int,
        help="Number of ratio steps for brute-force search",
        required=True,
    )
    parser.add_argument(
        "--n_hashes_list", type=int, nargs="*", help="number of hashes", required=True
    )
    parser.add_argument(
        "--n_workers", type=int, default=1, help="Number of worker processes"
    )
    parser.add_argument("--prediction", action="store_true", default=False)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for CMS simulation",
    )

    args = parser.parse_args()
    print(f"[INFO] Random seed: {args.seed}")

    if args.prediction and not (args.valid_score and args.test_score):
        raise ValueError("--prediction requires both --valid_score and --test_score")

    # Load counts only (queries are not used in this script).
    y_valid = get_query_counts(args.valid_data)
    y_test = get_query_counts(args.test_data)

    if args.prediction:
        score_valid = get_prediction_scores(args.valid_score)
        score_test = get_prediction_scores(args.test_score)
        if len(score_valid) != len(y_valid):
            raise ValueError(
                f"Validation score length ({len(score_valid)}) "
                f"must match validation counts length ({len(y_valid)})"
            )
        if len(score_test) != len(y_test):
            raise ValueError(
                f"Test score length ({len(score_test)}) "
                f"must match test counts length ({len(y_test)})"
            )

    # Prepare data sorted by prediction score

    if args.prediction:
        sort_indices = np.argsort(score_valid)[::-1]
        y_valid_sorted = y_valid[sort_indices]
        y_test_sorted_by_score = y_test[np.argsort(score_test)[::-1]]
    else:
        y_valid_sorted = np.sort(y_valid)[::-1]
        y_test_sorted = np.sort(y_test)[::-1]

    # Cumulative sums for score-sorted data
    start_calc = time.time()
    y_valid_cumsum, y_valid_squared_cumsum = calculate_cumulative_sums(y_valid_sorted)
    end_calc = time.time()
    cumulative_sum_time = end_calc - start_calc
    print(f"[INFO] calculate_cumulative_sums took: {cumulative_sum_time:.6f} seconds")

    n_unique_valid = len(y_valid_sorted)
    space_ratios = np.linspace(
        args.space_ratio_min, args.space_ratio_max, args.space_steps
    )
    spaces = [max(1, int(r * n_unique_valid)) for r in space_ratios]

    # --- Validation Phase ---
    print(f"[INFO] Starting validation phase with {args.n_workers} workers")
    with Pool(
        args.n_workers,
        initializer=_init_validation_worker,
        initargs=(
            y_valid_sorted,
            y_valid_cumsum,
            y_valid_squared_cumsum,
            args.ratio_min,
            args.ratio_max,
            args.ratio_steps,
            tuple(args.n_hashes_list),
            args.seed,
        ),
    ) as pool:
        results_valid = run_pool_with_progress(
            pool,
            _run_compare_task,
            spaces,
            "Validation",
        )

    (
        valid_weighted_errors_ternary,
        valid_weighted_errors_brute_force,
        ternary_search_times,
        brute_force_times,
        best_b_cutoffs_ternary,
        best_n_hashes_ternary,
        best_params_brute_force_list,
    ) = zip(*results_valid)

    # Keep plotting behavior unchanged: use ternary-search + cumulative-sum time.
    ternary_times = [t + cumulative_sum_time for t in ternary_search_times]

    # Extract best parameters for brute-force search for each space
    best_b_cutoffs_brute_force = [p.get("b_cutoff") for p in best_params_brute_force_list]
    best_n_hashes_brute_force = [p.get("n_hash") for p in best_params_brute_force_list]

    print("[INFO] Validation phase completed")

    # --- Testing Phase ---
    print("[INFO] Starting testing phase")
    n_unique_test = len(y_test)
    spaces_test = [max(1, int(r * n_unique_test)) for r in space_ratios]

    # Helper to create cutoff arguments for testing (via valid->test ratio transfer).
    def get_test_args(b_cutoff_list, n_hashes_list):
        b_cutoffs_test = []
        for b_cutoff in b_cutoff_list:
            if b_cutoff is None or b_cutoff < 0 or n_unique_valid <= 0:
                ratio = 1.0
            else:
                ratio = float(b_cutoff) / float(n_unique_valid)
            ratio = float(np.clip(ratio, 0.0, 1.0))
            b_cutoff_test = int(np.floor(ratio * n_unique_test))
            b_cutoffs_test.append(min(max(b_cutoff_test, 0), n_unique_test))

        return [
            (space, b_cutoff_test, n_hash)
            for space, b_cutoff_test, n_hash in zip(
                spaces_test, b_cutoffs_test, n_hashes_list
            )
        ]

    if args.prediction:
        y_test_sorted_eval = y_test_sorted_by_score
    else:
        y_test_sorted_eval = y_test_sorted

    y_test_sum = float(np.sum(y_test_sorted_eval))

    with Pool(
        args.n_workers,
        initializer=_init_test_cutoff_worker,
        initargs=(y_test_sorted_eval, y_test_sum, args.seed),
    ) as pool:
        # Evaluate test data using best brute-force parameters.
        test_results_brute_force = run_pool_with_progress(
            pool,
            _run_test_cutoff_task,
            get_test_args(best_b_cutoffs_brute_force, best_n_hashes_brute_force),
            "Testing (Brute-force Params)",
        )
        test_weighted_errors_brute_force = test_results_brute_force

        # Evaluate test data using best ternary search parameters.
        test_results_ternary = run_pool_with_progress(
            pool,
            _run_test_cutoff_task,
            get_test_args(best_b_cutoffs_ternary, best_n_hashes_ternary),
            "Testing (Ternary Params)",
        )
        test_weighted_errors_ternary = test_results_ternary

    print("[INFO] Testing phase completed")

    # --- Saving and Plotting ---
    # Create a timestamped directory
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(args.save_dir, timestamp)
    os.makedirs(results_dir, exist_ok=True)

    # Save experiment configuration
    config_path = os.path.join(results_dir, "experiment_config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=4)

    # Save data
    np.savez(
        os.path.join(results_dir, "accuracy.npz"),
        spaces=spaces,
        spaces_test=spaces_test,
        valid_weighted_errors_ternary=valid_weighted_errors_ternary,
        valid_weighted_errors_brute_force=valid_weighted_errors_brute_force,
        test_weighted_errors_ternary=test_weighted_errors_ternary,
        test_weighted_errors_brute_force=test_weighted_errors_brute_force,
        best_n_hashes_ternary=best_n_hashes_ternary,
        best_n_hashes_brute_force=best_n_hashes_brute_force,
    )
    np.savez(
        os.path.join(results_dir, "time.npz"),
        spaces=spaces,
        brute_force_times=brute_force_times,
        ternary_search_times=ternary_search_times,
        cumulative_sum_times=np.full(len(spaces), cumulative_sum_time, dtype=float),
        cumulative_sum_time=cumulative_sum_time,
        ternary_times=ternary_times,
    )

    # Plot 1: Validation weighted error comparison
    plot_weighted_error_comparison(
        spaces,
        valid_weighted_errors_ternary,
        valid_weighted_errors_brute_force,
        os.path.join(results_dir, "valid_weighted_error.pdf"),
        ternary_label="Validation Weighted Error (Ternary)",
        brute_force_label="Validation Weighted Error (Brute-force)",
        ylabel="Minimum Weighted Error",
    )

    # Plot 2: Test weighted error comparison
    plot_weighted_error_comparison(
        spaces_test,
        test_weighted_errors_ternary,
        test_weighted_errors_brute_force,
        os.path.join(results_dir, "test_weighted_error.pdf"),
        ternary_label="Ternary Search",
        brute_force_label="Brute-force Search",
        ylabel="Weighted Error",
    )

    # Plot 3: Time comparison
    plot_time_comparison(
        spaces,
        ternary_times,
        brute_force_times,
        os.path.join(results_dir, "time.pdf"),
    )

    print(f"[INFO] Saved results and plots in: {results_dir}")


if __name__ == "__main__":
    main()
