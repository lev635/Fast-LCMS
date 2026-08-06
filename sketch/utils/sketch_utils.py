import time
from itertools import repeat

import numpy as np


UINT64_MASK = (1 << 64) - 1


def derive_seed(base_seed, *parts):
    if base_seed is None:
        return None

    seed = int(base_seed) & UINT64_MASK
    for part in parts:
        part_val = int(part) & UINT64_MASK
        seed ^= (part_val + 0x9E3779B97F4A7C15 + ((seed << 6) & UINT64_MASK) + (seed >> 2))
        seed &= UINT64_MASK
    return seed


def count_min(y, n_buckets, n_hash, random_seed=None):
    """Simulate Count-Min Sketch and return weighted estimation error."""
    if len(y) == 0 or n_buckets == 0:
        return 0

    rng = np.random.default_rng(random_seed)
    y_buckets_all = rng.integers(0, n_buckets, size=(n_hash, len(y)))
    counts_all = np.zeros((n_hash, n_buckets))

    for hash_index in range(n_hash):
        np.add.at(counts_all[hash_index], y_buckets_all[hash_index], y)

    estimates_all = counts_all[np.arange(n_hash)[:, None], y_buckets_all]
    y_est = np.min(estimates_all, axis=0)

    return np.sum(np.abs(y - y_est) * y)


def estimate_expected_weighted_error(
    y_cumsum,
    y_squared_cumsum,
    total_space,
    unique_cutoff,
):
    """Theoretical expected weighted_error from cumulative count statistics."""
    if total_space - unique_cutoff <= 0:
        return float("inf")
    if y_cumsum[-1] == 0:
        return 0.0

    sketch_count_sum = y_cumsum[-1] - y_cumsum[unique_cutoff]
    sketch_squared_count_sum = y_squared_cumsum[-1] - y_squared_cumsum[unique_cutoff]
    weighted_error = np.power(sketch_count_sum, 2) - sketch_squared_count_sum
    weighted_error /= y_cumsum[-1] * (total_space - unique_cutoff)
    return weighted_error


def _find_best_cutoff_ternary(objective_fn, min_val, max_val):
    """General ternary search for optimal cutoff."""
    left, right = min_val, max_val
    for _ in range(40):
        if right - left < 3:
            break
        left_probe = left + (right - left) // 3
        right_probe = right - (right - left) // 3
        if objective_fn(left_probe) < objective_fn(right_probe):
            right = right_probe
        else:
            left = left_probe

    min_weighted_error, best_b = float("inf"), -1
    for cutoff in range(left, right + 1):
        cur_weighted_error = objective_fn(cutoff)
        if cur_weighted_error < min_weighted_error:
            min_weighted_error, best_b = cur_weighted_error, cutoff
    return best_b, min_weighted_error


def _generate_parameter_grid(ratio_min, ratio_max, ratio_steps, n_hashes_list):
    """Generate grid for brute-force search."""
    ratios = np.linspace(ratio_min, ratio_max, ratio_steps)
    return [(n_hash, ratio) for n_hash in n_hashes_list for ratio in ratios]


def _select_best_params_from_results(results):
    """Select best result from brute-force results."""
    if not results:
        return float("inf"), {}
    weighted_errors, param_dicts = zip(*results)
    best_index = int(np.argmin(weighted_errors))
    return weighted_errors[best_index], param_dicts[best_index]


def search_optimal_params_ternary(space, y_cumsum, y_squared_cumsum):
    """Find best cutoff by ternary search under CMS theory."""
    start = time.time()
    best_b, weighted_error = _find_best_cutoff_ternary(
        lambda cutoff: estimate_expected_weighted_error(
            y_cumsum,
            y_squared_cumsum,
            space,
            cutoff,
        ),
        0,
        space - 1,
    )
    return weighted_error, time.time() - start, best_b


def evaluate_params_brute_force_unit(
    y_sorted, space, y_sum_val, n_hash, ratio, random_seed=None
):
    """Single unit for brute-force parallel execution under CMS."""
    b_cutoff = int(np.floor(space * ratio))
    if b_cutoff >= space or b_cutoff >= len(y_sorted):
        return float("inf"), {}

    n_sketch_buckets = space - b_cutoff
    if n_sketch_buckets < n_hash:
        return float("inf"), {}

    y_sketch = y_sorted[b_cutoff:]
    weighted_error_sim = count_min(
        y_sketch,
        n_sketch_buckets // n_hash,
        n_hash,
        random_seed=random_seed,
    )
    return weighted_error_sim / y_sum_val, {"b_cutoff": b_cutoff, "n_hash": n_hash}


def evaluate_weighted_error_with_cutoff(
    y_sorted,
    y_sum,
    space,
    b_cutoff,
    n_hash,
    random_seed=None,
):
    """Evaluate normalized CMS weighted_error for explicitly specified cutoff/hash."""
    if y_sum == 0:
        return 0.0

    if b_cutoff >= space or b_cutoff >= len(y_sorted):
        return float("inf")

    n_sketch_buckets = space - b_cutoff
    if n_sketch_buckets <= 0:
        return float("inf")

    y_sketch = y_sorted[b_cutoff:]
    weighted_error_rh = count_min(
        y_sketch,
        n_sketch_buckets // n_hash,
        n_hash,
        random_seed=random_seed,
    )
    return weighted_error_rh / y_sum


def search_optimal_params_brute_force(
    space,
    y_sorted,
    y_sum_val,
    ratio_min,
    ratio_max,
    ratio_steps,
    n_hashes_list,
    random_seed=None,
):
    """Brute-force search of cutoff/hash parameters under CMS simulation."""
    start = time.time()
    params = _generate_parameter_grid(ratio_min, ratio_max, ratio_steps, n_hashes_list)
    if random_seed is None:
        param_seeds = [None] * len(params)
    else:
        param_seeds = [derive_seed(random_seed, idx) for idx in range(len(params))]

    starmap_args = zip(
        repeat(y_sorted),
        repeat(space),
        repeat(y_sum_val),
        [param[0] for param in params],
        [param[1] for param in params],
        param_seeds,
    )

    results = [evaluate_params_brute_force_unit(*arg) for arg in starmap_args]
    weighted_error, best_params = _select_best_params_from_results(results)
    return weighted_error, time.time() - start, best_params


def compare_optimization_methods(
    space,
    y_sorted,
    y_cumsum,
    y_squared_cumsum,
    ratio_min,
    ratio_max,
    ratio_steps,
    n_hashes_list,
    random_seed=None,
):
    """Compare CMS-ternary and CMS-brute-force optimization methods."""
    weighted_error_ternary, time_ternary, best_cutoff_ternary = search_optimal_params_ternary(
        space, y_cumsum, y_squared_cumsum
    )
    weighted_error_brute_force, time_brute_force, best_params_brute_force = (
        search_optimal_params_brute_force(
            space,
            y_sorted,
            y_cumsum[-1],
            ratio_min,
            ratio_max,
            ratio_steps,
            n_hashes_list,
            random_seed=random_seed,
        )
    )

    return (
        weighted_error_ternary,
        weighted_error_brute_force,
        time_ternary,
        time_brute_force,
        best_cutoff_ternary,
        best_params_brute_force,
    )
