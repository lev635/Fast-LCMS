import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import os
import re
from collections import defaultdict
from typing import Dict, Optional, Tuple

COLOR_CYCLE = ["#FF4B00", "#005AFF", "#03AF7A", "#4DC4FF"]
MARKER_CYCLE = ["o", "s", "^", "D", "v", "P", "X", "*"]
LINE_ALPHA_MAIN = 0.68

KEY_PATTERN_D1 = re.compile(
    r"^space_(?P<space_value>\d+(?:\.\d+)?)_nhash_(?P<n_hash>\d+)_(?P<kind>ratios|weighted_errors)$"
)

plt.rcParams.update(
    {
        "font.size": 28,
        "axes.titlesize": 36,
        "axes.labelsize": 32,
        "xtick.labelsize": 28,
        "ytick.labelsize": 28,
        "legend.fontsize": 32,
    }
)


def _set_xaxis_sigfig2():
    ax = plt.gca()
    formatter = ScalarFormatter(useMathText=False)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))
    ax.xaxis.set_major_formatter(formatter)

def plot_weighted_error_comparison(
    spaces,
    weighted_errors_ternary,
    weighted_errors_brute_force,
    save_path,
    ternary_label="Ternary Search",
    brute_force_label="Brute-force Search",
    ylabel="Weighted Error",
):
    """Plots the weighted error comparison."""
    spaces_arr = np.asarray(spaces, dtype=float)
    weighted_errors_ternary_arr = np.asarray(weighted_errors_ternary, dtype=float)
    weighted_errors_brute_force_arr = np.asarray(weighted_errors_brute_force, dtype=float)
    y_all = np.concatenate([weighted_errors_ternary_arr, weighted_errors_brute_force_arr])
    finite_positive = np.isfinite(y_all) & (y_all > 0)
    if not np.any(finite_positive):
        raise ValueError("Weighted error values must include at least one positive finite value")
    y_positive = y_all[finite_positive]

    plt.figure(figsize=(10, 6))
    plt.plot(
        spaces_arr,
        weighted_errors_brute_force_arr,
        marker="x",
        linestyle="--",
        label=brute_force_label,
        linewidth=2,
        color="#FF4B00",
        alpha=LINE_ALPHA_MAIN,
    )
    plt.plot(
        spaces_arr,
        weighted_errors_ternary_arr,
        marker="o",
        linestyle="-",
        label=ternary_label,
        linewidth=2,
        color="#005AFF",
        alpha=LINE_ALPHA_MAIN,
    )
    plt.xlabel("B")
    plt.ylabel(ylabel)
    plt.xlim(float(np.min(spaces_arr)), float(np.max(spaces_arr)))
    plt.yscale("log")
    y_min = float(np.min(y_positive))
    y_max = float(np.max(y_positive))
    if np.isclose(y_min, y_max):
        y_min *= 0.9
        y_max *= 1.1
    plt.ylim(y_min, y_max)
    _set_xaxis_sigfig2()
    plt.margins(x=0.0, y=0.0)
    plt.legend()
    plt.grid(True, which="both", linestyle="--")
    plt.tight_layout(pad=0.2)
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0.02)
    plt.close()


def plot_time_comparison(
    spaces,
    times_ternary,
    times_brute_force,
    save_path,
    ternary_label="Ternary Search",
    brute_force_label="Brute-force Search",
):
    """Plots the execution time comparison."""
    spaces_arr = np.asarray(spaces, dtype=float)
    plt.figure(figsize=(10, 6))
    t_times = np.array(times_ternary, dtype=float)
    b_times = np.array(times_brute_force, dtype=float)
    eps = 1e-12
    t_times = np.where(t_times <= 0, eps, t_times)
    b_times = np.where(b_times <= 0, eps, b_times)

    plt.plot(
        spaces_arr,
        b_times,
        marker="x",
        linestyle="--",
        label=brute_force_label,
        linewidth=2,
        color="#FF4B00",
        alpha=LINE_ALPHA_MAIN,
    )
    plt.plot(
        spaces_arr,
        t_times,
        marker="o",
        linestyle="-",
        label=ternary_label,
        linewidth=2,
        color="#005AFF",
        alpha=LINE_ALPHA_MAIN,
    )
    plt.xlabel("B")
    plt.ylabel("Construction Time (s)")
    plt.xlim(0.0, float(np.max(spaces_arr)))
    plt.margins(x=0.0)
    plt.yscale("log")
    plt.legend()
    plt.grid(True, which="both", linestyle="--")
    plt.tight_layout(pad=0.2)
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0.02)
    plt.close()


def plot_unique_buckets_ratio_curves(
    series_list,
    title,
    save_path,
    xlabel="Unique Buckets Proportion",
    ylabel="Weighted Error",
    logy=False,
):
    """
    Plot multiple ratio-weighted_error curves with fixed color/marker cycles.

    series_list: list of dicts with keys:
      - x: x values
      - y: y values
      - label: legend label
      - linestyle: optional line style (default '-')
    """
    plt.figure(figsize=(10, 6))
    for i, series in enumerate(series_list):
        x = np.asarray(series["x"], dtype=float)
        y = np.asarray(series["y"], dtype=float)
        if x.size == 0 or y.size == 0:
            continue
        mask = np.isfinite(y) & (y > 0)
        if not np.any(mask):
            continue
        plt.plot(
            x[mask],
            y[mask],
            label=series["label"],
            linestyle=series.get("linestyle", "-"),
            linewidth=2,
            color=COLOR_CYCLE[i % len(COLOR_CYCLE)],
            marker=MARKER_CYCLE[i % len(MARKER_CYCLE)],
        )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xlim(0.0, 1.0)
    if logy:
        plt.yscale("log")
    else:
        plt.ylim(bottom=0.0)
    plt.margins(x=0.0, y=0.0)
    plt.grid(True, which="both" if logy else "major")
    plt.legend()
    plt.tight_layout(pad=0.2)
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0.02)
    plt.close()


def _space_from_key_value(
    raw_space_value: str, n_unique: Optional[int]
) -> Tuple[float, str]:
    if "." not in raw_space_value:
        return float(int(raw_space_value)), "space"

    space_ratio = float(raw_space_value)
    if n_unique is not None:
        return float(int(space_ratio * n_unique)), "space"
    return space_ratio, "space_ratio"


def load_grouped_results(npz_path: str, n_unique: Optional[int]):
    data = np.load(npz_path, allow_pickle=False)
    grouped = defaultdict(lambda: defaultdict(dict))
    file_labels = {}
    axis_mode = None

    for key in data.files:
        m = KEY_PATTERN_D1.match(key)
        if m is None:
            continue

        n_hash = int(m.group("n_hash"))

        raw_space_value = m.group("space_value")
        space_value, current_mode = _space_from_key_value(raw_space_value, n_unique)
        kind = m.group("kind")

        if axis_mode is None:
            axis_mode = current_mode
        elif axis_mode != current_mode:
            axis_mode = "space"

        if space_value not in file_labels:
            file_labels[space_value] = raw_space_value
        grouped[space_value][n_hash][kind] = np.asarray(data[key], dtype=float)

    return grouped, file_labels, axis_mode or "space"


def _axis_labels() -> Dict[str, str]:
    return {
        "value": "B/n",
        "summary_title": "Best Weighted Error vs Space",
        "summary_xlabel": "Space",
    }


def _format_space_value(space_value: float, axis_mode: str) -> str:
    if axis_mode == "space":
        return str(int(space_value))
    return f"{space_value:.2f}"


def _space_to_absolute(space_value: float, axis_mode: str, n_unique: int) -> int:
    if axis_mode == "space":
        return int(space_value)
    return int(np.floor(space_value * n_unique))


def compute_theory_curve(y_cumsum, y_squared_cumsum, space, ratios):
    from utils.sketch_utils import estimate_expected_weighted_error

    weighted_errors = []
    for ratio in ratios:
        b_cutoff = int(np.floor(space * float(ratio)))
        weighted_error = estimate_expected_weighted_error(
            y_cumsum,
            y_squared_cumsum,
            space,
            b_cutoff,
        )
        weighted_errors.append(float(weighted_error))
    return np.asarray(weighted_errors, dtype=float)


def plot_per_space(
    grouped,
    file_labels,
    output_dir: str,
    fig_ext: str,
    axis_mode: str,
    with_theory: bool,
    theory_inputs,
    collect_summary: bool = True,
):
    os.makedirs(output_dir, exist_ok=True)
    labels = _axis_labels()
    summary_sim = defaultdict(list)
    summary_theory = defaultdict(list)

    n_unique = (
        len(theory_inputs[0]) if with_theory and theory_inputs is not None else None
    )

    for space_value in sorted(grouped.keys()):
        curve_series = []
        plotted = False

        n_hash_values = sorted(grouped[space_value].keys(), reverse=True)
        for n_hash in n_hash_values:
            item = grouped[space_value][n_hash]
            if "ratios" not in item or "weighted_errors" not in item:
                continue

            ratios = np.asarray(item["ratios"], dtype=float)
            sim_weighted_errors = np.asarray(item["weighted_errors"], dtype=float)
            finite_sim = np.isfinite(sim_weighted_errors) & (sim_weighted_errors > 0)
            if np.any(finite_sim):
                curve_series.append(
                    {
                        "x": ratios[finite_sim],
                        "y": sim_weighted_errors[finite_sim],
                        "label": f"d={n_hash}" if not with_theory else f"d={n_hash} Sim",
                    }
                )
                if collect_summary:
                    summary_sim[n_hash].append(
                        (space_value, float(np.min(sim_weighted_errors[finite_sim])))
                    )
                plotted = True

            if (
                with_theory
                and n_hash == 1
                and theory_inputs is not None
                and n_unique is not None
            ):
                _, y_cumsum, y_squared_cumsum = theory_inputs
                space_abs = _space_to_absolute(space_value, axis_mode, n_unique)
                if space_abs > 0:
                    theory_weighted_errors = compute_theory_curve(
                        y_cumsum,
                        y_squared_cumsum,
                        space_abs,
                        ratios,
                    )
                    finite_theory = np.isfinite(theory_weighted_errors) & (theory_weighted_errors > 0)
                    if np.any(finite_theory):
                        curve_series.append(
                            {
                                "x": ratios[finite_theory],
                                "y": theory_weighted_errors[finite_theory],
                                "label": "d=1 Theory",
                                "linestyle": "--",
                            }
                        )
                        if collect_summary:
                            summary_theory[n_hash].append(
                                (space_value, float(np.min(theory_weighted_errors[finite_theory])))
                            )
                        plotted = True

        if not plotted:
            continue

        file_label = file_labels.get(space_value)
        if file_label is not None:
            filename_stem = f"space_{file_label}"
        else:
            filename_stem = f"space_{_format_space_value(space_value, axis_mode)}"
        if with_theory:
            filename_stem += "_with_theory"

        out_path = os.path.join(output_dir, f"{filename_stem}.{fig_ext}")
        plot_unique_buckets_ratio_curves(
            curve_series,
            f"{labels['value']}={_format_space_value(space_value, axis_mode)}",
            out_path,
            logy=True,
        )

    return summary_sim, summary_theory
