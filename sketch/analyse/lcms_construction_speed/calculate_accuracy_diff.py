import numpy as np
import os
import argparse


def summarize_split(name, spaces, ternary_weighted_errors, brute_force_weighted_errors):
    print(f"[INFO] {name} weighted_error comparison")
    print("-" * 86)
    print(
        f"{'Space':>10} | {'Ternary':>12} | {'Brute Force':>12} | {'Diff (T-BF)':>12} | {'Diff %':>12}"
    )
    print("-" * 86)

    diff_pcts = []
    for s, weighted_error_ternary, weighted_error_brute_force in zip(
        spaces,
        ternary_weighted_errors,
        brute_force_weighted_errors,
    ):
        diff = weighted_error_ternary - weighted_error_brute_force
        if weighted_error_brute_force != 0:
            diff_pct = (diff / weighted_error_brute_force) * 100.0
        else:
            diff_pct = float("inf")
        diff_pcts.append(diff_pct)
        print(
            f"{int(s):10d} | {weighted_error_ternary:12.6f} | {weighted_error_brute_force:12.6f} | {diff:12.6f} | {diff_pct:11.2f}%"
        )

    print("-" * 86)
    print(f"[INFO] Average diff % (vs BF): {np.mean(diff_pcts):.2f}%")
    print(f"[INFO] Mean ternary weighted_error: {np.mean(ternary_weighted_errors):.6f}")
    print(f"[INFO] Mean brute-force weighted_error: {np.mean(brute_force_weighted_errors):.6f}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Analyze accuracy.npz (ternary vs brute force)."
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Directory containing accuracy.npz",
    )
    args = parser.parse_args()

    file_path = os.path.join(args.results_dir, "accuracy.npz")

    if not os.path.exists(file_path):
        print(f"[ERROR] File not found: {file_path}")
        return

    data = np.load(file_path)

    spaces = np.array(data["spaces"], dtype=int)
    spaces_test = np.array(data["spaces_test"], dtype=int)
    valid_weighted_errors_ternary = np.array(data["valid_weighted_errors_ternary"], dtype=float)
    valid_weighted_errors_brute_force = np.array(data["valid_weighted_errors_brute_force"], dtype=float)
    test_weighted_errors_ternary = np.array(data["test_weighted_errors_ternary"], dtype=float)
    test_weighted_errors_brute_force = np.array(data["test_weighted_errors_brute_force"], dtype=float)

    print(f"[INFO] Analysis target: {file_path}")
    print("=" * 86)
    summarize_split(
        "Validation",
        spaces,
        valid_weighted_errors_ternary,
        valid_weighted_errors_brute_force,
    )
    summarize_split(
        "Test",
        spaces_test,
        test_weighted_errors_ternary,
        test_weighted_errors_brute_force,
    )


if __name__ == "__main__":
    main()
