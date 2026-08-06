import numpy as np


def calculate_cumulative_sums(y):
    """Calculate cumulative sums and squared cumulative sums."""
    # Use float64 accumulators to avoid int64 overflow on large count values.
    y_float = np.asarray(y, dtype=np.float64)
    return np.concatenate(
        (np.array([0.0]), np.cumsum(y_float, dtype=np.float64))
    ), np.concatenate((np.array([0.0]), np.cumsum(y_float * y_float, dtype=np.float64)))


def get_query_data(data_path):
    data = np.load(data_path, allow_pickle=True)
    queries = data["queries"]
    counts = data["counts"]

    if len(queries) != len(counts):
        raise ValueError(
            f"queries/counts length mismatch in {data_path}: "
            f"{len(queries)} != {len(counts)}"
        )
    return queries, counts


def get_query_counts(data_path):
    """Load only count values from query dataset for faster evaluation."""
    data = np.load(data_path, allow_pickle=True)
    if "counts" not in data:
        raise ValueError(f"counts not found in {data_path}")
    return data["counts"]


def get_prediction_scores(prediction_path):
    data = np.load(prediction_path, allow_pickle=True)
    if prediction_path.endswith(".npz"):
        if "test_output" in data:
            preds = data["test_output"]
        else:
            # Use the first key if test_output is not found
            key = data.files[0]
            preds = data[key]
    else:
        preds = data
    return preds.flatten()
