# Fast-LCMS

Implementation of Fast-LCMS for efficient parameter optimization in Learned Count-Min Sketch (LCMS).

## Abstract
The Learned Count-Min Sketch (LCMS) is a learned data structure that estimates element frequencies in a multiset and has been experimentally shown to outperform classical data structures in the capacity-accuracy trade-off.
However, its performance depends heavily on parameter selection.
Because systematic optimization has not been adequately discussed, previous approaches relied on inefficient brute-force methods.
In this study, we propose a method to rapidly optimize the parameters of the original LCMS.
We experimentally confirmed that when the machine learning model performs well enough, using a single hash function is sufficient to optimize the weighted error metric.
Based on this, we introduce a ternary search approach to efficiently find the optimal proportion of Unique Buckets.
Our method achieves the same performance as brute-force approaches while speeding up parameter optimization by $216$ - $729$ times when the machine learning model's performance is sufficient.
Furthermore, even when the model's performance is suboptimal, our approach still determines appropriate parameters $221$ - $740$ times faster than the brute-force approach.

## Environment

- Python: `3.11.x`
- Package manager: [`uv`](https://docs.astral.sh/uv/)
- Deep learning: `torch==2.1.2` (CUDA 12.1 wheel configured in `pyproject.toml`)

## Setup

```bash
git clone https://github.com/lev635/Fast-LCMS.git
cd Fast-LCMS

uv venv
uv sync
source .venv/bin/activate
```

## Data Preparation

### AOL

```bash
./preprocessing/datafetch/aol/run_download_data.sh
./preprocessing/datafetch/aol/run_extract_data.sh
```

### Wikipedia (example: 2020-01-01)

```bash
./preprocessing/datafetch/wikipedia/run_download_pageviews.sh 2020 01 01
python preprocessing/datafetch/wikipedia/convert_to_npz.py --year_month 2020-01
```

### Google Ngram

```bash
./preprocessing/datafetch/google/run_download_data.sh
./preprocessing/datafetch/google/run_unify_data.sh
python preprocessing/datafetch/google/aggregate_ngram.py
```

## Train and Evaluate Frequency Predictors

### AOL

```bash
./preprocessing/train/aol/run_train.sh 42 true
./preprocessing/train/aol/run_eval.sh models/aol/checkpoints/<MODEL_NAME>/best_model_epoch_<N>.pth 42 true
```

### Wikipedia

```bash
./preprocessing/train/wikipedia/run_train.sh 20200101 2020-01 42 true
./preprocessing/train/wikipedia/run_eval.sh models/wikipedia/checkpoints/<MODEL_NAME>/best_model.pth all 2020-01 42 true
```

### Google Ngram

```bash
./preprocessing/train/google/run_train.sh 2019 42 standard stratified true
./preprocessing/train/google/run_eval.sh models/google_ngram/checkpoints/<MODEL_NAME>/best_model.pth 2019 42 true
```

## LCMS Experiments

### 1. Weighted error over hash count and Unique Bucket ratio (Fig. 1)

Ideal model setting:

```bash
./sketch/run_evaluate_lcms_error_sweep.sh /path/to/data.npz
```

### 2. Proposed method vs. brute-force method (Fig. 2, Fig. 3)

Ideal model setting:

```bash
./sketch/run_compare_lcms_construction_speed.sh /path/to/valid_data.npz /path/to/test_data.npz
```

General model setting:

```bash
./sketch/run_compare_lcms_construction_speed.sh /path/to/valid_data.npz /path/to/test_data.npz /path/to/valid_score.npz /path/to/test_score.npz
```

## Optional: Regenerate Figures from Experiment Results

```bash
# For Fig. 1-style plots
./sketch/analyse/lcms_error/run_analysis.sh sketch/results/lcms_error/ideal_model/<TIMESTAMP>

# For Fig. 2/3-style analysis and plots
./sketch/analyse/lcms_construction_speed/run_analysis.sh sketch/results/lcms_construction_speed/general_model/<TIMESTAMP> all
```

## Acknowledgements and Attribution

This project includes code adapted from `chenyuhsu/learnedsketch`, with substantial modifications and improvements.

- Source repository: https://github.com/chenyuhsu/learnedsketch
- License: MIT (https://github.com/chenyuhsu/learnedsketch/blob/master/LICENSE)
- Dataset setting: benchmark setup following `learnedsketch` (AOL Query Log)

We gratefully acknowledge their implementation and experimental setup as an important foundation for this work.
