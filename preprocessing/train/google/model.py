import os
import sys
import time
import datetime
import random
import shlex
import json
import atexit
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import glob
import pickle
import argparse
import matplotlib.pyplot as plt

# --- Optimization Settings ---
torch.backends.cudnn.benchmark = True

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))
DEFAULT_MODEL_ROOT = os.path.join(REPO_ROOT, "models", "google_ngram")


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def configure_reproducibility(seed, deterministic=True):
    set_global_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class WeightedMSELoss(nn.Module):
    def __init__(self):
        super(WeightedMSELoss, self).__init__()

    def forward(self, outputs, targets):
        # targets are log1p(counts), so exp(targets) is counts + 1
        weights = torch.exp(targets)
        # Normalize weights to keep loss scale stable
        weights = weights / weights.mean()
        loss = weights * (outputs - targets) ** 2
        return torch.mean(loss)


def keep_latest_files(path, n_keep):
    """Keep only the n_keep latest files in a directory."""

    def sorted_ls(path):
        mtime = lambda f: os.stat(os.path.join(path, f)).st_mtime
        pth_files = [f for f in os.listdir(path) if f.endswith(".pth") and "epoch" in f]
        return list(sorted(pth_files, key=mtime))

    files = sorted_ls(path)
    if len(files) <= n_keep:
        return
    for dfile in files[0 : (len(files) - n_keep)]:
        os.remove(os.path.join(path, dfile))


def build_command_string():
    python_bin = shlex.quote(sys.executable)
    script_path = shlex.quote(os.path.abspath(__file__))
    cli_args = " ".join(shlex.quote(arg) for arg in sys.argv[1:])
    if cli_args:
        return f"{python_bin} {script_path} {cli_args}"
    return f"{python_bin} {script_path}"


def expand_input_files(patterns):
    expanded = []
    for pattern in patterns or []:
        matches = sorted(glob.glob(pattern))
        if matches:
            expanded.extend(matches)
    # Keep order while removing duplicates
    unique = list(dict.fromkeys(expanded))
    return [os.path.abspath(path) for path in unique]


def to_serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {key: to_serializable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(item) for item in value]
    return value


class StreamTee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            try:
                stream.write(data)
            except ValueError:
                continue
        return len(data)

    def flush(self):
        for stream in self.streams:
            try:
                stream.flush()
            except ValueError:
                continue

    def isatty(self):
        return self.streams[0].isatty() if self.streams else False


def setup_run_log_tee(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    run_log_path = os.path.join(log_dir, "run.log")

    log_file = open(run_log_path, "a", buffering=1, encoding="utf-8")
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    tee_stdout = StreamTee(original_stdout, log_file)
    tee_stderr = StreamTee(original_stderr, log_file)

    def cleanup_streams():
        try:
            tee_stdout.flush()
            tee_stderr.flush()
        except Exception:
            pass
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        try:
            log_file.close()
        except Exception:
            pass

    atexit.register(cleanup_streams)

    sys.stdout = tee_stdout
    sys.stderr = tee_stderr

    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Log file: {run_log_path}"
    )


def write_run_metadata(args, command_str, dataset_summary):
    run_started_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    metadata = {
        "run_started_at": run_started_at,
        "cwd": os.getcwd(),
        "python_executable": sys.executable,
        "script_path": os.path.abspath(__file__),
        "command": command_str,
        "arguments": to_serializable(vars(args)),
        "dataset_summary": dataset_summary,
    }

    run_log_dir = os.path.join(args.log_dir, args.save_name)
    os.makedirs(run_log_dir, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    metadata_path = os.path.join(
        run_log_dir, f"run_metadata_{timestamp}.{args.seed}.json"
    )
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Saved run metadata: {metadata_path}"
    )


def extract_checkpoint_state(checkpoint_obj):
    if isinstance(checkpoint_obj, dict) and "model_state_dict" in checkpoint_obj:
        return checkpoint_obj["model_state_dict"], checkpoint_obj.get(
            "optimizer_state_dict"
        )
    return checkpoint_obj, None


# --- Character Alphabet ---
ALPHABET = " abcdefghijklmnopqrstuvwxyz0123456789-,;.!?:'\"/\\|_@#$%^&*~`+-=<>()[]{}"
CHAR_TO_ID = {char: i + 1 for i, char in enumerate(ALPHABET)}
VOCAB_SIZE = len(ALPHABET) + 1  # +1 for padding (index 0)


class GoogleNgramDataset(Dataset):
    def __init__(self, file_paths, max_len=64, sample_size=None, stratified=False):
        all_words = []
        all_counts = []

        if not file_paths:
            self.words = np.array([])
            self.counts = np.array([])
            self.max_len = max_len
            return

        print(f"[INFO] Loading {len(file_paths)} NPZ files into memory pool")
        for f in file_paths:
            data = np.load(f, allow_pickle=True)
            # Use 'queries' if 'words' is not available (new format), else use 'words' (old format)
            if "queries" in data:
                all_words.append(data["queries"])
            else:
                all_words.append(data["words"])
            all_counts.append(data["counts"])

        self.words = np.concatenate(all_words)
        self.counts = np.log1p(np.concatenate(all_counts)).astype(np.float32)
        self.max_len = max_len

        if sample_size and sample_size > 0 and sample_size < len(self.words):
            if stratified:
                print(
                    f"[INFO] Applying stratified sampling to get {sample_size} samples"
                )
                num_bins = 10
                min_c = self.counts.min()
                max_c = self.counts.max()
                bins = np.linspace(min_c, max_c, num_bins + 1)

                indices = []
                target_per_bin = sample_size // num_bins

                for i in range(num_bins):
                    lower = bins[i]
                    upper = bins[i + 1]
                    if i == num_bins - 1:
                        bin_indices = np.where(
                            (self.counts >= lower) & (self.counts <= upper)
                        )[0]
                    else:
                        bin_indices = np.where(
                            (self.counts >= lower) & (self.counts < upper)
                        )[0]

                    if len(bin_indices) == 0:
                        continue

                    n_sample = min(len(bin_indices), target_per_bin)
                    if n_sample > 0:
                        idx = np.random.choice(bin_indices, n_sample, replace=False)
                        indices.extend(idx)

                # Fill the remaining if target not reached
                if len(indices) < sample_size:
                    selected_mask = np.zeros(len(self.words), dtype=bool)
                    selected_mask[indices] = True
                    remaining_indices = np.where(~selected_mask)[0]
                    extra_needed = sample_size - len(indices)
                    if len(remaining_indices) > 0:
                        extra_idx = np.random.choice(
                            remaining_indices,
                            min(extra_needed, len(remaining_indices)),
                            replace=False,
                        )
                        indices.extend(extra_idx)

                indices = np.array(indices)
                self.words = self.words[indices]
                self.counts = self.counts[indices]
                print(
                    f"[INFO] Stratified sampling completed: {len(self.words)} samples"
                )
            else:
                indices = np.random.choice(len(self.words), sample_size, replace=False)
                self.words = self.words[indices]
                self.counts = self.counts[indices]

    def __len__(self):
        return len(self.words)

    def __getitem__(self, idx):
        word = str(self.words[idx]).lower()
        word_len = len(word)

        # 文字をIDに変換
        ids = [CHAR_TO_ID.get(c, 0) for c in word[: self.max_len]]

        # パディング
        padded_ids = np.zeros(self.max_len, dtype=np.int64)
        padded_ids[: len(ids)] = ids

        return (
            torch.from_numpy(padded_ids),
            torch.tensor(min(word_len, self.max_len), dtype=torch.int64),
            torch.tensor([self.counts[idx]], dtype=torch.float32),
        )


class NgramFreqModelV2(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_size=128,
        hidden_size=512,
        n_layers=3,
        fc_dims=(512, 256, 128),
        max_len=64,
    ):
        super(NgramFreqModelV2, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.max_len = max_len
        self.lstm = nn.LSTM(
            embed_size,
            hidden_size,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2 if n_layers > 1 else 0,
        )

        # 2 (bidirectional) * hidden_size + 1 (length feature)
        self.fc_dims = list(fc_dims)

        layers = []
        in_dim = hidden_size * 2 + 1
        for i, out_dim in enumerate(self.fc_dims):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            if i == 0:
                layers.append(nn.Dropout(0.2))
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 1))
        self.fc = nn.Sequential(*layers)

    def forward(self, x, lengths):
        # x: [batch, max_len]
        embedded = self.embedding(x)  # [batch, max_len, embed_size]

        # 可変長シーケンスのパッキング
        lengths_cpu = lengths.cpu().clamp(min=1)
        packed_embedded = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths_cpu, batch_first=True, enforce_sorted=False
        )

        packed_output, (h_n, c_n) = self.lstm(packed_embedded)

        # 双方向の最後の隠れ状態を結合
        # h_n shape: [num_layers * num_directions, batch, hidden_size]
        h_forward = h_n[-2, :, :]
        h_backward = h_n[-1, :, :]
        combined_h = torch.cat(
            (h_forward, h_backward), dim=1
        )  # [batch, hidden_size * 2]

        # 長さ特徴量を結合
        norm_lengths = lengths.float().unsqueeze(1) / float(max(self.max_len, 1))
        feat = torch.cat((combined_h, norm_lengths), dim=1)

        return self.fc(feat)


def train_epoch(model, optimizer, loader, criterion, device, epoch, n_epochs):
    model.train()
    losses = AverageMeter()
    num_steps = len(loader)

    for step, (inputs, lengths, targets) in enumerate(loader):
        inputs, lengths, targets = (
            inputs.to(device),
            lengths.to(device),
            targets.to(device),
        )

        optimizer.zero_grad()
        outputs = model(inputs, lengths)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        losses.update(loss.item(), inputs.size(0))

        if step % 100 == 0:
            print(
                f"Epoch {epoch+1}/{n_epochs} [{step}/{num_steps}], loss: {loss.item():.4f}, avg: {losses.avg:.4f}",
                end="\r",
            )
            sys.stdout.flush()

    print()
    return losses.avg


def evaluate(model, loader, criterion, device):
    model.eval()
    losses = AverageMeter()
    all_preds, all_actuals = [], []

    with torch.no_grad():
        for inputs, lengths, targets in loader:
            inputs, lengths, targets = (
                inputs.to(device),
                lengths.to(device),
                targets.to(device),
            )
            outputs = model(inputs, lengths)
            loss = criterion(outputs, targets)

            losses.update(loss.item(), inputs.size(0))
            all_preds.extend(outputs.cpu().numpy())
            all_actuals.extend(targets.cpu().numpy())

    return losses.avg, np.array(all_preds), np.array(all_actuals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train", nargs="+", help="Path to training NPZ files (can use glob)"
    )
    parser.add_argument(
        "--test", nargs="+", help="Path to test NPZ files (can use glob)"
    )
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation only")
    parser.add_argument(
        "--checkpoint", type=str, default="", help="Path to model checkpoint"
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=os.path.join(DEFAULT_MODEL_ROOT, "checkpoints"),
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default=os.path.join(DEFAULT_MODEL_ROOT, "logs"),
    )
    parser.add_argument(
        "--predictions_dir",
        type=str,
        default=os.path.join(DEFAULT_MODEL_ROOT, "predictions"),
    )
    parser.add_argument(
        "--save_name",
        type=str,
        default=None,
        help="Name for saving (defaults to google_ngram_TIMESTAMP)",
    )
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--n_epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--rnn_dim", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument(
        "--fc_dims",
        nargs="+",
        type=int,
        default=[512, 256, 128],
        help="Hidden layer dims for FC head (e.g. --fc_dims 512 256 128)",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--sample_size", type=int, default=3000000)
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="Enable stratified sampling based on log-frequency bins",
    )
    parser.add_argument(
        "--loss",
        type=str,
        choices=["standard", "weighted"],
        default="weighted",
        help="Loss type: standard MSE or weighted MSE",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global random seed for reproducibility",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable deterministic execution for reproducibility",
    )
    args = parser.parse_args()

    # save_name が未指定の場合はタイムスタンプを付与
    if args.save_name is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        args.save_name = f"google_ngram_{timestamp}"

    args.model_dir = os.path.abspath(args.model_dir)
    args.log_dir = os.path.abspath(args.log_dir)
    args.predictions_dir = os.path.abspath(args.predictions_dir)
    if args.checkpoint:
        args.checkpoint = os.path.abspath(args.checkpoint)

    # パスの設定
    checkpoint_dir = os.path.join(args.model_dir, args.save_name)
    log_dir = os.path.join(args.log_dir, args.save_name)
    setup_run_log_tee(log_dir)
    if not args.evaluate:
        os.makedirs(checkpoint_dir, exist_ok=True)

    def log_print(message):
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        msg = f"[{timestamp}] {message}"
        print(msg)

    configure_reproducibility(args.seed, deterministic=args.deterministic)
    log_print(f"Using seed={args.seed}, deterministic={args.deterministic}")
    command_str = build_command_string()
    log_print(f"Run command: {command_str}")
    log_print(f"Arguments: {args}")

    if args.evaluate and not args.checkpoint:
        log_print("Error: --checkpoint is required in evaluation mode.")
        return

    # デバイス設定
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_print(f"Using device: {device}")

    # モデル・最適化手法の設定
    model = NgramFreqModelV2(
        VOCAB_SIZE,
        embed_size=args.embed_dim,
        hidden_size=args.rnn_dim,
        n_layers=args.n_layers,
        fc_dims=args.fc_dims,
        max_len=args.max_len,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log_print(
        f"Model config: embed_dim={args.embed_dim}, "
        f"lstm_dims={[args.rnn_dim] * args.n_layers}, "
        f"fc_dims={model.fc_dims}, params={n_params:,}"
    )

    if args.loss == "weighted":
        log_print("Using weighted MSE loss")
        criterion = WeightedMSELoss()
    else:
        log_print("Using standard MSE loss")
        criterion = nn.MSELoss()

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # チェックポイントのロード
    if args.checkpoint:
        if os.path.exists(args.checkpoint):
            checkpoint = torch.load(args.checkpoint, map_location=device)
            model_state_dict, _ = extract_checkpoint_state(checkpoint)
            model.load_state_dict(model_state_dict)
            log_print(f"Loaded checkpoint from {args.checkpoint}")
        else:
            log_print(f"Error: Checkpoint not found at {args.checkpoint}")
            return

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    # --- 評価モード ---
    if args.evaluate:
        test_files = expand_input_files(args.test)

        if not test_files:
            log_print("Error: No test files provided for evaluation.")
            return

        log_print(f"Evaluation data files ({len(test_files)}):")
        for path in test_files:
            log_print(f"  - {path}")

        dataset_summary = {
            "train": {"files": [], "num_files": 0, "num_rows": 0},
            "test": {
                "files": test_files,
                "num_files": len(test_files),
                "num_rows": 0,
            },
        }

        # Load all data for scoring (no sampling)
        full_test_ds = GoogleNgramDataset(
            test_files, max_len=args.max_len, sample_size=-1
        )
        dataset_summary["test"]["num_rows"] = int(len(full_test_ds))
        write_run_metadata(args, command_str, dataset_summary)

        full_test_loader = DataLoader(
            full_test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )

        log_print(f"Starting evaluation on ALL {len(full_test_ds)} samples...")
        loss, preds, actuals = evaluate(model, full_test_loader, criterion, device)
        log_print(f"Evaluation finished. Test Loss: {loss:.4f}")

        # 結果の保存とプロット (Unified with sea2026 format)
        results = {
            "test_output": preds.reshape(-1),
            "test_actuals": actuals.reshape(-1),
            "test_loss": loss,
        }
        os.makedirs(args.predictions_dir, exist_ok=True)
        results_path = os.path.join(args.predictions_dir, f"{args.save_name}_res.npz")
        np.savez(results_path, **results)

        plt.figure(figsize=(10, 10))
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(actuals), min(2000, len(actuals)), replace=False)
        plt.scatter(actuals[idx], preds[idx], alpha=0.3, s=10)
        plt.plot(
            [actuals.min(), actuals.max()], [actuals.min(), actuals.max()], "r--", lw=2
        )
        plt.xlabel("Actual log1p(count)")
        plt.ylabel("Predicted log1p(count)")
        plt.title(f"Evaluation Results (Loss: {loss:.4f})")
        plt.grid(True, alpha=0.3)
        scatter_path = os.path.join(
            args.predictions_dir, f"{args.save_name}_eval_scatter.png"
        )
        plt.savefig(scatter_path)
        log_print(f"Results saved to {results_path} and {scatter_path}")
        return

    # --- 学習モード ---
    train_files = expand_input_files(args.train)
    test_files = expand_input_files(args.test)

    if not train_files:
        log_print("Error: No training files provided.")
        return

    log_print(f"Train data files ({len(train_files)}):")
    for path in train_files:
        log_print(f"  - {path}")

    log_print(f"Test data files ({len(test_files)}):")
    if test_files:
        for path in test_files:
            log_print(f"  - {path}")
    else:
        log_print("  - (none)")

    log_print(f"Loading datasets...")
    train_ds = GoogleNgramDataset(
        train_files,
        max_len=args.max_len,
        sample_size=args.sample_size,
        stratified=args.stratified,
    )
    # テスト用は少し少なめにする（サンプリング指定がなければ）
    test_sample_size = args.sample_size // 10 if args.sample_size > 0 else -1
    test_ds = (
        GoogleNgramDataset(
            test_files,
            max_len=args.max_len,
            sample_size=test_sample_size,
            stratified=args.stratified,
        )
        if test_files
        else None
    )

    dataset_summary = {
        "train": {
            "files": train_files,
            "num_files": len(train_files),
            "num_rows": int(len(train_ds)),
        },
        "test": {
            "files": test_files,
            "num_files": len(test_files),
            "num_rows": int(len(test_ds)) if test_ds else 0,
        },
    }
    write_run_metadata(args, command_str, dataset_summary)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )
    test_loader = (
        DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )
        if test_ds
        else None
    )

    log_print(
        f"Training on {len(train_ds)} samples, validating on {len(test_ds) if test_ds else 0} samples"
    )

    best_val_loss = float("inf")

    for epoch in range(args.n_epochs):
        start_time = time.time()

        avg_train_loss = train_epoch(
            model, optimizer, train_loader, criterion, device, epoch, args.n_epochs
        )

        val_loss = 0
        if test_loader:
            val_loss, _, _ = evaluate(model, test_loader, criterion, device)

        elapsed = time.time() - start_time
        log_print(
            f"Epoch {epoch+1}/{args.n_epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f} ({elapsed:.1f}s)"
        )

        if test_loader and val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(checkpoint_dir, "best_model.pth")
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": val_loss,
                },
                save_path,
            )
            log_print(f"New best model saved with val_loss: {val_loss:.4f}")

        if (epoch + 1) % 10 == 0:
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": val_loss,
                },
                os.path.join(checkpoint_dir, f"model_epoch_{epoch+1}.pth"),
            )
            keep_latest_files(checkpoint_dir, 3)

    # 最終モデルとボキャブラリの保存
    torch.save(
        {
            "epoch": args.n_epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": best_val_loss,
        },
        os.path.join(checkpoint_dir, "model_final.pth"),
    )
    with open(os.path.join(checkpoint_dir, "vocab.pkl"), "wb") as f:
        pickle.dump({"char_to_id": CHAR_TO_ID, "alphabet": ALPHABET}, f)
    log_print(f"Training finished. Model saved to {checkpoint_dir}")


if __name__ == "__main__":
    main()
