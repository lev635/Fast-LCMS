import os
import glob
import time
import datetime
import random
import shlex
import sys
import json
import atexit
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import argparse

# --- Optimization Settings ---
torch.backends.cudnn.benchmark = True

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))
DEFAULT_MODEL_ROOT = os.path.join(REPO_ROOT, "models", "wikipedia")


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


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


def keep_latest_files(path, n_keep):
    """Keep only the n_keep latest files in a directory."""

    def sorted_ls(path):
        mtime = lambda f: os.stat(os.path.join(path, f)).st_mtime
        # Filter only .pth files that contain "epoch" in their name
        pth_files = [f for f in os.listdir(path) if f.endswith(".pth") and "epoch" in f]
        return list(sorted(pth_files, key=mtime))

    files = sorted_ls(path)
    if len(files) <= n_keep:
        return

    del_list = files[0 : (len(files) - n_keep)]
    for dfile in del_list:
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
VOCAB_SIZE = len(ALPHABET) + 1  # +1 for padding (index 0)


class StringTokenizer:
    def __init__(self, alphabet, max_len=50):
        self.alphabet = alphabet
        self.max_len = max_len
        self.char_to_idx = {char: i + 1 for i, char in enumerate(alphabet)}

    def __call__(self, texts):
        if isinstance(texts, (str, np.str_)):
            texts = [texts]

        batch_size = len(texts)
        x = np.zeros((batch_size, self.max_len), dtype=np.int64)
        lengths = np.zeros(batch_size, dtype=np.int64)

        for i, text in enumerate(texts):
            text_str = str(text).lower()
            actual_len = min(len(text_str), self.max_len)
            lengths[i] = actual_len
            for j, char in enumerate(text_str[:actual_len]):
                x[i, j] = self.char_to_idx.get(char, 0)

        return torch.from_numpy(x), torch.from_numpy(lengths)


class WikipediaNPZDataset(Dataset):
    """Dataset class for loading pre-processed .npz files with dynamic weighted resampling"""

    def __init__(self, file_paths, max_len=50, sample_size=None, seed=42):
        self.tokenizer = StringTokenizer(ALPHABET, max_len)
        X_raw_list = []
        y_raw_list = []

        print(f"[INFO] Loading {len(file_paths)} NPZ files into memory pool")
        for f in file_paths:
            data = np.load(f, allow_pickle=True)
            X_raw_list.append(data["queries"])
            y_raw_list.append(data["counts"].astype(np.float32))

        self.full_X_raw = np.concatenate(X_raw_list, axis=0)
        self.full_y_raw = np.concatenate(y_raw_list, axis=0)
        self.sample_size = sample_size
        self.rng = np.random.default_rng(seed)

        # Pre-calculate sampling probabilities
        weights = self.full_y_raw + 1.0
        self.probabilities = weights / weights.sum()

        # Initial sample
        self.resample()

    def resample(self):
        """Pick a new subset of data from the pool and tokenize it"""
        if self.sample_size and self.sample_size < len(self.full_X_raw):
            indices = self.rng.choice(
                len(self.full_X_raw),
                self.sample_size,
                replace=False,
                p=self.probabilities,
            )
            X_raw = self.full_X_raw[indices]
            y_raw = self.full_y_raw[indices]
        else:
            X_raw = self.full_X_raw
            y_raw = self.full_y_raw

        # Tokenize sampled queries
        self.X, self.lengths = self.tokenizer(X_raw)
        self.y = np.log1p(y_raw).astype(np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            self.X[idx],
            self.lengths[idx],
            torch.tensor([self.y[idx]], dtype=torch.float32),
        )


class WikipediaViewPredictorV2(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        rnn_hidden_dim,
        fc_hidden_dim,
        num_rnn_layers=2,
        max_len=50,
    ):
        super(WikipediaViewPredictorV2, self).__init__()
        self.tokenizer = StringTokenizer(ALPHABET, max_len)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            rnn_hidden_dim,
            num_layers=num_rnn_layers,
            batch_first=True,
            dropout=0.2 if num_rnn_layers > 1 else 0,
        )
        self.fc = nn.Sequential(
            nn.Linear(rnn_hidden_dim + 1, fc_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(fc_hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        lengths_fixed = torch.clamp(lengths, min=1)
        packed_embedded = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths_fixed.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_output, (h_n, c_n) = self.lstm(packed_embedded)
        last_hidden = h_n[-1]
        norm_lengths = lengths.float().unsqueeze(1) / 50.0
        combined = torch.cat([last_hidden, norm_lengths], dim=1)
        out = self.fc(combined)
        return out

    def predict(self, strings):
        """Pipeline method to predict from raw strings"""
        self.eval()
        device = next(self.parameters()).device
        x, lengths = self.tokenizer(strings)
        x = x.to(device)
        lengths = lengths.to(device)
        with torch.no_grad():
            out = self.forward(x, lengths)
        return out


def train_epoch(model, optimizer, train_loader, criterion, device, epoch, writer=None):
    model.train()
    losses = AverageMeter()
    num_steps = len(train_loader)
    for step, (batch_X, batch_len, batch_y) in enumerate(train_loader):
        batch_X, batch_len, batch_y = (
            batch_X.to(device, non_blocking=True),
            batch_len.to(device, non_blocking=True),
            batch_y.to(device, non_blocking=True),
        )

        optimizer.zero_grad()
        outputs = model(batch_X, batch_len)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

        losses.update(loss.item(), batch_X.size(0))
        if writer and step % 100 == 0:
            writer.add_scalar("train_loss_step", loss.item(), epoch * num_steps + step)
    return losses.avg


def evaluate(model, test_loader, criterion, device):
    model.eval()
    losses = AverageMeter()
    all_preds, all_actuals = [], []
    with torch.no_grad():
        for batch_X, batch_len, batch_y in test_loader:
            batch_X, batch_len, batch_y = (
                batch_X.to(device, non_blocking=True),
                batch_len.to(device, non_blocking=True),
                batch_y.to(device, non_blocking=True),
            )
            outputs = model(batch_X, batch_len)
            loss = criterion(outputs, batch_y)
            losses.update(loss.item(), batch_X.size(0))
            all_preds.extend(outputs.cpu().numpy())
            all_actuals.extend(batch_y.cpu().numpy())
    return losses.avg, np.array(all_preds), np.array(all_actuals)


def main():
    parser = argparse.ArgumentParser(
        description="Wikipedia View Prediction V2 - Dynamic NPZ Sampling"
    )
    parser.add_argument("--train", type=str, nargs="*", default=[])
    parser.add_argument("--test", type=str, nargs="*", default=[])
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation only")
    parser.add_argument(
        "--checkpoint", type=str, default="", help="Path to model checkpoint"
    )
    parser.add_argument("--sample_size", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--n_epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--max_len", type=int, default=50)
    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--rnn_dim", type=int, default=256)
    parser.add_argument("--fc_dim", type=int, default=64)
    parser.add_argument("--num_rnn_layers", type=int, default=2)
    parser.add_argument(
        "--model_dir",
        type=str,
        default=os.path.join(DEFAULT_MODEL_ROOT, "checkpoints"),
    )
    parser.add_argument(
        "--summary_dir",
        type=str,
        default=os.path.join(DEFAULT_MODEL_ROOT, "summaries"),
    )
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument(
        "--save_name",
        type=str,
        default=None,
        help="Name for saving (defaults to wiki_prediction_TIMESTAMP)",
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

    args.model_dir = os.path.abspath(args.model_dir)
    args.log_dir = os.path.abspath(args.log_dir)
    args.summary_dir = os.path.abspath(args.summary_dir)
    args.predictions_dir = os.path.abspath(args.predictions_dir)
    if args.checkpoint:
        args.checkpoint = os.path.abspath(args.checkpoint)

    configure_reproducibility(args.seed, deterministic=args.deterministic)

    # save_name が未指定の場合はタイムスタンプを付与
    if args.save_name is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        args.save_name = f"wiki_prediction_{timestamp}"

    # Create directories
    checkpoint_dir = os.path.join(args.model_dir, args.save_name)
    log_dir = os.path.join(args.log_dir, args.save_name)
    summary_run_dir = os.path.join(args.summary_dir, args.save_name)

    os.makedirs(checkpoint_dir, exist_ok=True)
    setup_run_log_tee(log_dir)
    os.makedirs(summary_run_dir, exist_ok=True)
    os.makedirs(args.predictions_dir, exist_ok=True)

    def log_print(*msg):
        text = " ".join(map(str, msg))
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        full_msg = f"[{timestamp}] {text}"
        print(full_msg)

    log_print(
        f"Start session: {args.save_name} (Mode: {'Evaluate' if args.evaluate else 'Train'})"
    )
    log_print(f"Using seed={args.seed}, deterministic={args.deterministic}")
    command_str = build_command_string()
    log_print(f"Run command: {command_str}")
    log_print(f"Arguments: {args}")

    if args.evaluate and not args.checkpoint:
        log_print("Error: --checkpoint is required in evaluation mode.")
        return

    # 1. Load Pool from NPZ
    train_files = expand_input_files(args.train)
    test_files = expand_input_files(args.test)

    log_print(f"Train data files ({len(train_files)}):")
    if train_files:
        for path in train_files:
            log_print(f"  - {path}")
    else:
        log_print("  - (none)")

    log_print(f"Test data files ({len(test_files)}):")
    if test_files:
        for path in test_files:
            log_print(f"  - {path}")
    else:
        log_print("  - (none)")

    dataset_summary = {
        "train": {
            "files": train_files,
            "num_files": len(train_files),
            "num_rows": 0,
        },
        "test": {
            "files": test_files,
            "num_files": len(test_files),
            "num_rows": 0,
        },
    }

    log_print(
        f"Initializing Memory Pool: {len(train_files)} train files, {len(test_files)} test files"
    )
    train_ds = (
        WikipediaNPZDataset(
            train_files,
            max_len=args.max_len,
            sample_size=args.sample_size,
            seed=args.seed,
        )
        if train_files
        else None
    )
    test_ds = (
        WikipediaNPZDataset(
            test_files,
            max_len=args.max_len,
            sample_size=(
                args.sample_size // 5 if args.sample_size and test_files else None
            ),
            seed=args.seed,
        )
        if test_files
        else None
    )

    dataset_summary["train"]["num_rows"] = int(len(train_ds)) if train_ds else 0
    dataset_summary["test"]["num_rows"] = int(len(test_ds)) if test_ds else 0
    write_run_metadata(args, command_str, dataset_summary)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    # 2. Model, Loss, Optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WikipediaViewPredictorV2(
        VOCAB_SIZE,
        args.embed_dim,
        args.rnn_dim,
        args.fc_dim,
        args.num_rnn_layers,
        max_len=args.max_len,
    )
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Load checkpoint if provided
    if args.checkpoint:
        if not os.path.exists(args.checkpoint):
            log_print(f"Error: Checkpoint file not found: {args.checkpoint}")
            return
        checkpoint = torch.load(args.checkpoint, map_location=device)
        state_dict, _ = extract_checkpoint_state(checkpoint)

        # Handle DataParallel prefix
        if isinstance(model, nn.DataParallel):
            if not any(k.startswith("module.") for k in state_dict.keys()):
                state_dict = {"module." + k: v for k, v in state_dict.items()}
        else:
            if any(k.startswith("module.") for k in state_dict.keys()):
                state_dict = {
                    k.replace("module.", ""): v for k, v in state_dict.items()
                }

        model.load_state_dict(state_dict)
        log_print(f"Loaded checkpoint from {args.checkpoint}")

    # Evaluation only mode
    if args.evaluate:
        if test_ds is None:
            log_print("Error: No test data provided for evaluation.")
            return

        log_print("Running evaluation on ALL test data (no sampling)...")
        # Load all data for scoring (no sampling)
        full_test_ds = WikipediaNPZDataset(
            test_files, max_len=args.max_len, sample_size=None, seed=args.seed
        )
        full_test_loader = DataLoader(
            full_test_ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )

        test_loss, test_output, test_actuals = evaluate(
            model, full_test_loader, criterion, device
        )
        log_print(f"Evaluation finished. Test Loss: {test_loss:.4f}")

        # Save predictions (Unified with sea2026 format)
        results = {
            "test_output": test_output.reshape(-1),
            "test_actuals": test_actuals.reshape(-1),
            "test_loss": test_loss,
        }
        # Save to predictions_dir
        pred_res_path = os.path.join(args.predictions_dir, f"{args.save_name}_res.npz")
        pred_res_dir = os.path.dirname(pred_res_path)
        if pred_res_dir:
            os.makedirs(pred_res_dir, exist_ok=True)
        np.savez(pred_res_path, **results)
        log_print(f"Predictions saved to {pred_res_path}")

        # Plot results
        plt.figure(figsize=(10, 6))
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(
            len(test_actuals), min(500, len(test_actuals)), replace=False
        )
        plt.scatter(test_actuals[indices], test_output[indices], alpha=0.5)
        plt.plot(
            [test_actuals.min(), test_actuals.max()],
            [test_actuals.min(), test_actuals.max()],
            "r--",
        )
        plt.xlabel("Actual (log1p)")
        plt.ylabel("Predicted (log1p)")
        plt.title(f"Evaluation Results: {args.save_name}")
        plt.savefig(os.path.join(checkpoint_dir, "results_scatter.png"))
        return

    writer = SummaryWriter(summary_run_dir)

    # 3. Training Loop with Dynamic Resampling
    if train_ds is None or test_ds is None:
        log_print("Error: Both train and test data are required for training.")
        return

    best_test_loss = float("inf")
    for epoch in range(args.n_epochs):
        # RESAMPLE train and test data each epoch to see fresh records
        if epoch > 0:
            log_print(f"\nResampling data for Epoch {epoch+1}...")
            train_ds.resample()
            # test_ds.resample() # Optional: keep test set fixed for stable evaluation or resample too

        # Re-create DataLoader with new samples
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )

        start_time = time.time()
        train_loss = train_epoch(
            model, optimizer, train_loader, criterion, device, epoch, writer
        )
        test_loss, preds, actuals = evaluate(model, test_loader, criterion, device)
        elapsed = time.time() - start_time

        writer.add_scalar("train_loss", train_loss, epoch)
        writer.add_scalar("test_loss", test_loss, epoch)

        log_print(
            f"Epoch {epoch+1}/{args.n_epochs}, train loss: {train_loss:.4f}, test loss: {test_loss:.4f} ({elapsed:.1f}s)"
        )

        if test_loss < best_test_loss:
            best_test_loss = test_loss

            # 1. Save epoch-specific best model
            save_path = os.path.join(checkpoint_dir, f"best_model_epoch_{epoch+1}.pth")
            state_dict = (
                model.module.state_dict()
                if isinstance(model, nn.DataParallel)
                else model.state_dict()
            )
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": state_dict,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": test_loss,
                },
                save_path,
            )

            # 2. Maintain fixed best_model.pth (copy)
            fixed_save_path = os.path.join(checkpoint_dir, "best_model.pth")
            import shutil

            shutil.copy2(save_path, fixed_save_path)

            # 3. Keep only latest N checkpoints
            keep_latest_files(checkpoint_dir, n_keep=3)

            log_print(f"Saved new best model to {save_path}")

    # Final Visualization
    plt.figure(figsize=(10, 6))
    rng = np.random.default_rng(args.seed)
    indices = rng.choice(len(actuals), min(500, len(actuals)), replace=False)
    plt.scatter(actuals[indices], preds[indices], alpha=0.5)
    plt.plot([actuals.min(), actuals.max()], [actuals.min(), actuals.max()], "r--")
    plt.xlabel("Actual (log1p)")
    plt.ylabel("Predicted (log1p)")
    plt.savefig(os.path.join(checkpoint_dir, f"{args.save_name}_results.png"))
    writer.close()
    log_print("Training finished.")


if __name__ == "__main__":
    main()
