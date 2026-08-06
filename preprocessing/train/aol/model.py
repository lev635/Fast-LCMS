import os
import atexit
import time
import argparse
import random
import datetime
import json
import shlex
import sys
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from utils import format_data_statistics, AverageMeter, keep_latest_files

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))
DEFAULT_MODEL_ROOT = os.path.join(REPO_ROOT, "models", "aol")


def get_data_aol_feat(data_path):
    data = np.load(data_path)
    query_char_ids = data["query_char_ids"]
    counts = data["counts"]
    q_lens = data["query_lens"]

    features = np.concatenate((q_lens.reshape(-1, 1), query_char_ids), axis=1)
    targets = counts
    if len(features) != len(targets):
        raise ValueError(
            f"Feature/target length mismatch in {data_path}: "
            f"{len(features)} != {len(targets)}"
        )
    return features, targets


def get_data_aol_feat_list(data_paths):
    all_features = np.array([]).reshape(0, 61)
    all_targets = np.array([])
    for data_path in data_paths:
        features, targets = get_data_aol_feat(data_path)
        all_features = np.concatenate((all_features, features))
        all_targets = np.concatenate((all_targets, targets))
    return all_features, all_targets


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def configure_reproducibility(seed, deterministic=True):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)


def extract_checkpoint_state(checkpoint_obj):
    if isinstance(checkpoint_obj, dict) and "model_state_dict" in checkpoint_obj:
        return checkpoint_obj["model_state_dict"], checkpoint_obj.get(
            "optimizer_state_dict"
        )
    return checkpoint_obj, None


def validate_args(args):
    if not args.train and not args.resume_training:
        raise ValueError("Must provide training data or a model")
    if args.evaluate and not args.resume_training:
        raise ValueError("Provide a model with --resume for evaluation")
    if not args.evaluate and (not args.train or not args.valid):
        raise ValueError("Use --train and --valid for training")
    if args.batch_size % 2 != 0:
        raise ValueError("Use a multiple of 2 for batch_size")
    if args.keep_probs and len(args.hiddens) + 1 != len(args.keep_probs):
        raise ValueError("len(keep_probs) must be len(hiddens) + 1")


def load_xy(paths):
    if not paths:
        return np.array([]), np.array([])
    return get_data_aol_feat_list(paths)


def resolve_paths(paths):
    return [path if os.path.isabs(path) else os.path.abspath(path) for path in paths]


def expand_input_files(patterns):
    expanded = []
    for pattern in patterns or []:
        matches = sorted(glob.glob(pattern))
        if matches:
            expanded.extend(matches)
        else:
            expanded.append(pattern)
    unique = list(dict.fromkeys(expanded))
    return resolve_paths(unique)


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


def build_command_string():
    python_bin = shlex.quote(sys.executable)
    script_path = shlex.quote(os.path.abspath(__file__))
    cli_args = " ".join(shlex.quote(arg) for arg in sys.argv[1:])
    if cli_args:
        return f"{python_bin} {script_path} {cli_args}"
    return f"{python_bin} {script_path}"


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


def setup_run_log_tee(args):
    run_log_dir = os.path.join(args.log_dir, args.save_name)
    os.makedirs(run_log_dir, exist_ok=True)
    run_log_path = os.path.join(run_log_dir, "run.log")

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


def create_dataloader(dataset, args, shuffle, loader_generator):
    if dataset is None:
        return None
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )


class AOLModel(nn.Module):
    """AOL Query Frequency Prediction Model using PyTorch"""

    def __init__(self, args):
        super(AOLModel, self).__init__()

        # Embedding layer for character-level encoding
        self.alphabet_size = 44
        self.embedding = nn.Embedding(
            num_embeddings=self.alphabet_size, embedding_dim=args.embed_size
        )
        # Initialize embedding weights
        nn.init.uniform_(self.embedding.weight, -1.0, 1.0)

        # RNN layers
        self.rnn_layers = nn.ModuleList()
        for i, hidden_size in enumerate(args.rnn_hiddens):
            if args.cell == "LSTM":
                self.rnn_layers.append(
                    nn.LSTM(
                        input_size=(
                            args.embed_size if i == 0 else args.rnn_hiddens[i - 1]
                        ),
                        hidden_size=hidden_size,
                        batch_first=True,
                    )
                )
            elif args.cell == "GRU":
                self.rnn_layers.append(
                    nn.GRU(
                        input_size=(
                            args.embed_size if i == 0 else args.rnn_hiddens[i - 1]
                        ),
                        hidden_size=hidden_size,
                        batch_first=True,
                    )
                )

        # Fully connected layers
        self.fc_layers = nn.ModuleList()
        fc_input_size = 1 + args.rnn_hiddens[-1]  # Length feature + last RNN output
        for i, hidden_size in enumerate(args.hiddens):
            self.fc_layers.append(nn.Linear(fc_input_size, hidden_size))
            fc_input_size = hidden_size

        # Activation function
        self.activation = self._get_activation(args.activation)

        # Dropout layers
        self.dropouts = nn.ModuleList()
        for i, keep_prob in enumerate(args.keep_probs[:-1]):
            if keep_prob < 1.0:
                self.dropouts.append(nn.Dropout(1.0 - keep_prob))
            else:
                self.dropouts.append(nn.Identity())

        # Output layer
        self.output_layer = nn.Linear(
            args.hiddens[-1] if args.hiddens else fc_input_size, 1
        )
        self.relu_output = args.relu_output

    def _get_activation(self, activation_name):
        """Get activation function by name"""
        if activation_name.lower() == "leakyrelu":
            return nn.LeakyReLU()
        elif activation_name.lower() == "relu":
            return nn.ReLU()
        elif activation_name.lower() == "tanh":
            return nn.Tanh()
        elif activation_name.lower() == "sigmoid":
            return nn.Sigmoid()
        else:
            return nn.Identity()

    def forward(self, inputs):
        """Forward pass"""
        device = inputs.device
        feat = inputs
        feat_len = feat[:, 0:1].long()  # Query length
        feat_char = feat[:, 1:].long()  # Character indices

        # Embedding lookup
        embeds = self.embedding(feat_char)

        # Create mask for variable length sequences
        batch_size, seq_len = feat_char.shape
        lengths = feat_len.squeeze(1)
        # Cap lengths at sequence length to avoid mismatch
        lengths = torch.clamp(lengths, max=seq_len)
        # RNN processing
        rnn_output = embeds
        lengths_cpu = lengths.cpu()
        for i, rnn_layer in enumerate(self.rnn_layers):
            # Pack padded sequence for efficient RNN processing
            packed_input = nn.utils.rnn.pack_padded_sequence(
                rnn_output, lengths_cpu, batch_first=True, enforce_sorted=False
            )
            packed_output, _ = rnn_layer(packed_input)
            rnn_output, _ = nn.utils.rnn.pad_packed_sequence(
                packed_output, batch_first=True
            )

            # Take the last valid output for each sequence
            if i == len(self.rnn_layers) - 1:
                # Get the last valid output for each sequence
                batch_indices = torch.arange(batch_size, device=device)
                last_indices = (lengths - 1).clamp(min=0)
                rnn_output = rnn_output[batch_indices, last_indices]

        # Concatenate length feature with RNN output
        feat_len_float = feat_len.float()
        feat_combined = torch.cat([feat_len_float, rnn_output], dim=1)

        # Fully connected layers
        fc_output = feat_combined
        for i, fc_layer in enumerate(self.fc_layers):
            fc_output = fc_layer(fc_output)
            if self.activation is not None:
                fc_output = self.activation(fc_output)
            if i < len(self.dropouts):
                fc_output = self.dropouts[i](fc_output)

        # Output layer
        output = self.output_layer(fc_output)
        output = output.squeeze(1)

        if self.relu_output:
            output = torch.relu(output)

        return output


class AOLDataset(Dataset):
    """PyTorch Dataset for AOL data"""

    def __init__(self, x, y):
        self.x = torch.FloatTensor(x)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def train_epoch(model, optimizer, train_loader, criterion, device, epoch, writer=None):
    """Train for one epoch"""
    loss_meter = AverageMeter()
    model.train()

    num_steps = len(train_loader)
    for step, (batch_x, batch_y) in enumerate(train_loader):
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        predictions = model(batch_x)
        loss = criterion(predictions, batch_y)
        loss.backward()
        optimizer.step()

        loss_item = loss.item()
        loss_meter.update(loss_item)

        # Log to TensorBoard
        if writer and step % 100 == 0:
            writer.add_scalar("train_loss_step", loss_item, epoch * num_steps + step)

        # Print progress
        if step % 100 == 0:
            print(
                f"Epoch {epoch} [{step}/{num_steps}], train loss: {loss_item:.4f}, avg: {loss_meter.avg:.4f}",
                end="\r",
            )

    print()  # New line after epoch
    return loss_meter.avg


def evaluate(model, data_loader, criterion, device):
    """Evaluate the model"""
    loss_meter = AverageMeter()
    prediction_chunks = []
    target_chunks = []
    model.eval()

    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)

            loss_meter.update(loss.item())
            prediction_chunks.append(predictions.cpu().numpy())
            target_chunks.append(batch_y.cpu().numpy())

    if prediction_chunks:
        all_predictions = np.concatenate(prediction_chunks).reshape(-1, 1)
    else:
        all_predictions = np.empty((0, 1), dtype=np.float32)

    if target_chunks:
        all_targets = np.concatenate(target_chunks).reshape(-1, 1)
    else:
        all_targets = np.empty((0, 1), dtype=np.float32)

    return loss_meter.avg, all_predictions, all_targets


def run_training(
    model,
    optimizer,
    train_loader,
    valid_loader,
    test_loader,
    args,
    writer,
    device,
    criterion,
):
    """Main training loop"""
    best_eval_loss = float("inf")
    checkpoint_dir = os.path.join(args.model_dir, args.save_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Resume from checkpoint if specified
    if args.resume_training:
        checkpoint = torch.load(args.resume_training, map_location=device)
        model_state_dict, optimizer_state_dict = extract_checkpoint_state(checkpoint)
        model.load_state_dict(model_state_dict)
        if optimizer_state_dict is not None:
            optimizer.load_state_dict(optimizer_state_dict)
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Restored checkpoint: {args.resume_training}"
        )

    for epoch in range(args.start_epoch, args.n_epochs):
        start_time = time.time()

        # Training
        train_loss = train_epoch(
            model, optimizer, train_loader, criterion, device, epoch, writer
        )
        train_time = time.time() - start_time

        # Evaluation
        if epoch % args.eval_n_epochs == 0:
            start_time = time.time()
            valid_loss, valid_output, valid_actuals = evaluate(
                model, valid_loader, criterion, device
            )
            test_loss, test_output, test_actuals = evaluate(
                model, test_loader, criterion, device
            )
            eval_time = time.time() - start_time

            # Log to TensorBoard
            if writer:
                writer.add_scalar("train_loss", train_loss, epoch)
                writer.add_scalar("valid_loss", valid_loss, epoch)
                writer.add_scalar("test_loss", test_loss, epoch)

            # Save best model
            if valid_loss < best_eval_loss:
                best_eval_loss = valid_loss
                save_path = os.path.join(
                    checkpoint_dir, f"best_model_epoch_{epoch}.pth"
                )
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": epoch,
                        "loss": valid_loss,
                    },
                    save_path,
                )
                print(
                    f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"Saved checkpoint: {save_path}"
                )

                # Save predictions
                folder = os.path.join(args.predictions_dir, args.save_name, "")
                os.makedirs(folder, exist_ok=True)

                time_now = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
                file_name = f"{args.save_name}_{time_now}_ep{epoch}.{args.seed}.npz"
                np.savez(
                    os.path.join(folder, file_name),
                    args=args,
                    valid_output=valid_output,
                    valid_actuals=valid_actuals,
                    test_output=test_output,
                    test_actuals=test_actuals,
                )
                keep_latest_files(folder, n_keep=3)

            print(
                f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                f"Epoch {epoch}, train loss: {train_loss:.4f} ({train_time:.1f}s), "
                f"valid loss: {valid_loss:.4f}, test loss: {test_loss:.4f} ({eval_time:.1f}s)"
            )
        else:
            print(
                f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                f"Epoch {epoch}, train loss: {train_loss:.4f} ({train_time:.1f}s)"
            )


def main():
    parser = argparse.ArgumentParser(description="AOL Model - PyTorch")
    parser.add_argument(
        "--train", type=str, nargs="*", help="training data (.npy file)", default=[]
    )
    parser.add_argument(
        "--valid", type=str, nargs="*", help="validation data (.npy file)", default=[]
    )
    parser.add_argument(
        "--test", type=str, nargs="*", help="testing data (.npy file)", required=True
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        help="directory to save models",
        default=os.path.join(DEFAULT_MODEL_ROOT, "checkpoints"),
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        help="directory to save logs",
        default=os.path.join(DEFAULT_MODEL_ROOT, "logs"),
    )
    parser.add_argument(
        "--summary_dir",
        type=str,
        help="directory to save summaries",
        default=os.path.join(DEFAULT_MODEL_ROOT, "summaries"),
    )
    parser.add_argument(
        "--predictions_dir",
        type=str,
        help="directory to save predictions",
        default=os.path.join(DEFAULT_MODEL_ROOT, "predictions"),
    )
    parser.add_argument(
        "--save_name", type=str, help="name for the save results", default=None
    )
    parser.add_argument("--seed", type=int, help="random seed", default=42)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable deterministic execution for reproducibility",
    )
    parser.add_argument(
        "--n_epochs", type=int, help="number of epochs for training", default=1
    )
    parser.add_argument(
        "--eval_n_epochs", type=int, help="evaluate every N epochs", default=20
    )
    parser.add_argument(
        "--batch_size", type=int, help="batch size for training", default=128
    )
    parser.add_argument(
        "--num_workers", type=int, help="number of workers for data loading", default=4
    )
    parser.add_argument(
        "--hiddens",
        type=int,
        nargs="*",
        default=[32],
        help="hidden units for FC layers",
    )
    parser.add_argument(
        "--rnn_hiddens",
        type=int,
        nargs="*",
        default=[256],
        help="hidden units for RNN layers",
    )
    parser.add_argument("--embed_size", type=int, default=64)
    parser.add_argument(
        "--keep_probs",
        type=float,
        nargs="*",
        default=[],
        help="keep probabilities (1-dropout)",
    )
    parser.add_argument("--lr", type=float, default=0.0001, help="learning rate")
    parser.add_argument("--memory", type=float, default=1.0, help="GPU memory fraction")
    parser.add_argument(
        "--resume_training", type=str, default="", help="Path to checkpoint"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="Path to checkpoint (alias of --resume_training)",
    )
    parser.add_argument("--start_epoch", type=int, default=0, help="Starting epoch")
    parser.add_argument(
        "--activation", type=str, default="LeakyReLU", help="activation function"
    )
    parser.add_argument(
        "--evaluate", action="store_true", default=False, help="Evaluation only"
    )
    parser.add_argument("--regress_actual", action="store_true", default=False)
    parser.add_argument("--regress_min", type=float, default=1, help="minimum cutoff")
    parser.add_argument("--word_max_len", type=int, default=60)
    parser.add_argument("--cell", type=str, default="LSTM", choices=["LSTM", "GRU"])
    parser.add_argument("--relu_output", action="store_true", default=False)

    args = parser.parse_args()

    args.train = expand_input_files(args.train)
    args.valid = expand_input_files(args.valid)
    args.test = expand_input_files(args.test)
    args.model_dir = os.path.abspath(args.model_dir)
    args.log_dir = os.path.abspath(args.log_dir)
    args.summary_dir = os.path.abspath(args.summary_dir)
    args.predictions_dir = os.path.abspath(args.predictions_dir)
    if args.checkpoint:
        args.checkpoint = os.path.abspath(args.checkpoint)
    if (
        args.checkpoint
        and args.resume_training
        and args.checkpoint != args.resume_training
    ):
        raise ValueError("--checkpoint and --resume_training point to different files")
    if args.checkpoint and not args.resume_training:
        args.resume_training = args.checkpoint
    if args.resume_training:
        args.resume_training = os.path.abspath(args.resume_training)

    if args.save_name is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        args.save_name = f"aol_model_{timestamp}"

    validate_args(args)

    # Set keep_probs if not provided
    if not args.keep_probs:
        args.keep_probs = np.ones(len(args.hiddens) + 1)
    else:
        args.keep_probs = np.array(args.keep_probs)

    # Create directories and enable run.log tee output
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.summary_dir, exist_ok=True)
    os.makedirs(args.predictions_dir, exist_ok=True)
    setup_run_log_tee(args)

    # Reproducibility settings
    configure_reproducibility(args.seed, deterministic=args.deterministic)
    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Using seed={args.seed}, deterministic={args.deterministic}"
    )
    command_str = build_command_string()
    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Run command: {command_str}"
    )

    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Train data files ({len(args.train)}):"
    )
    if args.train:
        for path in args.train:
            print(
                f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                f"  - {path}"
            )
    else:
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] " "  - (none)"
        )

    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Valid data files ({len(args.valid)}):"
    )
    if args.valid:
        for path in args.valid:
            print(
                f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                f"  - {path}"
            )
    else:
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] " "  - (none)"
        )

    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Test data files ({len(args.test)}):"
    )
    for path in args.test:
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] " f"  - {path}"
        )
    np.set_printoptions(precision=3, suppress=True)

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"PyTorch version: {torch.__version__}"
    )
    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"CUDA available: {torch.cuda.is_available()}"
    )
    if torch.cuda.is_available():
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
            f"GPU device: {torch.cuda.get_device_name()}"
        )
    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Using device: {device}"
    )

    # Set memory fraction if specified
    if torch.cuda.is_available() and args.memory < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.memory)

    # Load data
    args.n_feat = 1 + args.word_max_len
    start_t = time.time()

    train_x, train_y = load_xy(args.train)
    valid_x, valid_y = load_xy(args.valid)
    test_x, test_y = load_xy(args.test)
    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Data loading completed in {time.time() - start_t:.1f} seconds"
    )

    dataset_summary = {
        "train": {
            "files": args.train,
            "num_files": len(args.train),
            "num_rows": int(len(train_y)),
        },
        "valid": {
            "files": args.valid,
            "num_files": len(args.valid),
            "num_rows": int(len(valid_y)),
        },
        "test": {
            "files": args.test,
            "num_files": len(args.test),
            "num_rows": int(len(test_y)),
        },
    }
    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Loaded rows - train: {dataset_summary['train']['num_rows']}, "
        f"valid: {dataset_summary['valid']['num_rows']}, "
        f"test: {dataset_summary['test']['num_rows']}"
    )
    write_run_metadata(args, command_str, dataset_summary)

    # Process labels
    if len(train_y) > 0:
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Dataset stats (train before log transform):"
        )
        print(format_data_statistics("train before log", train_x, train_y), end="")

    if args.regress_actual:
        target_floor = args.regress_min
    else:
        if len(train_y) > 0:
            train_y = np.log(train_y)
        if len(valid_y) > 0:
            valid_y = np.log(valid_y)
        test_y = np.log(test_y)
        target_floor = np.log(args.regress_min)

    if len(train_y) > 0:
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Dataset stats (train before floor clipping):"
        )
        print(format_data_statistics("train before rmin", train_x, train_y), end="")
        floor_stats_msg = (
            f"target_floor {target_floor:.2f}, "
            f"# train_y < min {np.sum(train_y < target_floor):.2f}\n\n"
        )
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {floor_stats_msg.strip()}"
        )
        train_y[train_y < target_floor] = target_floor

    if len(valid_y) > 0:
        valid_y[valid_y < target_floor] = target_floor
    test_y[test_y < target_floor] = target_floor

    if len(train_y) > 0:
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Dataset stats (train):"
        )
        print(format_data_statistics("train", train_x, train_y), end="")
    if len(valid_y) > 0:
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Dataset stats (valid):"
        )
        print(format_data_statistics("valid", valid_x, valid_y), end="")
    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Dataset stats (test):"
    )
    print(format_data_statistics("test", test_x, test_y), end="")

    # Create datasets and data loaders
    train_dataset = AOLDataset(train_x, train_y) if len(train_y) > 0 else None
    valid_dataset = AOLDataset(valid_x, valid_y) if len(valid_y) > 0 else None
    test_dataset = AOLDataset(test_x, test_y)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    train_loader = create_dataloader(
        train_dataset, args, shuffle=True, loader_generator=loader_generator
    )
    valid_loader = create_dataloader(
        valid_dataset, args, shuffle=False, loader_generator=loader_generator
    )
    test_loader = create_dataloader(
        test_dataset, args, shuffle=False, loader_generator=loader_generator
    )

    # Create model
    model = AOLModel(args).to(device)
    print(
        f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}"
    )

    # Create optimizer and loss function
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    # TensorBoard writer
    summary_run_dir = os.path.join(args.summary_dir, f"{args.save_name}_{args.seed}")
    writer = SummaryWriter(summary_run_dir)

    # Training or evaluation
    if not args.evaluate:
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting training"
        )
        if train_loader is None or valid_loader is None:
            raise ValueError(
                "Training and validation data are required for training mode"
            )
        run_training(
            model,
            optimizer,
            train_loader,
            valid_loader,
            test_loader,
            args,
            writer,
            device,
            criterion,
        )
    else:
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting evaluation"
        )
        start_t = time.time()

        if args.resume_training:
            checkpoint = torch.load(args.resume_training, map_location=device)
            model_state_dict, _ = extract_checkpoint_state(checkpoint)
            model.load_state_dict(model_state_dict)
            print(
                f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                f"Restored model from checkpoint: {args.resume_training}"
            )

        results = {}
        if train_loader is not None:
            train_loss, train_output, train_actuals = evaluate(
                model, train_loader, criterion, device
            )
            results["train_loss"] = train_loss
            results["train_output"] = train_output.squeeze()
            results["train_actuals"] = train_actuals.squeeze()
            print(
                f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Train loss: {train_loss:.4f}"
            )

        if valid_loader is not None:
            valid_loss, valid_output, valid_actuals = evaluate(
                model, valid_loader, criterion, device
            )
            results["valid_loss"] = valid_loss
            results["valid_output"] = valid_output.squeeze()
            results["valid_actuals"] = valid_actuals.squeeze()
            print(
                f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Valid loss: {valid_loss:.4f}"
            )

        test_loss, test_output, test_actuals = evaluate(
            model, test_loader, criterion, device
        )
        results["test_loss"] = test_loss
        results["test_output"] = test_output.squeeze()
        results["test_actuals"] = test_actuals.squeeze()
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Test loss: {test_loss:.4f}"
        )

        # Save results to predictions_dir
        os.makedirs(args.predictions_dir, exist_ok=True)
        save_path = os.path.join(args.predictions_dir, f"{args.save_name}_res.npz")

        # Ensure subdirectory exists if save_name contains path
        if os.path.dirname(save_path):
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

        np.savez(save_path, **results)
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Saved evaluation results: {save_path}"
        )

        eval_time = time.time() - start_t
        print(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Evaluation completed in {eval_time:.2f} seconds"
        )

    writer.close()


if __name__ == "__main__":
    main()
