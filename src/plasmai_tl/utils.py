import os
import hashlib
import subprocess
from datetime import datetime
import torch


def compute_sha256(filepath):
    """Compute SHA-256 hash of a file for experiment reproducibility and provenance."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def get_git_commit(cwd=None):
    """Retrieve current Git commit hash if in a Git repository."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd or os.getcwd(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        return res.stdout.strip() if res.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def log_model_manifest(manifest_csv_path, run_id, model_path, git_commit=None):
    """
    Append an entry to models_manifest.csv (tracked in Git per Section 9.2).
    Format: run_id \t local_path \t sha256 \t git_commit \t date
    """
    if not os.path.exists(model_path):
        return

    sha256_val = compute_sha256(model_path)
    commit = git_commit or get_git_commit(os.path.dirname(manifest_csv_path))
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    file_exists = os.path.exists(manifest_csv_path)
    with open(manifest_csv_path, "a", encoding="utf-8") as f:
        if not file_exists:
            f.write("run_id\tlocal_path\tsha256\tgit_commit\tdate\n")
        f.write(f"{run_id}\t{model_path}\t{sha256_val}\t{commit}\t{date_str}\n")


def save_full_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None,
                         history=None, model_config=None, training_config=None,
                         stats=None, input_cols=None, output_cols=None,
                         test_metrics=None, git_commit=None, duration_sec=None):
    """
    Save a comprehensive PyTorch checkpoint dictionary containing model weights,
    optimizer/scheduler state, epoch counts, full training history, architecture,
    hyperparameters, normalization statistics, test metrics, and provenance.
    """
    history = history or {}
    training_config = training_config or {}

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epochs_run": int(history.get("epochs_run", 0)),
        "best_epoch": int(history.get("best_epoch", 0)),
        "max_epochs": int(training_config.get("max_epochs", 0)),
        "best_val_loss": float(history.get("best_val_loss", float("inf"))),
        "unfrozen_at_epoch": history.get("unfrozen_at_epoch"),
        "history": {
            "train_loss": list(history.get("train_loss", [])),
            "val_loss": list(history.get("val_loss", [])),
            "val_r2": list(history.get("val_r2", [])),
        },
        "model_config": dict(model_config or {}),
        "training_config": dict(training_config),
        "stats": dict(stats or {}),
        "input_cols": list(input_cols or []),
        "output_cols": list(output_cols or []),
        "test_metrics": dict(test_metrics or {}),
        "duration_sec": float(duration_sec) if duration_sec is not None else None,
        "git_commit": git_commit or "unknown",
        "pytorch_version": torch.__version__,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


def load_full_checkpoint(checkpoint_path, device="cpu"):
    """Load a full PyTorch checkpoint saved by save_full_checkpoint."""
    return torch.load(checkpoint_path, map_location=device, weights_only=False)
