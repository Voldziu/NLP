"""`Trainer` log history as a DataFrame, and learning curves."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from transformers import Trainer


def save_log_history(trainer: Trainer, out_dir: str | Path) -> pd.DataFrame:
    """Saves `trainer.state.log_history` to `out_dir/log_history.csv`."""
    df = pd.DataFrame(trainer.state.log_history)
    df.to_csv(Path(out_dir) / "log_history.csv", index=False)
    return df


def load_log_history(out_dir: str | Path) -> pd.DataFrame:
    """Loads `out_dir/log_history.csv` written by `train_sft` / `train_dpo`."""
    return pd.read_csv(Path(out_dir) / "log_history.csv")


def plot_learning_curves(
    runs: dict[str, pd.DataFrame],
    metrics: tuple[str, ...] = ("loss",),
    *,
    ncols: int = 2,
) -> Figure:
    """Learning curves: one panel per metric, one line per training run.

    `runs = {"DPO 1K": log1, "DPO 5K": log5}`. A metric `m` also draws `eval_m` if present.
    For DPO e.g. `metrics=("loss", "rewards/margins", "rewards/accuracies")`.
    """
    nrows = -(-len(metrics) // ncols)
    fig, axes = plt.subplots(
        nrows, min(ncols, len(metrics)), figsize=(6 * ncols, 4 * nrows), squeeze=False
    )
    for ax, metric in zip(axes.flat, metrics, strict=False):
        for name, df in runs.items():
            if metric in df:
                part = df.dropna(subset=[metric])
                ax.plot(part["step"], part[metric], label=f"{name}")
            if f"eval_{metric}" in df:
                part = df.dropna(subset=[f"eval_{metric}"])
                ax.plot(part["step"], part[f"eval_{metric}"], "--", label=f"{name} (eval)")
        ax.set_title(metric)
        ax.set_xlabel("step")
        ax.legend()
    for ax in list(axes.flat)[len(metrics) :]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig
