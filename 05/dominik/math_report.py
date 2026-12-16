"""Report helpers for part A: tables and figures from the cached generations and logs.

Used by `dominik.ipynb`; all heavy work (generation, training) is in `run_pipeline.py`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from math_eval import NUMBER, is_correct, mcnemar, sample_diversity, score, summarize
from math_eval import _clean_number as clean_number
from matplotlib.figure import Figure
from run_pipeline import STAGES, TEST_SETS, load_generations, stage_dir
from utils.train import load_log_history, plot_learning_curves

FIGURES = Path(__file__).resolve().parent / "figures"
STAGE_NAMES = {"base": "bazowy", "sft": "SFT", "dpo_1k": "DPO 1K", "dpo_5k": "DPO 5K"}
SET_NAMES = {"test_gsm8k": "GSM8K", "test_svamp": "SVAMP"}


def scored(stage: str, test_set: str) -> pd.DataFrame:
    """Scored generations of one stage on one test set (`score` rows)."""
    return score(load_generations(stage, test_set))


def all_scored() -> dict[tuple[str, str], pd.DataFrame]:
    return {(s, t): scored(s, t) for s in STAGES for t in TEST_SETS}


def results_table(dfs: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    """One row per (test set, stage) with all `summarize` metrics: GSM8K stages, then SVAMP."""
    rows = [
        {"zbiór": SET_NAMES[t], "etap": STAGE_NAMES[s], **summarize(dfs[s, t])}
        for t in TEST_SETS
        for s in STAGES
        if (s, t) in dfs
    ]
    return pd.DataFrame(rows).set_index(["zbiór", "etap"])


def mcnemar_table(dfs: dict[tuple[str, str], pd.DataFrame], metric: str = "strict") -> pd.DataFrame:
    """McNemar between consecutive / interesting stage pairs, on each test set."""
    pairs = [("base", "sft"), ("sft", "dpo_1k"), ("sft", "dpo_5k"), ("dpo_1k", "dpo_5k")]
    rows = []
    for t in TEST_SETS:
        for a, b in pairs:
            da, db = dfs[(a, t)], dfs[(b, t)]
            assert list(da["id"]) == list(db["id"])
            r = mcnemar(list(da[metric]), list(db[metric]))
            rows.append(
                {
                    "zbiór": SET_NAMES[t],
                    "A → B": f"{STAGE_NAMES[a]} → {STAGE_NAMES[b]}",
                    "acc A": da[metric].mean(),
                    "acc B": db[metric].mean(),
                    "tylko A": r["a_only"],
                    "tylko B": r["b_only"],
                    "p (McNemar)": r["p_value"],
                }
            )
    return pd.DataFrame(rows)


def diversity_table() -> pd.DataFrame:
    """Sampled diversity (4 samples, T=0.7, 50 GSM8K questions) per stage."""
    rows = []
    for s in STAGES:
        df = score(load_generations(s, "samples"))
        rows.append({"etap": STAGE_NAMES[s], **sample_diversity(df)})
    return pd.DataFrame(rows).set_index("etap")


# --- learning curves ---


def logs() -> dict[str, pd.DataFrame]:
    return {STAGE_NAMES[s]: load_log_history(stage_dir(s)) for s in STAGES[1:]}


def sft_curves() -> Figure:
    """SFT curves; the step-0 validation point (base model, `sft_start_loss.py`) if measured."""
    metrics = ("loss", "mean_token_accuracy", "learning_rate")
    fig = plot_learning_curves({"SFT": logs()["SFT"]}, metrics=metrics, ncols=3)
    start = stage_dir("sft") / "start_eval.json"
    if start.exists():
        base = json.loads(start.read_text())["base"]
        for ax, m in zip(fig.axes[:2], metrics[:2], strict=True):
            ax.plot(0, base[f"eval_{m}"], "o", color="C1", label="bazowy, krok 0 (eval)")
            ax.legend()
    fig.suptitle("SFT: krzywe uczenia (linia przerywana: walidacja)")
    fig.tight_layout()
    return fig


def dpo_curves(x: str = "epoch") -> Figure:
    """DPO curves of both runs. `x="epoch"` puts 1K and 5K on a common 0..1 axis."""
    runs = {k: v for k, v in logs().items() if k.startswith("DPO")}
    metrics = (
        "loss",
        "rewards/margins",
        "rewards/accuracies",
        "rewards/chosen",
        "rewards/rejected",
        "logps/chosen",
    )
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, m in zip(axes.flat, metrics, strict=True):
        for name, df in runs.items():
            for col, style in ((m, "-"), (f"eval_{m}", "--")):
                if col in df:
                    part = df.dropna(subset=[col])
                    ax.plot(part[x], part[col], style, label=f"{name}{' (eval)' * (style == '--')}")
        ax.set_title(m)
        ax.set_xlabel(x)
        ax.legend(fontsize=8)
    fig.suptitle("DPO na modelu SFT: 1K vs 5K par (przerywana: 200 par walidacyjnych)")
    fig.tight_layout()
    return fig


def accuracy_figure(table: pd.DataFrame) -> Figure:
    """Strict and lenient accuracy with 95% Wilson intervals, per stage and test set."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (zbior, part) in zip(axes, table.groupby(level=0, sort=False), strict=True):
        part = part.droplevel(0)
        xs = range(len(part))
        for off, col, color in ((-0.18, "strict", "C0"), (0.18, "lenient", "C1")):
            y = part[f"acc_{col}"]
            err = [y - part[f"acc_{col}_lo"], part[f"acc_{col}_hi"] - y]
            ax.bar([x + off for x in xs], y, 0.36, yerr=err, capsize=3, color=color, label=col)
        ax.set_xticks(list(xs), part.index)
        ax.set_title(zbior)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("accuracy")
    axes[0].legend()
    fig.tight_layout()
    return fig


def save(fig: Figure, name: str) -> Path:
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# --- manual analysis ---

NUMBER_RE = re.compile(NUMBER)
_ANSWER_MARK = re.compile(r"####\s*\S+|\\boxed\{")


def auto_flags(response: str, n_tokens: int, eos: bool) -> list[str]:
    """Mechanical hints for the manual analysis (the error type itself is judged by hand)."""
    flags = []
    if not eos:
        flags.append("limit tokenów")
    m = _ANSWER_MARK.search(response)
    if m is None:
        flags.append("brak formatu")
    elif len(response) - m.end() > 80:
        flags.append("pisze dalej po wyniku")
    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    if len(lines) >= 6 and len(set(lines)) <= len(lines) / 2:
        flags.append("pętla")
    return flags


def side_by_side(
    dfs: dict[tuple[str, str], pd.DataFrame], ids: list[str], test_set: str = "test_gsm8k"
) -> pd.DataFrame:
    """Long table: one row per (question, stage) with the answer, correctness and flags."""
    rows = []
    for s in STAGES:
        df = dfs[(s, test_set)].set_index("id")
        for i in ids:
            r = df.loc[i]
            rows.append(
                {
                    "id": i,
                    "etap": STAGE_NAMES[s],
                    "gold": r["gold"],
                    "pred": r["pred"],
                    "strict": r["strict"],
                    "lenient": r["lenient"],
                    "tokeny": r["n_tokens"],
                    "flagi": ", ".join(auto_flags(r["response"], r["n_tokens"], r["eos"])),
                    "response": r["response"],
                }
            )
    return pd.DataFrame(rows)


def flips(
    dfs: dict[tuple[str, str], pd.DataFrame],
    a: str,
    b: str,
    test_set: str = "test_gsm8k",
    metric: str = "strict",
) -> pd.DataFrame:
    """Questions where stage `b` differs from `a`: `fixed` (b right) and `broken` (b wrong)."""
    da, db = dfs[(a, test_set)].set_index("id"), dfs[(b, test_set)].set_index("id")
    diff = da[metric] != db[metric]
    out = pd.DataFrame(
        {
            "zmiana": db.loc[diff, metric].map({True: "naprawione", False: "zepsute"}),
            "gold": da.loc[diff, "gold"],
            f"pred {STAGE_NAMES[a]}": da.loc[diff, "pred"],
            f"pred {STAGE_NAMES[b]}": db.loc[diff, "pred"],
            f"odp. {STAGE_NAMES[a]}": da.loc[diff, "response"],
            f"odp. {STAGE_NAMES[b]}": db.loc[diff, "response"],
        }
    )
    return out.sort_values("zmiana")


# --- consistency diagnostics (DPO 5K) ---


def _consistent(r: pd.Series) -> bool | None:
    """Does the `#### N` answer equal the last number of the reasoning before it?"""
    if r["source"] != "hash":
        return None
    nums = NUMBER_RE.findall(r["response"].split("####")[0])
    return is_correct(clean_number(nums[-1]), r["pred"]) if nums else None


def _gold_in_reasoning(r: pd.Series) -> bool:
    return any(is_correct(clean_number(n), r["gold"]) for n in NUMBER_RE.findall(r["response"]))


def consistency_table(dfs: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    """Per stage and test set:

    - `niespójne`: share of `####` answers that differ from the last computed number,
    - `błędne`: number of wrong (lenient) answers,
    - `złota w toku (błędne)`: share of wrong answers whose reasoning contains the gold
      number somewhere (the model computed it, then wrote something else or kept going),
    - `blok output`: share of answers with an invented ```output``` block (base model).
    """
    rows = []
    for t in TEST_SETS:
        for s in STAGES:
            df = dfs[s, t]
            cons = df.apply(_consistent, axis=1).dropna()
            wrong = df[~df["lenient"]]
            rows.append(
                {
                    "zbiór": SET_NAMES[t],
                    "etap": STAGE_NAMES[s],
                    "niespójne": 1 - cons.mean() if len(cons) else float("nan"),
                    "błędne": len(wrong),
                    "złota w toku (błędne)": wrong.apply(_gold_in_reasoning, axis=1).mean(),
                    "blok output": df["response"].str.contains("```output").mean(),
                }
            )
    return pd.DataFrame(rows).set_index(["zbiór", "etap"])
