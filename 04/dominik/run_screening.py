"""Wybór formatu utahnlp i screening kandydatów (kroki 1–4 z PORADNIK.md).

Uruchomienie z katalogu `04/`:  `uv run python dominik/run_screening.py`

Zapisuje do `artifacts/dominik/`:
- `clf_formats.csv`: dokładność utahnlp dla formatów wejścia (50 losowych przykładów),
- `screen_all_clf.csv`: utahnlp (`q_nl_p`) na wszystkich kandydatach, szum w pytaniu i wszędzie,
- `screen_all_gpt2xl.csv`, `screen_all_gpt2xl_2shot.csv`: gpt2-xl 0-shot i 2-shot.
Czas: ok. 20 min na RTX 5060.
"""

import gc
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from boolq import (  # noqa: E402
    candidates,
    evaluate_clf_formats,
    example_from_candidate,
    load_boolq,
    pick_shots,
    screen,
)
from utils.infra import artifacts_dir, load_boolq_classifier, load_gpt2_xl, set_seed  # noqa: E402
from utils.tracing import NOTEBOOK_NOISE_LEVEL_GPT2_XL as NOISE  # noqa: E402


def main() -> None:
    set_seed(42)
    out = artifacts_dir("dominik")
    ds, train = load_boolq(), load_boolq("train")

    clf, tok = load_boolq_classifier()
    short = [i for i in range(len(ds)) if len(tok(ds[i]["passage"])["input_ids"]) <= 300]
    fmt_idx = np.random.default_rng(42).choice(short, 50, replace=False)
    evaluate_clf_formats(clf, tok, ds, fmt_idx).to_csv(out / "clf_formats.csv")

    cand = candidates(ds, tok)
    examples = [example_from_candidate(r) for r in cand.itertuples()]
    sc = screen(
        clf,
        tok,
        "clf",
        examples,
        ds,
        noise_modes=("question", "all"),
        noise_level=NOISE,
        clf_format="q_nl_p",
    )
    sc["q_gpt2"] = [e.q_gpt2 for e in examples]
    sc.to_csv(out / "screen_all_clf.csv", index=False)
    shots = pick_shots(train, tok)
    del clf, tok
    gc.collect()
    torch.cuda.empty_cache()

    model, tok = load_gpt2_xl()
    for suffix, kw in (("", {}), ("_2shot", {"shots": shots})):
        s = screen(model, tok, "gpt2xl", examples, ds, noise_level=NOISE, **kw)
        s["q_gpt2"] = [e.q_gpt2 for e in examples]
        s["subject_cased"] = [e.subject_gpt2 for e in examples]
        s.to_csv(out / f"screen_all_gpt2xl{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
