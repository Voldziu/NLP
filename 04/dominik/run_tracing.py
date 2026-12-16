"""Liczy wszystkie tracingi BoolQ i zapisuje je do `artifacts/dominik/` (cache dla notebooka).

Uruchomienie z katalogu `04/`:

    uv run python dominik/run_tracing.py            # pełne 48 warstw
    uv run python dominik/run_tracing.py --quick    # próba: 1 przykład, co 16. warstwa

Gotowe pliki są wczytywane zamiast liczone, więc przerwany przebieg można wznowić.
Modele ładowane po kolei (8 GB VRAM): najpierw utahnlp, potem gpt2-xl (+ kontrola z passage).
"""

import argparse
import gc
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from boolq import (  # noqa: E402
    CONTROL_EXAMPLES,
    EXAMPLES,
    build_input,
    char_spans,
    corrupted_over_seeds,
    example_by_name,
    load_boolq,
    tokens_in_spans,
    trace_boolq,
    trace_text,
)
from utils.infra import artifacts_dir, load_boolq_classifier, load_gpt2_xl, set_seed  # noqa: E402
from utils.tracing import NOTEBOOK_NOISE_LEVEL_GPT2_XL as NOISE  # noqa: E402

CLF_FORMAT = "q_nl_p"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    set_seed(42)
    ds = load_boolq()
    examples = EXAMPLES[:1] if args.quick else EXAMPLES
    out = artifacts_dir("dominik", "quick") if args.quick else artifacts_dir("dominik")
    layers = range(0, 48, 16) if args.quick else None

    # (kind, loader, [(example, with_passage, suffix)])
    plan = [
        ("clf", load_boolq_classifier, [(e, None, "clf") for e in examples]),
        (
            "gpt2xl",
            load_gpt2_xl,
            [(e, None, "gpt2xl") for e in examples]
            + [(e, True, "gpt2xl_passage") for e in examples if e.name in CONTROL_EXAMPLES],
        ),
    ]
    for kind, loader, jobs in plan:
        model, tok = loader()
        seed_rows = []
        for ex, with_passage, suffix in jobs:
            row = ds[ex.idx]
            kw = {"clf_format": CLF_FORMAT, "with_passage": with_passage}
            inp = build_input(tok, kind, ex, row, **kw)
            seed_rows.append(
                {
                    "name": ex.name,
                    "variant": suffix,
                    **corrupted_over_seeds(model, tok, kind, inp, noise_level=NOISE),
                }
            )
            t0 = time.time()
            trace_boolq(
                model,
                tok,
                kind,
                ex,
                row,
                **kw,
                out_dir=out,
                name=f"{ex.name}__{suffix}",
                noise_level=NOISE,
                layers=layers,
            )
            print(
                f"{ex.name}__{suffix}: {len(inp.restore or range(inp.meta['n_tokens']))} pozycji, "
                f"{inp.meta['n_tokens']} tokenów, {time.time() - t0:.0f} s",
                flush=True,
            )
        pd.DataFrame(seed_rows).to_csv(out / f"seeds__{kind}.csv", index=False)

        # Demo pkt 3a: dowolne tokeny do zaszumienia. W „Is the House of Representatives the
        # same as Congress?” zaszumiamy „Congress” zamiast podmiotu.
        if not args.quick:
            ex = example_by_name("house_of_reps")
            inp = build_input(tok, kind, ex, ds[ex.idx], clf_format=CLF_FORMAT)
            congress = [
                p
                for p in tokens_in_spans(tok, inp.text, char_spans(inp.text, "congress"))
                if p in inp.question
            ]
            trace_text(
                model,
                tok,
                kind,
                inp.text,
                congress,
                restore_positions=inp.restore,
                out_dir=out,
                name=f"house_of_reps_congress__{kind}",
                noise_level=NOISE,
            )
        del model, tok  # zwalniamy VRAM przed załadowaniem drugiego modelu
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
