"""Moduł do sondowania (linear probing) reprezentacji modeli językowych.

Zadanie 4, Część II (Piotrek):
- budowa zbiorów danych z `tasksource/babi_nli` (`agents-motivations`, `compound-coreference`),
- statystyki zbiorów i baseline klasy większościowej,
- zbieranie aktywacji `block_output` dla wszystkich warstw i pozycji (od końca sekwencji),
- trening liniowych sond (`LogisticRegression`) oraz obliczanie accuracy i macro-F1,
- zadanie kontrolne i selektywność (Hewitt & Liang, 2019),
- ewaluacja zachowania modelu (next-token prediction + Logit Lens).
"""

from __future__ import annotations

import inspect
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. Budowa zbiorów danych z tasksource/babi_nli
# ---------------------------------------------------------------------------

_MOTIV_RE = re.compile(
    r"^(?P<name>[A-Z][a-z]+)\s+"
    r"(?:went|journeyed|moved|travelled|traveled|walked|ran)\s+"
    r"(?:back\s+)?to\s+the\s+(?P<room>[a-zA-Z][a-zA-Z\s]*?)\s+"
    r"because\s+(?:he|she|they)\s+(?:was|were|is|are)\s+(?P<mot>[a-zA-Z]+)\.?\s*$"
)

_COREF_HYP_RE = re.compile(
    r"^(?P<prefix>.+?\b(?:is|was)\s+in\s+the)\s+(?P<room>[a-zA-Z][a-zA-Z\s]*?)\.?\s*$",
    flags=re.IGNORECASE,
)


def _load_split(dataset_or_split: str | Dataset, subset: str) -> Dataset:
    """Akceptuje albo nazwę splitu ('train'/'test'), albo gotowy obiekt HuggingFace Dataset."""
    if isinstance(dataset_or_split, str):
        return load_dataset("tasksource/babi_nli", subset, split=dataset_or_split)
    return dataset_or_split


def _normalize_room_label(room: str) -> str:
    """Normalizuje etykietę pomieszczenia do pierwszego słowa (np. 'living room' -> 'living')."""
    return room.strip().lower().split()[0]


def build_motivations_dataset(
    split: str | Dataset,
    *,
    return_metadata: bool = False,
) -> list[tuple[str, str]] | tuple[list[tuple[str, str]], list[dict[str, str]]]:
    """Buduje zbiór `(text, label)` dla zadania `agents-motivations` (tylko `label == 1`).

    Przykład transformacji hipotezy:
        "Sumit went to the garden because she was bored."
        -> text:  "Sumit is bored. Sumit will go to the"
        -> label: "garden" (pierwsze słowo nazwy pomieszczenia, np. 'living room' -> 'living').
    """
    ds = _load_split(split, "agents-motivations")
    examples: list[tuple[str, str]] = []
    meta: list[dict[str, str]] = []

    for row in ds:
        if row["label"] != 1:
            continue
        hyp = " ".join(row["hypothesis"].strip().split())
        m = _MOTIV_RE.match(hyp)
        if not m:
            continue
        name = m.group("name")
        room = _normalize_room_label(m.group("room"))
        mot = m.group("mot").strip().lower()
        text = f"{name} is {mot}. {name} will go to the"
        examples.append((text, room))
        meta.append({"name": name, "motivation": mot, "room": room, "hypothesis": hyp})

    if return_metadata:
        return examples, meta
    return examples


def build_coreference_dataset(
    split: str | Dataset,
    *,
    return_metadata: bool = False,
) -> list[tuple[str, str]] | tuple[list[tuple[str, str]], list[dict[str, str]]]:
    """Buduje zbiór `(text, label)` dla zadania `compound-coreference` (tylko `label == 1`).

    Przykład transformacji (premisa + początek hipotezy):
        premise:    "John and Daniel went to the office. After that they went back to the kitchen."
        hypothesis: "John is in the kitchen."
        -> text:  "John and Daniel went to the office. After that they went back to the kitchen. John is in the"
        -> label: "kitchen"
    """
    ds = _load_split(split, "compound-coreference")
    examples: list[tuple[str, str]] = []
    meta: list[dict[str, str]] = []

    for row in ds:
        if row["label"] != 1:
            continue
        premise = " ".join(row["premise"].strip().split())
        hyp = " ".join(row["hypothesis"].strip().split())
        m = _COREF_HYP_RE.match(hyp)
        if not m:
            continue
        prefix = m.group("prefix").strip()
        room = _normalize_room_label(m.group("room"))
        subject = prefix.split()[0]
        text = f"{premise} {prefix}"
        examples.append((text, room))
        meta.append({"name": subject, "room": room, "premise": premise, "hypothesis": hyp})

    if return_metadata:
        return examples, meta
    return examples


# ---------------------------------------------------------------------------
# 2. Statystyki zbiorów i baseline klasy większościowej
# ---------------------------------------------------------------------------

def dataset_stats(
    train_data: Sequence[tuple[str, str]],
    test_data: Sequence[tuple[str, str]],
    task_name: str = "",
) -> dict[str, Any]:
    """Oblicza liczności, rozkład etykiet oraz baseline klasy większościowej (na zbiorze testowym)."""
    y_train = [y for _, y in train_data]
    y_test = [y for _, y in test_data]

    train_counts = Counter(y_train)
    test_counts = Counter(y_test)
    majority_class, _ = train_counts.most_common(1)[0]

    majority_preds = [majority_class] * len(y_test)
    majority_acc = accuracy_score(y_test, majority_preds)
    majority_f1 = f1_score(y_test, majority_preds, average="macro", zero_division=0)

    labels = sorted(set(y_train) | set(y_test))
    dist_df = pd.DataFrame(
        {
            "label": labels,
            "train_count": [train_counts[c] for c in labels],
            "train_pct": [round(100.0 * train_counts[c] / len(y_train), 2) for c in labels],
            "test_count": [test_counts[c] for c in labels],
            "test_pct": [round(100.0 * test_counts[c] / len(y_test), 2) for c in labels],
        }
    )

    return {
        "task": task_name,
        "n_train": len(train_data),
        "n_test": len(test_data),
        "n_classes": len(labels),
        "labels": labels,
        "majority_class": majority_class,
        "majority_acc": float(majority_acc),
        "majority_f1": float(majority_f1),
        "distribution": dist_df,
    }


def make_position_labels(
    tok: Any,
    sample_text: str,
    positions: Sequence[int],
    *,
    generic_names: Sequence[str] | None = None,
) -> list[str]:
    """Tworzy czytelne etykiety osi X dla indeksów pozycji liczonych od końca (np. -6..-1)."""
    if generic_names is not None:
        return [f"{p} ({name})" for p, name in zip(positions, generic_names)]
    ids = tok.encode(sample_text, add_special_tokens=False)
    labels = []
    for p in positions:
        raw = tok.decode([ids[p]])
        token_str = raw.replace("\n", "\\n").strip() or repr(raw)
        labels.append(f"{p}\n'{token_str}'")
    return labels


# ---------------------------------------------------------------------------
# 3. Zbieranie aktywacji (`block_output`)
# ---------------------------------------------------------------------------

def _ensure_pad_token(tok: Any) -> None:
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token


def _collect_all_hidden_states(
    model: torch.nn.Module,
    tok: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    positions: Sequence[int],
    batch_size: int = 32,
) -> dict[tuple[int, int], np.ndarray]:
    """Zbiera aktywacje `block_output` przez `output_hidden_states=True` w jednym przebiegu.

    Używamy right-paddingu z maską uwagi (`attention_mask`) i indeksujemy rzeczywistą
    długość każdej sekwencji `L_i + pos` (dla `pos < 0`). Dzięki masce przyczynowej
    w modelach autoregresyjnych reprezentacje tokenów nie-paddingowych są identyczne
    jak przy pojedynczym przebiegu bez paddingu.

    W `GPTNeoXForCausalLM` (`EleutherAI/pythia-70m`):
    - `hidden_states[0]` to wejściowe embeddingi,
    - `hidden_states[layer + 1]` to wyjście bloku `layer` (`block_output`).
    """
    _ensure_pad_token(tok)
    orig_padding_side = tok.padding_side
    tok.padding_side = "right"

    device = next(model.parameters()).device
    model.eval()

    buffers: dict[tuple[int, int], list[np.ndarray]] = {
        (layer, pos): [] for layer in layers for pos in positions
    }

    try:
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_texts = list(texts[start : start + batch_size])
                enc = tok(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to(device)
                lengths = enc["attention_mask"].sum(dim=1)  # (B,)
                min_len = int(lengths.min().item())
                neg_positions = [p for p in positions if p < 0]
                required_len = max(abs(p) for p in neg_positions) if neg_positions else 0
                if min_len < required_len:
                    raise ValueError(
                        f"Najkrótsza sekwencja ma długość {min_len} tokenów, "
                        f"a wymagane są pozycje {list(positions)}."
                    )

                out = model(**enc, output_hidden_states=True)
                hidden_states = out.hidden_states  # tuple długości num_layers + 1
                batch_idx = torch.arange(len(batch_texts), device=device)

                for layer in layers:
                    h = hidden_states[layer + 1]  # (B, T, D)
                    for pos in positions:
                        tok_idx = lengths + pos if pos < 0 else torch.full_like(lengths, pos)
                        vecs = h[batch_idx, tok_idx].detach().float().cpu().numpy()
                        buffers[(layer, pos)].append(vecs)
    finally:
        tok.padding_side = orig_padding_side

    return {k: np.concatenate(v, axis=0) for k, v in buffers.items()}


def _collect_layer_pyvene(
    model: torch.nn.Module,
    tok: Any,
    texts: Sequence[str],
    layer: int,
    positions: Sequence[int],
    batch_size: int = 32,
) -> dict[int, np.ndarray]:
    """Alternatywne zbieranie aktywacji dla jednej warstwy przez `pyvene.CollectIntervention`."""
    import pyvene as pv  # lokalny import - opcjonalna zależność

    _ensure_pad_token(tok)
    orig_padding_side = tok.padding_side
    tok.padding_side = "right"
    device = next(model.parameters()).device
    model.eval()

    pv_config = pv.IntervenableConfig(
        representations=[
            pv.RepresentationConfig(
                layer=layer,
                component="block_output",
                intervention_type=pv.CollectIntervention,
            )
        ]
    )
    pv_model = pv.IntervenableModel(pv_config, model=model)
    pv_model.set_device(device)

    buffers: dict[int, list[np.ndarray]] = {pos: [] for pos in positions}
    try:
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_texts = list(texts[start : start + batch_size])
                enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True).to(device)
                lengths = enc["attention_mask"].sum(dim=1)
                for pos in positions:
                    unit_pos = [int(l.item() + pos) if pos < 0 else int(pos) for l in lengths]
                    collected = pv_model(
                        base=enc,
                        unit_locations={"base": [[u] for u in unit_pos]},
                    )[0][1][0]
                    vecs = collected.squeeze(1).detach().float().cpu().numpy()
                    buffers[pos].append(vecs)
    finally:
        tok.padding_side = orig_padding_side

    return {pos: np.concatenate(v, axis=0) for pos, v in buffers.items()}


def collect_activations(
    model: torch.nn.Module,
    tok: Any,
    texts: Sequence[str],
    layer: int,
    positions: Sequence[int],
    *,
    batch_size: int = 32,
    backend: str = "hidden_states",
) -> dict[int, np.ndarray]:
    """Zbiera aktywacje `block_output` dla wybranej warstwy i listy pozycji.

    Parametry
    ---------
    backend:
        - `"hidden_states"` (domyślny): używa `output_hidden_states=True`, szybki i bez dodatkowych zależności.
        - `"pyvene"`: używa `pv.CollectIntervention` na `block_output` (jak w `Probing_Gender.ipynb`).

    Zwraca
    ------
    Słownik `{pos: np.ndarray o kształcie (N, hidden_size)}`.
    """
    if backend == "hidden_states":
        all_acts = _collect_all_hidden_states(
            model, tok, texts, layers=[layer], positions=positions, batch_size=batch_size
        )
        return {pos: all_acts[(layer, pos)] for pos in positions}
    if backend == "pyvene":
        return _collect_layer_pyvene(model, tok, texts, layer, positions, batch_size=batch_size)
    raise ValueError(f"Nieznany backend: {backend!r}. Użyj 'hidden_states' lub 'pyvene'.")


def collect_all_activations(
    model: torch.nn.Module,
    tok: Any,
    texts: Sequence[str],
    layers: Sequence[int] | None = None,
    positions: Sequence[int] = (-6, -5, -4, -3, -2, -1),
    *,
    batch_size: int = 32,
) -> dict[tuple[int, int], np.ndarray]:
    """Zbiera aktywacje dla wszystkich podanych par `(layer, pos)` w jednym przebiegu modelu."""
    if layers is None:
        layers = list(range(model.config.num_hidden_layers))
    return _collect_all_hidden_states(
        model, tok, texts, layers=layers, positions=positions, batch_size=batch_size
    )


# ---------------------------------------------------------------------------
# 4. Trening sondy liniowej i siatka warstwa x pozycja
# ---------------------------------------------------------------------------

def train_probe(
    X_train: np.ndarray,
    y_train: Sequence[str],
    X_test: np.ndarray,
    y_test: Sequence[str],
    *,
    C: float = 0.1,
    max_iter: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Trenuje wieloklasową liniową sondę (`StandardScaler` + `LogisticRegression`)."""
    X_tr = np.ascontiguousarray(X_train, dtype=np.float64)
    X_te = np.ascontiguousarray(X_test, dtype=np.float64)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=max_iter,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipe.fit(X_tr, y_train)
    y_pred = pipe.predict(X_te)
    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    return {
        "acc": acc,
        "f1_macro": f1,
        "y_pred": y_pred,
        "pipeline": pipe,
    }


def make_control_labels(
    train_meta: Sequence[dict[str, str]],
    test_meta: Sequence[dict[str, str]],
    valid_labels: Sequence[str],
    *,
    key: str = "name",
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Tworzy deterministyczne etykiety zadania kontrolnego (Hewitt & Liang, 2019).

    Każdemu unikalnemu typowi encji (`name`) przypisywana jest losowa, stała etykieta
    pomieszczenia (wspólna dla train i test). Sonda może uzyskać wysoką dokładność
    w tym zadaniu tylko wtedy, gdy zapamiętuje tożsamość leksykalną encji zamiast
    odczytywać właściwość semantyczną zadania.
    """
    rng = np.random.default_rng(seed)
    all_keys = sorted({m[key] for m in train_meta} | {m[key] for m in test_meta})
    mapping = {k: str(rng.choice(valid_labels)) for k in all_keys}
    y_train_ctrl = [mapping[m[key]] for m in train_meta]
    y_test_ctrl = [mapping[m[key]] for m in test_meta]
    return y_train_ctrl, y_test_ctrl


def run_probing_grid(
    acts_train: dict[tuple[int, int], np.ndarray],
    y_train: Sequence[str],
    acts_test: dict[tuple[int, int], np.ndarray],
    y_test: Sequence[str],
    layers: Sequence[int],
    positions: Sequence[int],
    *,
    y_train_ctrl: Sequence[str] | None = None,
    y_test_ctrl: Sequence[str] | None = None,
    C: float = 1.0,
    max_iter: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Trenuje sondę liniową dla każdej pary `(layer, pos)` i zwraca ramkę wyników.

    Kolumna `pos` przyjmuje indeksy `0 .. len(positions)-1` (odpowiadające kolejności
    w `positions`, np. od `-6` do `-1`), co gwarantuje spójne mapowanie na `pos_labels`
    w `utils.plot.plot_layer_position_heatmap`. Oryginalny indeks względny zapisany jest
    w `rel_pos`.
    """
    rows: list[dict[str, Any]] = []
    for layer in layers:
        for pos_idx, rel_pos in enumerate(positions):
            res = train_probe(
                acts_train[(layer, rel_pos)],
                y_train,
                acts_test[(layer, rel_pos)],
                y_test,
                C=C,
                max_iter=max_iter,
                seed=seed,
            )
            row: dict[str, Any] = {
                "layer": int(layer),
                "pos": int(pos_idx),
                "rel_pos": int(rel_pos),
                "acc": res["acc"],
                "f1_macro": res["f1_macro"],
            }
            if y_train_ctrl is not None and y_test_ctrl is not None:
                ctrl_res = train_probe(
                    acts_train[(layer, rel_pos)],
                    y_train_ctrl,
                    acts_test[(layer, rel_pos)],
                    y_test_ctrl,
                    C=C,
                    max_iter=max_iter,
                    seed=seed,
                )
                row["control_acc"] = ctrl_res["acc"]
                row["selectivity"] = res["acc"] - ctrl_res["acc"]
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Zachowanie modelu: Next-Token Prediction (top-k + constrained) i Logit Lens
# ---------------------------------------------------------------------------

def _label_token_id(tok: Any, label: str) -> int:
    """Zwraca ID pierwszego tokenu etykiety ze spacją wiodącą (kontynuacja po '... the')."""
    ids = tok.encode(" " + label, add_special_tokens=False)
    return int(ids[0])


def evaluate_next_token_prediction(
    model: torch.nn.Module,
    tok: Any,
    data: Sequence[tuple[str, str]],
    candidate_labels: Sequence[str],
    *,
    top_k: Sequence[int] = (1, 5, 10),
    batch_size: int = 32,
    n_examples: int = 5,
) -> dict[str, Any]:
    """Sprawdza, czy model sam przewiduje poprawne pomieszczenie jako następny token.

    Zwraca:
    - dokładność unconstrained `top_k` (po całym słowniku ~50k tokenów),
    - dokładność `constrained_acc` (argmax wyłącznie wśród tokenów kandydatów-pomieszczeń),
    - średnią prawdopodobieństwa przypisanego poprawnej etykiecie (`mean_gold_prob`),
    - tabelę przykładowych predykcji `examples_df`.
    """
    _ensure_pad_token(tok)
    orig_padding_side = tok.padding_side
    tok.padding_side = "right"
    device = next(model.parameters()).device
    model.eval()

    texts = [x for x, _ in data]
    labels = [y for _, y in data]
    cand_list = list(candidate_labels)
    cand_ids = torch.tensor([_label_token_id(tok, c) for c in cand_list], device=device)
    label_to_tid = {c: _label_token_id(tok, c) for c in cand_list}

    max_k = max(top_k)
    hits_k = {k: 0 for k in top_k}
    constrained_hits = 0
    gold_probs: list[float] = []
    sample_rows: list[dict[str, Any]] = []

    try:
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                batch_labels = labels[start : start + batch_size]
                enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True).to(device)
                lengths = enc["attention_mask"].sum(dim=1) - 1  # indeks ostatniego tokenu
                logits = model(**enc).logits  # (B, T, V)
                batch_idx = torch.arange(len(batch_texts), device=device)
                last_logits = logits[batch_idx, lengths]  # (B, V)
                probs = torch.softmax(last_logits, dim=-1)

                _, topk_ids = torch.topk(last_logits, k=max_k, dim=-1)
                cand_logits = last_logits[:, cand_ids]  # (B, C)
                cand_preds = cand_logits.argmax(dim=-1).cpu().tolist()

                for i, (txt, gold) in enumerate(zip(batch_texts, batch_labels)):
                    gold_tid = label_to_tid[gold]
                    row_topk = topk_ids[i].cpu().tolist()
                    for k in top_k:
                        if gold_tid in row_topk[:k]:
                            hits_k[k] += 1
                    pred_cand = cand_list[cand_preds[i]]
                    if pred_cand == gold:
                        constrained_hits += 1
                    gold_probs.append(float(probs[i, gold_tid].item()))

                    if len(sample_rows) < n_examples:
                        top5_tokens = [
                            f"{tok.decode([tid]).strip()!r} ({probs[i, tid].item():.2f})"
                            for tid in row_topk[:5]
                        ]
                        sample_rows.append(
                            {
                                "prompt": txt if len(txt) <= 85 else "..." + txt[-82:],
                                "gold": gold,
                                "pred_cand": pred_cand,
                                "top5_vocab": ", ".join(top5_tokens),
                            }
                        )
    finally:
        tok.padding_side = orig_padding_side

    n = len(data)
    res: dict[str, Any] = {
        "constrained_acc": constrained_hits / n,
        "mean_gold_prob": float(np.mean(gold_probs)),
        "examples_df": pd.DataFrame(sample_rows),
    }
    for k in top_k:
        res[f"top{k}_acc"] = hits_k[k] / n
    return res


def evaluate_logit_lens(
    model: torch.nn.Module,
    tok: Any,
    acts_test: dict[tuple[int, int], np.ndarray],
    y_test: Sequence[str],
    candidate_labels: Sequence[str],
    layers: Sequence[int],
    pos: int = -1,
) -> pd.DataFrame:
    """Logit Lens na ostatniej pozycji: rzutuje `block_output` każdej warstwy przez
    `final_layer_norm` + `embed_out` modelu Pythia i mierzy constrained accuracy.

    Pozwala porównać, co jest liniowo odczytywalne przez wytrenowaną sondę,
    z tym, co sam model już zapisał w podprzestrzeni wyjściowej (unembedding).
    """
    device = next(model.parameters()).device
    final_ln = model.gpt_neox.final_layer_norm
    lm_head = model.get_output_embeddings()
    cand_list = list(candidate_labels)
    cand_ids = torch.tensor([_label_token_id(tok, c) for c in cand_list], device=device)

    rows = []
    with torch.no_grad():
        for layer in layers:
            h = torch.tensor(
                acts_test[(layer, pos)],
                dtype=next(lm_head.parameters()).dtype,
                device=device,
            )
            if layer < model.config.num_hidden_layers - 1:
                h = final_ln(h)
            logits = lm_head(h)  # (N, V)
            cand_preds = logits[:, cand_ids].argmax(dim=-1).cpu().tolist()
            pred_labels = [cand_list[idx] for idx in cand_preds]
            rows.append(
                {
                    "layer": int(layer),
                    "logit_lens_acc": float(accuracy_score(y_test, pred_labels)),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. Pomocnicze zapisywanie wykresów i podsumowanie eksperymentów
# ---------------------------------------------------------------------------

def save_plot(
    plot_obj: Any,
    filename: str,
    figures_dir: str | Path = "figures",
    save_fn: Any = None,
) -> Path:
    """Bezpiecznie zapisuje figurę zwróconą przez `plot_layer_position_heatmap` do PNG."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    fig = plot_obj[0] if isinstance(plot_obj, tuple) else plot_obj
    if hasattr(fig, "figure") and not hasattr(fig, "savefig"):
        fig = fig.figure

    if save_fn is not None:
        try:
            sig = inspect.signature(save_fn)
            if len(sig.parameters) == 2:
                save_fn(fig, out_path)
                return out_path
        except Exception:
            pass

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    return out_path


def summarize_task(
    task_name: str,
    stats: dict[str, Any],
    df: pd.DataFrame,
    pos_labels: Sequence[str],
    ntp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tworzy wiersz zbiorczej tabeli wyników dla porównania obu zadań."""
    best_row = df.loc[df["acc"].idxmax()]
    best_pos_label = pos_labels[int(best_row["pos"])].replace("\n", " ")
    last_pos_df = df[df["rel_pos"] == -1]
    best_last_row = last_pos_df.loc[last_pos_df["acc"].idxmax()]

    summary: dict[str, Any] = {
        "Zadanie": task_name,
        "N train / test": f"{stats['n_train']} / {stats['n_test']}",
        "Klasy": stats["n_classes"],
        "Baseline (maj.)": round(stats["majority_acc"], 4),
        "Best Probe Acc": round(float(best_row["acc"]), 4),
        "Best Probe F1": round(float(best_row["f1_macro"]), 4),
        "Best (warstwa, poz.)": f"L{int(best_row['layer'])}, {best_pos_label}",
        "Best Acc @ pos=-1": f"{best_last_row['acc']:.4f} (L{int(best_last_row['layer'])})",
    }
    if "selectivity" in df.columns:
        summary["Selectivity @ best"] = round(float(best_row["selectivity"]), 4)
        summary["Control Acc @ best"] = round(float(best_row["control_acc"]), 4)
    if ntp is not None:
        summary["Zero-shot Top-1"] = round(float(ntp["top1_acc"]), 4)
        summary["Zero-shot Top-5"] = round(float(ntp["top5_acc"]), 4)
        summary["Zero-shot Constrained"] = round(float(ntp["constrained_acc"]), 4)
    return summary
