"""Causal tracing na BoolQ (Zadanie 4, Część I, plan pkt 3).

Ten moduł to „modyfikacja kodu” z pkt 3a–b. Pętlę tracingu (szum, przywracanie,
warstwy × pozycje × strumienie) bierze z `utils.tracing`, a sam dokłada:

- dane: wczytanie BoolQ, kandydaci z wyraźną encją, tabela `Example`,
- formaty wejścia dla obu modeli (gpt2-xl: samo pytanie; utahnlp: passage + pytanie),
- `score_fn` z P(Yes) / P(No) dla głowicy LM i dla klasyfikatora,
- wybór tokenów do zaszumienia i do przywracania (`build_input`),
- `trace_boolq` / `trace_text`: dowolny przykład, dowolne zaszumione tokeny,
- selekcję przykładów (`screen`) i analizę zbiorczą w stylu ROME (`category_curves`).

Słowniczek pojęć i mapa „punkt polecenia → kod”: `PORADNIK.md` obok.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from matplotlib.figure import Figure
from tqdm.auto import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from utils.plot import save_figure
from utils.tracing import (
    STREAMS,
    TraceResult,
    run_clean,
    run_corrupted,
    trace_all_streams,
)
from utils.tracing.scores import ScoreFn, target_token_id

Kind = Literal["gpt2xl", "clf"]
"""`gpt2xl`: gpt2-xl z głowicą LM; `clf`: utahnlp/boolq_gpt2-xl_seed-1 (klasyfikator)."""

NoiseMode = Literal["question", "all"]
"""`question`: zaszumiamy encję tylko w pytaniu; `all`: także wszystkie wystąpienia w passage."""

# ---------------------------------------------------------------------------
# Dane
# ---------------------------------------------------------------------------


def load_boolq(split: str = "validation") -> Dataset:
    """BoolQ z HF. Kolumny: `question` (małe litery, bez „?”), `answer` (bool), `passage`."""
    return load_dataset("google/boolq", split=split)


_CONNECTORS = r"(?:of|the|and|from|de|la|le|du|von|van|in|for|on|at|a|&)"
_CAP_WORD = r"[A-Z0-9][\w'’.\-]*"
_CAP_PHRASE = re.compile(rf"{_CAP_WORD}(?:\s+(?:{_CONNECTORS}\s+)*{_CAP_WORD})*")
_STOP = {"the", "it", "a", "an", "in", "is", "this", "he", "she", "they", "there", "i"}


def find_entity(question: str, passage: str) -> str | None:
    """Jednostka nazewnicza z passage (w oryginalnej pisowni), która występuje w pytaniu.

    Bierzemy frazy pisane wielką literą (z łącznikami „of”, „the”, „and”…) i wszystkie ich
    spójne podfrazy; zwracamy najdłuższą, której wersja małymi literami jest w pytaniu jako
    całe słowa. Np. „Harry Potter and the Escape from Gringotts” dla
    „is harry potter and the escape from gringotts a roller coaster ride”.
    """
    best: str | None = None
    for m in _CAP_PHRASE.finditer(passage):
        words = m.group().split()
        for i in range(len(words)):
            for j in range(len(words), i, -1):
                cand = " ".join(words[i:j]).strip(".,")
                low = cand.lower()
                if low in _STOP or len(low) < 3 or not cand[0].isupper():
                    continue
                if best is not None and len(cand) <= len(best):
                    break
                if re.search(rf"(?<!\w){re.escape(low)}(?!\w)", question):
                    best = cand
                    break
    return best


@dataclass(frozen=True)
class Example:
    """Jeden przykład do tracingu.

    - `idx`: indeks w splicie `validation`,
    - `q_gpt2`: pytanie dla gpt2-xl z poprawioną wielkością liter i „?”,
    - `subject_gpt2`: encja w `q_gpt2` (dokładny podciąg),
    - `subject_clf`: ta sama encja małymi literami, jak w oryginalnym pytaniu BoolQ.
    """

    name: str
    idx: int
    q_gpt2: str
    subject_gpt2: str
    subject_clf: str


def example_from_candidate(row: Any) -> Example:
    """`Example` z wiersza `candidates()`: encja w pytaniu gpt2-xl dostaje pisownię z passage.

    Inne nazwy własne w pytaniu zostają małymi literami (w `EXAMPLES` poprawione ręcznie).
    """
    q = re.sub(
        rf"(?<!\w){re.escape(row.subject)}(?!\w)",
        lambda _: row.subject_cased,
        row.question,
        count=1,
    )
    q = q[0].upper() + q[1:] + "?"
    name = re.sub(r"\W+", "_", row.subject).strip("_")[:24] + f"_{row.idx}"
    return Example(name, int(row.idx), q, row.subject_cased, row.subject)


def pick_shots(train: Dataset, tokenizer: PreTrainedTokenizerBase, n_scan: int = 400) -> list[Shot]:
    """2-shot z `train`: pierwsze pytanie True i pierwsze False z wielowyrazową encją."""
    tc = candidates(train.select(range(n_scan)), tokenizer)
    tc = tc[tc.subject_cased.str.count(" ") >= 1]
    return [
        (example_from_candidate(tc[tc.answer == ans].iloc[0]).q_gpt2, ans) for ans in (True, False)
    ]


EXAMPLES: list[Example] = [
    # True
    Example(
        "michigan", 1578, "Does Michigan have the stand-your-ground law?", "Michigan", "michigan"
    ),
    Example(
        "wcws",
        346,
        "Is Women's College World Series double elimination?",
        "Women's College World Series",
        "women's college world series",
    ),
    Example("colombia", 3200, "Did Colombia make it to the round of 16?", "Colombia", "colombia"),
    Example(
        "house_of_cards",
        1200,
        "Is House of Cards based on the British series?",
        "House of Cards",
        "house of cards",
    ),
    Example(
        "house_of_reps",
        1762,
        "Is the House of Representatives the same as Congress?",
        "House of Representatives",
        "house of representatives",
    ),
    Example("estonia", 2142, "Did Estonia used to be part of Russia?", "Estonia", "estonia"),
    # False
    Example(
        "brazil", 1104, "Has Brazil ever been eliminated in the group stage?", "Brazil", "brazil"
    ),
    Example(
        "new_hampshire",
        695,
        "Is there a seat belt law in New Hampshire?",
        "New Hampshire",
        "new hampshire",
    ),
    Example(
        "ursa_major", 1562, "Is the Big Dipper the same as Ursa Major?", "Ursa Major", "ursa major"
    ),
    Example(
        "mycosis",
        954,
        "Is Mycosis fungoides caused by a fungal infection?",
        "Mycosis fungoides",
        "mycosis fungoides",
    ),
]
"""10 przykładów do tracingu (6 True, 4 False), wybranych przez `screen` na 1639 kandydatach.

Kryteria: utahnlp odpowiada poprawnie z `p_pred ≥ 0,7` i zaszumienie encji w pytaniu obniża
`p_pred` o ≥ 0,1; przy True preferowane przykłady, w których gpt2-xl też reaguje (spadek ≳ 0,08).
Przykładów False spełniających kryteria jest mało (18/166), stąd proporcja 6:4.
"""

CONTROL_EXAMPLES = ("colombia", "brazil", "estonia")
"""Kontrola: gpt2-xl na tym samym wejściu co utahnlp (passage + pytanie + „Answer:”)."""


def example_by_name(name: str) -> Example:
    return next(e for e in EXAMPLES if e.name == name)


def candidates(
    ds: Dataset,
    tokenizer: PreTrainedTokenizerBase | None = None,
    *,
    max_question_words: int = 9,
    max_passage_tokens: int = 220,
) -> pd.DataFrame:
    """Wstępny filtr kandydatów: krótkie pytania z jednostką nazewniczą z passage (`find_entity`).

    Krótkie passage (`max_passage_tokens`) skracają tracing klasyfikatora.
    Kolumny: `subject` (małe litery, jak w pytaniu), `subject_cased` (pisownia z passage).
    """
    rows = []
    for i, ex in enumerate(ds):
        q = ex["question"]
        if len(q.split()) > max_question_words:
            continue
        cased = find_entity(q, ex["passage"])
        if cased is None:
            continue
        n_tok = len(tokenizer(ex["passage"])["input_ids"]) if tokenizer is not None else None
        if n_tok is not None and n_tok > max_passage_tokens:
            continue
        rows.append(
            {
                "idx": i,
                "question": q,
                "subject": cased.lower(),
                "subject_cased": cased,
                "answer": ex["answer"],
                "passage_tokens": n_tok,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Formaty wejścia
# ---------------------------------------------------------------------------

GPT2_TEMPLATE = "Question: {question}\nAnswer:"
"""Prompt dla gpt2-xl (samo pytanie). Odpowiedź czytamy z następnego tokenu: `" Yes"` / `" No"`."""

Shot = tuple[str, bool]
"""Przykład few-shot: (pytanie z „?”, odpowiedź)."""


def gpt2_prompt(question: str, shots: Sequence[Shot] = ()) -> str:
    """Prompt gpt2-xl; z `shots` dokleja na początku przykłady Q/A (few-shot)."""
    prefix = "".join(
        GPT2_TEMPLATE.format(question=q) + (" Yes" if a else " No") + "\n\n" for q, a in shots
    )
    return prefix + GPT2_TEMPLATE.format(question=question)


ClfFormat = Callable[[str, str], str]
"""(passage, question) -> tekst wejściowy klasyfikatora."""

CLF_FORMATS: dict[str, ClfFormat] = {
    "q_space_p": lambda p, q: f"{q} {p}",
    "q_nl_p": lambda p, q: f"{q}?\n{p}",
    "p_nl_q": lambda p, q: f"{p}\n{q}?",
    "labeled": lambda p, q: f"question: {q}?\npassage: {p}",
}
"""Kandydaci na format, w którym trenowano utahnlp (model card go nie podaje).

`q_space_p` przybliża `tokenizer(question, passage)` (para zdań w HF): dla GPT-2 to po prostu
sklejenie tokenów pytania i passage bez separatora. `evaluate_clf_formats` sprawdza też
wariant `pair` liczony bezpośrednio na id tokenów.
"""

# ---------------------------------------------------------------------------
# P(Yes) / P(No): score_fn
# ---------------------------------------------------------------------------


def yes_no_ids(tokenizer: PreTrainedTokenizerBase) -> tuple[int, int]:
    """Id tokenów `" Yes"` i `" No"` (w GPT-2 oba są pojedynczymi tokenami, ze spacją)."""
    return target_token_id(tokenizer, " Yes"), target_token_id(tokenizer, " No")


def yes_no_probs(
    outputs: Any, kind: Kind, ids: tuple[int, int] | None = None
) -> tuple[float, float]:
    """(P(Yes), P(No)) z wyjścia modelu.

    - `gpt2xl`: softmax po całym słowniku na ostatniej pozycji, odczyt dwóch tokenów,
    - `clf`: softmax po 2 klasach (`id2label = {0: False, 1: True}`), więc P(Yes) + P(No) = 1.
    """
    if kind == "clf":
        p = outputs.logits[0].float().softmax(-1)
        return float(p[1]), float(p[0])
    assert ids is not None, "gpt2xl potrzebuje id tokenów Yes/No"
    p = outputs.logits[0, -1].float().softmax(-1)
    return float(p[ids[0]]), float(p[ids[1]])


def make_score_fn(kind: Kind, tokenizer: PreTrainedTokenizerBase, pred: bool) -> ScoreFn:
    """`score_fn` dla tracingu (kontrakt z README).

    Zwraca `p_pred` (pierwszy klucz, czyli domyślny na wykresach), `p_yes`, `p_no`, `p_yes_norm`.
    `p_pred` to prawdopodobieństwo odpowiedzi, którą model daje na **czystym** wejściu
    (`pred=True` -> Yes). To odpowiednik P(" Seattle") z pkt 2: tracing pyta, które stany
    przywracają zachowanie modelu z czystego przebiegu.
    """
    ids = yes_no_ids(tokenizer) if kind == "gpt2xl" else None

    def score(outputs: Any) -> dict[str, float]:
        p_yes, p_no = yes_no_probs(outputs, kind, ids)
        return {
            "p_pred": p_yes if pred else p_no,
            "p_yes": p_yes,
            "p_no": p_no,
            "p_yes_norm": p_yes / (p_yes + p_no),
        }

    return score


def clean_prediction(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, kind: Kind, text: str
) -> dict[str, float | bool]:
    """Czysty przebieg: P(Yes), P(No), masa Yes+No i przewidywana odpowiedź.

    Przewidywana odpowiedź to Yes, jeśli P(Yes) ≥ P(No).
    """
    s = run_clean(model, tokenizer, text, make_score_fn(kind, tokenizer, pred=True))
    return {
        "p_yes": s["p_yes"],
        "p_no": s["p_no"],
        "mass": s["p_yes"] + s["p_no"],
        "pred": s["p_yes"] >= s["p_no"],
    }


# ---------------------------------------------------------------------------
# Wybór tokenów: co zaszumiamy, co przywracamy
# ---------------------------------------------------------------------------


def char_spans(text: str, substring: str, *, ignore_case: bool = True) -> list[tuple[int, int]]:
    """Wszystkie wystąpienia `substring` w `text` jako zakresy znaków (całe słowa)."""
    flags = re.IGNORECASE if ignore_case else 0
    return [m.span() for m in re.finditer(rf"\b{re.escape(substring)}\b", text, flags)]


def tokens_in_spans(
    tokenizer: PreTrainedTokenizerBase, text: str, spans: Iterable[tuple[int, int]]
) -> list[int]:
    """Pozycje tokenów, które nachodzą na którykolwiek zakres znaków."""
    offsets = tokenizer(text, return_offsets_mapping=True)["offset_mapping"]
    spans = list(spans)
    return [
        i for i, (a, b) in enumerate(offsets) if any(a < end and b > start for start, end in spans)
    ]


@dataclass
class TraceInput:
    """Gotowe wejście do tracingu: tekst + pozycje.

    - `noise`: pozycje zaszumiane (osadzenia + szum),
    - `restore`: pozycje, na których przywracamy stany (`None` = wszystkie),
    - `subject`: pozycje encji **w pytaniu** (do kategorii w analizie zbiorczej),
    - `question`: pozycje tokenów pytania.
    """

    text: str
    noise: list[int]
    restore: list[int] | None
    subject: list[int]
    question: list[int]
    meta: dict[str, Any] = field(default_factory=dict)


def build_input(
    tokenizer: PreTrainedTokenizerBase,
    kind: Kind,
    example: Example,
    row: Mapping[str, Any],
    *,
    noise: NoiseMode = "question",
    clf_format: str = "p_nl_q",
    shots: Sequence[Shot] = (),
    with_passage: bool | None = None,
) -> TraceInput:
    """Tekst i pozycje dla przykładu BoolQ.

    - `gpt2xl` bez passage: `gpt2_prompt(example.q_gpt2, shots)`; przywracamy wszystko od
      docelowego pytania do końca (bez przykładów few-shot).
    - `clf` (oraz `gpt2xl` z `with_passage=True`, kontrola): format `clf_format` z oryginalnym
      pytaniem; przywracamy tokeny pytania, ostatni token i (przy `noise="all"`) encję w passage.
      Kontrola gpt2-xl dostaje ten sam tekst z dopisanym `"\\nAnswer:"`.
    """
    with_passage = (kind == "clf") if with_passage is None else with_passage
    if not with_passage:
        text = gpt2_prompt(example.q_gpt2, shots)
        q_start = text.rindex(example.q_gpt2)
        q_span = (q_start, q_start + len(example.q_gpt2))
        subject_spans = char_spans(text[: q_span[1]], example.subject_gpt2, ignore_case=False)[-1:]
        passage_span = None
    else:
        passage, question = row["passage"], row["question"]
        text = CLF_FORMATS[clf_format](passage, question)
        if kind == "gpt2xl":
            text += "\nAnswer:"
        q_start = text.index(question) if clf_format != "p_nl_q" else text.rindex(question)
        q_span = (q_start, q_start + len(question))
        subject_spans = [s for s in char_spans(text, example.subject_clf) if _inside(s, q_span)]
        p_start = text.index(passage)
        passage_span = (p_start, p_start + len(passage))

    n_tokens = len(tokenizer(text)["input_ids"])
    question_pos = tokens_in_spans(tokenizer, text, [q_span])
    subject_pos = tokens_in_spans(tokenizer, text, subject_spans)
    if not subject_pos:
        raise ValueError(f"Nie znaleziono encji w pytaniu: {example}")

    noise_pos = list(subject_pos)
    if noise == "all" and passage_span is not None:
        in_passage = [s for s in char_spans(text, example.subject_clf) if _inside(s, passage_span)]
        noise_pos = sorted(set(noise_pos) | set(tokens_in_spans(tokenizer, text, in_passage)))

    if not with_passage and not shots:
        restore = None  # krótki prompt: przywracamy wszystkie pozycje
    else:
        # pytanie + to, co po nim (np. „Answer:”), o ile passage nie stoi za pytaniem;
        # zawsze ostatni token
        passage_after = passage_span is not None and passage_span[0] > q_span[0]
        suffix = [n_tokens - 1] if passage_after else list(range(max(question_pos) + 1, n_tokens))
        restore = sorted(set(question_pos) | set(suffix) | set(noise_pos))
    return TraceInput(
        text=text,
        noise=noise_pos,
        restore=restore,
        subject=subject_pos,
        question=question_pos,
        meta={
            "kind": kind,
            "noise_mode": noise,
            "with_passage": with_passage,
            "n_tokens": n_tokens,
        },
    )


def _inside(span: tuple[int, int], region: tuple[int, int]) -> bool:
    return span[0] >= region[0] and span[1] <= region[1]


# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------


def trace_text(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    kind: Kind,
    text: str,
    noise_positions: Sequence[int],
    *,
    restore_positions: Sequence[int] | None = None,
    streams: Sequence[str] = STREAMS,
    out_dir: str | Path | None = None,
    name: str | None = None,
    **kwargs: Any,
) -> dict[str, TraceResult]:
    """Najogólniejsze wejście (pkt 3a): **dowolny tekst, dowolne zaszumione pozycje**.

    Sam ustala przewidywaną odpowiedź na czystym wejściu i buduje `score_fn` z `p_pred`.
    Pozostałe argumenty (`layers`, `noise_level`, `window`, `overwrite`...) idą do
    `trace_all_streams` / `trace_stream`.
    """
    pred = bool(clean_prediction(model, tokenizer, kind, text)["pred"])
    score_fn = make_score_fn(kind, tokenizer, pred)
    return trace_all_streams(
        model,
        tokenizer,
        text,
        noise_positions,
        score_fn,
        streams,
        restore_positions=restore_positions,
        out_dir=out_dir,
        name=name,
        **kwargs,
    )


def trace_boolq(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    kind: Kind,
    example: Example,
    row: Mapping[str, Any],
    *,
    noise: NoiseMode = "question",
    clf_format: str = "p_nl_q",
    shots: Sequence[Shot] = (),
    with_passage: bool | None = None,
    out_dir: str | Path | None = None,
    name: str | None = None,
    **kwargs: Any,
) -> tuple[TraceInput, dict[str, TraceResult]]:
    """Tracing przykładu BoolQ: `build_input` + `trace_text`.

    Zwraca (wejście, wyniki 3 strumieni).
    """
    inp = build_input(
        tokenizer,
        kind,
        example,
        row,
        noise=noise,
        clf_format=clf_format,
        shots=shots,
        with_passage=with_passage,
    )
    results = trace_text(
        model,
        tokenizer,
        kind,
        inp.text,
        inp.noise,
        restore_positions=inp.restore,
        out_dir=out_dir,
        name=name,
        **kwargs,
    )
    return inp, results


# ---------------------------------------------------------------------------
# Ewaluacja i selekcja
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_clf_formats(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    ds: Dataset,
    indices: Sequence[int],
    formats: Mapping[str, ClfFormat] = CLF_FORMATS,
    *,
    with_pair: bool = True,
) -> pd.DataFrame:
    """Dokładność klasyfikatora dla każdego formatu wejścia na `indices`.

    Służy do wyboru formatu (pkt 2 planu).
    """
    rows = []
    for i in tqdm(indices, desc="formaty"):
        ex = ds[int(i)]
        inputs: dict[str, dict[str, torch.Tensor]] = {
            n: tokenizer(f(ex["passage"], ex["question"]), return_tensors="pt")
            for n, f in formats.items()
        }
        if with_pair:
            inputs["pair"] = tokenizer(ex["question"], ex["passage"], return_tensors="pt")
        for n, enc in inputs.items():
            p_yes, _ = yes_no_probs(model(**enc.to(model.device)), "clf")
            rows.append({"idx": int(i), "format": n, "p_yes": p_yes, "answer": ex["answer"]})
    df = pd.DataFrame(rows)
    df["correct"] = (df["p_yes"] >= 0.5) == df["answer"]
    return (
        df.groupby("format")
        .agg(accuracy=("correct", "mean"), mean_p_yes=("p_yes", "mean"), n=("idx", "size"))
        .sort_values("accuracy", ascending=False)
    )


def screen(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    kind: Kind,
    examples: Sequence[Example],
    ds: Dataset,
    *,
    noise_modes: Sequence[NoiseMode] = ("question",),
    noise_level: float | None = None,
    **build_kwargs: Any,
) -> pd.DataFrame:
    """Selekcja (pkt 2 planu): clean i corrupted dla każdego przykładu, bez przywracania.

    Kolumny: `clean_p_pred`, `correct`, `mass` (P(Yes)+P(No)), `pred`, oraz dla każdego trybu
    szumu `corr_<tryb>` i `drop_<tryb>` = clean − corrupted (efekt całkowity, TE).
    """
    rows = []
    for ex in tqdm(examples, desc=f"screen {kind}"):
        row = ds[ex.idx]
        out: dict[str, Any] = {"name": ex.name, "idx": ex.idx, "answer": row["answer"]}
        for mode in noise_modes:
            inp = build_input(tokenizer, kind, ex, row, noise=mode, **build_kwargs)
            clean = clean_prediction(model, tokenizer, kind, inp.text)
            score_fn = make_score_fn(kind, tokenizer, bool(clean["pred"]))
            clean_p = score_fn_value(clean)
            corr = run_corrupted(model, tokenizer, inp.text, inp.noise, score_fn, noise_level)
            out.update(
                {
                    "pred": clean["pred"],
                    "correct": clean["pred"] == row["answer"],
                    "clean_p_pred": clean_p,
                    "mass": clean["mass"],
                    f"corr_{mode}": corr["p_pred"],
                    f"drop_{mode}": clean_p - corr["p_pred"],
                    "n_tokens": inp.meta["n_tokens"],
                }
            )
        rows.append(out)
    return pd.DataFrame(rows)


def corrupted_over_seeds(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    kind: Kind,
    inp: TraceInput,
    seeds: Sequence[int] = (1, 2, 3, 4, 5),
    noise_level: float | None = None,
) -> dict[str, float]:
    """Kontrola wiarygodności: `p_pred` po zaszumieniu dla kilku ziaren szumu.

    Tracing używa jednego losowania (`seed=1`, jak notebook #2). Tu sprawdzamy, czy spadek
    nie jest przypadkiem tego jednego losowania. Zwraca clean, corrupted dla `seed=1`,
    średnią i odchylenie po `seeds`.
    """
    clean = clean_prediction(model, tokenizer, kind, inp.text)
    score_fn = make_score_fn(kind, tokenizer, bool(clean["pred"]))
    vals = [
        run_corrupted(model, tokenizer, inp.text, inp.noise, score_fn, noise_level, s)["p_pred"]
        for s in seeds
    ]
    s = pd.Series(vals, index=list(seeds))
    return {
        "clean": score_fn_value(clean),
        "corr_seed1": float(s.get(1, float("nan"))),
        "corr_mean": float(s.mean()),
        "corr_std": float(s.std()),
        "corr_min": float(s.min()),
        "corr_max": float(s.max()),
    }


def score_fn_value(clean: Mapping[str, float | bool]) -> float:
    """P(przewidywanej odpowiedzi) z wyniku `clean_prediction`."""
    return float(clean["p_yes"] if clean["pred"] else clean["p_no"])


# ---------------------------------------------------------------------------
# Analiza zbiorcza w stylu ROME (średni znormalizowany IE po kategoriach tokenów)
# ---------------------------------------------------------------------------

CATEGORIES = (
    "przed podmiotem",
    "pierwszy token podmiotu",
    "środek podmiotu",
    "ostatni token podmiotu",
    "pierwszy po podmiocie",
    "dalsze tokeny",
    "ostatni token",
    "podmiot w passage",
)


def categorize(pos: int, subject: Sequence[int], last: int, noised: Sequence[int] = ()) -> str:
    """Kategoria pozycji względem podmiotu w pytaniu (jak Rys. 2 w ROME).

    `subject` to pozycje encji w pytaniu; zaszumione pozycje spoza `subject` to encja w passage.
    """
    first_s, last_s = min(subject), max(subject)
    if pos == last:
        return "ostatni token"
    if pos in subject:
        if pos == last_s:
            return "ostatni token podmiotu"
        return "pierwszy token podmiotu" if pos == first_s else "środek podmiotu"
    if pos in noised:
        return "podmiot w passage"
    if pos < first_s:
        return "przed podmiotem"
    return "pierwszy po podmiocie" if pos == last_s + 1 else "dalsze tokeny"


def normalized_ie(result: TraceResult, key: str | None = None) -> pd.DataFrame | None:
    """`df` z kolumną `nie` = (przywrócone − corrupted) / (clean − corrupted).

    0 = przywrócenie nic nie daje, 1 = pełny powrót do czystego wyniku. Zwraca `None`, gdy
    efekt całkowity clean − corrupted < 0,05 (dzielenie przez prawie zero).
    """
    key = key or result.score_keys[0]
    te = result.clean[key] - result.corrupted[key]
    if te < 0.05:
        return None
    df = result.df.copy()
    df["nie"] = (df[key] - result.corrupted[key]) / te
    return df


def category_curves(
    traced: Mapping[str, tuple[Sequence[int], Mapping[str, TraceResult]]],
    key: str | None = None,
) -> pd.DataFrame:
    """Średni znormalizowany IE po przykładach: kolumny `stream`, `layer`, `category`, `nie`, `n`.

    `traced`: nazwa przykładu -> (pozycje podmiotu w pytaniu, wyniki strumieni). Dla faktów
    Mikołaja pozycje podmiotu = `result.noised`. W obrębie przykładu uśredniamy pozycje danej
    kategorii, potem uśredniamy przykłady.
    """
    parts = []
    for name, (subject, results) in traced.items():
        for stream, res in results.items():
            df = normalized_ie(res, key)
            if df is None:
                continue
            last = len(res.tokens) - 1
            df["category"] = [categorize(p, subject, last, res.noised) for p in df["pos"]]
            g = df.groupby(["layer", "category"], as_index=False)["nie"].mean()
            g["stream"], g["example"] = stream, name
            parts.append(g)
    allp = pd.concat(parts, ignore_index=True)
    return allp.groupby(["stream", "layer", "category"], as_index=False).agg(
        nie=("nie", "mean"), n=("example", "nunique")
    )


def peaks_table(
    traced: Mapping[str, Mapping[str, TraceResult]],
    subjects: Mapping[str, Sequence[int]],
    key: str | None = None,
) -> pd.DataFrame:
    """Tabela porównawcza: jeden wiersz na (przykład, strumień).

    Kolumny: clean, corrupted, TE, szczyt znormalizowanego IE (wartość, warstwa, token) oraz
    maksimum znormalizowanego IE na ostatnim tokenie podmiotu i na ostatnim tokenie wejścia
    (czyli „wczesne” i „późne” miejsce z ROME).
    """
    rows = []
    for name, results in traced.items():
        last_s = max(subjects[name])
        for stream, res in results.items():
            k = key or res.score_keys[0]
            te = res.clean[k] - res.corrupted[k]
            df = normalized_ie(res, k)
            row: dict[str, Any] = {
                "example": name,
                "stream": stream,
                "clean": res.clean[k],
                "corrupted": res.corrupted[k],
                "TE": te,
            }
            if df is not None:
                top = df.loc[df["nie"].idxmax()]
                last = len(res.tokens) - 1
                row.update(
                    {
                        "peak_nIE": top["nie"],
                        "peak_layer": int(top["layer"]),
                        "peak_token": str(top["token"]).strip(),
                        "nIE_last_subject": df.loc[df["pos"] == last_s, "nie"].max(),
                        "nIE_last_token": df.loc[df["pos"] == last, "nie"].max(),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


CATEGORY_COLORS = {
    "przed podmiotem": "#bbbbbb",
    "pierwszy token podmiotu": "#9ecae1",
    "środek podmiotu": "#4292c6",
    "ostatni token podmiotu": "#08306b",
    "pierwszy po podmiocie": "#fdae6b",
    "dalsze tokeny": "#e6550d",
    "ostatni token": "#a50f15",
    "podmiot w passage": "#31a354",
}


def plot_example(
    rows: Mapping[str, Mapping[str, TraceResult]],
    key: str = "p_pred",
    *,
    suptitle: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Heatmapy jednego przykładu: wiersz = model / wariant, kolumna = strumień.

    W tytule panelu: clean i corrupted (wartości `key`), jak w `plot_trace_streams`.
    Skala kolorów wspólna w wierszu (0 … max(clean, wartości po przywróceniu)).
    """
    from utils.tracing.plot import plot_trace

    labels = list(rows)
    streams = list(next(iter(rows.values())))
    n_pos = max(r[streams[0]].df["pos"].nunique() for r in rows.values())
    row_h = max(2.4, 0.28 * n_pos + 1.1)
    fig, axes = plt.subplots(
        len(labels), len(streams), figsize=(5.2 * len(streams), row_h * len(labels)), squeeze=False
    )
    for r, label in enumerate(labels):
        for c, stream in enumerate(streams):
            res = rows[label][stream]
            scores = f"clean={res.clean[key]:.2f}, corrupted={res.corrupted[key]:.2f}"
            title = f"{label} · {stream}\n{scores}"
            plot_trace(res, key, ax=axes[r][c], title=title, vmin=0)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig


def plot_category_curves(
    curves: Mapping[str, pd.DataFrame],
    *,
    streams: Sequence[str] = STREAMS,
    save_path: str | Path | None = None,
) -> Figure:
    """Siatka wykresów: kolumna = strumień, wiersz = seria.

    Serie to np. gpt2-xl BoolQ, utahnlp BoolQ i fakty z pkt 2.
    """
    names = list(curves)
    fig, axes = plt.subplots(
        len(names), len(streams), figsize=(5.0 * len(streams), 3.0 * len(names)), squeeze=False
    )
    for r, name in enumerate(names):
        df = curves[name]
        for c, stream in enumerate(streams):
            ax = axes[r][c]
            part = df[df["stream"] == stream]
            for cat in CATEGORIES:
                g = part[part["category"] == cat]
                if len(g):
                    ax.plot(g["layer"], g["nie"], label=cat, color=CATEGORY_COLORS[cat], lw=1.6)
            n = int(part["n"].max()) if len(part) else 0
            ax.set_title(f"{name} · {stream} (n={n})", fontsize=10)
            ax.set_xlabel("warstwa (środek okna)")
            ax.set_ylabel("znormalizowany IE")
            ax.axhline(0, c="gray", lw=0.6)
    axes[0][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path)
    return fig
