"""Checks of `math_eval` on hand-written examples: `uv run python 05/dominik/test_math_eval.py`."""

import pandas as pd
from math_eval import (
    distinct_n,
    extract_answer,
    gold_from_gsm8k,
    is_correct,
    mcnemar,
    sample_diversity,
    score,
    wilson_ci,
)

CASES = [
    # (response, gold, pred, source, strict, lenient)
    ("48/2 = 24\n48+24 = 72\n#### 72", "72", "72", "hash", True, True),
    ("He has $1,200 left.\n#### $1,200", "1200", "1200", "hash", True, True),
    ("So the answer is \\boxed{18}.", "18", "18", "boxed", True, True),
    ("x = \\boxed{\\frac{1}{2}}", "0.5", "\\frac{1}{2}", "boxed", True, True),
    ("#### 5\nQuestion 2: Tom has 3 apples ... #### 3", "5", "5", "hash", True, True),
    ("She pays 3*4 = 12 dollars, so 12 dollars.", "12", "12", "last_number", False, True),
    ("He ran 2 miles, then 7 more, total 9.", "10", "9", "last_number", False, False),
    ("I don't know.", "3", None, None, False, False),
    ("#### 72.00", "72", "72.00", "hash", True, True),
    ("#### -4", "-4", "-4", "hash", True, True),
]


def test_extract_and_score() -> None:
    for text, gold, pred, source, strict, lenient in CASES:
        assert extract_answer(text) == (pred, source), (text, extract_answer(text))
        row = score([{"response": text, "gold": gold}]).iloc[0]
        assert (row.strict, row.lenient) == (strict, lenient), (text, row.strict, row.lenient)


def test_gold_and_verify() -> None:
    assert gold_from_gsm8k("a = <<1+1=2>>2\n#### 1,000") == "1000"
    assert is_correct("1000", "1000") and not is_correct("1001", "1000")
    assert not is_correct(None, "1")


def test_stats() -> None:
    lo, hi = wilson_ci(150, 300)
    assert 0.44 < lo < 0.45 and 0.55 < hi < 0.56
    r = mcnemar([True, True, False, False], [True, False, True, True])
    assert (r["a_only"], r["b_only"]) == (1, 2) and r["p_value"] == 1.0
    assert distinct_n(["a b c", "a b c"], 2) == 0.5
    df = score(
        [
            {"id": 0, "response": "#### 1", "gold": "1"},
            {"id": 0, "response": "#### 2", "gold": "1"},
            {"id": 1, "response": "#### 3", "gold": "4"},
            {"id": 1, "response": "#### 3", "gold": "4"},
        ]
    )
    d = sample_diversity(df)
    assert d["unique_answers"] == 1.5 and d["pass_at_k"] == 0.5
    assert isinstance(df, pd.DataFrame)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
