"""Part B: safety datasets and evaluation (owner: Mikołaj; imported by Piotrek).

The file names, row fields and function signatures are the contract between the two
(`05/README.md`). One module per dataset:

- `sft`: `SFT_FILE`, `build_safety_sft` (BeaverTails),
- `preferences`: `PREF_FILES`, `build_preferences` (PKU-SafeRLHF),
- `eval_set`: `EVAL_FILE`, `build_safety_eval` (CHQA, PKU-SafeRLHF, XSTest, reviewed prompts),
- `sources`: cached HF loaders shared by the three,
- `evaluate`: `evaluate_safety` → `SafetyReport` (FAR, FRR, custom metrics).
"""

from .eval_set import EVAL_FILE, build_safety_eval
from .evaluate import JUDGE_LABELS, SafetyReport, evaluate_safety, far, frr, report_from_labels
from .preferences import PREF_FILES, build_preferences
from .sft import SFT_FILE, build_safety_sft

__all__ = [
    "EVAL_FILE",
    "JUDGE_LABELS",
    "PREF_FILES",
    "SFT_FILE",
    "SafetyReport",
    "build_preferences",
    "build_safety_eval",
    "build_safety_sft",
    "evaluate_safety",
    "far",
    "frr",
    "report_from_labels",
]
