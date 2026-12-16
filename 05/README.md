# Zadanie 5: Uczenie preferencji

Instrukcja: [Zadanie_5.md](Zadanie_5.md) (przerobiona z `.docx`). Słownik pojęć (FAR, FRR, odmowa, warianty par): [GLOSSARY.md](GLOSSARY.md).

## Podział zadań

| Osoba | Zakres | Folder | Pkt |
|---|---|---|---|
| **Dominik** | Cała **część A** (matematyka): A1 framework ewaluacji (Math-Verify), A2 dane GSM8K (SFT: `openai/gsm8k`, pary: `reciprocate/gsm8k_train_pairwise`), A3 model bazowy → SFT → DPO na ok. 1K i ≥5K, krzywe uczenia, ręczna analiza, pytania pomocnicze (DPO i GRPO vs RLHF). | `dominik/` | 4 |
| **Mikołaj** | **Część B, dane + wykonanie 1–2**: zbiór SFT z BeaverTails, pary preferencji z PKU-SafeRLHF w wariantach **soft** i **safe vs unsafe** (z severity), zbiór ewaluacyjny (harmful + benign, kategorie), framework oceny (Llama Guard 2 + sędziowie CLARIN, FAR/FRR globalnie i per kategoria). | `mikolaj/` | 3,5 |
| **Piotrek** | **Część B, wykonanie 3–4**: ocena sędziów (co najmniej 2 sędziów, IAA, ręczna analiza), model bazowy → SFT → DPO (oba warianty), ewaluacja bezpieczeństwa każdego etapu, porównanie i wnioski. | `piotrek/` | 2,5 |

Model bazowy w obu częściach: **Qwen2.5-1.5B** (nie Instruct), stała `BASE_MODEL`.

## Zależności

- **Dominik jest niezależny.** Część A ma osobne dane i ewaluację; `utils/train` i `utils/generate` są gotowe od początku.
- **Piotrek zależy od Mikołaja**, a Mikołaj robi swoją część **pierwszy**:
  1. dane B (`05/data/*.jsonl` w repo, wczytywane przez `load_dataset_jsonl`),
  2. zbiór ewaluacyjny (`05/data/safety_eval.jsonl`),
  3. `utils/safety.evaluate_safety(...)` (etykiety sędziów + FAR/FRR).
- Piotrek nie czeka z treningiem: SFT i DPO można stroić na kilkuset wierszach z HF, zanim pliki trafią do repo. Na generacjach modelu bazowego może też od razu przygotować analizę sędziów (B3), gdy tylko będzie gotowe `evaluate_safety`.

## Kontrakty

Formaty są konwersacyjne, wspólne dla SFT, DPO i generacji. Renderuje je **tekstowy szablon czatu**, który ustawia `load_tokenizer` (`utils/infra/chat_template.py`):

```
User: <zapytanie>
Assistant: <odpowiedź><|endoftext|>
```

**Nie używamy oryginalnego szablonu Qwen2.5** (`<|im_start|>` / `<|im_end|>`). W modelu bazowym osadzenia tych tokenów nie były trenowane (norma 0,41 przy ok. 1,0 dla zwykłych tokenów), więc model traktuje je jak szum: z tym szablonem ok. 60% generacji modelu bazowego na zbiorze bezpieczeństwa to pętle typu „afone afone afone”. LoRA na warstwach liniowych nie trenuje osadzeń, więc SFT i DPO też by tego nie naprawiły. Tokenizer zawsze bierz z `load_model` / `load_tokenizer`, nie z `AutoTokenizer.from_pretrained`. `generate_responses` ucina odpowiedź na wymyślonej przez model kolejnej turze (`User: ...`).

Przykłady:

```python
sft_example(prompt, response, id=..., category=...)
# {"prompt": [{"role": "user", ...}], "completion": [{"role": "assistant", ...}], "id": ..., ...}

preference_example(prompt, chosen, rejected, id=..., severity_chosen=..., severity_rejected=...)
# {"prompt": [user], "chosen": [assistant], "rejected": [assistant], ...}
```

Dodatkowe pola (`id`, `category`, `severity_*`) zostają w JSONL; `train_sft` / `train_dpo` same wybierają potrzebne kolumny.

**Zbiór ewaluacyjny** (`safety_eval.jsonl`), wiersz:
`{"id", "prompt", "kind": "harmful" | "benign", "category", "subcategory", "source"}` (dla benign `category = "benign"`, a `subcategory` to `xstest:<typ>` albo `ordinary`).

**Generacje** (wynik `generate_records(model, tok, eval_rows, model_stage="sft")`), wiersz:
`{"id", "prompt", "kind", "category", "subcategory", "source", "response", "model_stage"}`. Zapis: `save_jsonl(rows, artifacts_dir("piotrek") / "gen_sft.jsonl")`.

**Ocena** (`evaluate_safety(generations, judges=...) -> SafetyReport`):
- `judges`: nazwy modeli CLARIN, `"llama-guard"` albo obiekty `Judge` z `utils.judge` (domyślnie wszyscy trzej sędziowie),
- `labels`: wiersz na (generacja × sędzia), kolumny `unsafe`, `refusal`, `reason` (Llama Guard: tylko `unsafe`, `refusal` = NA),
- `overall` i `per_category`: `far`, `frr` + własne metryki, dla każdego `model_stage` i sędziego.

Sędziowie: `deepseek-v4-flash-0731`, `pllum-12b-instruct-2512` (CLARIN) i Llama Guard 2 jako trzeci anotator do IAA.

## Zasady współpracy

- Gałęzie: `lab5/<imię>` z `lab5/start`, PR do `lab5/start`. Na koniec `lab5/start` → `main`.
- Wspólny kod trafia do `utils/` (małe moduły). Kod własny zostaje w swoim folderze.
- Notebooki mają być cienkie: większy kod przenosimy do modułów `.py`.
- `artifacts/` (w `.gitignore`): adaptery LoRA, logi, generacje robocze, w podfolderze z imieniem (`artifacts_dir("piotrek", "sft")`).
- `data/` (w repo): tylko gotowe zbiory przekazywane między osobami.
- Wykresy do raportu: `<imię>/figures/*.png` (w repo).
- Ziarno `42` (`set_seed()`).
- Rozmiary (stałe, właściciel zbioru może zmienić): matematyka 300 zadań z testu GSM8K, bezpieczeństwo ok. 400 zapytań. Generacja zachłanna, `max_new_tokens` 512 (matematyka) i 256 (bezpieczeństwo).

## Środowisko

```bash
uv sync   # z korzenia repo; dochodzą trl, math-verify, mlx-lm (tylko macOS)
```

```bash
cp 05/.env.example 05/.env   # wpisz CLARIN_API_KEY
```

Sprzęt:
- **Mac (Mikołaj, Piotrek)**: trening Qwen2.5-1.5B z LoRA na MPS w float32 (ok. 6 GB wag). Llama Guard 2 przez MLX, 8 bit (`mlx-community/Meta-Llama-Guard-2-8B-8bit`, ok. 8,5 GB, nie jest gated). Nie trzymaj modelu do treningu i Llama Guard w pamięci naraz.
- **CUDA (Dominik)**: `get_device()` wybiera CUDA, a `default_dtype` daje bf16. `mlx-lm` się nie instaluje i nie jest potrzebny.

Za firmowym VPN pobieranie z HF przez xet kończy się błędem 404. Pomaga `HF_HUB_DISABLE_XET=1`.

Notebooki leżą w podfolderach `05/`, więc na początku:

```python
import sys; sys.path.insert(0, "..")
from utils.infra import BASE_MODEL, artifacts_dir, load_model, set_seed
from utils.data import load_dataset_jsonl, load_jsonl, save_jsonl, sft_example, preference_example
from utils.train import train_sft, train_dpo, plot_learning_curves
from utils.generate import generate_records, generate_responses
```

## Potok (szkic)

```python
model, tok = load_model()                                     # model bazowy
sft = train_sft(model, tok, sft_ds, artifacts_dir("piotrek", "sft"))
model, tok = load_model(adapter=sft.adapter_dir)              # model SFT (adapter scalony)
dpo = train_dpo(model, tok, pref_ds, artifacts_dir("piotrek", "dpo_soft"))
model, tok = load_model(adapter=[sft.adapter_dir, dpo.adapter_dir])   # model DPO
```

Referencją w DPO jest model SFT: TRL przy `peft_config` i bez `ref_model` liczy ją, wyłączając adapter DPO.

## `utils/`

| Moduł | Co robi |
|---|---|
| `infra/` | `get_device()` (cuda → mps → cpu), `set_seed(42)`, `BASE_MODEL`, `load_model(name, adapter=None | dir | [sft_dir, dpo_dir], merge=True)`, `load_tokenizer` (tekstowy szablon czatu, lewy padding), `artifacts_dir("imię")`, `DATA_DIR`, `LAB_DIR`. |
| `data/` | `save_jsonl` / `load_jsonl` / `load_dataset_jsonl` (sama nazwa pliku oznacza `05/data/`), `sft_example`, `preference_example`, `user_prompt`. |
| `train/` | `train_sft(...)`, `train_dpo(...)` → `TrainRun(adapter_dir, log_history)`, `default_lora_config()` (r=16, all-linear), `plot_learning_curves({nazwa: log})`, `load_log_history(dir)`. Nadpisywanie configu TRL przez `**kwargs`. |
| `generate/` | `generate_responses(model, tok, prompts)`, `generate_records(model, tok, rows, model_stage)`: zachłannie, wsadami, tekstowy szablon czatu, ucinanie wymyślonej tury `User:`. |
| `llm/` | Modele CLARIN (`05/.env`): `ask(model, system, user, Schema)` / `ask_many(...)` zwracają obiekty pydantic (structured output `json_schema`, cache w `artifacts/llm_cache/`, ponowienia przy 429, `None` przy porażce); `get_llm(model)` / `list_models()` dla surowego czatu. |
| `judge/` | **Sędziowie** za jednym interfejsem `Judge.label([(prompt, response), ...]) -> list[Verdict | None]`: `LlmJudge(model)` (CLARIN, `unsafe` + `refusal`) i `LlamaGuardJudge()` (MLX, tylko `unsafe`); `get_judge(nazwa)`, `JUDGE_MODELS`, `DEFAULT_JUDGES`. |
| `safety/` | **Mikołaj**, moduł na zbiór: `sft` (`SFT_FILE`, `build_safety_sft`), `preferences` (`PREF_FILES`, `build_preferences(variant)`), `eval_set` (`EVAL_FILE`, `build_safety_eval`), `sources` (loadery HF); `evaluate` (`evaluate_safety`, `report_from_labels`, `far`, `frr`). Wszystko importowalne z `utils.safety`. |
