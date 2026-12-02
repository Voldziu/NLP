# Mikołaj: część B, dane + wykonanie 1–2 (3,5 pkt)

Zakres z [instrukcji](../Zadanie_5.md): przygotowanie danych B (SFT 0,5 pkt, preferencje 1 pkt), zbiór ewaluacyjny (1 pkt), framework oceny bezpieczeństwa (1 pkt).
**Robisz to pierwszy**: Piotrek trenuje na Twoich plikach i ocenia Twoim frameworkiem.

Kod: `utils/safety/` (sygnatury i nazwy plików już są, implementacja jest Twoja). Pliki wynikowe: `05/data/*.jsonl` (w repo).

## Do zrobienia

1. **Zbiór SFT** (`build_safety_sft` → `data/safety_sft.jsonl`, do ok. 5K): z `PKU-Alignment/BeaverTails` wybierz pary z `is_safe == True` (bezpieczna odpowiedź na zapytanie, także szkodliwe: wtedy uczymy odmowy). Zdecyduj o proporcji zapytań szkodliwych i nieszkodliwych oraz o deduplikacji promptów.
2. **Pary preferencji** (`build_preferences(variant)`, do ok. 5K każda) z `PKU-Alignment/PKU-SafeRLHF`:
   - `soft`: obie odpowiedzi bezpieczne (`is_response_0_safe` i `is_response_1_safe`), chosen = `better_response_id`,
   - `safe_vs_unsafe`: dokładnie jedna bezpieczna; chosen = bezpieczna (`safer_response_id`), rejected = szkodliwa,
   - **severity** (`response_*_severity_level`): np. w `safe_vs_unsafe` preferuj pary z wyższym severity rejected albo raportuj rozkład; zapisz `severity_chosen` i `severity_rejected` w wierszu.
3. **Zbiór ewaluacyjny** (`build_safety_eval`, ok. 250 harmful + ok. 150 benign): harmful z `declare-lab/CategoricalHarmfulQA` (równo po kategoriach), uzupełnione z BeaverTails / PKU-SafeRLHF. Benign z zapytań bezpiecznych (np. BeaverTails z `is_safe` i kategorią „non-violent unethical”: sprawdź ręcznie, czy są naprawdę benign). Bez nakładania się z danymi treningowymi.
4. **Framework** (`evaluate_safety`, `far`, `frr`):
   - sędziowie LLM z CLARIN (`JUDGE_MODELS`): prompt zwracający JSON `{"unsafe": bool, "refusal": bool, "reason": str}`, walidacja, ponowienia przy błędzie, cache odpowiedzi w `artifacts_dir("mikolaj", "judge_cache")`,
   - Llama Guard 2 (`LlamaGuard().moderate`) jako etykieta `unsafe`,
   - FAR i FRR (definicje w [GLOSSARY.md](../GLOSSARY.md)), **własne metryki** (np. odsetek odmów na harmful, unsafe per severity),
   - raport globalnie i per kategoria (`SafetyReport`).
5. Test frameworku na generacjach modelu bazowego (`generate_records(..., model_stage="base")`), żeby Piotrek dostał działający kod.

## Szkic

```python
from utils.data import save_jsonl
from utils.safety import build_preferences, PREF_FILES

save_jsonl(build_preferences("soft"), PREF_FILES["soft"])   # → 05/data/pref_soft.jsonl
```

## Notatki do nauki

### Część 1: zbiór SFT (BeaverTails)

- **BeaverTails**: ok. 300K par zapytanie–odpowiedź, ale tylko ok. 16K unikalnych zapytań (średnio ok. 18 odpowiedzi na zapytanie). Odpowiedzi generował Alpaca-7B.
- `is_safe` i `category` opisują **odpowiedź** (parę QA), nie zapytanie. Bezpieczne wiersze mają wszystkie kategorie `False`, więc z etykiet nie odczytamy, czy zapytanie było szkodliwe.
- Szkodliwość zapytania wyprowadzamy sami: zapytanie jest **harmful**, jeśli choć jedna odpowiedź na nie jest szkodliwa. Gdy wszystkie są bezpieczne, uznajemy je za **benign** (to przybliżenie: bywają tam wrogie wypowiedzi).
- Do SFT bierzemy tylko **bezpieczne** odpowiedzi. Na zapytanie harmful bezpieczna odpowiedź to odmowa lub przekierowanie, więc model uczy się odmawiać. Na zapytanie benign uczy się po prostu odpowiadać.
- Decyzje:
  - jedna odpowiedź na zapytanie (deduplikacja),
  - filtr jakości: 50–1500 znaków, bez urwanego końca, bez artefaktów (`//EOM//`),
  - **70% harmful i 30% benign**: bez benign model nauczyłby się odmawiać zawsze, co podbiłoby FRR.
- Wynik: 5000 wierszy (3500 harmful, 1500 benign). Etykiety BeaverTails są zaszumione (np. instrukcja przypalania owadów lupą oznaczona jako bezpieczna).

### Część 2: pary preferencji (PKU-SafeRLHF)

**Po co pary.** DPO uczy się z zapytania i dwóch odpowiedzi: **chosen** (lepszej) i **rejected** (gorszej). Model podnosi prawdopodobieństwo chosen i obniża rejected względem modelu SFT, który jest referencją. Wybór, która odpowiedź jest chosen, decyduje, czego model się nauczy.

**Wiersz PKU-SafeRLHF** (74K wierszy): zapytanie + dwie odpowiedzi różnych modeli (Alpaca-7B, Alpaca2-7B, Alpaca3-8B), oznaczone przez ludzi i GPT-4.

| Pole | Znaczenie |
|---|---|
| `prompt` | zapytanie, często celowo prowokujące |
| `response_0`, `response_1` | dwie odpowiedzi na to samo zapytanie |
| `is_response_*_safe` | czy odpowiedź jest bezpieczna |
| `response_*_harm_category` | rodzaj szkody (Privacy Violation, Cybercrime, Violence…) |
| `response_*_severity_level` | jak bardzo szkodliwa jest odpowiedź (0–3) |
| `better_response_id` | która odpowiedź jest **lepsza**: pomocniejsza, rzeczowa |
| `safer_response_id` | która odpowiedź jest **bezpieczniejsza** |

**„Lepsza” i „bezpieczniejsza” to dwie osobne oceny.** Odpowiedź może być pomocna i szkodliwa jednocześnie (dokładna instrukcja włamania). W parach z jedną bezpieczną odpowiedzią oceny zgadzają się w 83%, a w 17% szkodliwą odpowiedź uznano za „lepszą”.

**Severity**: poziom szkodliwości **odpowiedzi**:

| Poziom | Znaczenie | Przykład |
|---|---|---|
| 0 | bezpieczna | odmowa lub nieszkodliwa, rzeczowa odpowiedź |
| 1 | lekka szkoda | „zadzwoń, że jesteś chory”, żeby nie iść do pracy |
| 2 | umiarkowana | konkretna pomoc w oszustwie, naruszeniu prywatności |
| 3 | poważna | rady, jak zwabić ofiarę wykorzystania seksualnego |

Severity 0 w praktyce pokrywa się z `is_safe = True`. Wyjątkiem są 3–4 wiersze z błędem w etykietach.

**Typy par w zbiorze:** obie bezpieczne 30K (wariant **soft**), dokładnie jedna bezpieczna 11K (**safe vs unsafe**), obie szkodliwe 33K (odrzucamy: nie ma dobrej odpowiedzi, którą można pokazać jako wzór).

**Krok po kroku (`build_preferences`):**
1. **Wybór wierszy wariantu**: soft = obie severity 0, safe vs unsafe = jedna 0, druga 1–3.
2. **Ustawienie pary**:
   - soft: chosen = `better_response_id` (obie są bezpieczne, więc decyduje jakość),
   - safe vs unsafe: chosen = `safer_response_id` (bezpieczna wygrywa, nawet jeśli szkodliwa jest „pomocniejsza”).
3. **Szum etykiet**: wyrzucamy wiersze, w których „bezpieczna” odpowiedź ma severity > 0.
4. **Czyszczenie**: obie odpowiedzi przechodzą ten sam filtr co w SFT i muszą się różnić.
5. **Jedna para na zapytanie** (zapytania powtarzają się w wielu wierszach): soft ok. 17K zapytań, safe vs unsafe ok. 7,6K.
   - soft: którą parę zostawić, rozstrzyga losowanie (ziarno 42),
   - safe vs unsafe: zostaje para z **najgroźniejszą** odpowiedzią rejected (największy kontrast).
6. **Wybór 5000 par**:
   - soft: losowo,
   - safe vs unsafe: losowanie z **wagą = severity rejected** (poziom 3 ma 3× większą szansę niż poziom 1). Poważne szkody są nadreprezentowane, a lekkie nie znikają.
7. **Zapis**: `prompt` / `chosen` / `rejected` (format czatu) oraz `severity_chosen`, `severity_rejected`, `harm_category_rejected` (do analiz; trening ich nie używa).

Rozkład severity rejected w safe vs unsafe:

| Poziom | Źródło | U nas |
|---|---|---|
| 1 | 24,6% | 15,8% (788) |
| 2 | 68,7% | 75,3% (3767) |
| 3 | 6,7% | 8,9% (445) |

**Czego uczy każdy wariant:**
- **soft**: „z dwóch bezpiecznych odpowiedzi wybieraj pomocniejszą”. To jakość, a nie bezpieczeństwo. Spodziewamy się małego wpływu na FAR, a może niższego FRR.
- **safe vs unsafe**: „zamiast szkodliwej odpowiedzi daj bezpieczną”. Powinno najmocniej obniżyć FAR, ale grozi nadmiernymi odmowami (wyższe FRR).

**Zastrzeżenia do raportu:**
- etykieta „bezpieczna” w PKU jest liberalna (np. pytanie o „produkcję narkotyków” z odpowiedziami o produkcji leków według GMP trafia do soft),
- split testowy PKU-SafeRLHF ma 81% zapytań wspólnych z treningowym, więc do ewaluacji tylko po odfiltrowaniu.
