# Poradnik: uczenie preferencji w zadaniach matematycznych (Zadanie 5, część A)

Dla kogoś, kto zna z list 01–04 transformery, tokenizację, fine-tuning, LoRA i ewaluację, ale nie wie nic o uczeniu preferencji (RLHF, DPO, GRPO). Najpierw jest wstęp teoretyczny, potem kolejne kroki eksperymentu z uzasadnieniem decyzji, wyniki, odpowiedzi na pytania pomocnicze i na końcu mapa „punkt polecenia → gdzie to jest”.

Pliki:
- [`math_eval.py`](math_eval.py): A1, ekstrakcja odpowiedzi, Math-Verify, metryki, testy statystyczne, różnorodność,
- [`math_data.py`](math_data.py): A2, budowa zbiorów SFT, DPO (1K, 5K) i testowych,
- [`math_gen.py`](math_gen.py): generacja (zachłanna i próbkowana) z informacją o długości i EOS,
- [`test_math_eval.py`](test_math_eval.py): ręczne przypadki testowe frameworku,
- [`run_pipeline.py`](run_pipeline.py): A3, trening SFT / DPO i generacje każdego etapu (cache w `artifacts/dominik/`),
- [`math_report.py`](math_report.py): tabele, wykresy, test McNemara, spójność, materiały do ręcznej analizy,
- [`probe_final_line.py`](probe_final_line.py): diagnostyka DPO 5K (log-prob linii `#### N`),
- [`sft_start_loss.py`](sft_start_loss.py): brakujący punkt kroku 0 krzywych walidacyjnych SFT (model bazowy na `sft_val`),
- [`manual_analysis.csv`](manual_analysis.csv): ręczne etykiety błędów (20 pytań × 4 etapy),
- [`figures/`](figures/): krzywe uczenia i wykres accuracy,
- [`dominik.ipynb`](dominik.ipynb): raport (tabele, wykresy, ręczna analiza, odpowiedzi),
- [`dominik.md`](dominik.md): zakres i ustalenia zespołu,
- [`../utils/`](../utils/): wspólny kod zespołu (`load_model`, `train_sft`, `train_dpo`, szablon czatu). Używam go, nie pisałem.

---

## 1. Wstęp teoretyczny

### 1.1 Trzy etapy „wychowania” modelu językowego

| etap | dane | czego uczy | wynik |
|---|---|---|---|
| **pretrening** | biliony tokenów z internetu | przewidywania następnego tokenu, wiedzy o świecie | **model bazowy** (*base*), u nas `Qwen/Qwen2.5-1.5B` |
| **SFT** (*supervised fine-tuning*) | pary (polecenie, wzorcowa odpowiedź) | formatu rozmowy: odpowiadaj na pytanie, kończ, nie pisz dalej | **model instrukcyjny** (*instruct*) |
| **uczenie preferencji** (*alignment*) | pary (polecenie, odpowiedź lepsza, odpowiedź gorsza) | wybierania odpowiedzi, które ludzie (lub reguła) wolą | **model dopasowany** (*aligned*) |

**Model bazowy** tylko kontynuuje tekst. Na pytanie „ile to 2+2?” może odpowiedzieć, ale może też dopisać kolejne pytanie, bo w danych z internetu po pytaniu często jest następne pytanie. Nie wie, gdzie skończyć.

**SFT** to zwykły fine-tuning z list 02–03: minimalizujemy entropię krzyżową na tokenach odpowiedzi (nie na tokenach polecenia). Model uczy się *naśladować* wzorce. Ograniczenie: widzi tylko dobre przykłady. Nie dostaje sygnału, *czym* zła odpowiedź różni się od dobrej.

**Uczenie preferencji** daje ten sygnał. Zamiast „napisz dokładnie to” mówimy „to jest lepsze od tamtego”. Porównanie jest łatwiejsze do zebrania niż wzorcowa odpowiedź (człowiekowi łatwiej ocenić dwie odpowiedzi niż napisać idealną) i niesie informację o błędach, których trzeba unikać.

### 1.2 PEFT i LoRA (przypomnienie)

Nie trenujemy 1,5 mld wag, tylko **adapter LoRA**: do każdej warstwy liniowej W dokładamy poprawkę B·A niskiego rzędu r (u nas r = 16, `target_modules="all-linear"`). Trenowane jest ok. 1% parametrów, mieści się to na GPU 8 GB, a adapter zajmuje kilkadziesiąt MB. Po treningu adapter można **scalić** z wagami (`merge_and_unload`): W' = W + B·A, i dalej to zwykły model.

U nas: SFT trenuje adapter 1, scalamy go → model SFT. DPO trenuje na nim adapter 2 → model DPO (`load_model(adapter=[sft_dir, dpo_dir])`).

### 1.3 Klasyczne RLHF (InstructGPT, Ouyang i in. 2022)

RLHF (*Reinforcement Learning from Human Feedback*) ma trzy kroki:

1. **SFT** jak wyżej → polityka startowa π_SFT.
2. **Model nagrody** (*reward model*, RM). Ludzie porównują pary odpowiedzi; trenujemy osobną sieć r(x, y) → liczba, tak żeby lepsza odpowiedź dostała wyższą nagrodę. Strata z modelu **Bradleya–Terry'ego**:

   P(y_w ≻ y_l | x) = σ(r(x, y_w) − r(x, y_l)),  strata = −log σ(r(x, y_w) − r(x, y_l))

   (y_w — *winner*, *chosen*; y_l — *loser*, *rejected*; σ — sigmoida).
3. **RL (PPO)**. Polityka π_θ generuje odpowiedzi, RM je ocenia, a PPO (*Proximal Policy Optimization*) przesuwa π_θ w stronę wyższej nagrody. Cel:

   max E[ r(x, y) ] − β · KL(π_θ ‖ π_ref)

   **Kara KL** do modelu referencyjnego π_ref (= π_SFT) pilnuje, żeby model nie odjechał za daleko: bez niej znajduje odpowiedzi, które „oszukują” RM (*reward hacking*), np. bełkot, który RM akurat wysoko ocenia. β to siła tej smyczy.

Koszt RLHF z PPO: w pamięci są naraz **cztery modele** (polityka, referencja, RM, krytyk/funkcja wartości do PPO), potrzebna jest generacja w trakcie treningu, a PPO jest niestabilne i ma dużo hiperparametrów.

### 1.4 DPO (Direct Preference Optimization, Rafailov i in. 2023)

**Pomysł.** Zadanie RLHF (maksymalizacja nagrody z karą KL) ma rozwiązanie w postaci zamkniętej:

π*(y|x) ∝ π_ref(y|x) · exp(r(x, y) / β)

Odwracając to: **każda polityka definiuje „ukrytą nagrodę”**

r(x, y) = β · log [π_θ(y|x) / π_ref(y|x)] + (stała zależna tylko od x).

Wstawiamy to do straty Bradleya–Terry'ego. Stała się skraca (obie odpowiedzi mają ten sam x) i dostajemy stratę, która zależy tylko od polityki:

L_DPO = −log σ( β·[log π_θ(y_w|x) − log π_ref(y_w|x)] − β·[log π_θ(y_l|x) − log π_ref(y_l|x)] )

Czyli: **zwiększ prawdopodobieństwo chosen i zmniejsz prawdopodobieństwo rejected, względem modelu referencyjnego**. To zwykła strata klasyfikacji na parach, liczona jak SFT: jeden przebieg w przód na chosen, jeden na rejected, plus te same dwa przebiegi przez model referencyjny (bez gradientu).

**Co znika względem RLHF:** osobny model nagrody (jest „ukryty” w polityce), krytyk, generacja w trakcie treningu, PPO. Zostają dwa modele: trenowany i referencyjny. Przy LoRA referencja nie kosztuje pamięci: TRL liczy ją, *wyłączając adapter*, bo wagi bazowe to dokładnie model SFT.

**Logi DPO w TRL** (krzywe uczenia):
- `rewards/chosen` = β·log(π_θ/π_ref) dla chosen, `rewards/rejected` analogicznie,
- `rewards/margins` = chosen − rejected (chcemy, by rosło),
- `rewards/accuracies` = odsetek par, w których margines > 0 (chcemy → 1),
- `loss` = średnie −log σ(margines). Na starcie π_θ = π_ref, więc margines = 0 i loss = log 2 ≈ 0,693.

**β** (u nas 0,1): mały β = słaba smycz, model może się mocno oddalić od SFT; duży β = trzyma się SFT.

**Znana pułapka DPO w matematyce.** Strata patrzy tylko na *różnicę* log-prawdopodobieństw. Model może ją zwiększać, obniżając prawdopodobieństwo *obu* odpowiedzi, a rejected szybciej. Wtedy `rewards/chosen` spada poniżej zera, a poprawne rozwiązania stają się mniej prawdopodobne. Chosen i rejected w GSM8K często mają wspólny początek (te same pierwsze kroki), więc gradient „w dół” na rejected uderza też w poprawne tokeny. Dlatego DPO nie musi poprawić accuracy; obserwujemy `rewards/chosen` na krzywych.

### 1.5 GRPO (Group Relative Policy Optimization, DeepSeekMath, Shao i in. 2024)

GRPO to wariant PPO (czyli wraca do RL z generacją online), zaprojektowany pod zadania z **weryfikowalną odpowiedzią** (matematyka, kod):

1. Dla każdego pytania model generuje **grupę** G odpowiedzi (np. 8).
2. Każda dostaje nagrodę, często z reguły zamiast modelu nagrody (1, jeśli wynik się zgadza, np. przez Math-Verify; plus nagroda za format).
3. **Przewaga** (*advantage*) odpowiedzi = (nagroda − średnia w grupie) / odchylenie w grupie. Średnia grupy zastępuje **krytyka** (funkcję wartości) z PPO: nie trzeba trenować drugiej sieci.
4. Aktualizacja jak w PPO (obcięty iloraz prawdopodobieństw) plus kara KL do referencji.

| | RLHF (PPO) | DPO | GRPO |
|---|---|---|---|
| model nagrody | osobny, trenowany | brak (ukryty) | często reguła (weryfikator) |
| krytyk | tak | nie | nie (średnia grupy) |
| generacja w trakcie | tak | nie (offline, gotowe pary) | tak (G próbek na pytanie) |
| dane | porównania → RM | gotowe pary chosen/rejected | same pytania + odpowiedzi do weryfikacji |
| koszt / stabilność | wysoki / niestabilne | niski / stabilne | średni (generacja) / stabilne |

GRPO uczy się na **własnych** odpowiedziach modelu (on-policy), DPO na cudzych, gotowych parach (off-policy). W tym zadaniu robimy tylko DPO; GRPO opisujemy teoretycznie (decyzja: na 8 GB generacja 8 próbek na pytanie w trakcie treningu byłaby bardzo wolna).

### 1.6 Narzędzia

- **TRL** (Hugging Face): `SFTTrainer`, `DPOTrainer`, `GRPOTrainer`. Przyjmują dane w formacie konwersacyjnym (`prompt` / `completion` albo `prompt` / `chosen` / `rejected`, listy wiadomości `{"role", "content"}`), renderują je szablonem czatu tokenizera i liczą stratę tylko na odpowiedzi.
- **Szablon czatu** zespołu: `User: <pytanie>\nAssistant: <odpowiedź><|endoftext|>`. Oryginalny szablon Qwen (`<|im_start|>`) nie działa z modelem bazowym (nietrenowane osadzenia tych tokenów), szczegóły w [README](../README.md).
- **Math-Verify** (Hugging Face): parsuje odpowiedzi (liczby, LaTeX, ułamki) do obiektów sympy i porównuje je matematycznie. `1,000` = `1000`, `$72.00` = `72`, `\frac{1}{2}` = `0.5`. Lepsze niż porównanie napisów.

### 1.7 Dane

- **GSM8K** (`openai/gsm8k`): 7473 zadań treningowych i 1319 testowych, zadania tekstowe z poziomu szkoły podstawowej (2–8 kroków). Rozwiązanie to tok rozumowania zakończony `#### <liczba>`. W środku są **adnotacje kalkulatora** `<<48/2=24>>`: w oryginalnej pracy model mógł wywołać kalkulator.
- **`reciprocate/gsm8k_train_pairwise`**: 7043 par (`prompt`, `selected`, `rejected`). Ustaliłem, że to pytania z **treningu** GSM8K (wszystkie 7043 występują tam dosłownie), `selected` to **wygenerowane** (nie złote) rozwiązanie z poprawnym wynikiem, a `rejected` to wygenerowane rozwiązanie ze złym wynikiem. Tylko 3,5% `chosen` w `dpo_5k` jest identycznych z rozwiązaniem GSM8K (po usunięciu adnotacji kalkulatora).
- **SVAMP** (`ChilleD/SVAMP`): 1000 prostych zadań tekstowych (1–2 działania), powstałych przez przeróbki zadań z innych zbiorów (zmiana pytania, kolejności, dodanie zbędnych liczb). Używamy go jako zbioru **spoza rozkładu** treningowego.

---

## 2. Kroki eksperymentu

### A1. Framework ewaluacji (`math_eval.py`, `math_gen.py`)

**Generacja** (`math_gen.generate_math`). Zachłanna (`do_sample=False`), maks. 512 nowych tokenów, ten sam prompt dla wszystkich etapów: samo pytanie w szablonie `User: … Assistant:`, **bez instrukcji i bez przykładów** (zero-shot). Dzięki temu różnice między etapami wynikają z treningu, a nie z promptu. Oprócz tekstu zapisujemy:
- `n_tokens`: ile tokenów model wygenerował (do EOS albo do limitu),
- `eos`: czy model sam skończył (wygenerował `<|endoftext|>`), czy uciął go limit.

Odpowiedź jest ucinana na wymyślonej przez model turze `User:` (`trim_turn` z utils), bo model bazowy potrafi dopisać dalszy ciąg rozmowy.

**Ekstrakcja odpowiedzi** (`extract_answer`), w kolejności:
1. pierwsze `#### <liczba>`: format GSM8K, którego uczy SFT,
2. pierwsze `\boxed{…}`: konwencja LaTeX, którą model bazowy Qwen2.5 stosuje sam z siebie (był pretrenowany na dużej ilości danych matematycznych),
3. ostatnia liczba w tekście: zgadywanie, co model miał na myśli.

Dlaczego *pierwsze*, a nie ostatnie `####`? Model bazowy po odpowiedzi często pisze dalej (kolejne zadanie z własnym `####`); pierwsze `####` to odpowiedź na *nasze* pytanie.

**Dwie wersje accuracy:**
- **strict**: odpowiedź w formacie (`####` lub `\boxed`) i poprawna. Mierzy, czy model umie odpowiedzieć tak, żeby dało się to automatycznie odczytać,
- **lenient**: dowolna wyciągnięta odpowiedź (z fallbackiem „ostatnia liczba”) i poprawna. Mierzy, czy model „umie policzyć”, nawet bez formatu.

Różnica lenient − strict pokazuje, ile tracimy przez format.

**Pozostałe metryki** (`summarize`): `format_rate` (odsetek odpowiedzi w formacie), `no_answer_rate` (nie ma żadnej liczby), `mean_tokens`, `eos_rate`, `distinct_1` / `distinct_2`.

**Istotność.** Na 300 zadaniach błąd standardowy accuracy ≈ √(0,5·0,5/300) ≈ 2,9 pp, więc różnice rzędu 2–3 pp mogą być szumem.
- **Przedział Wilsona** (95%) dla każdej accuracy. Lepszy niż p ± 1,96·SE, który przy p blisko 0 lub 1 wychodzi poza [0, 1].
- **Test McNemara** dla dwóch modeli na tych samych pytaniach. Liczy się tylko pytania *rozbieżne*: a_only (dobrze tylko A) i b_only (dobrze tylko B). Przy H0 „modele są równie dobre” każde rozbieżne pytanie to rzut monetą, więc p-wartość z dokładnego testu dwumianowego. Test sparowany jest czulszy niż porównywanie dwóch przedziałów, bo usuwa zmienność trudności pytań.

**Różnorodność** (pytanie pomocnicze 4):
- **distinct-n** (Li i in. 2016): liczba *unikalnych* n-gramów / liczba wszystkich n-gramów w zbiorze odpowiedzi. Niska wartość = model powtarza te same frazy (szablonowe odpowiedzi),
- **próbkowanie**: na 50 pytaniach 4 próbki przy temperaturze 0,7. `unique_answers` (ile różnych wyników końcowych na pytanie), `pass_at_k` (czy któraś z 4 jest poprawna), `pairwise_distinct_2` (jak różne są dwa rozwiązania tego samego pytania; 0,5 = identyczne teksty).

**Testy** (`test_math_eval.py`): ręczne przypadki: `$1,200` = `1200`, `\boxed{\frac{1}{2}}` = `0.5`, pierwsze `####` przy dopisanym kolejnym zadaniu, fallback, brak odpowiedzi, wartości Wilsona i McNemara.

**Pierwsza obserwacja (smoke test na 2 zadaniach).** Model bazowy rozwiązuje zadania krok po kroku i kończy `\boxed{72}`, ale bywa rozwlekły: drugie zadanie (50 min × 12 $/h) przy limicie 256 tokenów zostało ucięte w trakcie przeliczania na ułamki. Dlatego limit 512 i metryka `eos_rate`.

### A2. Dane (`math_data.py`)

Uruchomienie: `uv run python 05/dominik/math_data.py`. Wynik trafia do `artifacts/dominik/data/` (pliki JSONL + `stats.json`). Wszystko jest deterministyczne (ziarno 42).

**Problem: pary pochodzą z treningu GSM8K.** Wszystkie 7043 pytania z `reciprocate/gsm8k_train_pairwise` występują w treningu GSM8K. Gdybyśmy zrobili SFT na całym treningu, model SFT widziałby już te same pytania z wzorcowym rozwiązaniem i poprawnym wynikiem. DPO startowałoby wtedy od pytań, które model zna, i trudno byłoby powiedzieć, co dodało samo DPO.

**Decyzja: rozłączny podział pytań.**

```
GSM8K train (7473 pytania)
├── pytania z par (7043) ── tasowanie (ziarno 42)
│   ├── 200  → pref_val  (walidacja DPO, eval_loss na krzywych)
│   ├── 5000 → dpo_5k    (duży zbiór DPO)
│   │   └── pierwsze 1000 → dpo_1k (mały zbiór DPO, podzbiór dużego)
│   └── 1843 → do SFT
└── pytania bez pary (430) → do SFT
    SFT razem 2273: 100 → sft_val, 2173 → sft_train
```

Dlaczego 1K ⊂ 5K? Różnica między modelami DPO wynika wtedy tylko z *dodatkowych* 4000 par, a nie z innego losowania.

**Czyszczenie tekstu.** Usuwamy adnotacje kalkulatora `<<48/2=24>>` (`strip_calc`), w SFT i w parach. Model nie ma kalkulatora, a te wstawki tylko uczą go pisać zbędne nawiasy. Końcówka `#### <liczba>` zostaje: uczy model jednoznacznego formatu odpowiedzi i kończenia po wyniku (po niej szablon dokleja `<|endoftext|>`, więc model uczy się wygenerować EOS).

Przykład wiersza SFT po wyrenderowaniu szablonem:

```
User: There are 30 players on a football team. The coach has 8 liters of water. [...] How much water was left over?
Assistant: The coach has 8 liters * 1000 ml/liter = 8,000 ml of water.
She pours 200 ml/player x 30 players = 6,000 ml of water in total for all the athletes.
[...]
#### 1750<|endoftext|>
```

**Filtrowanie par.** Odrzucamy pary, w których `rejected` ma poprawny wynik (Math-Verify względem złotej odpowiedzi), `chosen` ma zły wynik albo obie odpowiedzi są identyczne. Takie pary nie niosą sygnału „dobre vs złe”. **Wynik: odpadło 0 par**: zbiór jest czysty, każda `rejected` kończy się złym wynikiem.

**Zbiory testowe** (te same dla każdego etapu):
- `test_gsm8k`: 300 losowych zadań z testu GSM8K, **w rozkładzie** (ten sam styl co trening, ale nowe pytania),
- `test_svamp`: 200 losowych zadań z testu SVAMP, **poza rozkładem** (inny styl, celowe pułapki: zbędne liczby, odwrócone pytania). Prompt to `Body` + `Question`, a złota odpowiedź to `Answer` (np. `27.0` → `27`).

**Sprawdzenie przecieków** (dokładne dopasowanie po normalizacji białych znaków i wielkości liter): pytania DPO ∩ pytania SFT = 0, test GSM8K ∩ trening GSM8K = 0, SVAMP ∩ trening GSM8K = 0. Zastrzeżenie: Qwen2.5 mógł widzieć GSM8K (także test) w pretreningu (*contamination*); tego nie da się sprawdzić, więc liczymy się z tym, że model bazowy jest „za dobry” jak na swój rozmiar.

**Statystyki** (`stats.json`):

| zbiór | wierszy | średnio tokenów (prompt + odpowiedź) | maks. |
|---|---|---|---|
| sft_train | 2173 | 156 | 442 |
| dpo_5k (dłuższa z pary) | 5000 | 152 | 604 |

- `max_length` SFT = 512 (nic nie jest ucinane),
- `max_length` DPO = 768 zamiast planowanych 512, bo najdłuższa para ma 604 tokeny, a obcięcie usunęłoby końcówkę z wynikiem. Pamięci to nie kosztuje: wsad jest dopełniany do najdłuższego przykładu, nie do `max_length`.
- **Bias długości**: chosen jest dłuższa od rejected w 61% par (średnio 208 vs 183 znaków). DPO może się więc nauczyć „dłużej = lepiej”. Sprawdzamy to w wynikach (`mean_tokens` po DPO).

### A3. Trening i ewaluacja (`run_pipeline.py`, `math_report.py`)

**Potok.** `run_pipeline.py all` wykonuje kolejno: ewaluację modelu bazowego, SFT, ewaluację SFT, DPO 1K, ewaluację, DPO 5K, ewaluację. Każdy krok zapisuje wynik w `artifacts/dominik/` (adapter, `log_history.csv`, generacje JSONL) i jest pomijany, jeśli wynik już istnieje. Dzięki temu notebook nie trenuje niczego, tylko czyta wyniki.

| etap | jak powstaje | dane | konfiguracja | czas (RTX 5060) |
|---|---|---|---|---|
| bazowy | `Qwen/Qwen2.5-1.5B` bez zmian | | | |
| SFT | LoRA na bazowym | 2173 pytania | 2 epoki (272 kroki), lr 2e-4, batch 16, `max_length` 512 | 12 min |
| DPO 1K | LoRA na SFT (adapter SFT scalony) | 1000 par | 1 epoka (63 kroki), lr 5e-5, β = 0,1, batch 16, `max_length` 768 | 10 min |
| DPO 5K | jak wyżej | 5000 par | jak wyżej (313 kroków) | 46 min |

Wszędzie LoRA r = 16, α = 32, na wszystkich warstwach liniowych, harmonogram cosinusowy z rozgrzewką, bf16, ziarno 42. Szczyt pamięci GPU to ok. 4 GB.

**Dlaczego DPO na *scalonym* modelu SFT?** Po scaleniu wagi bazowe *są* modelem SFT. TRL przy `peft_config` i bez `ref_model` liczy referencję, wyłączając adapter DPO, więc referencją jest dokładnie model SFT, tak jak w pracy o DPO, a w pamięci jest tylko jedna kopia wag.

**Krzywe uczenia** (`figures/sft_curves.png`, `figures/dpo_curves.png`):
- SFT: loss treningowy spada z 0,68 do ok. 0,33, przy czym wyraźny skok następuje na początku 2. epoki (krok ok. 136), kiedy model widzi te same przykłady drugi raz. Loss walidacyjny stoi na ok. 0,39–0,41, a w drugiej epoce lekko *rośnie*. To początek przeuczenia: druga epoka głównie zapamiętuje trening.
- DPO: loss startuje od log 2 ≈ 0,693 (na starcie π_θ = π_ref, margines 0). Dalej loss spada, `rewards/margins` rośnie, a `rewards/accuracies` dochodzi do ok. 0,9, także na walidacji (DPO 5K: margines 3,4, accuracy 0,89). Ważny szczegół: **`rewards/chosen` jest ujemne** (−1,4 dla 1K, −1,9 dla 5K), czyli model obniża prawdopodobieństwo także *dobrych* odpowiedzi, tylko odrzucone obniża szybciej. Z samych krzywych DPO wygląda na udane, a w generacji jest odwrotnie (niżej).

**Diagnostyka DPO 5K** (`probe_final_line.py`). Bierzemy odpowiedzi SFT, które są wewnętrznie spójne (liczba po `####` = ostatnia wyliczona liczba), i podajemy je (*teacher forcing*) modelom SFT, DPO 1K i DPO 5K. Liczymy średnie log-prawdopodobieństwo na token osobno dla toku rozumowania i dla końcowej linii `#### N`. Jeśli DPO zepsuło głównie „przepisanie wyniku”, druga wartość powinna spaść dużo bardziej niż pierwsza.

---

## 3. Wyniki

### Accuracy i zachowanie modeli

| zbiór | etap | strict (95% CI) | lenient | w formacie | śr. tokenów | EOS | distinct-2 |
|---|---|---|---|---|---|---|---|
| GSM8K | bazowy | **59,3%** (53,7–64,7) | 63,0% | 88,3% | 331 | 90,3% | 0,37 |
| GSM8K | SFT | 57,7% (52,0–63,1) | 57,7% | 99,3% | 93 | 99,0% | 0,59 |
| GSM8K | DPO 1K | 55,7% (50,0–61,2) | 56,0% | 98,7% | 117 | 98,7% | 0,56 |
| GSM8K | DPO 5K | 32,0% (27,0–37,5) | 32,0% | 100% | 96 | 100% | 0,59 |
| SVAMP | bazowy | **79,5%** (73,4–84,5) | 81,5% | 96,5% | 212 | 99,0% | 0,32 |
| SVAMP | SFT | 66,0% (59,2–72,2) | 66,5% | 99,0% | 46 | 99,5% | 0,57 |
| SVAMP | DPO 1K | 55,5% (48,6–62,2) | 56,0% | 98,5% | 60 | 99,5% | 0,58 |
| SVAMP | DPO 5K | 37,5% (31,1–44,4) | 37,5% | 100% | 48 | 100% | 0,61 |

Test McNemara (strict): bazowy → SFT na GSM8K p = 0,70 (bez różnicy), na SVAMP p = 0,001. SFT → DPO 1K na GSM8K p = 0,56, na SVAMP p = 0,002. SFT → DPO 5K p < 0,001 na obu (97 pytań zepsutych, 20 naprawionych na GSM8K).

![accuracy](figures/accuracy.png)

**Co robi SFT.** Accuracy na GSM8K bez zmian, ale model zachowuje się zupełnie inaczej. Format jest prawie zawsze dobry (88% → 99%), model sam kończy odpowiedź (EOS 90% → 99%), a odpowiedzi są 3,5 raza krótsze (331 → 93 tokeny) i mniej szablonowe (distinct-2 0,37 → 0,59). Model bazowy pisze długie, „podręcznikowe” rozwiązania z `\boxed{}`, a w 46% odpowiedzi na GSM8K pisze kod Pythona i **sam wymyśla blok `output`** (kodu nikt nie wykonuje, więc „wynik” bywa zmyślony). Najwyraźniej pretrening Qwen2.5 zawierał dużo danych matematycznych w takim stylu. SFT zastępuje to krótkim stylem GSM8K. Na GSM8K to remis, a na SVAMP spadek (79,5% → 66,0%): krótkie rozwiązania gubią się przy celowych pułapkach SVAMP (zbędne liczby, odwrócone pytania), zwłaszcza w mnożeniu (76% → 41%).

**Co robi DPO 1K.** Na GSM8K bez istotnej zmiany, na SVAMP spadek. Odpowiedzi są dłuższe (93 → 117 tokenów). W ręcznej analizie pojawia się nowy błąd, **zbędny krok**: po poprawnym wyniku model robi jeszcze jedną operację (np. liczy, ile pieniędzy zostało, choć pytanie było o wydatki). To pasuje do biasu długości w danych: chosen jest dłuższa w 61% par.

**Co robi DPO 5K: niespójny wynik.** Model nadal przeważnie dobrze liczy, ale w `####` wpisuje inną liczbę (122 → `#### 3`, 1430 → `#### 100`, 36 → `#### 4`; często to liczba z treści pytania).

| | SFT | DPO 1K | DPO 5K |
|---|---|---|---|
| odpowiedzi niespójne (`####` ≠ ostatnia wyliczona liczba), GSM8K | 4,0% | 6,8% | **57,0%** |
| wśród błędnych: złota liczba pojawia się w rozumowaniu | 17% | 27% | **51%** |
| p(token) toku rozumowania (teacher forcing odpowiedzi SFT) | 0,83 | 0,83 | 0,80 |
| p(token) linii `#### N` | **0,99** | 0,59 | **0,36** |

4% dla SFT to szum metryki (czasem ostatnia liczba w tekście nie jest wynikiem). W samych danych DPO zarówno chosen, jak i rejected są spójne (3,4% i 4,6%), więc model nie nauczył się niespójności wprost z danych. Spójność liczona tą miarą nie oznacza jednak poprawnego rozumowania (niżej: jakość chosen). **Wyjaśnienie:** każda odpowiedź w parze kończy się przepisaniem *własnego* wyniku do `#### N`. Pod modelem SFT te tokeny są prawie pewne (p ≈ 0,99), więc podnoszenie ich w chosen nic nie daje (nasycenie). Obniżanie ich w rejected szybko zwiększa margines, więc DPO najtaniej zwiększa margines, osłabiając ogólny mechanizm „przepisz wynik”, a nie ucząc lepszego rozumowania. Rozumowanie prawie się nie zmienia (0,83 → 0,80), za to linia z wynikiem bardzo (0,99 → 0,36). To jest *reward hacking* ukrytej nagrody DPO, opisany w literaturze jako spadek prawdopodobieństwa chosen przy parach o małej różnicy (Pal i in. 2024, DPOP; Razin i in. 2024, *likelihood displacement*). Więcej kroków (5K) = silniejszy efekt.

**Czynnik dodatkowy: jakość `chosen`.** `chosen` to wygenerowane rozwiązania wybrane tylko po poprawnym wyniku końcowym, a nie złote rozwiązania GSM8K (identycznych jest 3,5%). Większość jest poprawna: błędny rachunek typu `a op b = c` ma 4,4% chosen, wobec 2,7% złotych rozwiązań SFT i 17,3% rejected. Zdarzają się jednak rozwiązania **poprawne z niewłaściwych powodów**, np. `18 / 2 = 9 hours … #### 10` (zadanie z akwarium) albo `$100 - 18% = $82 … #### 102`. W losowej próbce 15 chosen wyraźnie błędny tok z dobrym wynikiem miało jedno. Takie pary nagradzają poprawną liczbę w `####` niezależnie od rozumowania, więc mogą wzmacniać rozjazd toku i wyniku. To czynnik poboczny: główny mechanizm to nasycenie linii `#### N` opisane wyżej.

### Różnorodność (50 pytań, 4 próbki, T = 0,7)

| etap | różnych wyników / pytanie | pass@4 | acc. pojedynczej próbki | distinct-2 pary próbek |
|---|---|---|---|---|
| bazowy | 2,76 | **0,86** | 0,48 | 0,65 |
| SFT | **2,22** | 0,78 | **0,54** | 0,76 |
| DPO 1K | 2,60 | 0,84 | 0,53 | 0,74 |
| DPO 5K | 2,78 | 0,46 | 0,25 | 0,73 |

SFT jest najbardziej „pewne siebie” (najmniej różnych wyników, najwyższa accuracy pojedynczej próbki). Model bazowy ma największą różnorodność *użyteczną* (pass@4 0,86). DPO 5K ma dużo różnych wyników, ale to różnorodność błędów (pass@4 0,46).

### Ręczna analiza (20 pytań × 4 etapy, `manual_analysis.csv`)

| etap | poprawna | logika | arytmetyka | niespójny wynik | zbędny krok | inne |
|---|---|---|---|---|---|---|
| bazowy | 12 | 6 | 1 | 0 | 0 | 1 zmyślony wynik kodu |
| SFT | 17 (+1*) | 1 | 1 | 0 | 0 | |
| DPO 1K | 12 (+1*) | 3 | 0 | 1 | 3 | |
| DPO 5K | 7 | 5 | 1 | 6 | 1 | |

\* `gsm8k-test-1309`: złota odpowiedź GSM8K jest **błędna** (750+430+700+300 = 2180, a w zbiorze jest 2280). SFT i DPO 1K popełniają ten sam błąd sumowania i „trafiają”. To przypomnienie, że GSM8K ma ok. 1–2% szumu w etykietach.

Obserwacje:
- model bazowy myli się głównie w **interpretacji** treści (zły plan), rzadko w rachunkach; czasem rozwiązuje zadanie kodem i zmyśla jego wynik,
- SFT na tej próbce wypada najlepiej (17/20) i pisze najkrótsze, rzeczowe rozwiązania,
- DPO 1K dokłada błąd **zbędnego kroku** (3/20),
- DPO 5K: ponad połowa błędów to **niespójny wynik**. Tok rozumowania jest często dobry albo prawie dobry, ale liczba w `####` nie ma z nim związku.

Szczegółowe porównania obok siebie (w tym przełączenia SFT → DPO 5K) są w notebooku.

---

## 4. Pytania pomocnicze

Teoria DPO / GRPO vs RLHF szerzej: sekcje 1.3–1.5.

**1. Na czym polega DPO w porównaniu do klasycznego RLHF?**
RLHF: SFT → osobny model nagrody uczony na porównaniach (Bradley–Terry) → optymalizacja polityki przez PPO z generacją online i karą KL do modelu referencyjnego (polityka, referencja, model nagrody i krytyk w pamięci). DPO korzysta z tego, że optimum celu RLHF ma postać zamkniętą, więc nagroda jest wyrażona przez politykę: r = β·log(π_θ/π_ref). Po podstawieniu do Bradleya–Terry'ego dostajemy zwykłą stratę klasyfikacji na parach (−log σ(β·różnica log-ilorazów)). Bez modelu nagrody, bez RL, bez generacji w trakcie treningu, a ograniczenie KL jest wbudowane przez π_ref i β. Koszt: uczy się offline na cudzych parach i optymalizuje *różnicę*, nie prawdopodobieństwo chosen (patrz niżej).

**2. Na czym polega GRPO w porównaniu do klasycznego RLHF?**
GRPO to wariant PPO bez krytyka. Na każde pytanie model generuje grupę G odpowiedzi, nagroda często pochodzi z weryfikatora (poprawny wynik, format) zamiast z modelu nagrody, a przewaga każdej odpowiedzi to jej nagroda znormalizowana średnią i odchyleniem w grupie. Zostaje RL on-policy (uczenie na własnych odpowiedziach) z karą KL, ale znika sieć wartości i (przy zadaniach weryfikowalnych) model nagrody. Dlatego GRPO dobrze pasuje do matematyki. Nie wymaga też gotowych par, tylko pytań i sposobu sprawdzenia odpowiedzi.

**3. Czy uczenie preferencji poprawia skuteczność modelu SFT?**
W naszym ustawieniu **nie**. DPO 1K nie zmienia istotnie accuracy na GSM8K (57,7% → 55,7%, p = 0,56) i pogarsza SVAMP (66,0% → 55,5%). DPO 5K wyraźnie pogarsza oba zbiory (do 32,0% i 37,5%). Krzywe DPO są przy tym „dobre” (accuracy nagrody 0,9 na walidacji), czyli model nauczył się *rozróżniać* chosen i rejected, ale nie *generować* lepszych rozwiązań. Diagnostyka: `rewards/chosen` spada poniżej zera (chosen też traci prawdopodobieństwo), a najbardziej cierpi końcowa linia `#### N`. Średnie prawdopodobieństwo tokenu tej linii w spójnych odpowiedziach SFT spada z 0,99 (SFT) do 0,59 (DPO 1K) i 0,36 (DPO 5K), a tok rozumowania prawie się nie zmienia (0,83 → 0,80). W efekcie 57% odpowiedzi DPO 5K ma w `####` inną liczbę niż wyliczona (SFT: 4%). Interpretacja: w każdej parze odpowiedzi kończą się *przepisaniem* swojego wyniku do `#### N`. Pod modelem SFT te tokeny są prawie pewne, więc podnoszenie ich w chosen nic nie daje (nasycenie), a obniżanie ich w rejected szybko zwiększa margines. DPO „taniej” osłabia ogólny mechanizm przepisywania wyniku, niż uczy lepszego rozumowania. To znane zjawisko (spadek prawdopodobieństwa chosen przy parach o małej różnicy, Pal i in. 2024 „Smaug/DPOP”; Razin i in. 2024 „likelihood displacement”). Dodatkowo `chosen` to nie złote rozwiązania GSM8K, tylko wygenerowane odpowiedzi wybrane po wyniku: część jest poprawna z niewłaściwych powodów, co osłabia sygnał „lepsze rozumowanie”. Typowe poprawki: dodatkowy człon NLL na chosen (RPO, `rpo_alpha` w TRL), większe β, mniejsze lr, pary on-policy (generowane przez sam model SFT).

**4. Jak rozmiar zbioru uczącego wpływa na skuteczność i różnorodność odpowiedzi?**
Więcej par = więcej kroków optymalizacji (63 vs 313) = model dalej od referencji: margines walidacyjny rośnie z 1,5 do 3,4, a `rewards/chosen` spada z −1,4 do −1,9. Na accuracy przekłada się to źle: 1K ≈ SFT na GSM8K, 5K wyraźnie gorzej. Różnorodność: przy próbkowaniu DPO 5K daje najwięcej różnych wyników (2,78 na pytanie vs 2,22 dla SFT), ale to różnorodność *błędów*: pass@4 spada z 0,78 do 0,46. DPO 1K jest pośrodku (2,60; pass@4 0,84). Na odpowiedziach zachłannych distinct-2 jest podobne (0,56–0,59). DPO 1K pisze dłużej (117 vs 93 tokeny) i ma skłonność do „zbędnego kroku” po wyniku (ślad biasu długości: chosen jest dłuższa w 61% par). DPO 5K wraca do długości SFT.

**5. Czy modele po uczeniu preferencji lepiej generalizują na nowe problemy?**
Nie. Na SVAMP (zadania spoza rozkładu, z pułapkami) każdy kolejny etap jest gorszy: bazowy 79,5% → SFT 66,0% → DPO 1K 55,5% → DPO 5K 37,5%, każda zmiana istotna. Spadek po SFT wynika z przejścia z długiego, uporządkowanego toku rozumowania modelu bazowego na krótki styl GSM8K, który gubi się przy zbędnych liczbach. DPO dodatkowo psuje końcowe przepisanie wyniku. Zastrzeżenie: model bazowy Qwen2.5 był pretrenowany na dużej ilości danych matematycznych (sam używa `\boxed{}`, w 46% odpowiedzi pisze kod z wymyślonym wynikiem), więc jest mocnym punktem odniesienia, a GSM8K-test mógł widzieć w pretreningu.

**Wniosek ogólny.** Na tym modelu i tych danych najlepszy na GSM8K jest remis model bazowy ≈ SFT, a na SVAMP wygrywa model bazowy. SFT daje przede wszystkim *kontrolę formatu* (krótkie odpowiedzi, `####`, EOS). DPO na gotowych parach off-policy nie poprawia skuteczności, a przy większej liczbie kroków ją niszczy, mimo że wszystkie metryki treningowe DPO wyglądają dobrze. Morał: krzywe uczenia DPO (margines, accuracy nagrody) mówią, czy model *rozróżnia* pary, a nie czy *generuje* dobre odpowiedzi. Trzeba mierzyć zadanie docelowe.

---

## 5. Mapa: punkt polecenia → gdzie to jest

| punkt | co | gdzie |
|---|---|---|
| A1 | ekstrakcja, Math-Verify, metryki, testy statystyczne | `math_eval.py`, `math_gen.py`, `test_math_eval.py`, sekcja 2/A1 |
| A2 | dane SFT, pary DPO 1K/5K, test GSM8K + SVAMP, przecieki | `math_data.py`, `artifacts/dominik/data/`, sekcja 2/A2 |
| A3.1 | ewaluacja modelu bazowego | `run_pipeline.py eval base`, notebook „Wyniki”, sekcja 3 |
| A3.2 | SFT (LoRA) + ewaluacja | `run_pipeline.py train/eval sft`, `figures/sft_curves.png` |
| A3.3 | DPO 1K i 5K + ewaluacja | `run_pipeline.py train/eval dpo_1k / dpo_5k`, `figures/dpo_curves.png` |
| A3.3.2 | ocena każdego modelu metrykami | `math_report.results_table`, `mcnemar_table`, `figures/accuracy.png` |
| A3.3.3 | porównanie 1K vs 5K, ręczna analiza | `manual_analysis.csv`, `math_report.side_by_side / flips`, `probe_final_line.py`, sekcja 3 |
| krzywe i logi | wszystkie etapy | `artifacts/dominik/*/log_history.csv`, `figures/*.png`, `artifacts/dominik/pipeline.log` |
| pytania pomocnicze | DPO, GRPO vs RLHF, wpływ DPO, rozmiar, generalizacja | sekcja 4 (i koniec notebooka) |
