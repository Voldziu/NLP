# Poradnik: uczenie preferencji w zadaniach matematycznych (Zadanie 5, część A)

Dla kogoś, kto zna z list 01–04 transformery, tokenizację, fine-tuning, LoRA i ewaluację, ale nie wie nic o uczeniu preferencji (RLHF, DPO, GRPO). Najpierw jest wstęp teoretyczny, potem kolejne kroki eksperymentu z uzasadnieniem decyzji, wyniki, odpowiedzi na pytania pomocnicze i na końcu mapa „punkt polecenia → gdzie to jest”.

Pliki:
- [`math_eval.py`](math_eval.py): A1, ekstrakcja odpowiedzi, Math-Verify, metryki, testy statystyczne, różnorodność,
- [`math_data.py`](math_data.py): A2, budowa zbiorów SFT, DPO (1K, 5K) i testowych,
- [`math_gen.py`](math_gen.py): generacja (zachłanna i próbkowana) z informacją o długości i EOS,
- [`test_math_eval.py`](test_math_eval.py): ręczne przypadki testowe frameworku,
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
- **`reciprocate/gsm8k_train_pairwise`**: 7043 par (`prompt`, `selected`, `rejected`). Ustaliłem, że to pytania z **treningu** GSM8K (wszystkie 7043 występują tam dosłownie), `selected` to złote rozwiązanie GSM8K, a `rejected` to błędne rozwiązanie (inny tok rozumowania, zły wynik).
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

**Problem: pary pochodzą z treningu GSM8K.** Wszystkie 7043 pytania z `reciprocate/gsm8k_train_pairwise` występują w treningu GSM8K, a `selected` to złote rozwiązanie GSM8K. Gdybyśmy zrobili SFT na całym treningu, model SFT widziałby dokładnie teksty *chosen* z DPO. DPO startowałoby wtedy od par, w których chosen jest już bardzo prawdopodobne, i trudno byłoby powiedzieć, co dodało samo DPO.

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

---

## 3. Wyniki

*(uzupełniane w miarę eksperymentów)*

---

## 4. Pytania pomocnicze

*(uzupełniane po eksperymentach; teoria DPO / GRPO vs RLHF: sekcje 1.3–1.5)*

---

## 5. Mapa: punkt polecenia → gdzie to jest

| punkt | co | gdzie |
|---|---|---|
| A1 | ekstrakcja, Math-Verify, metryki, testy statystyczne | `math_eval.py`, `math_gen.py`, `test_math_eval.py`, sekcja 2/A1 |
| A2 | dane SFT, pary DPO 1K/5K, test GSM8K + SVAMP, przecieki | `math_data.py`, `artifacts/dominik/data/`, sekcja 2/A2 |
