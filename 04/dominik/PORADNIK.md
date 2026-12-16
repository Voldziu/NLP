# Poradnik: causal tracing na BoolQ (Zadanie 4, Część I, pkt 3)

Dla kogoś, kto zna transformery, GPT-2, tokenizację i fine-tuning z poprzednich list, ale nie zna causal tracingu ani pyvene. Najpierw jest słowniczek, potem kolejne kroki eksperymentu, a na końcu mapa „punkt polecenia → gdzie to jest”.

Pliki:
- [`boolq.py`](boolq.py): cały kod tej części (dane, formaty, `score_fn`, tracing, selekcja, analiza zbiorcza),
- [`dominik.ipynb`](dominik.ipynb): raport (uruchomienie, wykresy, tabele, odpowiedzi),
- [`dominik.md`](dominik.md): ustalenia i decyzje (krótko),
- [`../utils/tracing/`](../utils/tracing/): wspólna pętla tracingu (nie pisałem jej, tylko używam).

---

## 1. Słowniczek

### Idea

**Analiza mediacji.** Metoda statystyczna z nauk społecznych. X wpływa na Y, a pytamy, przez jaką zmienną pośrednią M (mediator) ten wpływ płynie. Przenosimy to na sieć:
- X: tokeny wejścia (u nas encja w pytaniu, np. „statue of liberty”),
- Y: wyjście modelu (P(Yes) / P(No)),
- M: stany ukryte konkretnej warstwy na konkretnej pozycji.

**Causal tracing** (ROME, Meng i in. 2022). Konkretny przepis na analizę mediacji w transformerze. Składa się z trzech przebiegów modelu na tym samym tekście:
1. **czysty** (*clean*): zwykły przebieg, zapisujemy wszystkie stany ukryte,
2. **zaszumiony** (*corrupted*): do osadzeń (embeddingów) tokenów encji dodajemy szum gaussowski. Model „nie wie”, o co pytamy, więc pewność odpowiedzi spada,
3. **zaszumiony z przywróceniem** (*corrupted-with-restoration*): jak 2, ale w **jednym miejscu** (warstwa *l*, pozycja *i*) podstawiamy stan z przebiegu czystego. Jeśli pewność wraca, to ten stan niesie informację o encji potrzebną do odpowiedzi.

Powtarzamy krok 3 dla każdej pary (warstwa, pozycja) i dostajemy **heatmapę warstwa × token**.

**Interwencja.** Każda zmiana stanu ukrytego w trakcie przebiegu (dodanie szumu, podmiana stanu). W pyvene interwencja to mały moduł wpinany w wybrane miejsce modelu.

**TE, efekt całkowity** = P_clean − P_corrupted. Mówi, ile encja w ogóle znaczy dla odpowiedzi. Jeśli TE ≈ 0, model odpowiada tak samo bez encji (np. zgaduje „Yes”) i nie ma czego lokalizować.

**IE, efekt pośredni** = P_przywrócone − P_corrupted. Mówi, ile odzyskuje ten jeden przywrócony stan.

**Znormalizowany IE** = IE / TE, czyli (P_przywr. − P_corr) / (P_clean − P_corr). Wartość 0 oznacza, że przywrócenie nic nie daje, a 1 pełny powrót do czystego wyniku. Pozwala porównywać przykłady i modele o różnych skalach prawdopodobieństw. Używamy go tylko na wykresie zbiorczym. Przykłady z TE < 0,05 pomijamy, bo dzielimy przez prawie zero.

**Poziom szumu ν = 0,1346.** Szum ma odchylenie 3σ, gdzie σ to odchylenie standardowe osadzeń gpt2-xl (stała z notebooka #2). Używamy tej samej wartości dla obu modeli, żeby wyniki były porównywalne. Szum ma stałe ziarno (`seed=1`), więc każdy przebieg widzi ten sam szum.

### Gdzie przywracamy: strumienie

Blok GPT-2: `h_l = h_{l-1} + Attn(h_{l-1}) + MLP(h_{l-1} + Attn(...))`. Stan `h` to **strumień resztkowy** (*residual stream*), do którego każda warstwa coś dopisuje.

| strumień (nazwa pyvene) | co przywracamy | okno | co pokazuje |
|---|---|---|---|
| `block_output` | cały stan `h_l` po bloku | 1 warstwa | gdzie informacja *jest* (suma wszystkiego) |
| `mlp_activation` | aktywacje MLP | 10 warstw | gdzie MLP *dopisuje* wiedzę (pamięć klucz → wartość) |
| `attention_output` | wyjście atencji | 10 warstw | gdzie atencja *przenosi* informację między pozycjami |

**Okno.** Pojedyncza warstwa MLP czy atencji wnosi mały wkład, więc przywracamy 10 kolejnych warstw naraz. Na osi X wykresu jest środek okna.

**Wczesne i późne miejsce** (*early / late site*, ROME). Dla faktów („The Space Needle is in downtown → Seattle”):
- wczesne: MLP w środkowych warstwach na **ostatnim tokenie podmiotu**, tu model „przypomina sobie” fakt,
- późne: atencja w późnych warstwach na **ostatnim tokenie wejścia**, tu fakt trafia tam, gdzie powstaje predykcja.

### pyvene

- **`IntervenableModel(config, model)`**: owija model HF i wpina interwencje według konfiguracji.
- **`RepresentationConfig(layer, component)`**: miejsce interwencji, np. `(0, "block_input")` to osadzenia, a `(17, "mlp_activation")` to aktywacje MLP w warstwie 17.
- **`VanillaIntervention`**: podmienia stan na stan ze źródła (u nas źródło to ten sam tekst w przebiegu czystym, czyli „przywrócenie”).
- **`unit_locations`**: na których pozycjach tokenów działa każda interwencja (szum na pozycjach encji, przywrócenie na jednej pozycji *i*).

Szczegóły (krok po kroku z notebooka #2): `utils/tracing/interventions.py` i `core.py`. Z perspektywy tego zadania wystarczy wywołać `trace_all_streams(model, tok, text, noise_positions, score_fn, restore_positions=...)`.

### BoolQ i modele

**BoolQ** (`google/boolq`): pytania tak/nie z wyszukiwarki Google. Każde pytanie ma fragment Wikipedii (*passage*) z odpowiedzią. Pytania są pisane **małymi literami i bez „?”**. Wersja na HF nie ma tytułu artykułu, więc encję wyszukuje `find_entity`: bierze najdłuższą frazę pisaną wielką literą z passage (np. „Mount Everest”), która małymi literami występuje w pytaniu. Przy okazji daje to poprawną pisownię dla promptu gpt2-xl.

**gpt2-xl** (1,5 mld parametrów, 48 warstw, d = 1600). Zwykły model językowy z **głowicą LM**: przewiduje następny token. „Odpowiedź” to porównanie prawdopodobieństw tokenów `" Yes"` i `" No"` (ze spacją; w GPT-2 to pojedyncze tokeny) po prompcie `Question: ...?\nAnswer:`. Model nie był uczony na BoolQ, więc to **zero-shot**: pytamy o jego wiedzę parametryczną, bez passage.

**utahnlp/boolq_gpt2-xl_seed-1.** Ten sam gpt2-xl, **dostrojony** (fine-tuning całego modelu) do BoolQ jako `GPT2ForSequenceClassification`. Głowica LM została zastąpiona głowicą `score` (liniowa d → 2), która czyta stan **ostatniego tokenu** (ostatniego różnego od paddingu). Wyjście: 2 logity, `id2label = {0: False, 1: True}`. Nie ma tokenów Yes/No, więc „P(Yes)” to softmax po tych 2 klasach. Dostaje passage + pytanie, bo tak był trenowany.

**Few-shot.** Przed pytaniem doklejamy kilka gotowych par pytanie/odpowiedź, żeby model „zrozumiał format” i odpowiadał Yes/No. Stosujemy to tylko wtedy, gdy zero-shot daje za mało masy na Yes+No albo ciągle tę samą odpowiedź (reguła w `dominik.md`).

### Miary (`score_fn`)

`score_fn(outputs) -> dict` to funkcja wywoływana po każdym przebiegu z interwencją. Każdy klucz staje się kolumną w wynikach. Nasza (`make_score_fn`) zwraca:

| klucz | znaczenie |
|---|---|
| `p_pred` | P odpowiedzi, którą model daje **na czystym wejściu** (P(Yes), jeśli mówi Yes, w przeciwnym razie P(No)). Główna miara na heatmapach, odpowiednik P(" Seattle") z pkt 2. |
| `p_yes`, `p_no` | surowe prawdopodobieństwa (dla gpt2-xl: po całym słowniku, więc często małe) |
| `p_yes_norm` | P(Yes) / (P(Yes) + P(No)), czyli „która odpowiedź wygrywa”, niezależnie od reszty słownika |
| masa | P(Yes) + P(No): ile rozkładu gpt2-xl kładzie na sensownych odpowiedziach (tylko w selekcji) |

Dlaczego `p_pred`, a nie zawsze `p_yes`: tracing pyta, które stany **odtwarzają zachowanie modelu**. Dla pytania z odpowiedzią „No” śledzenie P(Yes) mierzyłoby spadek, a nie powrót.

### Pozycje

- **Zaszumiane** (`noise`): tokeny encji w pytaniu (domyślnie), a w trybie `noise="all"` także wszystkie wystąpienia encji w passage (bez rozróżniania wielkości liter). Tryb `all` jest potrzebny wtedy, gdy klasyfikator odczytuje encję z passage i zaszumienie samego pytania nic nie zmienia.
- **Przywracane** (`restore`): przy krótkim prompcie gpt2-xl wszystkie pozycje. Przy wejściu z passage tylko pytanie, ewentualne „Answer:”, ostatni token i zaszumione wystąpienia w passage. Pełna siatka dla ~200 tokenów to 48 × 200 × 3 ≈ 29 tys. przebiegów gpt2-xl na przykład, a tak jest ok. 2 tys.
- Na heatmapie zaszumione tokeny mają `*` przy etykiecie.
- **Ta sama encja ma inną tokenizację w obu modelach.** gpt2-xl dostaje pisownię z wielkiej litery (`" Michigan"`, `" Brazil"`: jeden token), a utahnlp oryginał małymi literami. Małymi literami GPT-2 tnie nazwy na kawałki (`" m" "ich" "igan"`, `" b" "razil"`), bo jego słownik BPE był budowany na tekście z normalną pisownią. Konsekwencja: u gpt2-xl przywrócenie jedynego tokenu encji w warstwie 0 cofa całe zaszumienie (pasek na heatmapie bloku; „pułapka jednotokenowego podmiotu” z notatek Mikołaja), a u utahnlp model musi najpierw „złożyć” encję z kawałków.

**Kategorie tokenów** (wykres zbiorczy, jak Rys. 2 w ROME): przed podmiotem · pierwszy token podmiotu · środek podmiotu · ostatni token podmiotu · pierwszy po podmiocie · dalsze tokeny · ostatni token · podmiot w passage.

---

## 2. Przebieg eksperymentu (co robi kod, krok po kroku)

1. **Wybór formatu wejścia utahnlp** (`evaluate_clf_formats`). Model card nie podaje formatu, więc mierzymy dokładność kilku wariantów (pytanie przed/po passage, z etykietami, para zdań HF) na 50 przykładach z walidacji i bierzemy najlepszy. *Wynik: patrz `dominik.md`.*
2. **Zachowanie gpt2-xl zero-shot** (`screen` z `kind="gpt2xl"`): masa Yes+No, odsetek odpowiedzi „Yes”, trafność. Według reguły z `dominik.md` decydujemy, czy zostaje zero-shot, czy przechodzimy na 2-shot.
3. **Kandydaci** (`candidates`, `find_entity`): krótkie pytania i passage, w których pytaniu występuje jednostka nazewnicza z passage. Potem ręczny przegląd i tabela `EXAMPLES` (`Example`: indeks, pytanie poprawione dla gpt2-xl, encja w dwóch wersjach).
4. **Selekcja** (`screen`): clean i corrupted bez przywracania. Bierzemy 8–10 przykładów, w których utahnlp odpowiada poprawnie z `p_pred ≥ 0,7`, a zaszumienie obniża `p_pred` co najmniej o 0,1. True/False mniej więcej po połowie.
5. **Tracing** (`trace_boolq`): 3 strumienie × 48 warstw, osobno dla obu modeli. Wyniki trafiają do `artifacts/dominik/<przykład>__<model>__<strumień>.csv|json`; przy ponownym uruchomieniu są wczytywane, a nie liczone.
6. **Kontrola**: 3 przykłady, gpt2-xl na **tym samym wejściu co utahnlp** (`with_passage=True`). Oddziela wpływ dostrojenia od wpływu innego wejścia.
7. **Wykresy**: heatmapy `p_pred` dla każdego przykładu i wykres zbiorczy znormalizowanego IE (`category_curves`, `plot_category_curves`) dla trzech serii: gpt2-xl BoolQ, utahnlp BoolQ, fakty Mikołaja z pkt 2.
8. **Analiza** i odpowiedzi na pytania pomocnicze (notebook, sekcja 7).

## 3. Jak czytać heatmapę

- Oś Y: tokeny wejścia (od góry), `*` oznacza token zaszumiony. Oś X: warstwa (dla MLP i atencji środek okna 10 warstw).
- Kolor: `p_pred` po przywróceniu tego jednego stanu. Tytuł podaje `clean` i `corrupted` dla porównania.
- Jasne pole na ostatnim tokenie encji w środkowych warstwach MLP to „wczesne miejsce” (model wydobywa wiedzę o encji).
- Jasne pole na ostatnim tokenie w późnych warstwach atencji to „późne miejsce” (informacja trafia tam, gdzie powstaje odpowiedź).
- Pasek `block_output` w warstwie 0 na tokenach encji to artefakt: przywrócenie w warstwie 0 cofa szum, a gdy encja ma jeden token, cofa go w całości.

---

## 4. Mapa: punkt polecenia → gdzie jest rozwiązany

| polecenie (Część I, plan pkt 3) | gdzie |
|---|---|
| użyć BoolQ, wybrać 8–10 przykładów | `boolq.py`: `load_boolq`, `find_entity`, `candidates`, `Example`, `screen`; notebook: sekcje 1 i 4 (tabela `EXAMPLES`) |
| dwa modele: gpt2-xl i utahnlp | `utils.infra.load_gpt2_xl`, `load_boolq_classifier`; `Kind = "gpt2xl" \| "clf"` w całym `boolq.py` |
| **3a** dowolny przykład i dowolne zaszumione tokeny | `trace_text(model, tok, kind, text, noise_positions, restore_positions=...)` (dowolny tekst i pozycje), `trace_boolq(..., noise="question"\|"all")` (przykład BoolQ), `char_spans` / `tokens_in_spans` (pozycje z podciągu) |
| **3b** P("Yes") i P("No") | `yes_no_ids`, `yes_no_probs`, `make_score_fn` (`p_yes`, `p_no`, `p_yes_norm`, `p_pred`) |
| **3c** zaszumiać przedmiot pytania (jednostki nazewnicze) | `build_input`: encja z `Example.subject_*` → `noise`; tryb `all` dla wystąpień w passage |
| **3d** wykresy i analiza, porównanie z pkt 2 | notebook: sekcje 5–7; `plot_trace_streams`, `plot_trace_grid` (utils), `category_curves`, `plot_category_curves` (`boolq.py`); figury w `figures/` |
| **3d** porównanie dwóch modeli | notebook: sekcja 7 (tabela szczytów IE i wykres zbiorczy), kontrola `with_passage=True` |
| pytanie pomocnicze 1 (utahnlp vs gpt2-xl) | notebook: „Pytania pomocnicze” |
| pytanie pomocnicze 2 (vs pkt 2) | notebook: „Pytania pomocnicze”; dane z pkt 2: `load_trace_streams(artifacts_dir("mikolaj"), ...)` |

---

## 5. Wyniki i wnioski

Pełna wersja z liczbami jest w `dominik.ipynb`: komentarze pod wykresami i sekcja „Pytania pomocnicze”. Tu najważniejsze w skrócie.

| co | gdzie | wniosek |
|---|---|---|
| screening | sekcja 3 | gpt2-xl 0-shot odpowiada głównie „Yes” (73%) i prawie nie reaguje na zaszumienie encji (średni spadek 0,014). utahnlp ma trafność 0,79, a zaszumienie encji często przełącza jego decyzję. |
| kontrola ziaren | sekcja 4 | Efekt u utahnlp jest prawdziwy, bo średni TE po 5 ziarnach wynosi 0,23–0,95, ale jego siła zależy od losowania szumu. U gpt2-xl TE jest często bliskie 0. |
| heatmapy | sekcja 6, `figures/<przykład>.png` | utahnlp: podmiot (wczesne warstwy) → słowo relacji w pytaniu → koniec passage (od warstwy ok. 21). gpt2-xl: kształt podobny do ROME, ale słaby. |
| kontrola wejścia | `figures/control_*.png` | gpt2-xl z passage nie odpowiada Yes/No (P ≈ 0,03), więc wzorzec utahnlp jest efektem dostrojenia. |
| demo 3a | `figures/demo_congress.png` | Zaszumienie „Congress” nic nie zmienia, a zaszumienie podmiotu tak. |
| zbiorczo | sekcja 8, `figures/aggregate.png` | Te same dwa miejsca co w ROME (MLP na podmiocie, atencja na ostatnim tokenie). Na BoolQ dochodzi do tego późne MLP na ostatnim tokenie i udział słów relacji. utahnlp przekazuje informację wcześniej (warstwa ok. 21 zamiast ok. 30). |

**Intuicja:** w pkt 2 odpowiedź („Seattle”) jest cechą encji, więc model tylko ją kopiuje na koniec. W BoolQ odpowiedź „tak/nie” trzeba wyliczyć z porównania wiedzy o encji z pytaniem. Dlatego ważne są też słowa relacji i obliczenia (MLP) na pozycji decyzji.
