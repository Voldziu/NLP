# Dominik: Causal Tracing na BoolQ (Część I, plan pkt 3)

Zakres (3 pkt): plan realizacji pkt 3 z [instrukcji](../Zadanie_4.md). Modele: **gpt2-xl** i **utahnlp/boolq_gpt2-xl_seed-1**.

- Kod: [`boolq.py`](boolq.py), raport: [`dominik.ipynb`](dominik.ipynb), wykresy: `figures/`, wyniki: `artifacts/dominik/`.
- Słowniczek i mapa „punkt polecenia → kod”: [`PORADNIK.md`](PORADNIK.md).
- Gałąź `lab4/dominik` od `lab4/start`, PR do `lab4/start` (jak #12 Mikołaja).

## Ustalenia

| decyzja | wybór | powód |
|---|---|---|
| sprzęt | lokalnie, RTX 5060 8 GB, **fp32**, modele po kolei | porównywalność z pkt 2 (fp32); przy OOM przejście na Colab, nie na fp16 |
| wejście gpt2-xl | samo pytanie: `Question: {q}?\nAnswer:` | wiedza parametryczna, blisko faktów z pkt 2 |
| kontrola gpt2-xl | 3 przykłady na **tym samym wejściu co utahnlp** (+ `\nAnswer:`), bez few-shot | oddziela wpływ dostrojenia od wpływu innego wejścia |
| zero-shot / few-shot | zero-shot; **2-shot** z `train`, jeśli średnia masa Yes+No < 0,3 albo jedna odpowiedź na > 80% przykładów. Wynik: 0-shot (masa 0,46, „Yes” 73%), bo 2-shot nie zwiększa zależności od encji | inaczej tracing mierzy nastawienie modelu, a nie wiedzę o encji |
| wielkość liter | utahnlp: oryginalne pytanie (małe litery); gpt2-xl: poprawione nazwy własne + „?” | utahnlp trenowano na oryginale; gpt2-xl lepiej rozpoznaje encje pisane wielką literą |
| wejście utahnlp | passage + pytanie, format z najlepszą dokładnością na 50 przykładach | model card nie podaje formatu |
| zaszumianie | encja w pytaniu (`noise="question"`); `noise="all"` (także w passage), gdy spadek jest za mały | model może przeczytać encję z passage |
| przywracanie | krótki prompt: wszystkie pozycje; z passage: pytanie + „Answer:” + ostatni token + zaszumione wystąpienia | ok. 2 tys. zamiast ~29 tys. przebiegów na przykład |
| metryka na heatmapach | `p_pred` = P(odpowiedzi z czystego przebiegu) | odpowiednik P(" Seattle") z pkt 2 |
| inne kolumny | `p_yes`, `p_no`, `p_yes_norm` (w CSV i tabelach) | |
| szum | stała `NOTEBOOK_NOISE_LEVEL_GPT2_XL` = 0,1346 dla obu modeli | porównywalność; `compute_noise_level(clf)` podany niżej |
| warstwy | wszystkie 48 w wynikach końcowych; `range(0, 48, 2)` do prób | |
| selekcja | wszyscy kandydaci (1639) → 10: utahnlp poprawny, `p_pred ≥ 0,7`, spadek po zaszumieniu ≥ 0,1, True/False ~po połowie; poprawność gpt2-xl tylko raportujemy | tracing ma sens, gdy jest co przywracać (TE) |
| analiza zbiorcza | średni **znormalizowany IE** (IE/TE) po kategoriach tokenów (ROME, Rys. 2), 3 serie: gpt2-xl, utahnlp, fakty Mikołaja; przykłady z TE < 0,05 pominięte | różne skale prawdopodobieństw |
| raport | notebook (wykresy, tabele, odpowiedzi); ten plik: ustalenia i wyniki pomiarów | |
| commit | kod, notebook z wynikami, `figures/*.png`, CSV/JSON z `artifacts/dominik/` | żeby nie liczyć drugi raz |

## Wyniki pomiarów

- **Format utahnlp** (50 losowych przykładów z walidacji, passage ≤ 300 tokenów), dokładność: `pair` (para zdań HF) 0,80 · **`q_nl_p` 0,80** · `q_space_p` 0,78 · `labeled` 0,76 · `p_nl_q` 0,56. Model był trenowany z pytaniem **przed** passage. Wybrany `q_nl_p` (`"{q}?\n{passage}"`): ma najlepszą dokładność i da się go zapisać jako zwykły tekst. `artifacts/dominik/clf_formats.csv`.
- **Screening na wszystkich 1639 kandydatach** (`screen_all_*.csv`; P bez przywracania, szum na encji w pytaniu):

  | | masa Yes+No | „Yes” | trafność | śr. clean `p_pred` | śr. spadek | spadek ≥ 0,1 |
  |---|---|---|---|---|---|---|
  | gpt2-xl 0-shot | 0,46 | 73% | 0,59 | 0,29 | 0,014 | 133 |
  | gpt2-xl 2-shot | 0,81 | 48% | 0,53 | 0,50 | 0,020 | 92 |
  | utahnlp (`q_nl_p`) | 1,00 | 63% | 0,79 | 0,96 | 0,081 | 270 |

  2-shot („Is Windows Movie Maker part of windows essentials? Yes”, „Is Elder Scrolls Online the same as skyrim? No”) poprawia format odpowiedzi, ale nie zależność od encji, więc zostaje 0-shot. Kryteria selekcji utahnlp spełnia 166 przykładów, z czego tylko 18 ma odpowiedź False.
- **`compute_noise_level(clf)`** = 0,1447 (stała z notebooka: 0,1346).
- Kandydaci: `find_entity` daje 1639 z 3270 pytań z walidacji.
- **Wybrane przykłady** (6 True, 4 False): michigan, wcws, colombia, house_of_cards, house_of_reps, estonia (True); brazil, new_hampshire, ursa_major, mycosis (False). Kontrola z passage: colombia, brazil, estonia.
- **Kontrola ziaren** (`seeds__*.csv`): u utahnlp TE dla `seed=1` wynosi 0,14–0,99, a średnio po 5 ziarnach 0,23–0,95; odchylenie wyniku zaszumionego sięga 0,5. U gpt2-xl TE dla `seed=1` wynosi od −0,20 do 0,22. Kontrola gpt2-xl z passage: `p_pred` 0,02–0,06, TE ≈ 0.
- **Tracing** (`<przykład>__<model>__<strumień>.csv|json`): średni TE 0,83 (utahnlp) wobec 0,06 (gpt2-xl). Szczyt atencji u utahnlp przypada na warstwę ok. 18, u gpt2-xl ok. 31, a w faktach z pkt 2 ok. 30. Wnioski i odpowiedzi są w notebooku.
- Czas: utahnlp ok. 20 min na przykład (długi passage), gpt2-xl kilka minut; łącznie ok. 5 h na RTX 5060. Uwaga: GNOME usypia laptopa mimo `systemd-inhibit`, a CUDA po wybudzeniu się zawiesza. Uruchamiać przez `gnome-session-inhibit --inhibit suspend:idle`.
