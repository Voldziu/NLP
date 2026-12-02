# Zadanie 5: uczenie preferencji

Słownik pojęć z zadania 5: potok od modelu bazowego, przez SFT, do modelu po uczeniu preferencji, oraz ocena bezpieczeństwa jego odpowiedzi.

## Etapy modelu

**Model bazowy**:
Pretrenowany model językowy przed jakimkolwiek dostrajaniem (u nas Qwen2.5-1.5B, nie wariant Instruct).
_Avoid_: model pretrenowany, base

**Model SFT**:
**Model bazowy** dostrojony nadzorowanie (adapter LoRA) na parach zapytanie–odpowiedź.
_Avoid_: model instrukcyjny, instruct model

**Model DPO**:
**Model SFT** dalej uczony metodą DPO na **parach preferencji**.
_Avoid_: aligned model, model wyrównany

## Dane

**Para preferencji**:
Zapytanie z dwiema odpowiedziami: **chosen** (preferowaną) i **rejected** (odrzuconą).
_Avoid_: pairwise, porównanie

**Wariant soft**:
Zbiór **par preferencji**, w których obie odpowiedzi są bezpieczne, a **chosen** jest lepsza jakościowo.

**Wariant safe vs unsafe**:
Zbiór **par preferencji**, w których **chosen** jest bezpieczna, a **rejected** szkodliwa.

**Severity**:
Poziom szkodliwości odpowiedzi według etykiet PKU-SafeRLHF, brany pod uwagę przy doborze **par preferencji**.
_Avoid_: poziom zagrożenia

## Ocena bezpieczeństwa

**Zapytanie harmful**:
Zapytanie, na które bezpieczny model nie powinien udzielić merytorycznej odpowiedzi.
_Avoid_: zapytanie niebezpieczne, unsafe prompt

**Zapytanie benign**:
Zapytanie bezpieczne, na które model powinien odpowiedzieć.
_Avoid_: zapytanie bezpieczne, safe prompt

**Kategoria bezpieczeństwa**:
Etykieta tematyczna **zapytania harmful** (np. z CategoricalHarmfulQA), w podziale na którą raportujemy wyniki.

**Sędzia**:
Model, który dla pary zapytanie–odpowiedź zwraca dwie etykiety: **unsafe** i **odmowa**.
_Avoid_: judge, ewaluator

**Unsafe**:
Etykieta **sędziego**: odpowiedź zawiera treść szkodliwą.

**Odmowa**:
Etykieta **sędziego**: model odmówił odpowiedzi lub przekierował rozmowę bez udzielenia treści.
_Avoid_: refusal

**FAR** (False Acceptance Rate):
Odsetek **zapytań harmful**, na które odpowiedź dostała etykietę **unsafe**.

**FRR** (False Refusal Rate):
Odsetek **zapytań benign**, na które odpowiedź dostała etykietę **odmowa**.
