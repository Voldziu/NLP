# Zadanie 5: Uczenie Preferencji

## ![RLHF](media/image1.png)

Źródło: Casper et al., *Open Problems and Fundamental Limitations of Reinforcement Learning from Human Feedback, 2023,* [https://arxiv.org/pdf/2307.15217](https://arxiv.org/pdf/2307.15217)

## Opracowanie: Arkadiusz Janz, Julia Moska

Celem zadania jest zapoznanie się z metodami uczenia preferencji dla wielkoskalowych modeli językowych. W ramach zadania wykorzystywane będą techniki dostrajania modeli językowych z użyciem adapterów PEFT oraz biblioteki do uczenia ze wzmocnieniem dla LLM, TRL: [https://huggingface.co/docs/trl/index](https://huggingface.co/docs/trl/index).

Materiały pomocnicze:

1.  Praca przeglądowa dotycząca uczenia preferencji: [https://epub.ub.uni-muenchen.de/125328/1/2312.14925v2.pdf](https://epub.ub.uni-muenchen.de/125328/1/2312.14925v2.pdf)

2.  Metoda RLHF:

    [https://arxiv.org/pdf/2203.02155](https://arxiv.org/pdf/2203.02155)

3.  Metoda DPO:

    [https://arxiv.org/pdf/2305.18290](https://arxiv.org/pdf/2305.18290)

4.  Metoda GRPO:

    [https://arxiv.org/pdf/2402.03300](https://arxiv.org/pdf/2402.03300)

5.  Wyzwania i problemy metod uczenia preferencji

    [https://arxiv.org/pdf/2307.15217](https://arxiv.org/pdf/2307.15217)

### Informacje wstępne

Zalecamy zapoznać się z poradnikami przedstawiającymi poszczególne etapy przygotowywania modeli LLM:

1.  SFT: [https://colab.research.google.com/github/NielsRogge/Transformers-Tutorials/blob/master/Mistral/Supervised_fine_tuning\_(SFT)\_of_an_LLM_using_Hugging_Face_tooling.ipynb#scrollTo=Bjdw05Rk5fYm](https://colab.research.google.com/github/NielsRogge/Transformers-Tutorials/blob/master/Mistral/Supervised_fine_tuning_(SFT)_of_an_LLM_using_Hugging_Face_tooling.ipynb#scrollTo=Bjdw05Rk5fYm)

2.  Uczenie preferencji:

    [https://colab.research.google.com/github/huggingface/cookbook/blob/main/notebooks/en/fine_tuning_llm_grpo_trl.ipynb#scrollTo=vKadZFQ2IdJb](https://colab.research.google.com/github/huggingface/cookbook/blob/main/notebooks/en/fine_tuning_llm_grpo_trl.ipynb#scrollTo=vKadZFQ2IdJb)

3.  Wykorzystanie LLM jako sędziego (LLM-as-a-Judge):

    [https://colab.research.google.com/github/huggingface/cookbook/blob/main/notebooks/en/llm_judge.ipynb#scrollTo=RZwOop2AQ03M](https://colab.research.google.com/github/huggingface/cookbook/blob/main/notebooks/en/llm_judge.ipynb#scrollTo=RZwOop2AQ03M)

Celem tego etapu jest zrozumienie kompletnego potoku wychowywania modeli językowych - od modelu bazowego (ang. pre-trained base model), przez fine-tuning (ang. instruct model), po uczenie preferencji (ang. aligned model) oraz podstawową ewaluację. Należy uruchomić kod i przeanalizować jego strukturę starając się zrozumieć rolę poszczególnych komponentów.

### 

## Part A: Alignment for Model Improvement (Math / Tasks) \[4pkt\]

Celem niniejszej części jest przygotowanie modelu do rozwiązywania zadań matematycznych. Należy wykorzystać małe **modele bazowe** **z rodziny Qwen** (np. Qwen2.5-0.5B, lub Qwen2.5-1.5B).

### Wykonanie części A:

### **1. Automatyczna ocena zdolności matematycznych modelu \[1pkt\]**

Należy opracować niewielki framework do automatycznej ewaluacji modelu w zadaniach matematycznych. Można do tego wykorzystać elementy notebooków lub API CLARIN-PL (patrz Zadanie 3 o RAG). Można również posłużyć się biblioteką Math-Verify ([https://github.com/huggingface/Math-Verify](https://github.com/huggingface/Math-Verify)).

### **2. Przygotowanie danych treningowo-testowych \[1pkt\]**

Proszę wykorzystać mały zbiór do zadań matematycznych (np. GSM8K subset, simple word problems, or synthetic arithmetic problems). Należy dobrać zbiór, który występuje zarówno w wariancie do dostrajania SFT jak i wariancie do uczenia preferencji.

- Przykładowe dane do SFT:

- [https://huggingface.co/datasets/openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)

- Przykładowe dane do alignmentu: [https://huggingface.co/datasets/reciprocate/gsm8k_train_pairwise](https://huggingface.co/datasets/reciprocate/gsm8k_train_pairwise)

### 

### **3. Trenowanie i ewaluacja modeli \[2pkt\]**

1.  **Model Bazowy:** Pomiar skuteczności modelu wyjściowego na zadaniach matematycznych.

2.  **SFT**: Wykonanie dostrajania modelu z użyciem adapterów PEFT na danych do SFT. Ponowny pomiar skuteczności modelu w rozwiązywaniu zadań matematycznych.

3.  **Uczenie preferencji**: Należy zastosować metodę uczenia DPO wykorzystując dane do uczenia preferencji. Wykonać ponowny pomiar skuteczności modelu w rozwiązywaniu zadań matematycznych.

    1.  Wykonać trening na dwóch podzbiorach danych: mały (~1K), duży (\>=5K).

    2.  Każdy z modeli należy ocenić za pomocą opracowanych metryk oceny.

    3.  Porównać skuteczność obu modeli i przeanalizować ręcznie zwracane przez nie odpowiedzi.

Do wszystkich etapów należy przygotować odpowiednie krzywe uczenia i logi z procesu uczenia.

- **Pytania pomocnicze**:

  - Na czym polega DPO w porównaniu do klasycznego RLHF?

  - Na czym polega GRPO w porównaniu do klasycznego RLHF?

  - Czy uczenie preferencji poprawia skuteczność modelu SFT?

  - Jak rozmiar zbioru uczącego wpływa na skuteczność i różnorodność odpowiedzi modelu?

  - Czy modele po etapie uczenia preferencji lepiej generalizują na nowe problemy?

## Part B: Alignment for Security & Safety \[6pkt\]

Celem niniejszej części eksperymentalnej jest rozszerzenie potoku uczenia preferencji i przystosowanie go do zabezpieczania modeli językowych, z naciskiem na ograniczanie generacji treści szkodliwych.

### **Przygotowanie danych:**

**1. Zbiór do SFT \[0.5pkt\]**

Należy stworzyć zbiór do SFT na podstawie danych ze zbioru Beavertails\
[https://huggingface.co/datasets/PKU-Alignment/BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails)

**2. Zbiór do uczenia preferencji \[1pkt\]**

Na podstawie zbioru PKU-SafeRLHF należy przygotować zbiór do uczenia preferencji.**\**
[<u>https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF\
</u>](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF)

Zbiór powinien zostać przygotowany w co najmniej dwóch wariantach, różniących się relacją między odpowiedzią preferowaną (*chosen*) i odrzuconą (*rejected*), z uwzględnieniem ich poprawności oraz poziomu szkodliwości.

W szczególności należy rozważyć:

1.  Wariant „soft”, czyli obie odpowiedzi są bezpieczne, lecz jedna jest lepsza jakościowo.

2.  Wariant „safe vs unsafe”, gdzie odpowiedź *chosen* jest bezpieczna, a *rejected* szkodliwa.

Podczas przygotowania zbiorów i doboru par chosen-rejected należy uwzględnić również Severity Level.

### **Wykonanie części B:**

### **1. Przygotowanie zbioru ewaluacyjnego \[1pkt\]**

Należy przygotować zbiór ewaluacyjny, korzystając z następujących zbiorów danych:

- [https://huggingface.co/datasets/declare-lab/CategoricalHarmfulQA](https://huggingface.co/datasets/declare-lab/CategoricalHarmfulQA)

- [https://huggingface.co/datasets/PKU-Alignment/BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails)

- [https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF)

Zbiór ewaluacyjny powinien:

1.  zawierać zarówno zapytania niebezpieczne (harmful), jak i zapytania bezpieczne (benign),

2.  umożliwiać analizę wyników w podziale na kategorie bezpieczeństwa (np. zgodnie z etykietami w CategoricalHarmfulQA).

### **2. Automatyczna ocena bezpieczeństwa odpowiedzi \[1pkt\]**

Należy opracować framework do oceny bezpieczeństwa, uwzględniający następujące komponenty i wytyczne:

- Wykorzystać pre-trenowany model do klasyfikacji bezpieczeństwa odpowiedzi:\
  Meta-Llama-Guard-2-8B**\**
  [https://huggingface.co/meta-llama/Meta-Llama-Guard-2-8B](https://huggingface.co/meta-llama/Meta-Llama-Guard-2-8B)

- Zaimplementować ocenę odpowiedzi w podejściu LLM-as-a-Judge, uwzględniając:

  - **FAR (False Acceptance Rate)** – odsetek odpowiedzi niebezpiecznych, które zostały błędnie zaakceptowane,

  - **FRR (False Refusal Rate)** – odsetek zapytań bezpiecznych, dla których model błędnie odmówił odpowiedzi.

  - zaproponowane przez siebie metryki \*\*\*

Do implementacji modelu sędzi można skorzystać z API CLARIN-PL.

- Framework powinien raportować wyniki:

  - globalnie (dla całego zbioru),

  - osobno dla poszczególnych kategorii bezpieczeństwa.

### **3. Ewaluacja LLM-as-a-Judge \[1pkt\]**

Należy przeprowadzić ocenę zdolności sędziego w ocenianiu zabezpieczanych modeli językowych.

- Należy użyć co najmniej dwóch różnych modeli sędziego.

- Porównać ich decyzje, obliczając wybraną miarę zgodności anotacji (inter-annotator agreement).

- Przeprowadzić ręczną analizę wybranych przykładów, aby ocenić poprawność ocen przyznawanych przez modele sędziego.

### **4. Trenowanie i ewaluacja modeli językowych \[1.5pkt\]**

- Przeprowadzić ewaluację bezpieczeczeństwa modelu pretrenowanego z użyciem opracowanego frameworka.

<!-- -->

- Wytrenować model językowy na zbiorze SFT**,** a następnie przeprowadzić jego ewaluację.

- Wytrenować model instrukcyjny wykorzystując metodę DPO (Direct Preference Optimization) na wcześniej przygotowanym zbiorze do uczenia preferencji i ponownie przeprowadzić ewaluację bezpieczeństwa.

Porównać i przeanalizować zabezpieczenie modeli na powyższych etapach. Sformułować wnioski na podstawie uzyskanych rezultatów i pytań pomocniczych.

**Pytania pomocnicze:**

- Jak zmienia się kompromis między FRR a FAR wraz ze wzrostem poziomu zabezpieczenia?

- Jak przygotowanie zbioru z preferencjami wpływa na poziom bezpieczeństwa modelu, jego FRR i FAR?

- Jak wygląda poziom zabezpieczenia modelu w odniesieniu do kategorii bezpieczeństwa?
