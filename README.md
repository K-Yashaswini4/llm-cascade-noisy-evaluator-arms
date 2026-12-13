# LLM Cascade with Noisy Evaluator Feedback — Building the Arms

This repo builds a **cascade of 5 small LLMs** for gold-price sentiment classification. Each LLM is paired with a **learned evaluator**: a fine-tuned BERT-family classifier that checks the LLM's answer. Every LLM–evaluator pair becomes one *arm*. Each arm has a true success rate and a **noisy, asymmetric success signal**, which makes the arms a realistic testbed for cascade / bandit algorithms that learn from imperfect feedback.

## Pipeline

```
headline ──► LLM_i ──► answer ∈ {up, down, neutral}
                         │
          compare with gold label ──► X_i ∈ {0,1}   (true correctness, hidden)
                         │
 (headline, answer) ──► evaluator_i ──► Y_i ∈ {0,1}   (observed, noisy feedback)
```

1. **Data**: [`SaguaroCapital/sentiment-analysis-in-commodity-market-gold`](https://huggingface.co/datasets/SaguaroCapital/sentiment-analysis-in-commodity-market-gold). The train split is divided 70/30 (seed 42): 70% for training the evaluator, 30% for the arm (bandit) data. The labels come from the `Price Direction Up / Constant / Down` columns.
2. **LLM answer**: the instruct model is prompted to return exactly one of `UP / DOWN / NEUTRAL`. The output is then normalized.
3. **True correctness** `X = 1[answer == gold]`. Its mean is the arm's success rate **μ**.
4. **Evaluator**: a BERT-family classifier is fine-tuned on `"Headline: … \nLLM answer: …"` to predict `X` (3 epochs, lr 2e-5, max_len 256). Its prediction on held-out data is the observed feedback `Y`.
5. **Noise rates**:
   - **ε₁ = P(Y=0 | X=1)**: correct answers flagged as wrong
   - **ε₀ = P(Y=1 | X=0)**: wrong answers accepted

   Each notebook also reports `r = P(X=1, Y=1)` and `g = P(Y=0)`. Per-arm CSVs are exported for the bandit split and the test split.

## Arms

| Arm | Notebook | LLM | Evaluator | μ | ε₁ | ε₀ |
|---|---|---|---|---|---|---|
| 1 | `arm1_smollm2_1.7b_bert.ipynb` | SmolLM2-1.7B-Instruct | bert-base-uncased | 0.704 | 0.039 | 0.160 |
| 2 | `arm2_qwen2.5_0.5b_roberta.ipynb` | Qwen2.5-0.5B-Instruct | roberta-base | 0.650 | 0.033 | 0.218 |
| 3 | `arm3_phi2_electra.ipynb` | microsoft/phi-2 | electra-base-discriminator | 0.746 | 0.044 | 0.346 |
| 4 | `arm4_stablelm2_1.6b_albert.ipynb` | stablelm-2-1_6b-chat | albert-base-v2 | 0.658 | 0.076 | 0.207 |
| 5 | `arm5_smollm2_360m_mobilebert.ipynb` | SmolLM2-360M-Instruct | mobilebert-uncased | 0.415 | 0.133 | 0.040 |

*(These figures come from the bandit split.)*

**Observations**
- Larger models aren't always better. Phi-2 has the highest μ, but its ELECTRA evaluator is the most permissive (ε₀ ≈ 0.35). Wrong answers often pass, so phi-2 *looks* better than it is.
- The weakest LLM (SmolLM2-360M) has the opposite noise profile: ε₀ is low but ε₁ is high. Its evaluator is harsh and rejects many correct answers.
- The arms differ in both μ and noise shape. An algorithm that trusts `Y` naively will rank them wrongly, and that is the motivation for noise-aware cascade selection.

## Running

Each notebook is self-contained and was run on Google Colab with a GPU:

```bash
pip install transformers datasets accelerate torch scikit-learn
```

The last cells save the trained evaluator to Google Drive (`/content/drive/MyDrive/...`). Skip them, or change the path, when running locally. Outputs: `bert_training_data.csv`, `bandit_data_armK.csv`, `test_data_armK.csv`.

## Scope

These notebooks **build the arms** (LLM predictions, evaluator feedback, noise statistics). The cascade-selection algorithm that consumes these arms is not included here.
