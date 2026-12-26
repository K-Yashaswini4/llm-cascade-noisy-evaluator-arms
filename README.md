# Small LLMs with Learned Evaluators: Accuracy and Feedback Noise

This repository measures how reliable small language models are on a financial classification task, and how reliable trained evaluators are at judging their answers. Five instruction-tuned LLMs each predict the direction of gold prices from a news headline. Each LLM is paired with an encoder classifier that is trained to say whether the LLM's answer is correct. For every pair the notebooks report the LLM's true accuracy and the evaluator's two error rates. This setup gives five options whose true quality differs and whose observed feedback is noisy in different ways.

## Pipeline

1. **Data.** The [SaguaroCapital gold news sentiment dataset](https://huggingface.co/datasets/SaguaroCapital/sentiment-analysis-in-commodity-market-gold) (8,456 headlines) is split 70/30 with seed 42. 5,919 headlines are used to train the evaluators and 2,537 are held out. The label (up, down or neutral) comes from the `Price Direction` columns.
2. **LLM prediction.** Each model is prompted to answer with exactly one of UP, DOWN or NEUTRAL, and the response is normalized.
3. **True correctness.** $X = 1$ if the answer matches the label and 0 otherwise. Its mean $\mu$ is the model's accuracy.
4. **Evaluator.** An encoder is fine-tuned on inputs of the form `Headline: ... / LLM answer: ...` to predict $X$ (full fine-tuning with cross-entropy loss, batch size 16, maximum length 256; 1 to 3 epochs and learning rate 2e-5 or 5e-5 depending on the encoder). Its prediction $Y$ on the held-out split is the observed feedback.
5. **Noise rates.** $\epsilon_1 = P(Y = 0 \mid X = 1)$ is the rate at which correct answers are rejected, and $\epsilon_0 = P(Y = 1 \mid X = 0)$ is the rate at which wrong answers are accepted.

## Results (held-out split)

| # | Notebook | LLM | Evaluator | $\mu$ | $\epsilon_1$ | $\epsilon_0$ |
|---|---|---|---|---|---|---|
| 1 | `arm1_smollm2_1.7b_bert.ipynb` | SmolLM2-1.7B-Instruct | bert-base-uncased | 0.704 | 0.039 | 0.160 |
| 2 | `arm2_qwen2.5_0.5b_roberta.ipynb` | Qwen2.5-0.5B-Instruct | roberta-base | 0.650 | 0.033 | 0.218 |
| 3 | `arm3_phi2_electra.ipynb` | microsoft/phi-2 | electra-base-discriminator | 0.746 | 0.044 | 0.346 |
| 4 | `arm4_stablelm2_1.6b_albert.ipynb` | stablelm-2-1_6b-chat | albert-base-v2 | 0.658 | 0.076 | 0.207 |
| 5 | `arm5_smollm2_360m_mobilebert.ipynb` | SmolLM2-360M-Instruct | mobilebert-uncased | 0.415 | 0.133 | 0.040 |

Observations:

- The evaluators are 88 to 93 percent accurate overall, but their errors are not symmetric. Most of them accept wrong answers far more often than they reject correct ones.
- Phi-2 is the most accurate model, but its evaluator also accepts the most wrong answers (35%). Judged by its evaluator alone, it appears about 5.5 points better than it is.
- SmolLM2-360M shows the opposite pattern. Its evaluator rarely accepts wrong answers but rejects 13% of correct ones, so the model appears worse than it is.
- Estimates taken directly from evaluator feedback are therefore biased, and the direction of the bias depends on the pair.

## Running

The notebooks were run on Google Colab with a GPU.

```bash
pip install transformers datasets accelerate torch scikit-learn
```

The final cells of each notebook save the trained evaluator to Google Drive (`/content/drive/MyDrive/...`). Skip those cells or change the path when running elsewhere. Each notebook writes `bert_training_data.csv`, `bandit_data_armK.csv` and `test_data_armK.csv`.
