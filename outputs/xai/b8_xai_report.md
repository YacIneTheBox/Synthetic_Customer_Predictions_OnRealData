# Rapport B8 : Explicabilité contrefactuelle (XAI) vs modèle d'uplift causal

## Synthèse d'alignement avec le T-Learner de Student A

| Modèle | Clients | Spearman (rang) | Top-1 LLM | Top-1 T-Learner | Recouvrement Top-3 |
| :--- | ---: | ---: | :--- | :--- | :---: |
| `qwen2.5-3b` | 30 | 0.371 | `newbie` | `category` | 2/3 |
| `qwen2.5-7b` | 30 | -0.551 | `recency` | `category` | 1/3 |

## Taux de bascule (flip rates) et parts d'importance par attribut

| Modèle | Attribut | Flip visite | Flip achat | Flip politique | `|Δ buy_prob|` | `|Δ uplift|` | Part LLM (%) | Part T-Learner (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5-3b` | `newbie` | 30.0% | 0.0% | 76.7% | 0.0482 | 0.0903 | 28.3% | 24.2% |
| `qwen2.5-3b` | `history` | 18.3% | 0.0% | 56.7% | 0.0373 | 0.0607 | 19.0% | 24.3% |
| `qwen2.5-3b` | `channel` | 16.7% | 0.0% | 46.7% | 0.0323 | 0.0540 | 16.9% | 10.4% |
| `qwen2.5-3b` | `zip_code` | 18.3% | 0.0% | 50.0% | 0.0295 | 0.0527 | 16.5% | 4.5% |
| `qwen2.5-3b` | `category` | 28.3% | 0.0% | 46.7% | 0.0382 | 0.0323 | 10.1% | 33.2% |
| `qwen2.5-3b` | `recency` | 11.7% | 0.0% | 26.7% | 0.0208 | 0.0287 | 9.0% | 3.4% |
| `qwen2.5-7b` | `recency` | 15.0% | 11.7% | 13.3% | 0.0533 | 0.1050 | 22.7% | 3.4% |
| `qwen2.5-7b` | `zip_code` | 3.3% | 15.0% | 6.7% | 0.0392 | 0.0867 | 18.8% | 4.5% |
| `qwen2.5-7b` | `category` | 85.0% | 23.3% | 90.0% | 0.2550 | 0.0817 | 17.7% | 33.2% |
| `qwen2.5-7b` | `newbie` | 3.3% | 15.0% | 6.7% | 0.0333 | 0.0683 | 14.8% | 24.2% |
| `qwen2.5-7b` | `history` | 1.7% | 11.7% | 10.0% | 0.0275 | 0.0600 | 13.0% | 24.3% |
| `qwen2.5-7b` | `channel` | 5.0% | 5.0% | 3.3% | 0.0258 | 0.0600 | 13.0% | 10.4% |
