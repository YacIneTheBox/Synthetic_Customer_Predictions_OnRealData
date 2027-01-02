# Rapport B7 : Contamination (`scrambled`) et sensibilité au wording (`prompt_v2`)

Comparaison appariée sur les mêmes clients tirés du préfixe `seed=42` de la campagne normale B6.

| Modèle | Test | Clients | `parse_ok` | `buy_prob` normal | `buy_prob` test | Écart | Spearman uplift | Flip meilleur e-mail | Biais `Both` normal | Biais `Both` test |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5-3b` | `scrambled` | 80 | 100.0% | 5.45% | 15.70% | +10.25% | -0.024 | 37.5% | +0.83% | +8.10% |
| `qwen2.5-3b` | `prompt_v2` | 80 | 100.0% | 5.45% | 5.60% | +0.15% | 0.056 | 41.2% | +0.83% | -0.80% |
| `qwen2.5-7b` | `scrambled` | 80 | 100.0% | 12.62% | 16.65% | +4.03% | 0.741 | 12.5% | -1.50% | -13.50% |
| `qwen2.5-7b` | `prompt_v2` | 80 | 100.0% | 12.62% | 14.98% | +2.36% | 0.795 | 6.2% | -1.50% | +0.50% |
