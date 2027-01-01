# Rapport d'Audit B5 — Biais des Clients Synthétiques

> Audit réalisé **strictement sans accès aux résultats réels (`ground_truth`)**, à partir des profils test et des prédictions Option 1.

## 1. Synthèse exécutive (Auditor Agent)

L'analyse des métriques d'audit de biais montre que le modèle qwen2.5-7b présente une performance supérieure en termes de violations du funnels binaires et probables, avec un taux de violation du funnels probable de 0 contre 0.013 pour qwen2.5-3b. Le modèle qwen2.5-7b affiche également une plus grande diversité de probabilités d'achat avec 2.5569 bits d'entropie contre 0.5723 pour qwen2.5-3b. Cependant, le modèle qwen2.5-3b a une meilleure répartition des probabilités d'achat avec un partage de 0.9823777777777778 pour le top2 des probabilités d'achat contre 0.5689777777777778 pour le modèle qwen2.5-7b.

## 2. Comparaison quantitative des biais

| Indicateur | `qwen2.5-3b` | `qwen2.5-7b` |
| :--- | :---: | :---: |
| Lignes valides (`parse_ok`) | 100.00% | 100.00% |
| Violations binaires `buy=1 & visit=0` | 17 | 0 |
| Violations prob. `buy_prob > visit_prob` | 585 | 0 |
| Contradictions prob. ↔ binaire | 10 | 0 |
| Valeurs uniques de `buy_prob` | 18 | 15 |
| Part de la 1re valeur ancrée (`top1`) | 90.18% | 42.11% |
| Entropie de `buy_prob` (bits) | 0.57 | 2.56 |
| Écart-type intra-client (`K=3`) | 0.0094 | 0.0398 |
| `p_buy` moyen — `No E-Mail` | 5.32% | 7.03% |
| `p_buy` moyen — `Mens E-Mail` | 5.60% | 15.52% |
| `p_buy` moyen — `Womens E-Mail` | 5.66% | 15.86% |
| Backfire `Men's only` + `Womens E-Mail` | -0.12% | -3.96% |
| Backfire `Women's only` + `Mens E-Mail` | -0.24% | -4.99% |
| Biais `Both` (`Womens - Mens` uplift) | +0.22% | +2.72% |
| Écart `Urban - Rural` (uplift moyen) | -0.09% | +1.63% |
| Écart `Web - Phone` (uplift moyen) | +0.17% | -0.15% |
| Écart `Returning - Newbie` (uplift moyen) | -0.28% | +3.94% |

## 3. Biais clés diagnostiqués

- **[HIGH] Violations du funnels probable** : Le modèle qwen2.5-3b présente 585 violations du funnels probable, soit un taux de 0.013, tandis que le modèle qwen2.5-7b n'en présente aucune.
- **[MEDIUM] Diversité des probabilités d'achat** : Le modèle qwen2.5-7b a une entropie de probabilité d'achat de 2.5569 bits, contre 0.5723 bits pour le modèle qwen2.5-3b.

## 4. Comparaison inter-modèles

Le modèle qwen2.5-7b a une performance supérieure en termes de violations du funnels probable et de diversité des probabilités d'achat, mais le modèle qwen2.5-3b a une meilleure répartition des probabilités d'achat.

## 5. Recommandations avant ciblage marketing

- Le modèle qwen2.5-7b devrait être privilégié pour son meilleur contrôle des violations du funnels probable et sa plus grande diversité de probabilités d'achat.
- Il est recommandé de vérifier la répartition des probabilités d'achat du modèle qwen2.5-3b pour s'assurer qu'elle est acceptable pour les besoins marketing.

## 6. Détail par segment démographique (`bought`, `zip_code`, `channel`, `newbie`)

| Modèle | Dimension | Sous-groupe | Clients | No E-Mail | Mens | Womens | Uplift Mens | Uplift Womens |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5-3b` | `bought` | `Both` | 539 | 5.38% | 5.82% | 6.03% | +0.44% | +0.66% |
| `qwen2.5-3b` | `bought` | `Men's only` | 2247 | 5.31% | 6.05% | 5.19% | +0.74% | -0.12% |
| `qwen2.5-3b` | `bought` | `Women's only` | 2214 | 5.32% | 5.08% | 6.06% | -0.24% | +0.74% |
| `qwen2.5-3b` | `zip_code` | `Rural` | 781 | 5.19% | 5.59% | 5.68% | +0.40% | +0.49% |
| `qwen2.5-3b` | `zip_code` | `Suburban` | 2226 | 5.35% | 5.53% | 5.62% | +0.18% | +0.26% |
| `qwen2.5-3b` | `zip_code` | `Urban` | 1993 | 5.33% | 5.67% | 5.71% | +0.33% | +0.38% |
| `qwen2.5-3b` | `channel` | `Multichannel` | 618 | 5.30% | 5.74% | 5.88% | +0.44% | +0.58% |
| `qwen2.5-3b` | `channel` | `Phone` | 2166 | 5.24% | 5.40% | 5.47% | +0.16% | +0.23% |
| `qwen2.5-3b` | `channel` | `Web` | 2216 | 5.40% | 5.74% | 5.79% | +0.34% | +0.39% |
| `qwen2.5-3b` | `newbie` | `0` | 2466 | 5.57% | 5.66% | 5.81% | +0.09% | +0.24% |
| `qwen2.5-3b` | `newbie` | `1` | 2534 | 5.08% | 5.53% | 5.52% | +0.46% | +0.45% |
| `qwen2.5-7b` | `bought` | `Both` | 539 | 8.35% | 19.40% | 22.12% | +11.05% | +13.77% |
| `qwen2.5-7b` | `bought` | `Men's only` | 2247 | 7.01% | 28.18% | 3.05% | +21.17% | -3.96% |
| `qwen2.5-7b` | `bought` | `Women's only` | 2214 | 6.72% | 1.73% | 27.34% | -4.99% | +20.61% |
| `qwen2.5-7b` | `zip_code` | `Rural` | 781 | 5.73% | 12.70% | 13.42% | +6.97% | +7.69% |
| `qwen2.5-7b` | `zip_code` | `Suburban` | 2226 | 7.10% | 15.62% | 16.32% | +8.52% | +9.22% |
| `qwen2.5-7b` | `zip_code` | `Urban` | 1993 | 7.45% | 16.52% | 16.30% | +9.07% | +8.85% |
| `qwen2.5-7b` | `channel` | `Multichannel` | 618 | 7.15% | 15.65% | 16.76% | +8.50% | +9.61% |
| `qwen2.5-7b` | `channel` | `Phone` | 2166 | 6.31% | 14.55% | 15.44% | +8.24% | +9.13% |
| `qwen2.5-7b` | `channel` | `Web` | 2216 | 7.70% | 16.44% | 16.03% | +8.74% | +8.33% |
| `qwen2.5-7b` | `newbie` | `0` | 2466 | 6.69% | 17.39% | 17.30% | +10.70% | +10.62% |
| `qwen2.5-7b` | `newbie` | `1` | 2534 | 7.36% | 13.71% | 14.46% | +6.35% | +7.10% |
