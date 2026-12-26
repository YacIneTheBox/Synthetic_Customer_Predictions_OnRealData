# Project 2 — Can Synthetic Customers Predict a Real A/B Test?

Projet académique évaluant si des **clients synthétiques** simulés par de petits modèles open-weight (1B à 10B paramètres) peuvent prédire les résultats d'un vrai test A/B (dataset **MineThatData / Kevin Hillstrom**, 64 000 clients, 3 bras : `Mens E-Mail`, `Womens E-Mail`, `No E-Mail`).

## Répartition des deux flux

- **Student A — Stream 1 (Données réelles, modèle causal & évaluation)** : préparation du split 70/30, calcul de l'uplift réel (*ground truth*), entraînement du modèle causal (`EconML` / `CausalML`), agent *Marketer*, évaluation finale (corrélation, sign accuracy, bootstrap, calibration, policy value).
- **Student B — Stream 2 (Système multi-agents, clients synthétiques & robustesse)** : orchestrateur et agents (*Population*, *Customer*, *Auditor*), simulations à grande échelle (5 000+ clients × 2 tailles de modèles), tests de contamination et de sensibilité aux prompts, analyse d'explicabilité XAI (*flip rates*).

## Arborescence partagée

```text
.
├── configs/                 # Paramètres communs (segments, templates d'e-mails, seeds)
├── schemas/                 # Contrats CSV/Parquet partagés — voir schemas/prediction_schema.md
├── data/
│   ├── raw/                 # Dataset brut Kevin Hillstrom (64 000 lignes)
│   ├── ground_truth/        # [Student A uniquement] Split 70/30 avec vrais outcomes
│   └── test_profiles/       # [A1 → B3] Profils du test set (30 %) SANS outcomes
├── outputs/
│   ├── predictions/         # [B6/B7 → A7] Prédictions des clients synthétiques
│   ├── xai/                 # [A5 → B8] Top features du modèle causal + flip rates
│   └── evaluation/          # [A8 → B9/B10] Métriques, tableaux et graphiques finaux
├── src/
│   ├── shared/              # Code commun (lecture/validation du schéma, constantes)
│   ├── student_a/           # Code de Student A (uplift, Marketer, évaluation)
│   └── student_b/           # Code de Student B (agents, orchestrateur, audit, XAI)
├── notebooks/               # Exploration et prototypage
├── tests/                   # Tests unitaires (schéma, parsers, outils)
└── README.md
```

## Points de synchronisation (A ↔ B)

> **Contrat d'interface obligatoire (B1)** : voir [schemas/prediction_schema.md](schemas/prediction_schema.md) pour le schéma standard Parquet/CSV (Option 1 — format Long granulaire), le contrat d'entrée `A1 → B3` et le guide d'évaluation Python pour Student A.

| Étape | Direction | Emplacement | Contenu |
| :--- | :--- | :--- | :--- |
| **A1 → B3** | A vers B | `data/test_profiles/` | Profils clients du test set **sans** `visit`, `conversion`, `spend`, avec `customer_id` stable |
| **A5 → B8** | A vers B | `outputs/xai/` | Liste des top features du modèle d'uplift causal pour comparaison XAI |
| **B6 → A7** | B vers A | `outputs/predictions/` | Prédictions des simulations normales (5 000+ clients × 2 modèles) |
| **B7 → A7** | B vers A | `outputs/predictions/` | Prédictions des tests de contamination et de sensibilité aux prompts |
| **A8 → B9/B10** | A vers B | `outputs/evaluation/` | Graphiques et métriques consolidés pour les rapports et slides |

> **Règle anti-fuite (obligatoire)** : le dossier `data/ground_truth/` contient les vrais résultats (`visit`, `conversion`, `spend`) et ne doit **jamais** être lu par les agents LLM de Student B. Student B lit uniquement `data/test_profiles/`.

## Workflow Git

- **`main`** : contient l'arborescence de base et les contrats communs validés ensemble (`configs/`, `schemas/`, `src/shared/`).
- **`StudA`** : branche de travail de Student A (`src/student_a/`, `data/ground_truth/`, `data/test_profiles/`, `outputs/evaluation/`).
- **`StudB`** : branche de travail de Student B (`src/student_b/`, `outputs/predictions/`).
- Fusion régulière vers `main` via commits/Pull Requests après validation des points d'interface.
