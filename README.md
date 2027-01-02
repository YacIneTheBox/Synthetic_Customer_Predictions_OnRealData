# Project 2 — Can Synthetic Customers Predict a Real A/B Test?

Academic project (AI Marketing) testing whether **synthetic customers**, simulated by small open-weight language models (1B to 10B parameters), can predict the results of a **real e-mail A/B test**.

## Research question

Some companies now test marketing ideas on AI "customers" instead of real ones: it is fast and cheap, but is it reliable?
We check it on a real experiment where the true answer is known, and compare the AI customers with a classic uplift model and a random baseline.

## Dataset

**MineThatData E-Mail Analytics Challenge** — Kevin Hillstrom (2008)

- 64,000 real customers, split **at random** into 3 groups: `Mens E-Mail`, `Womens E-Mail`, `No E-Mail`
- Profile: recency, money spent last year, men's / women's products bought, area, new customer, channel
- Outcomes over two weeks: `visit`, `conversion`, `spend`
- Source: https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html
- File: `data/raw/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`

## Work streams

- **Student A — Stream 1 (real data, uplift model and evaluation):** data cleaning, 70/30 split, real uplift per segment (*ground truth*), T-learner uplift model, overfitting check, *Marketer* agent, final evaluation (agreement, policy value, calibration, bootstrap intervals) and charts.
- **Student B — Stream 2 (multi-agent system, synthetic customers and robustness):** orchestrator and agents (*Population*, *Customer*, *Auditor*), large-scale simulations (5,000+ customers × 2 model sizes: Qwen 2.5 3B and 7B), contamination and prompt-sensitivity tests, explainability analysis (*flip rates*).

## Repository structure

```text
.
├── configs/                 # Shared settings (segments, e-mail templates, seeds)
├── schemas/                 # Shared file contracts — see schemas/prediction_schema.md
├── data/
│   ├── raw/                 # Original Kevin Hillstrom dataset (64,000 rows)
│   ├── ground_truth/        # [Student A only] 70/30 split with real outcomes, truth tables (not pushed)
│   └── test_profiles/       # [A → B] Test-set profiles (30%) WITHOUT outcomes
├── outputs/
│   ├── predictions/         # [B → A] Predictions of every method (same format)
│   ├── xai/                 # [A → B] Top features of the uplift model + flip rates
│   └── evaluation/          # [A → B] Metrics, tables and charts (figures/)
├── src/
│   ├── shared/              # Shared code (paths.py: all file paths in one place)
│   ├── student_a/           # Student A code (ground truth, uplift model, Marketer, evaluation)
│   └── student_b/           # Student B code (agents, orchestrator, audit, XAI)
├── notebooks/               # Exploration and prototyping
├── tests/                   # Unit tests (schema, parsers, tools)
├── pyproject.toml, uv.lock  # Python dependencies
└── README.md
```

## Setup

Python 3.10 or newer. From the root of the repository:

```bash
# with uv (recommended: same versions for everyone)
pip install uv
uv sync

# or with pip
pip install pandas numpy scikit-learn matplotlib
```

With uv, put `uv run` before each command below (for example `uv run python -m src.student_a.run_analysis`).

## How to run

### Student A — ground truth, uplift model and evaluation

```bash
python -m src.student_a.run_analysis   # 12 steps: load, clean, ground truth, split, uplift model,
                                       # overfitting check, random baseline, feature importance, evaluation
python -m src.student_a.make_charts    # evaluates every file in outputs/predictions/ and draws the charts
```

Evaluate one prediction file: `python -m src.student_a.evaluation <name>` (reads `outputs/predictions/<name>_predictions.csv`).

| File | Role |
| :--- | :--- |
| `load_data.py`, `clean_data.py` | Load the dataset; check missing values, duplicates, impossible values; fix the "Surburban" typo |
| `ab_test_results.py` | A/B test result for all customers (visit, purchase, spend per group) |
| `customer_segments.py`, `ground_truth.py` | RFM segments and real uplift per segment, with 95% bootstrap intervals |
| `data_split.py` | 70/30 split (seed 42) and export of the test profiles without outcomes |
| `model_features.py`, `uplift_model.py` | T-learner: 6 Random Forests (3 e-mail groups × visit/buy), trained on the 70% |
| `check_overfitting.py` | AUC on train vs test for each model |
| `random_baseline.py` | Random predictions in the same format (the minimum to beat) |
| `feature_importance.py` | Top features of the uplift model, for the XAI comparison |
| `marketer.py` | Marketer agent: e-mails the top 30% with their best e-mail; real extra spend (policy value) |
| `evaluation.py` | Agreement, policy value and calibration for any method |
| `make_charts.py` | Final charts in `outputs/evaluation/figures/` |

### Student B — synthetic customers

*To complete by Student B: commands to run the agents, the simulations and the contamination tests.*

## Synchronisation points (A ↔ B)

> **Mandatory interface contract:** see [schemas/prediction_schema.md](schemas/prediction_schema.md).

| Step | Direction | Location | Content |
| :--- | :--- | :--- | :--- |
| **A1 → B3** | A to B | `data/test_profiles/` | Test-set customer profiles **without** `visit`, `conversion`, `spend` and e-mail, with a stable `customer_id` |
| **A5 → B8** | A to B | `outputs/xai/` | Top features of the uplift model, for the XAI comparison |
| **B6 → A7** | B to A | `outputs/predictions/` | Predictions of the normal simulations (5,000+ customers × 2 models) |
| **B7 → A7** | B to A | `outputs/predictions/` | Predictions of the contamination and prompt-sensitivity tests |
| **A8 → B9/B10** | A to B | `outputs/evaluation/` | Final metrics and charts for the reports and slides |

### Prediction format (summary)

One row per customer and per e-mail (3 rows per customer), file `outputs/predictions/<method>_predictions.csv`:

| Column | Meaning |
| :--- | :--- |
| `customer_id` | Same ID as in `data/test_profiles/` |
| `email` | `mens_email`, `womens_email` or `no_email` |
| `p_visit` | Predicted probability of visiting the website (0 to 1) |
| `p_buy` | Predicted probability of buying (0 to 1) |

> **Anti-leak rule (mandatory):** `data/ground_truth/` contains the real outcomes (`visit`, `conversion`, `spend`) and must **never** be read by the LLM agents. It is excluded from Git (`.gitignore`). The agents read only `data/test_profiles/`.

## Key results (test set, 19,200 customers)

| Method | Right best e-mail per segment | Predicted share of buyers (real: 0.9%) | Ranks segments like reality |
| :--- | :--- | :--- | :--- |
| Random (100 draws) | 47% | – | 0.00 |
| Uplift model (T-learner) | **89%** | **0.9%** | **0.46** |
| AI customers, Qwen 2.5 3B | 28% | 5.5% | 0.34 |
| AI customers, Qwen 2.5 7B | 44% | 12.8% | 0.20 |

The AI customers pick the right e-mail less often than a coin flip and predict 6 to 14 times more buyers than reality. The money test (extra spend of the top 30%) cannot separate the methods: buyers are rare and the 95% ranges overlap. Full charts: `outputs/evaluation/figures/`.

## Reproducibility

- Fixed random seed (42) for the split, the models and the bootstrap.
- Ground truth and test profiles are regenerated by `run_analysis` from the raw file.
- Uplift model: T-learner implemented with scikit-learn Random Forests (minimum leaf size 1,000 for "buy", 300 for "visit", to limit overfitting on rare buyers).

## Git workflow

- **`main`**: base structure and shared contracts validated together (`configs/`, `schemas/`, `src/shared/`).
- **`uplift-analysis`**: Student A working branch (`src/student_a/`, `data/test_profiles/`, `outputs/evaluation/`, `outputs/xai/`).
- **`StudB`**: Student B working branch (`src/student_b/`, `outputs/predictions/`).
- Regular merges into `main` through Pull Requests, after checking the interface points.