# Schéma Standard des Données & Prédictions (Contrat A ↔ B — Tâche B1)

> Ce document est le contrat d'interface officiel entre **Student A (Stream 1 : données réelles, modèle causal, évaluation)** et **Student B (Stream 2 : système multi-agents, clients synthétiques, robustesse)**.  
> Il est rédigé pour être lu aussi bien par un humain que par un LLM assistant afin d'implémenter `A1`, `A6`, `A7`, `A8` et `B3`, `B6`, `B7` sans divergence.

---

## 1. Objectif & vue d'ensemble

- **Format retenu : Option 1 — Format Long granulaire** (`1 ligne = 1 client × 1 bras × 1 tirage LLM`).
- **Format de fichier recommandé** : **Parquet** (compression `snappy`, typage strict). Le **CSV** avec exactement les mêmes colonnes est accepté uniquement pour de petits échantillons de debug (ex. 100 clients).
- **Pourquoi ce format ?**
  - Aucune perte d'information : chaque tirage stochastique (`sample_id`) est conservé pour l'*Auditor* (**B5**) et les intervalles bootstrap (**A6**).
  - Un seul schéma couvre **B6** (runs normaux), **B7** (contamination `scrambled` et sensibilité aux prompts), les 2 tailles de modèles et les futures extensions (`logprobs`, ablation `persona` vs `tabular`).

---

## 2. Contrat d'entrée A1 → B3 (`data/test_profiles/`)

À exécuter **en premier par Student A** à partir du CSV brut `Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv` (64 000 lignes) :

1. **Créer `customer_id` AVANT le split 70/30** : entier `int64` égal à l'index de ligne d'origine (`0` à `63999`). Le CSV brut ne contient aucune colonne d'identifiant client ; cet index est donc la clé stable unique entre A et B.
2. **Effectuer le split fixe 70 % train / 30 % test** (seed partagé dans `configs/`).
3. **Sauvegarder les splits privés (A uniquement)** dans `data/ground_truth/` :
   - `data/ground_truth/train.parquet` (44 800 lignes, avec `customer_id` + 8 features + `segment`, `visit`, `conversion`, `spend`).
   - `data/ground_truth/test.parquet` (19 200 lignes, avec `customer_id` + 8 features + `segment`, `visit`, `conversion`, `spend`).
   - **Règle anti-fuite obligatoire** : `data/ground_truth/` ne doit **jamais** être lu par les agents LLM de Student B.
4. **Exporter le fichier public pour Student B** : `data/test_profiles/test_profiles.parquet` (19 200 lignes) contenant **strictement ces 9 colonnes** (aucun traitement ni outcome) :

| Colonne | Type | Remarque |
| :--- | :--- | :--- |
| `customer_id` | `int64` | `0..63999`, clé de jointure unique |
| `recency` | `int64` | `1..12` (mois depuis le dernier achat) |
| `history_segment` | `string` | Tranche de dépense d'origine (ex. `1) $0 - $100`) |
| `history` | `float64` | Dépense exacte sur les 12 derniers mois |
| `mens` | `int64` | `0` ou `1` |
| `womens` | `int64` | `0` ou `1` |
| `zip_code` | `string` | Valeurs d'origine : `Surburban`, `Urban`, `Rural` |
| `newbie` | `int64` | `0` ou `1` |
| `channel` | `string` | `Web`, `Phone`, `Multichannel` |

> **Attention donnée d'origine** : dans le dataset Hillstrom, `Surburban` comporte une faute d'orthographe d'origine (avec un `r` après `Su`). Ne pas la renommer silencieusement sans accord explicite dans `configs/`.

---

## 3. Contrat de sortie B6/B7 → A7 (`outputs/predictions/`)

### Convention de nommage des fichiers

```text
outputs/predictions/<experiment>__<model_slug>__<prompt_mode>.parquet
```

Exemples :
- `outputs/predictions/normal__qwen2.5-3b__persona.parquet`
- `outputs/predictions/normal__qwen2.5-7b__persona.parquet`
- `outputs/predictions/scrambled__qwen2.5-3b__persona.parquet`
- `outputs/predictions/prompt_v2__qwen2.5-7b__persona.parquet`
- `outputs/predictions/sample_100__qwen2.5-3b__persona.csv` (debug **B3**)

### Clé unique composite

Chaque ligne doit être strictement unique sur le tuple :

```text
(customer_id, model_name, experiment, prompt_version, prompt_mode, treatment, sample_id)
```

### Colonnes obligatoires

| Colonne | Type | Nullable | Valeurs autorisées / contraintes | Description |
| :--- | :--- | :---: | :--- | :--- |
| `customer_id` | `int64` | Non | `0..63999` (présent dans `test_profiles.parquet`) | Identifiant stable du client |
| `model_name` | `string` | Non | ex. `qwen2.5-3b`, `qwen2.5-7b` | Identifiant exact du modèle open-weight |
| `model_size_b` | `float32` | Non | `1.0` à `10.0` (ex. `3.0`, `7.0`) | Taille du modèle en milliards de paramètres |
| `experiment` | `string` | Non | `normal`, `scrambled`, `prompt_v2`, `sample_100`, etc. | Nom de la campagne / setting testé |
| `prompt_version` | `string` | Non | ex. `v1`, `v2` | Version du prompt utilisé |
| `prompt_mode` | `string` | Non | `persona` (défaut) ou `tabular` | Mode de présentation du profil client |
| `treatment` | `string` | Non | `No E-Mail`, `Mens E-Mail`, `Womens E-Mail` | Exactement les libellés de la colonne `segment` du CSV |
| `sample_id` | `int32` | Non | `>= 0` (`0, 1, ..., K-1`) | Numéro du tirage stochastique du LLM |
| `pred_visit` | `int8` | Si `parse_ok=False` | `0` ou `1` | Prédiction de visite sous 2 semaines |
| `pred_conversion` | `int8` | Si `parse_ok=False` | `0` ou `1` | Prédiction d'achat sous 2 semaines |
| `parse_ok` | `bool` | Non | `True` ou `False` | `True` si la réponse LLM a été parsée proprement |

### Colonnes optionnelles (présentes dans le schéma, `null` si non utilisées)

| Colonne | Type | Nullable | Valeurs autorisées / contraintes | Description |
| :--- | :--- | :---: | :--- | :--- |
| `pred_spend` | `float32` | Oui | `>= 0.0` | Dépense prédite (dollars) |
| `pred_visit_prob` | `float32` | Oui | `[0.0, 1.0]` | Probabilité continue de visite (ex. logprobs) |
| `pred_conversion_prob` | `float32` | Oui | `[0.0, 1.0]` | Probabilité continue d'achat (ex. logprobs) |
| `latency_ms` | `float32` | Oui | `>= 0.0` | Temps d'inférence de l'appel en ms (coût compute) |

### Règle de cohérence brute (importante pour B5)

Student B enregistre les sorties parsées **brutes** du LLM sans forcer silencieusement `pred_conversion == 1 => pred_visit == 1`.  
Cela permet à l'agent **Auditor (B5)** de mesurer et rapporter les incohérences logiques du modèle. Student A peut également les comptabiliser lors de la validation.

### Exemple concret (1 client × 3 bras × 2 tirages = 6 lignes)

| `customer_id` | `model_name` | `model_size_b` | `experiment` | `prompt_version` | `prompt_mode` | `treatment` | `sample_id` | `pred_visit` | `pred_conversion` | `parse_ok` | `pred_spend` | `pred_visit_prob` | `pred_conversion_prob` | `latency_ms` |
| ---: | :--- | ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `42` | `qwen2.5-3b` | `3.0` | `normal` | `v1` | `persona` | `No E-Mail` | `0` | `0` | `0` | `true` | `0.0` | `null` | `null` | `142.5` |
| `42` | `qwen2.5-3b` | `3.0` | `normal` | `v1` | `persona` | `No E-Mail` | `1` | `0` | `0` | `true` | `0.0` | `null` | `null` | `138.2` |
| `42` | `qwen2.5-3b` | `3.0` | `normal` | `v1` | `persona` | `Mens E-Mail` | `0` | `1` | `0` | `true` | `0.0` | `null` | `null` | `155.1` |
| `42` | `qwen2.5-3b` | `3.0` | `normal` | `v1` | `persona` | `Mens E-Mail` | `1` | `1` | `1` | `true` | `85.0` | `null` | `null` | `161.4` |
| `42` | `qwen2.5-3b` | `3.0` | `normal` | `v1` | `persona` | `Womens E-Mail` | `0` | `0` | `0` | `true` | `0.0` | `null` | `null` | `149.8` |
| `42` | `qwen2.5-3b` | `3.0` | `normal` | `v1` | `persona` | `Womens E-Mail` | `1` | `0` | `0` | `true` | `0.0` | `null` | `null` | `146.0` |

---

## 4. Guide pas-à-pas pour Student A (et son LLM) : tâches A6 / A7 / A8

1. **Charger** un fichier `.parquet` (ou `.csv`) depuis `outputs/predictions/`.
2. **Valider** la présence des colonnes obligatoires, les valeurs autorisées de `treatment` (`No E-Mail`, `Mens E-Mail`, `Womens E-Mail`) et l'unicité de la clé composite.
3. **Logger le taux d'échec de parsing** : `(~df["parse_ok"]).mean()`, puis filtrer `df = df[df["parse_ok"]].copy()`.
4. **Agréger sur `sample_id`** par `(customer_id, model_name, experiment, prompt_version, prompt_mode, treatment)` pour obtenir `visit_rate`, `conversion_rate`, `mean_spend` (et en option la moyenne de `pred_visit_prob` / `pred_conversion_prob` si non nulles).
5. **Pivoter sur `treatment`** vers le format Wide (1 ligne par client × run) et calculer les uplifts prédits individuels :
   - `uplift_mens_visit = visit_mens - visit_no_email`
   - `uplift_womens_visit = visit_womens - visit_no_email`
   - `uplift_mens_conv = conv_mens - conv_no_email`
   - `uplift_womens_conv = conv_womens - conv_no_email`
6. **Joindre en 1-à-1 sur `customer_id`** avec `data/ground_truth/test.parquet` pour calculer les métriques du Projet 2 :
   - **Agreement with truth** : corrélation entre uplift prédit et uplift réel par segment, et *sign accuracy*, avec intervalles de confiance bootstrap.
   - **Policy value (budget 30 %)** : l'agent *Marketer* choisit les 30 % de clients les plus prometteurs et leur meilleur e-mail (`Mens E-Mail` vs `Womens E-Mail`) à partir de l'uplift prédit ; mesurer la dépense réelle supplémentaire sur le test set (clients traités réels moins contrôle réel pour la politique retenue).
   - **Calibration** : comparer le taux prédit sur le bras réellement reçu (`treatment == real segment`) avec les vrais `visit` et `conversion`.
   - **Contamination & sensibilité aux prompts** : réexécuter exactement le même pipeline sur les fichiers `scrambled__*` et `prompt_v*__*`.

### Snippet Python de référence (`pandas`)

```python
import pandas as pd

REQUIRED_COLS = [
    "customer_id",
    "model_name",
    "model_size_b",
    "experiment",
    "prompt_version",
    "prompt_mode",
    "treatment",
    "sample_id",
    "pred_visit",
    "pred_conversion",
    "parse_ok",
]
ALLOWED_TREATMENTS = {"No E-Mail", "Mens E-Mail", "Womens E-Mail"}
KEY_COLS = [
    "customer_id",
    "model_name",
    "experiment",
    "prompt_version",
    "prompt_mode",
    "treatment",
    "sample_id",
]
RUN_COLS = ["customer_id", "model_name", "experiment", "prompt_version", "prompt_mode"]
TREATMENT_SLUGS = {
    "No E-Mail": "no_email",
    "Mens E-Mail": "mens",
    "Womens E-Mail": "womens",
}

def load_and_pivot_predictions(pred_path: str, test_gt_path: str) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    # 1. Chargement
    df = pd.read_parquet(pred_path) if pred_path.endswith(".parquet") else pd.read_csv(pred_path)

    # 2. Validation
    missing = set(REQUIRED_COLS) - set(df.columns)
    assert not missing, f"Colonnes obligatoires manquantes: {sorted(missing)}"
    invalid_tr = set(df["treatment"].dropna().unique()) - ALLOWED_TREATMENTS
    assert not invalid_tr, f"Valeurs treatment invalides: {sorted(invalid_tr)}"
    assert not df.duplicated(subset=KEY_COLS).any(), "Doublons détectés sur la clé unique composite"

    # 3. Taux d'échec de parsing puis filtrage
    parse_fail_rate = float((~df["parse_ok"]).mean())
    df_ok = df[df["parse_ok"]].copy()

    # 4. Agrégation sur sample_id
    agg_spec = {
        "visit_rate": ("pred_visit", "mean"),
        "conv_rate": ("pred_conversion", "mean"),
    }
    if "pred_spend" in df_ok.columns:
        agg_spec["mean_spend"] = ("pred_spend", "mean")
    if "pred_visit_prob" in df_ok.columns and df_ok["pred_visit_prob"].notna().any():
        agg_spec["visit_prob"] = ("pred_visit_prob", "mean")
    if "pred_conversion_prob" in df_ok.columns and df_ok["pred_conversion_prob"].notna().any():
        agg_spec["conv_prob"] = ("pred_conversion_prob", "mean")

    agg = (
        df_ok.groupby(RUN_COLS + ["treatment"], as_index=False)
        .agg(**agg_spec)
    )

    # 5. Pivot vers Wide + calcul des uplifts prédits
    metric_cols = [c for c in agg.columns if c not in RUN_COLS + ["treatment"]]
    wide = agg.pivot(index=RUN_COLS, columns="treatment", values=metric_cols)
    wide.columns = [f"{metric}_{TREATMENT_SLUGS[tr]}" for metric, tr in wide.columns]
    wide = wide.reset_index()

    for m_in, m_out in [("visit_rate", "visit"), ("conv_rate", "conv")]:
        wide[f"uplift_mens_{m_out}"] = wide[f"{m_in}_mens"] - wide[f"{m_in}_no_email"]
        wide[f"uplift_womens_{m_out}"] = wide[f"{m_in}_womens"] - wide[f"{m_in}_no_email"]

    # 6. Jointure avec ground truth (test set privé de Student A)
    gt = pd.read_parquet(test_gt_path)
    merged = wide.merge(gt, on="customer_id", how="inner", validate="many_to_one")

    # Pour la calibration : récupérer la prédiction correspondant au bras réellement reçu
    agg_cal = agg.rename(columns={"treatment": "segment"})
    calibration_df = gt[["customer_id", "segment", "visit", "conversion", "spend"]].merge(
        agg_cal, on=["customer_id", "segment"], how="inner", validate="one_to_many"
    )
    return merged, calibration_df, parse_fail_rate
```

---

## 5. Points à valider ensemble (Together — Semaine 1)

Avant de figer les runs complets, Student A et Student B confirment dans `configs/` :
- [ ] Les **définitions exactes des segments clients** (ex. par `history_segment`, `mens`/`womens`, `channel`, `recency`, etc.).
- [ ] Le **random seed fixe** utilisé par A pour le split 70/30 (`train.parquet` / `test.parquet`).
- [ ] Les **deux templates d'e-mail** (`Mens E-Mail` et `Womens E-Mail`) et leurs versions (`prompt_version`).
- [ ] Si `pred_spend` est demandé dès les premiers runs ou laissé à `null`.
- [ ] Les **2 modèles open-weight** (1B–10B) et le nombre `K` de tirages (`sample_id = 0..K-1`) par client et par bras.
