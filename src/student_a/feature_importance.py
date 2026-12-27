"""
FEATURE IMPORTANCE - what matters most for the uplift model?

Question: which customer information makes the e-mail effect go UP or DOWN?
(recency? money spent? channel?...)

Method (simple and common):
  1. Take the effect of the e-mail predicted by the T-learner for each customer
     (best of men's / women's: chance to buy with e-mail - chance with no e-mail)
  2. Train one small model that tries to explain this effect from the customer info
  3. Read how much each piece of information is used ("importance", total = 100%)

Output for the teammate (XAI comparison):
  outputs/xai/uplift_model_top_features.csv
"""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from src.student_a.model_features import prepare_features, FEATURES


def customer_effects(predictions):
    """One row per customer: effect of each e-mail on buying, and the best one."""
    table = predictions.pivot(index="customer_id", columns="email", values="p_buy")
    effects = pd.DataFrame({
        "mens_effect": table["mens_email"] - table["no_email"],
        "womens_effect": table["womens_email"] - table["no_email"],
    })
    effects["best_email"] = effects[["mens_effect", "womens_effect"]].idxmax(axis=1).str.replace(
        "_effect", "_email")
    effects["best_effect"] = effects[["mens_effect", "womens_effect"]].max(axis=1)
    return effects.reset_index()


def top_features(customers, predictions):
    effects = customer_effects(predictions)
    data = customers.merge(effects, on="customer_id")
    explainer = RandomForestRegressor(n_estimators=200, min_samples_leaf=50, random_state=42)
    explainer.fit(prepare_features(data), data["best_effect"])
    importance = pd.DataFrame({"feature": FEATURES,
                               "importance_pct": (explainer.feature_importances_ * 100).round(1)})
    return importance.sort_values("importance_pct", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    from src.shared.paths import TEST_SET, PREDICTIONS_DIR, XAI_DIR
    test = pd.read_csv(TEST_SET)
    predictions = pd.read_csv(PREDICTIONS_DIR / "uplift_model_predictions.csv")
    result = top_features(test, predictions)
    result.to_csv(XAI_DIR / "uplift_model_top_features.csv", index=False)
    print(result)
