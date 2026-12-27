"""
CHECK OVERFITTING - did the uplift model learn by heart?

Overfitting = the model is very good on the customers it learned from (train 70%)
but much worse on new customers (test 30%).

Test: we score each of the 6 models on BOTH sets with the AUC:
  AUC = how well the model ranks customers who visit/buy above those who don't
        0.5 = no better than random, 1.0 = perfect
Then we look at the gap (train AUC - test AUC):
  gap < 0.05         -> no overfitting, the model works on new customers
  gap 0.05 to 0.10   -> slight overfitting (expected for "buy": very few buyers)
  gap > 0.10         -> overfitting, the model learned by heart
"""
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.student_a.model_features import prepare_features, EMAIL_NAMES


def check_overfitting(models, train, test):
    rows = []
    for original_name, email in EMAIL_NAMES.items():
        for answer, column in [("visit", "visit"), ("buy", "conversion")]:
            model = models[(email, answer)]
            scores = {}
            for name, data in [("train", train), ("test", test)]:
                group = data[data["email"] == original_name]
                chances = model.predict_proba(prepare_features(group))[:, 1]
                scores[name] = roc_auc_score(group[column], chances)
            gap = scores["train"] - scores["test"]
            rows.append({"model": f"{email} -> {answer}",
                         "auc_train": round(scores["train"], 3),
                         "auc_test": round(scores["test"], 3),
                         "gap": round(gap, 3),
                         "overfitting": "YES" if gap > 0.10 else ("slight" if gap > 0.05 else "no")})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from src.shared.paths import TRAIN_SET, TEST_SET
    from src.student_a.uplift_model import train_t_learner
    train = pd.read_csv(TRAIN_SET)
    test = pd.read_csv(TEST_SET)
    models = train_t_learner(train)
    print(check_overfitting(models, train, test).to_string(index=False))
