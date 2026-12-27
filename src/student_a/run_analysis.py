"""
RUN ANALYSIS - runs the whole analysis, in order, and explains each step.

Run (from the root of the repository):
    python -m src.student_a.run_analysis

When the AI predictions arrive in outputs/predictions/ (same format,
see schemas/predictions_format.md), evaluate them with:
    python -m src.student_a.evaluation <method_name>
"""
import pandas as pd
from src.shared.paths import (GROUND_TRUTH_DIR, TRAIN_SET, TEST_SET, TEST_PROFILES,
                              PREDICTIONS_DIR, XAI_DIR, EVALUATION_DIR)
from src.student_a.load_data import load_data
from src.student_a.clean_data import clean_data
from src.student_a.ab_test_results import ab_test_results
from src.student_a.customer_segments import add_segments
from src.student_a.ground_truth import uplift, truth_table
from src.student_a.data_split import split_data, PROFILE_COLUMNS
from src.student_a.uplift_model import train_t_learner, predict
from src.student_a.check_overfitting import check_overfitting
from src.student_a.random_baseline import random_predictions
from src.student_a.feature_importance import top_features
from src.student_a.evaluation import evaluate, evaluate_random


def title(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


# =====================================================================
title("STEP 1 - Load the data")
print("I read the original CSV file from Kevin Hillstrom (2008).")
print("Each row = one real customer: profile + e-mail received + real answers.")
df = load_data()
print("\nNumber of customers:", df.shape[0])
print("Number of customers per e-mail group (the test was random):")
print(df["email"].value_counts())

# =====================================================================
title("STEP 2 - Check and clean the data")
print("I check for missing values, duplicates, impossible values and errors.")
df = clean_data(df)

# =====================================================================
title("STEP 3 - A/B test result for all customers")
print("For each e-mail group I compute the average of:")
print("  visit      -> share of customers who visited the website")
print("  conversion -> share of customers who bought")
print("  spend      -> average $ spent in the 2 weeks")
print()
print(ab_test_results(df))

# =====================================================================
title("STEP 4 - Customer segments (RFM logic)")
print("I create 3 new columns to group similar customers:")
print("  bought        -> WHAT they bought last year (men's / women's / both)")
print("  last_purchase -> WHEN they last bought (Recency)")
print("  spent         -> HOW MUCH they spent last year (Monetary)")
df = add_segments(df)
print("\nNumber of customers per 'bought' group:")
print(df["bought"].value_counts())

# =====================================================================
title("STEP 5 - Uplift: the real effect of each e-mail")
print("Uplift = average $ spent WITH the e-mail - average $ spent with NO e-mail")
print("\nExample on all customers, men's e-mail:")
with_email = df[df["email"] == "Mens E-Mail"]["spend"].mean()
no_email = df[df["email"] == "No E-Mail"]["spend"].mean()
print(f"  average spend WITH the men's e-mail : {with_email:.2f} $")
print(f"  average spend with NO e-mail        : {no_email:.2f} $")
print(f"  uplift = {with_email:.2f} - {no_email:.2f} = {uplift(df, 'Mens E-Mail'):.2f} $")

# =====================================================================
title("STEP 6 - Ground truth: uplift per customer segment (+ is it real?)")
print("I repeat the uplift calculation for every customer segment.")
print("Then the 'interval' checks if the effect is real or just luck:")
print("  I re-draw the customers 500 times at random and recompute the uplift.")
print("  interval above 0 (e.g. (0.20, 1.10))   -> REAL effect")
print("  interval contains 0 (e.g. (-0.10, 0.60)) -> could be LUCK")
print("This takes a little time...")
for segment in ["bought", "last_purchase", "spent"]:
    table = truth_table(df, segment, with_intervals=True)
    print(f"\nTruth table by '{segment}' (money spent):")
    print(table.to_string(index=False))
    table.to_csv(GROUND_TRUTH_DIR / f"Truth_Table_{segment}.csv", index=False)
print("\nSaved in data/ground_truth/: Truth_Table_bought.csv, Truth_Table_last_purchase.csv, Truth_Table_spent.csv")

# =====================================================================
title("STEP 7 - Split 70% / 30% and export the customer profiles")
print("70% (train) -> to train the uplift model")
print("30% (test)  -> the final exam for the AI and the models")
print("For the simulation I REMOVE the answers and the e-mail: the AI must not see them.")
train, test = split_data(df)
train.to_csv(TRAIN_SET, index=False)
test.to_csv(TEST_SET, index=False)
test[PROFILE_COLUMNS].to_csv(TEST_PROFILES, index=False)
print("\nTrain:", len(train), "customers | Test:", len(test), "customers")
print("Saved in data/ground_truth/ : Train_Set_70pct.csv, Test_Set_30pct_With_Outcomes.csv (keep private)")
print("Saved in data/test_profiles/: Customer_Profiles_Test_Set_No_Outcomes.csv (for the simulation)")

# =====================================================================
title("STEP 8 - Train the uplift model (T-learner with Random Forests)")
print("I train one model per e-mail group (men's / women's / none) and per answer")
print("(visit / buy), on the 70% train customers. That makes 6 models.")
models = train_t_learner(train)

print("\nThen each model predicts, for every test customer, the chance to visit and to buy.")
model_predictions = predict(models, test)
model_predictions.to_csv(PREDICTIONS_DIR / "uplift_model_predictions.csv", index=False)
print("Saved: outputs/predictions/uplift_model_predictions.csv")
print(model_predictions.head(6).round(4).to_string(index=False))

# =====================================================================
title("STEP 9 - Check overfitting (did the model learn by heart?)")
print("I score each model on the 70% it learned from AND on the 30% it never saw (AUC).")
print("  AUC: 0.5 = no better than random, 1.0 = perfect")
print("  gap = AUC train - AUC test:  < 0.05 no | 0.05-0.10 slight | > 0.10 overfitting")
overfit = check_overfitting(models, train, test)
overfit.to_csv(EVALUATION_DIR / "uplift_model_overfitting_check.csv", index=False)
print()
print(overfit.to_string(index=False))
print("Saved: outputs/evaluation/uplift_model_overfitting_check.csv")

# =====================================================================
title("STEP 10 - Random baseline (what pure luck gives)")
print("Random chances for each customer, in the same format as the model.")
rand = random_predictions(test)
rand.to_csv(PREDICTIONS_DIR / "random_predictions.csv", index=False)
print("Saved: outputs/predictions/random_predictions.csv")

# =====================================================================
title("STEP 11 - Feature importance: what matters most for the uplift model")
print("I train a small model to explain the predicted e-mail effect from the customer info,")
print("and read how much each piece of information is used (total = 100%).")
features = top_features(test, model_predictions)
features.to_csv(XAI_DIR / "uplift_model_top_features.csv", index=False)
print(features.to_string(index=False))
print("Saved for the XAI comparison: outputs/xai/uplift_model_top_features.csv")

# =====================================================================
title("STEP 12 - Marketer + evaluation (random vs uplift model)")
print("For each method, the Marketer picks the best e-mail per customer and e-mails")
print("the top 30%. Then I compare with the real 2008 answers.")
print("Luck changes at each draw, so the random baseline is drawn 100 times (average + range).")
results = [evaluate_random(test),
           evaluate("uplift_model", test, model_predictions)]

# =====================================================================
title("SUMMARY")
summary = pd.DataFrame(results)
summary.to_csv(EVALUATION_DIR / "summary_all_methods.csv", index=False)
print(summary[["method", "correlation", "same_sign", "best_email_right",
               "policy_value", "policy_value_low", "policy_value_high"]].round(2).to_string(index=False))
print("(random = average of 100 draws; uplift_model intervals = bootstrap)")
print("\nSaved: outputs/evaluation/summary_all_methods.csv")
print("When the AI predictions arrive, add them to this comparison.")

title("DONE")