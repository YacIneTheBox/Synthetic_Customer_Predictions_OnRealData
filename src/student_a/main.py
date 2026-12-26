"""
MAIN - Runs all the steps of the ground-truth analysis, in order,
and explains each step while it runs.

Run (from the root of the repository):
    python -m src.student_a.main
"""
from src.student_a.load_data import load_data
from src.student_a.ab_test_results import ab_test_results
from src.student_a.segments import add_segments
from src.student_a.uplift import uplift, truth_table
from src.student_a.split_data import split_data, PROFILE_COLUMNS
from src.student_a.random_baseline import coin_flip_accuracy, random_targeting
from src.shared.paths import GROUND_TRUTH_DIR, TRAIN_SET, TEST_SET, TEST_PROFILES


def title(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


# ---------------------------------------------------------------------
title("STEP 1 - Load the data")
print("I read the original CSV file from Kevin Hillstrom (2008).")
print("Each row = one real customer: profile + e-mail received + real answers.")
df = load_data()
print("\nNumber of customers:", df.shape[0])
print("Number of customers per e-mail group (the test was random):")
print(df["email"].value_counts())

# ---------------------------------------------------------------------
title("STEP 2 - A/B test result for all customers")
print("For each e-mail group I compute the average of:")
print("  visit      -> share of customers who visited the website")
print("  conversion -> share of customers who bought")
print("  spend      -> average $ spent in the 2 weeks")
print()
print(ab_test_results(df))

# ---------------------------------------------------------------------
title("STEP 3 - Make customer groups (segments, RFM logic)")
print("I create 3 new columns to group similar customers:")
print("  bought        -> WHAT they bought last year (men's / women's / both)")
print("  last_purchase -> WHEN they last bought (Recency)")
print("  spent         -> HOW MUCH they spent last year (Monetary)")
df = add_segments(df)
print("\nNumber of customers per 'bought' group:")
print(df["bought"].value_counts())

# ---------------------------------------------------------------------
title("STEP 4 - Uplift: the real effect of each e-mail")
print("Uplift = average $ spent WITH the e-mail - average $ spent with NO e-mail")
print("\nExample on all customers, men's e-mail:")
with_email = df[df["email"] == "Mens E-Mail"]["spend"].mean()
no_email = df[df["email"] == "No E-Mail"]["spend"].mean()
print(f"  average spend WITH the men's e-mail : {with_email:.2f} $")
print(f"  average spend with NO e-mail        : {no_email:.2f} $")
print(f"  uplift = {with_email:.2f} - {no_email:.2f} = {uplift(df, 'Mens E-Mail'):.2f} $")

# ---------------------------------------------------------------------
title("STEP 5 - Truth table: uplift per customer group (+ is it real?)")
print("I repeat the uplift calculation for every customer group.")
print("Then the 'interval' checks if the effect is real or just luck:")
print("  I re-draw the customers 500 times at random and recompute the uplift.")
print("  interval above 0 (e.g. (0.20, 1.10))   -> REAL effect")
print("  interval contains 0 (e.g. (-0.10, 0.60)) -> could be LUCK")
print("This takes about 1 minute...")
for segment in ["bought", "last_purchase", "spent"]:
    table = truth_table(df, segment, with_intervals=True)
    print(f"\nTruth table by '{segment}' (money spent):")
    print(table.to_string(index=False))
    table.to_csv(GROUND_TRUTH_DIR / f"Truth_Table_{segment}.csv", index=False)
print("\nSaved in data/ground_truth/: Truth_Table_bought.csv, Truth_Table_last_purchase.csv, Truth_Table_spent.csv")

# ---------------------------------------------------------------------
title("STEP 6 - Split 70% / 30% and export the customer profiles")
print("70% (train) -> to train the classic marketing model later")
print("30% (test)  -> the final exam for the AI and the models")
print("For the simulation I REMOVE the answers and the e-mail: the AI must not see them.")
train, test = split_data(df)
train.to_csv(TRAIN_SET, index=False)
test.to_csv(TEST_SET, index=False)
test[PROFILE_COLUMNS].to_csv(TEST_PROFILES, index=False)
print("\nTrain:", len(train), "customers | Test:", len(test), "customers")
print("Saved in data/ground_truth/ : Train_Set_70pct.csv, Test_Set_30pct_With_Outcomes.csv (keep private)")
print("Saved in data/test_profiles/: Customer_Profiles_Test_Set_No_Outcomes.csv (for the simulation)")

# ---------------------------------------------------------------------
title("STEP 7 - Random baseline (what pure luck gives)")
print("7a. I guess the best e-mail per group by flipping a coin, 1000 times,")
print("    and count how often the coin is right.")
print("    Coin flip accuracy:", round(coin_flip_accuracy(df), 2))
print("\n7b. I e-mail 30% of the test customers chosen at random, 200 times.")
print("    Among them: $ spent by those who got an e-mail - $ spent by those who got none.")
mean, low, high = random_targeting(test)
print(f"    Random targeting: {mean:.2f} $ extra per customer e-mailed "
      f"(95% range: {low:.2f} to {high:.2f})")
print("\n-> The AI and the classic model must do BETTER than these two numbers.")

title("DONE")
