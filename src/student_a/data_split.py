"""
DATA SPLIT - 70% train / 30% test, and export the customer profiles

  70% (train) -> later, to train the classic marketing model (uplift model)
  30% (test)  -> the final exam for the AI and the models

For the synthetic customer simulation we REMOVE the answers
(visit, conversion, spend) and the e-mail: the AI must never see them.
"""
from src.student_a.load_data import load_data
from src.shared.paths import TRAIN_SET, TEST_SET, TEST_PROFILES

PROFILE_COLUMNS = ["customer_id", "recency", "history", "mens", "womens",
                   "zip_code", "newbie", "channel"]


def split_data(df):
    test = df.sample(frac=0.30, random_state=42)   # 42 = always the same random draw
    train = df.drop(test.index)
    return train, test


if __name__ == "__main__":
    from src.student_a.clean_data import clean_data
    from src.student_a.customer_segments import add_segments
    df = add_segments(clean_data(load_data()))
    train, test = split_data(df)
    print("Train:", len(train), "customers")
    print("Test :", len(test), "customers")

    train.to_csv(TRAIN_SET, index=False)
    test.to_csv(TEST_SET, index=False)                            # keep private
    test[PROFILE_COLUMNS].to_csv(TEST_PROFILES, index=False)      # for the simulation
    print("Saved in data/ground_truth/ : Train_Set_70pct.csv, Test_Set_30pct_With_Outcomes.csv")
    print("Saved in data/test_profiles/: Customer_Profiles_Test_Set_No_Outcomes.csv")
