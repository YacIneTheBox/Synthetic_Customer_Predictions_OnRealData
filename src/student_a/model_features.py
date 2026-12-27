"""
MODEL FEATURES - prepare the customer information for the models

Models only understand numbers. So we turn text columns into 0/1 columns:
  zip_code = "Urban"  ->  zip_Urban = 1, zip_Rural = 0, zip_Suburban = 0
  channel  = "Web"    ->  channel_Web = 1, channel_Phone = 0, channel_Multichannel = 0
"""
import pandas as pd

FEATURES = [
    "recency", "history", "mens", "womens", "newbie",
    "zip_Rural", "zip_Suburban", "zip_Urban",
    "channel_Multichannel", "channel_Phone", "channel_Web",
]

EMAIL_NAMES = {"Mens E-Mail": "mens_email", "Womens E-Mail": "womens_email", "No E-Mail": "no_email"}


def prepare_features(df):
    X = df[["recency", "history", "mens", "womens", "newbie"]].copy()
    for zone in ["Rural", "Suburban", "Urban"]:
        X[f"zip_{zone}"] = (df["zip_code"] == zone).astype(int)
    for channel in ["Multichannel", "Phone", "Web"]:
        X[f"channel_{channel}"] = (df["channel"] == channel).astype(int)
    return X[FEATURES]


if __name__ == "__main__":
    from src.shared.paths import TRAIN_SET
    train = pd.read_csv(TRAIN_SET)
    print(prepare_features(train).head())
