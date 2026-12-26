"""
STEP 1 - Load the data

Real data from Kevin Hillstrom (2008), MineThatData E-Mail Analytics Challenge.
Source page : https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html
Download    : http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv

Columns:
  recency       months since last purchase
  history       $ spent last year
  mens, womens  1 = bought men's / women's products last year
  zip_code      Urban, Suburban, Rural
  newbie        1 = new customer
  channel       Phone, Web, Multichannel
  email         which e-mail the customer got (Mens E-Mail, Womens E-Mail, No E-Mail)
  visit         1 = visited the website (real answer)
  conversion    1 = bought (real answer)
  spend         $ spent in the 2 weeks (real answer)
"""
import pandas as pd
from src.shared.paths import RAW_DATA          # data/raw/Kevin_Hillstrom_....csv


def load_data():
    df = pd.read_csv(RAW_DATA)
    df = df.rename(columns={"segment": "email"})      # "segment" = which e-mail they got
    df["zip_code"] = df["zip_code"].replace("Surburban", "Suburban")   # fix typo in original file
    df["customer_id"] = range(1, len(df) + 1)         # an ID for each customer
    return df


if __name__ == "__main__":
    df = load_data()
    print("Rows, columns:", df.shape)                 # should be (64000, 13)
    print(df.head())
    print("\nCustomers per e-mail group:")
    print(df["email"].value_counts())
