import pandas as pd
from pathlib import Path

LOG_FILE = Path(__file__).resolve().parent / "logs" / "predictions.csv"

if not LOG_FILE.exists():

    print("No predictions logged yet.")

else:

    df = pd.read_csv(LOG_FILE)

    print("CivicResolve AI - Prediction Monitoring")

    print("\nTotal Predictions:", len(df))

    print(
        "\nAverage Predicted Resolution Hours:",
        round(df["resolution_hours"].mean(), 2)
    )

    print(
        "\nAverage Predicted Resolution Days:",
        round(df["resolution_days"].mean(), 2)
    )

    print("\nDelay Prediction Distribution:")

    print(df["delay_status"].value_counts())

    print("\nDelay Prediction Percentage:")

    print(
        df["delay_status"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nPredictions by Agency:")

    print(df["agency"].value_counts())