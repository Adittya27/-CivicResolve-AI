import pandas as pd
import numpy as np
#Reproduce Sprint 1 Feature Engineering
def feature_engineering(data):
    data = data.copy()

    data["created_date"] = pd.to_datetime(data["created_date"])

    data["month"] = data["created_date"].dt.month
    data["day"] = data["created_date"].dt.day
    data["day_of_week"] = data["created_date"].dt.dayofweek
    data["hour"] = data["created_date"].dt.hour
    data["quarter"] = data["created_date"].dt.quarter

    data["is_weekend"] = (
        data["day_of_week"] >= 5
    ).astype(int)

    data.drop(columns=["created_date"], inplace=True)

    return data
#Reproduce Sprint 3 Feature Engineering
def additional_feature_engineering(data):
    data = data.copy()

    data["is_business_hours"] = (
        (data["hour"] >= 9) &
        (data["hour"] < 17) &
        (data["is_weekend"] == 0)
    ).astype(int)

    data["is_night"] = (
        (data["hour"] >= 22) |
        (data["hour"] < 6)
    ).astype(int)

    return data

#Prepare User Input
def prepare_input(user_input):

    data = pd.DataFrame([user_input])

    categorical_cols = [
        "agency",
        "complaint_type",
        "complaint_detail",
        "additional_details",
        "location_type",
        "incident_zip",
        "address_type",
        "community_board",
        "council_district",
        "police_precinct",
        "open_data_channel_type"
    ]

    for col in categorical_cols:
        data[col] = (
            data[col]
            .astype("string")
            .str.strip()
            .str.upper()
            .replace("", pd.NA)
        )

    for col in ["latitude", "longitude"]:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        ).astype(float)

    # Classification features
    classification_data = feature_engineering(data)

    # Regression features
    regression_data = additional_feature_engineering(
        classification_data
    )

    regression_data = regression_data.drop(columns=["quarter"])

    return regression_data, classification_data

