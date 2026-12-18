import pandas as pd

from src.preprocessing import prepare_input
from src.predict import predict_complaint
X_test_fe = pd.read_pickle("data/processed/X_test_fe.pkl")

sample = X_test_fe.iloc[0]

print(sample)


created_date = pd.Timestamp(
    year=2025,
    month=int(sample["month"]),
    day=int(sample["day"]),
    hour=int(sample["hour"])
)

user_input = {
    "created_date": created_date,
    "agency": sample["agency"],
    "complaint_type": sample["complaint_type"],
    "complaint_detail": sample["complaint_detail"],
    "additional_details": sample["additional_details"],
    "location_type": sample["location_type"],
    "incident_zip": sample["incident_zip"],
    "address_type": sample["address_type"],
    "community_board": sample["community_board"],
    "council_district": sample["council_district"],
    "police_precinct": sample["police_precinct"],
    "open_data_channel_type": sample["open_data_channel_type"],
    "latitude": sample["latitude"],
    "longitude": sample["longitude"]
}

regression_data, classification_data = prepare_input(user_input)

print("\nRegression input shape:", regression_data.shape)
print("Classification input shape:", classification_data.shape)

print("\nRegression features:")
print(regression_data.columns.tolist())

print("\nClassification features:")
print(classification_data.columns.tolist())


result = predict_complaint(user_input)

print("\nPrediction Results")

print("Estimated resolution hours:", result["resolution_hours"])
print("Estimated resolution days:", result["resolution_days"])
print("Predicted delay status:", result["delay_status"])

from src.predict import regression_model, classification_model
from src.preprocessing import additional_feature_engineering

original_clf_data = X_test_fe.iloc[[0]].copy()

original_reg_data = additional_feature_engineering(
    original_clf_data
).drop(columns=["quarter"])

expected_hours = float(
    regression_model.predict(original_reg_data)[0]
)

expected_class = int(
    classification_model.predict(original_clf_data)[0]
)

assert result["resolution_hours"] == round(expected_hours, 2)
assert result["delay_prediction"] == expected_class

print("\nPrediction consistency test: PASSED")



