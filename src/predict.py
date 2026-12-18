import joblib
from pathlib import Path
from src.preprocessing import prepare_input


#Define Model Paths

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models" / "final"

# Load Saved Models
regression_model = joblib.load(
    MODEL_DIR / "random_forest_regressor.pkl"
)

classification_model = joblib.load(
    MODEL_DIR / "weighted_svm_classifier.pkl"
)

selected_features = joblib.load(
    MODEL_DIR / "selected_features.pkl"
)

#Create Prediction Function

def predict_complaint(user_input):

    regression_data, classification_data = prepare_input(user_input)

    regression_data = regression_data[
        selected_features["regression"]
    ]

    classification_data = classification_data[
        selected_features["classification"]
    ]

    resolution_hours = float(
        regression_model.predict(regression_data)[0]
    )

    delay_prediction = int(
        classification_model.predict(classification_data)[0]
    )

    resolution_days = resolution_hours / 24

    delay_status = (
        "Delayed" if delay_prediction == 1 else "Within 7 Days"
    )

    return {
        "resolution_hours": round(resolution_hours, 2),
        "resolution_days": round(resolution_days, 2),
        "delay_prediction": delay_prediction,
        "delay_status": delay_status
    }