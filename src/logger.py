import csv
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parents[1]

LOG_DIR = BASE_DIR / "logs"

LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "predictions.csv"


def log_prediction(user_input, result):

    log_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": "1.0",
        "created_date": user_input["created_date"],
        "agency": user_input["agency"],
        "complaint_type": user_input["complaint_type"],
        "complaint_detail": user_input["complaint_detail"],
        "incident_zip": user_input["incident_zip"],
        "resolution_hours": result["resolution_hours"],
        "resolution_days": result["resolution_days"],
        "delay_prediction": result["delay_prediction"],
        "delay_status": result["delay_status"]
    }

    write_header = (
        not LOG_FILE.exists() or LOG_FILE.stat().st_size == 0
    )

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(log_data.keys())
        )

        if write_header:
            writer.writeheader()

        writer.writerow(log_data)



