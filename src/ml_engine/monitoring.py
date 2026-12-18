import os
import json
from datetime import datetime, timezone

LOG_DIR = "reports"
LOG_FILE = os.path.join(LOG_DIR, "prediction_logs.jsonl")

os.makedirs(LOG_DIR, exist_ok=True)


def log_prediction(model_id, total_records, predictions):

    log_entry = {
        "model_id": model_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_records": total_records,
        "predictions": predictions
    }

    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(log_entry) + "\n")

    return {
        "message": "Prediction logged successfully",
        "model_id": model_id
    }
