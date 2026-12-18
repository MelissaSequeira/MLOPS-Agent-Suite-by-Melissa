import joblib
import pandas as pd

def predict_with_model(model_path, file_path):
    # Load the saved model
    model = joblib.load(model_path)

    # Read new input data
    df = pd.read_csv(file_path)

    # Generate predictions
    predictions = model.predict(df)

    return {
        "predictions": predictions.tolist(),
        "total_records": len(predictions)
    }