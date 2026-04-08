from pathlib import Path
import joblib

MODEL_DIR = Path(__file__).parent.parent / "model"

# Load model
model = joblib.load(MODEL_DIR / "inequality_model.pkl")

# Load columns
model_columns = joblib.load(MODEL_DIR / "model_columns.pkl")