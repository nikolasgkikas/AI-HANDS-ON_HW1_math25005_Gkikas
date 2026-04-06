from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel
import os
import sys

# Προσθήκη του path για εύρεση του μοντέλου
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

app = FastAPI(title="Product Return Prediction API")

# Φόρτωση κλασικού μοντέλου και του Scaler
model_path = 'models/classical_model.pkl'
scaler_path = 'models/scaler.pkl'

if os.path.exists(model_path) and os.path.exists(scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
else:
    model = None
    scaler = None

# Ορισμός δεδομένων 
class CustomerData(BaseModel):
    price: float
    quantity: int
    discount_pct: float
    days_since_last_purchase: int
    product_category: str
    region: str

@app.get("/")
def home():
    return {"status": "Online", "message": "Product Return Prediction API is running!"}

@app.post("/predict")
def predict(data: CustomerData):
    if model is None or scaler is None:
        return {"error": "Μοντέλο ή Scaler δεν βρέθηκε. Τρέξε πρώτα το train_classical.py!"}
    
    # Μετατροπή σε DataFrame
    input_data = pd.DataFrame([data.model_dump()])
    
    # Feature Engineering 
    input_data['revenue'] = input_data['price'] * input_data['quantity'] * (1 - input_data['discount_pct'] / 100)
    input_data['engagement_score'] = 1 / (input_data['days_since_last_purchase'] + 1)
    
    # Μετατροπή κειμένου σε αριθμούς
    input_data = pd.get_dummies(input_data, columns=['product_category', 'region'])
    
    # Ευθυγράμμιση στηλών (για όλες τις κλάσεις)
    expected_cols = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else input_data.columns
    for col in expected_cols:
        if col not in input_data.columns:
            input_data[col] = 0
    input_data = input_data[expected_cols]
    
    # Feature Scaling 
    input_scaled = scaler.transform(input_data)
    
    # Τελική Πρόβλεψη
    prediction = model.predict(input_scaled)[0]
    
    # Πρόβλεψη ως "1" (Θα επιστραφεί) ή "0" (Δεν θα επιστραφεί)
    return {
        "prediction_class": int(prediction),
        "message": "Return predicted" if prediction == 1 else "No return predicted"
    }