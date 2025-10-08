from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel

app = FastAPI()
model = joblib.load('Saved/DecisiontreeDiabetes.pkl')

class Patient(BaseModel):
    glucose: float
    blod_pres: int
    dfp: float
    age: int

@app.get('/')
def view():
    return {'message': '/predict'}

@app.post('/predict')
def predict_diabetes(data: Patient):
    input_data = np.array([[data.glucose, data.blod_pres, data.dfp, data.age]])
    prediction = model.predict(input_data) 
    result = "Diabetes" if prediction[0] == 1 else "Not Diabetes"
    return {"Prediction": result}





