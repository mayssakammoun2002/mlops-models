from fastapi import FastAPI
import mlflow.pyfunc
import pandas as pd

app = FastAPI()

model = mlflow.pyfunc.load_model("models:/best_model/1")

@app.post("/predict")
async def predict(data: dict):
    df = pd.DataFrame([data])
    prediction = model.predict(df)
    return {"prediction": int(prediction[0])}
