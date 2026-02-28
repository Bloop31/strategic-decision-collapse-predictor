from fastapi import FastAPI
from api.schemas import DecisionInput
from api.predictor import predict_decision
from fastapi.middleware.cors import CORSMiddleware
app=FastAPI(title="Strategic Decision Collapse Predictor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message":"SDCP API is running"}
@app.post("/predict")
def predict(input_data:DecisionInput):
    result=predict_decision(input_data.dict())
    return result