from fastapi import FastAPI
from schemas import InferenceRequest,InferenceResponse
from model import predict

app = FastAPI()

@app.get("/")
def health():
    return {"status":"ok"}

@app.post("/predict",response_model=InferenceResponse)
def run_predict(request: InferenceRequest):
    answer,latency = predict(request.instruction,request.question,request.options)
    return InferenceResponse(answer=answer,latency=latency)