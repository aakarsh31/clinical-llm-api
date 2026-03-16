from pydantic import BaseModel

class InferenceRequest(BaseModel):
    instruction: str
    question: str
    options: dict

class InferenceResponse(BaseModel):
    answer : str
    latency : float