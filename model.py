from unsloth import FastLanguageModel
import torch
import time

MODEL_NAME = "aakthepaak/clinical-llm-r32"
MAX_NEW_TOKENS = 30

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = MODEL_NAME,
    load_in_4bit = True
)

def format_sample(instruction,question,options):
    return {"text": f"""<|system|> You are a clinical medical assistant, answer the following question.
    <|user|> {instruction}\n{question}
    {options}"""}

FastLanguageModel.for_inference(model)

def predict(instruction: str, question: str, options: dict) -> tuple[str, float]:
    prompt = format_sample(instruction,question,options)['text']
    tokenized = tokenizer(prompt, return_tensors="pt").to("cuda")
    start = time.time()
    with torch.no_grad():
        evaluate = model.generate(**tokenized,max_new_tokens = MAX_NEW_TOKENS)
    end = time.time()
    latency = end - start
    response = tokenizer.decode(evaluate[0][tokenized['input_ids'].shape[1]:], skip_special_tokens=True)
    return response, latency