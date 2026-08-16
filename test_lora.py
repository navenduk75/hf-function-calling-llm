import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
LORA_PATH = "outputs/function-calling-lora"

PROMPT = """<|system|>
You are a function-calling model. You MUST respond ONLY with a JSON object describing the tool to call and its arguments.

<|tools|>
[{\"name\": \"get_weather\", \"description\": \"Get current weather for a location\", \"parameters\": {\"type\": \"object\", \"properties\": {\"location\": {\"type\": \"string\"}, \"unit\": {\"type\": \"string\", \"enum\": [\"celsius\", \"fahrenheit\"]}}, \"required\": [\"location\"]}}]

<|user|>
What's the weather in Berlin in celsius?

<|assistant|>
"""

def load_model():
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map="cpu",
        torch_dtype=torch.float32
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = PeftModel.from_pretrained(base_model, LORA_PATH)
    model = model.merge_and_unload()
    return model, tokenizer

def run(model, tokenizer):
    inputs = tokenizer(PROMPT, return_tensors="pt")
    output_ids = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=False
    )
    print(tokenizer.decode(output_ids[0], skip_special_tokens=True))

if __name__ == "__main__":
    model, tokenizer = load_model()
    run(model, tokenizer)
