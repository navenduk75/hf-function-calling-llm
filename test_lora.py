import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
LORA_PATH = "outputs/function-calling-lora"
TOOLS_PATH = Path("tools.json")

SYSTEM_PROMPT = (
    "You are a function-calling model. "
    "If the user's request matches one of the available tools, respond ONLY with a JSON object "
    "describing the tool to call and its arguments. "
    "If no tool applies, or required information is missing, respond in plain natural language instead."
)


def build_header(tools_str):
    return "<|system|>\n" + SYSTEM_PROMPT + "\n\n<|tools|>\n" + tools_str + "\n\n"


def single_turn_prompt(header, user_text):
    return header + "<|user|>\n" + user_text + "\n\n<|assistant|>\n"


def multiturn_prompt(header, user1, assistant1_call, tool1_name, tool1_result, user2):
    return (
        header +
        "<|user|>\n" + user1 + "\n\n"
        "<|assistant|>\n" + json.dumps(assistant1_call, ensure_ascii=False) + "\n\n"
        "<|tool|>\n" + tool1_name + ": " + tool1_result + "\n\n"
        "<|user|>\n" + user2 + "\n\n"
        "<|assistant|>\n"
    )


def build_scenarios(header):
    return {
        "single (weather)": single_turn_prompt(header, "What's the weather in Berlin in celsius?"),
        "single (news)": single_turn_prompt(header, "Give me 5 recent headlines about AI."),
        "single (calculate)": single_turn_prompt(header, "Calculate sqrt(16)."),
        "noisy": single_turn_prompt(header, "hey um whats the weather in tokyo in celsius thanks"),
        "no_tool_call (chitchat)": single_turn_prompt(header, "Who are you?"),
        "no_tool_call (clarify)": single_turn_prompt(header, "Get me the weather."),
        "multiturn": multiturn_prompt(
            header,
            "What's the weather like in Paris in celsius?",
            {"name": "get_weather", "arguments": {"location": "Paris", "unit": "celsius"}},
            "get_weather",
            '{"temperature": 18, "condition": "cloudy"}',
            "What about the news on technology, limit 3?",
        ),
    }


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


def run(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    output_ids = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


if __name__ == "__main__":
    tools = json.loads(TOOLS_PATH.read_text())
    tools_str = json.dumps(tools, ensure_ascii=False)
    header = build_header(tools_str)

    model, tokenizer = load_model()
    for label, prompt in build_scenarios(header).items():
        print(f"=== {label} ===")
        print(run(model, tokenizer, prompt).strip())
        print()

