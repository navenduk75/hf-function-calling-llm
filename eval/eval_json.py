"""Evaluate the LoRA function-calling adapter against data/function_calls.jsonl.

For each sample, reconstructs the same prompt template used by
scripts/prepare_training_data.py (up to the final <|assistant|> tag), generates
a completion, and checks whether the extracted tool call (or lack thereof)
matches the expected result. Reports accuracy broken down by sample type.

NOTE: this evaluates against the full raw dataset, which is currently also
used in full for training (data/train.jsonl has no held-out split), so these
numbers reflect train-set fit, not generalization. Add a real train/eval split
in scripts/prepare_training_data.py for a trustworthy held-out metric.
"""
import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

TOOLS_PATH = Path("tools.json")
DATA_PATH = Path("data/function_calls.jsonl")

SYSTEM_PROMPT = (
    "You are a function-calling model. "
    "If the user's request matches one of the available tools, respond ONLY with a JSON object "
    "describing the tool to call and its arguments. "
    "If no tool applies, or required information is missing, respond in plain natural language instead."
)


def load_samples(data_path, eval_frac, seed):
    samples = [json.loads(line) for line in data_path.open()]
    # deterministic hash-based held-out subset, independent of file order
    eval_samples = [
        s for s in samples
        if (hash((seed, json.dumps(s, sort_keys=True))) % 1000) < int(eval_frac * 1000)
    ]
    return eval_samples


def build_header(tools_str):
    return "<|system|>\n" + SYSTEM_PROMPT + "\n\n<|tools|>\n" + tools_str + "\n\n"


def build_eval_prompt(sample, header):
    """Returns (prompt_prefix, expected_call_or_none)."""
    if sample.get("type") == "multiturn":
        parts = [header.rstrip("\n")]
        turns = sample["turns"]
        for turn in turns[:-1]:
            role = turn["role"]
            if role == "user":
                parts.append("<|user|>\n" + turn["content"])
            elif role == "assistant":
                parts.append("<|assistant|>\n" + json.dumps(turn["tool_call"], ensure_ascii=False))
            elif role == "tool":
                parts.append("<|tool|>\n" + turn["name"] + ": " + turn["content"])
        parts.append("<|assistant|>\n")
        prefix = "\n\n".join(parts)
        expected = turns[-1]["tool_call"]
        return prefix, expected

    prefix = header + "<|user|>\n" + sample["user"] + "\n\n<|assistant|>\n"
    expected = None if sample.get("type") == "no_tool_call" else sample["assistant"]
    return prefix, expected


def extract_tool_call(text):
    text = text.strip()
    text = text.replace("<tool_call>", "").replace("</tool_call>", "")
    text = re.sub(r"^```(?:json)?", "", text.strip())
    text = re.sub(r"```$", "", text.strip()).strip()

    idx = text.find("{")
    if idx == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[idx:])
    except json.JSONDecodeError:
        return None

    if "tool_calls" in obj:
        calls = obj.get("tool_calls") or []
        if calls and "function" in calls[0]:
            return calls[0]["function"]
        return None
    if "name" in obj and "arguments" in obj:
        return obj
    return None


def load_model(base_model, adapter_path):
    base = AutoModelForCausalLM.from_pretrained(
        base_model, device_map="cpu", torch_dtype=torch.float32
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = PeftModel.from_pretrained(base, adapter_path)
    return model.merge_and_unload(), tokenizer


def generate(model, tokenizer, prompt, max_new_tokens):
    inputs = tokenizer(prompt, return_tensors="pt")
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter", default="outputs/function-calling-lora")
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--eval-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    tools = json.loads(TOOLS_PATH.read_text())
    tools_str = json.dumps(tools, ensure_ascii=False)
    header = build_header(tools_str)

    samples = load_samples(Path(args.data), args.eval_frac, args.seed)
    if args.max_samples:
        samples = samples[: args.max_samples]
    print(f"Evaluating on {len(samples)} held-out samples")

    model, tokenizer = load_model(args.base_model, args.adapter)

    totals = {}
    correct = {}
    failures = []

    for sample in samples:
        sample_type = sample.get("type", "single")
        prompt, expected = build_eval_prompt(sample, header)
        completion = generate(model, tokenizer, prompt, args.max_new_tokens)
        extracted = extract_tool_call(completion)

        is_correct = (extracted is None) if expected is None else (extracted == expected)

        totals[sample_type] = totals.get(sample_type, 0) + 1
        correct[sample_type] = correct.get(sample_type, 0) + int(is_correct)

        if not is_correct:
            failures.append({
                "type": sample_type,
                "expected": expected,
                "completion": completion.strip()[:200],
            })

    print("\nAccuracy by type:")
    for t in sorted(totals):
        print(f"  {t}: {correct[t]}/{totals[t]} ({correct[t] / totals[t]:.1%})")
    overall_total = sum(totals.values())
    overall_correct = sum(correct.values())
    print(f"Overall: {overall_correct}/{overall_total} ({overall_correct / overall_total:.1%})")

    if failures:
        print(f"\nFirst {min(5, len(failures))} failures:")
        for f in failures[:5]:
            print(json.dumps(f, indent=2))


if __name__ == "__main__":
    main()
