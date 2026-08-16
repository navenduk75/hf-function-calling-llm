import json
from pathlib import Path

TOOLS_PATH = Path("tools.json")
RAW_PATH = Path("data/function_calls.jsonl")
OUT_PATH = Path("data/train.jsonl")

SYSTEM_PROMPT = (
    "You are a function-calling model. "
    "You MUST respond ONLY with a JSON object describing the tool to call and its arguments."
)

def format_sample(sample, tools_json):
    tools_str = json.dumps(tools_json, ensure_ascii=False)
    assistant_str = json.dumps(sample["assistant"], ensure_ascii=False)

    text = (
        "<|system|>\n" + SYSTEM_PROMPT + "\n\n"
        "<|tools|>\n" + tools_str + "\n\n"
        "<|user|>\n" + sample["user"] + "\n\n"
        "<|assistant|>\n" + assistant_str
    )
    return {"text": text}

def main():
    tools = json.loads(TOOLS_PATH.read_text())
    out_lines = []

    with RAW_PATH.open() as f:
        for line in f:
            sample = json.loads(line)
            out_lines.append(format_sample(sample, tools))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        for s in out_lines:
            f.write(json.dumps(s) + "\n")

    print(f"Wrote", len(out_lines), "formatted samples to", OUT_PATH)

if __name__ == "__main__":
    main()
