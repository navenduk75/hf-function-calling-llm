import json
from pathlib import Path

TOOLS_PATH = Path("tools.json")
RAW_PATH = Path("data/function_calls.jsonl")
OUT_PATH = Path("data/train.jsonl")

SYSTEM_PROMPT = (
    "You are a function-calling model. "
    "If the user's request matches one of the available tools, respond ONLY with a JSON object "
    "describing the tool to call and its arguments. "
    "If no tool applies, or required information is missing, respond in plain natural language instead."
)

def render_tool_call(call, fmt="json"):
    call_str = json.dumps(call, ensure_ascii=False)
    if fmt == "codefence":
        return "```json\n" + call_str + "\n```"
    if fmt == "xml":
        return "<tool_call>\n" + call_str + "\n</tool_call>"
    if fmt == "toolcalls":
        wrapped = {"tool_calls": [{"type": "function", "function": call}]}
        return json.dumps(wrapped, ensure_ascii=False)
    return call_str

def format_single(sample, header):
    if sample.get("type") == "no_tool_call":
        assistant_str = sample["response"]
    else:
        fmt = sample.get("format", "json")
        assistant_str = render_tool_call(sample["assistant"], fmt)
    text = (
        header +
        "<|user|>\n" + sample["user"] + "\n\n"
        "<|assistant|>\n" + assistant_str
    )
    return {"text": text}

def format_multiturn(sample, header):
    parts = [header.rstrip("\n")]
    for turn in sample["turns"]:
        role = turn["role"]
        if role == "user":
            parts.append("<|user|>\n" + turn["content"])
        elif role == "assistant":
            parts.append("<|assistant|>\n" + render_tool_call(turn["tool_call"]))
        elif role == "tool":
            parts.append("<|tool|>\n" + turn["name"] + ": " + turn["content"])
    return {"text": "\n\n".join(parts)}

def format_sample(sample, tools_str):
    header = "<|system|>\n" + SYSTEM_PROMPT + "\n\n" + "<|tools|>\n" + tools_str + "\n\n"
    if sample.get("type") == "multiturn":
        return format_multiturn(sample, header)
    return format_single(sample, header)

def main():
    tools = json.loads(TOOLS_PATH.read_text())
    tools_str = json.dumps(tools, ensure_ascii=False)
    out_lines = []

    with RAW_PATH.open() as f:
        for line in f:
            sample = json.loads(line)
            out_lines.append(format_sample(sample, tools_str))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        for s in out_lines:
            f.write(json.dumps(s) + "\n")

    print(f"Wrote", len(out_lines), "formatted samples to", OUT_PATH)

if __name__ == "__main__":
    main()
