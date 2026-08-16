import json
from pathlib import Path

TOOLS_PATH = Path("tools.json")
OUT_PATH = Path("data/function_calls.jsonl")

def main():
    tools = json.loads(TOOLS_PATH.read_text())
    samples = []

    samples.append({
        "user": "What's the weather like in Berlin in celsius?",
        "assistant": {
            "name": "get_weather",
            "arguments": {
                "location": "Berlin",
                "unit": "celsius"
            }
        }
    })

    samples.append({
        "user": "Show me the latest AI news, up to 5 articles.",
        "assistant": {
            "name": "get_news",
            "arguments": {
                "topic": "AI",
                "limit": 5
            }
        }
    })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")

    print(f"Wrote {len(samples)} samples to {OUT_PATH}")

if __name__ == "__main__":
    main()
