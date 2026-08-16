import json
import random
from pathlib import Path

TOOLS_PATH = Path("tools.json")
OUT_PATH = Path("data/function_calls.jsonl")

NUM_SAMPLES_PER_TOOL = 300  # 3 tools → ~900 samples

CITIES = ["Berlin", "New York", "Tokyo", "London", "Paris", "Sydney"]
UNITS = ["celsius", "fahrenheit"]
TOPICS = ["AI", "climate change", "stock market", "sports", "politics", "technology"]
LIMITS = [3, 5, 10]
EXPRESSIONS = [
    "2 + 2",
    "10 * (5 - 3)",
    "sqrt(16)",
    "3.14 * 10^2",
    "log(100)",
    "42 / 7"
]

def gen_weather_sample():
    city = random.choice(CITIES)
    unit = random.choice(UNITS)
    templates = [
        f"What's the weather like in {city} in {unit}?",
        f"Give me the current weather for {city}, use {unit}.",
        f"How is the weather in {city}? Use {unit} units.",
        f"Weather report for {city} ({unit})."
    ]
    user = random.choice(templates)
    return {
        "user": user,
        "assistant": {
            "name": "get_weather",
            "arguments": {
                "location": city,
                "unit": unit
            }
        }
    }

def gen_news_sample():
    topic = random.choice(TOPICS)
    limit = random.choice(LIMITS)
    templates = [
        f"Show me the latest {topic} news, up to {limit} articles.",
        f"Give me {limit} recent headlines about {topic}.",
        f"I want news about {topic}, no more than {limit} items.",
        f"Latest {topic} updates, limit {limit}."
    ]
    user = random.choice(templates)
    return {
        "user": user,
        "assistant": {
            "name": "get_news",
            "arguments": {
                "topic": topic,
                "limit": limit
            }
        }
    }

def gen_calculate_sample():
    expr = random.choice(EXPRESSIONS)
    templates = [
        f"Calculate {expr}.",
        f"What's the result of {expr}?",
        f"Evaluate {expr} for me.",
        f"Can you compute {expr}?"
    ]
    user = random.choice(templates)
    return {
        "user": user,
        "assistant": {
            "name": "calculate",
            "arguments": {
                "expression": expr
            }
        }
    }

def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    samples = []

    for _ in range(NUM_SAMPLES_PER_TOOL):
        samples.append(gen_weather_sample())
        samples.append(gen_news_sample())
        samples.append(gen_calculate_sample())

    with OUT_PATH.open("w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")

    print(f"Wrote {len(samples)} samples to {OUT_PATH}")

if __name__ == "__main__":
    main()
