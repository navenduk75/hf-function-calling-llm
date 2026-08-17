import json
import random
from pathlib import Path

TOOLS_PATH = Path("tools.json")
OUT_PATH = Path("data/function_calls.jsonl")

NUM_SINGLE_PER_TOOL = 300       # clean single-turn samples per tool
NUM_NOISY_PER_TOOL = 100        # noisy single-turn samples per tool
NUM_MULTIFORMAT_PER_TOOL = 100  # single-turn samples rendered in alt tool-call formats
NUM_MULTITURN = 300             # multi-turn conversations
NUM_CHITCHAT = 150              # off-topic / small-talk, no tool call
NUM_CLARIFY = 150               # ambiguous tool request, model should ask for missing info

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

FORMATS = ["json", "codefence", "xml", "toolcalls"]

NOISE_PREFIXES = ["hey, ", "um, ", "so like, ", "quick one - ", "ok so ", "hmm, "]
NOISE_SUFFIXES = [" thanks!", " please.", "...", " asap", " if you can"]
NOISE_ASIDES = [
    "btw the weather's been weird lately, ",
    "not that it matters but ",
    "random thought aside, ",
    "just curious, "
]

CHITCHAT = [
    ("Hello!", "Hi there! I can help you check the weather, get news, or run calculations."),
    ("Hi, how are you?", "I'm doing well, thanks! I can help with weather, news, or calculations."),
    ("Who are you?", "I'm a function-calling assistant. I can look up weather, news, or evaluate math expressions."),
    ("What can you do?", "I can call tools for weather lookups, news headlines, and math calculations."),
    ("Thanks for the help!", "You're welcome! Let me know if you need weather, news, or a calculation."),
    ("What's the capital of France?", "I don't have a tool for general knowledge questions, but I can help with weather, news, or calculations."),
    ("Tell me a joke.", "I'm not built for jokes, but I can fetch weather, news, or do a calculation for you."),
    ("Explain photosynthesis.", "That's outside what my tools cover, I can only help with weather, news, or calculations."),
]

CLARIFY = [
    ("What's the weather like?", "Sure, which city would you like the weather for?"),
    ("Get me the weather.", "Happy to help, which location, and celsius or fahrenheit?"),
    ("Show me some news.", "Sure, what topic would you like news about, and how many articles?"),
    ("Give me headlines.", "Which topic should I search news for, and how many headlines do you want?"),
    ("Calculate this for me.", "Sure, what expression would you like me to evaluate?"),
    ("Can you do the math?", "Of course, what's the expression you'd like calculated?"),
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

GENERATORS = [gen_weather_sample, gen_news_sample, gen_calculate_sample]


def add_typo(word):
    if len(word) < 4:
        return word
    i = random.randrange(1, len(word) - 1)
    chars = list(word)
    chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)

def apply_noise(text):
    words = text.split(" ")
    noisy_ops = random.sample(
        ["typo", "prefix", "suffix", "aside", "lowercase", "dup_word"],
        k=random.randint(1, 3)
    )

    if "typo" in noisy_ops and len(words) > 2:
        idx = random.randrange(len(words))
        words[idx] = add_typo(words[idx])
    if "dup_word" in noisy_ops and len(words) > 2:
        idx = random.randrange(len(words))
        words.insert(idx, words[idx])

    text = " ".join(words)

    if "aside" in noisy_ops:
        text = random.choice(NOISE_ASIDES) + text[0].lower() + text[1:]
    if "prefix" in noisy_ops:
        text = random.choice(NOISE_PREFIXES) + text[0].lower() + text[1:]
    if "suffix" in noisy_ops:
        text = text.rstrip(".") + random.choice(NOISE_SUFFIXES)
    if "lowercase" in noisy_ops:
        text = text.lower()

    return text

def gen_noisy_sample():
    sample = random.choice(GENERATORS)()
    sample["user"] = apply_noise(sample["user"])
    sample["type"] = "noisy"
    return sample

def gen_multiformat_sample():
    sample = random.choice(GENERATORS)()
    sample["type"] = "multiformat"
    sample["format"] = random.choice(FORMATS)
    return sample

def synth_tool_result(call):
    name = call["name"]
    if name == "get_weather":
        return json.dumps({
            "temperature": random.randint(-5, 35),
            "condition": random.choice(["sunny", "cloudy", "rainy", "windy"])
        })
    if name == "get_news":
        limit = call["arguments"].get("limit", 3)
        return json.dumps({"headlines": [f"Headline {i + 1}" for i in range(limit)]})
    if name == "calculate":
        return json.dumps({"result": random.randint(1, 100)})
    return "{}"

def gen_chitchat_sample():
    user, response = random.choice(CHITCHAT)
    return {"type": "no_tool_call", "user": user, "response": response}

def gen_clarify_sample():
    user, response = random.choice(CLARIFY)
    return {"type": "no_tool_call", "user": user, "response": response}

def gen_multiturn_sample():
    num_turns = random.randint(2, 3)
    turns = []
    for i in range(num_turns):
        sample = random.choice(GENERATORS)()
        if i > 0 and random.random() < 0.5:
            sample["user"] = "and also, " + sample["user"][0].lower() + sample["user"][1:]
        turns.append({"role": "user", "content": sample["user"]})
        turns.append({"role": "assistant", "tool_call": sample["assistant"]})
        if i < num_turns - 1:
            turns.append({
                "role": "tool",
                "name": sample["assistant"]["name"],
                "content": synth_tool_result(sample["assistant"])
            })
    return {"type": "multiturn", "turns": turns}

def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    samples = []

    for _ in range(NUM_SINGLE_PER_TOOL):
        for gen in GENERATORS:
            sample = gen()
            sample["type"] = "single"
            samples.append(sample)

    for _ in range(NUM_NOISY_PER_TOOL):
        for _ in GENERATORS:
            samples.append(gen_noisy_sample())

    for _ in range(NUM_MULTIFORMAT_PER_TOOL):
        for _ in GENERATORS:
            samples.append(gen_multiformat_sample())

    for _ in range(NUM_MULTITURN):
        samples.append(gen_multiturn_sample())

    for _ in range(NUM_CHITCHAT):
        samples.append(gen_chitchat_sample())

    for _ in range(NUM_CLARIFY):
        samples.append(gen_clarify_sample())

    random.shuffle(samples)

    with OUT_PATH.open("w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")

    print(f"Wrote {len(samples)} samples to {OUT_PATH}")

if __name__ == "__main__":
    main()
