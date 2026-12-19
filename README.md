# hf-function-calling-llm

**Published adapter: [navenduk75/qwen2.5-3b-function-calling-lora](https://huggingface.co/navenduk75/qwen2.5-3b-function-calling-lora)**

Fine-tunes [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) with a LoRA
adapter to reliably turn natural-language requests into structured tool/function calls, using a
synthetic dataset generated locally (no external data needed).

## Supported tools

Defined in [tools.json](tools.json):

- `get_weather(location, unit)`
- `get_news(topic, limit)`
- `calculate(expression)`

## Project layout

```
tools.json                      # tool/function schemas exposed to the model
scripts/generate_dataset.py     # generates the raw synthetic dataset
scripts/prepare_training_data.py# flattens raw samples into SFT "text" format
scripts/train_lora.py           # LoRA fine-tuning with TRL's SFTTrainer
test_lora.py                    # manual sanity check across multiple scenarios
eval/eval_json.py               # automated accuracy evaluation
data/function_calls.jsonl       # raw generated samples
data/train.jsonl                # flattened training data ({"text": ...} per line)
outputs/function-calling-lora/  # trained LoRA adapter + model card
```

## Setup

```bash
uv sync
```

## 1. Generate the synthetic dataset

```bash
uv run scripts/generate_dataset.py
```

Writes `data/function_calls.jsonl`. Each line is a raw sample tagged with a `type`:

- **`single`** — clean single-turn request paired with the expected tool call.
- **`noisy`** — same as `single`, but the user text has injected typos, filler words, asides, or casing noise.
- **`multiformat`** — same as `single`, but tagged with an alternate assistant output format
  (`json`, `codefence`, `xml` i.e. Qwen-style `<tool_call>`, or `toolcalls` i.e. OpenAI-style).
- **`multiturn`** — a 2-3 turn conversation with synthetic tool results injected between turns,
  ending on a final tool call.
- **`no_tool_call`** — off-topic small talk or ambiguous requests missing required arguments, paired
  with a plain natural-language response instead of a tool call.

Sample counts per category are controlled by the `NUM_*` constants at the top of the script.

## 2. Flatten into SFT training format

```bash
uv run scripts/prepare_training_data.py
```

Writes `data/train.jsonl`, where every line is `{"text": "<full prompt+completion string>"}` regardless
of the raw sample's `type`. The `text` field uses a custom pseudo-chat format:

```
<|system|>
{system prompt}

<|tools|>
{tools.json as a JSON array}

<|user|>
{user message}

<|assistant|>
{tool call, rendered per format, or a plain-text reply for no_tool_call samples}
```

`multiturn` samples append additional `<|user|>` / `<|assistant|>` / `<|tool|>` blocks in sequence.
Training is unmasked full-sequence causal LM loss over the whole `text` string (no prompt/completion
masking).

> Note: all samples currently go into `data/train.jsonl` — there's no held-out split yet, so
> `eval/eval_json.py`'s numbers currently reflect train-set fit rather than true generalization.

## 3. Train the LoRA adapter

```bash
uv run scripts/train_lora.py
```

- Base model: `Qwen/Qwen2.5-3B-Instruct`
- LoRA config: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, targeting `q_proj`/`v_proj`
- CPU-friendly training args (`fp16=False`, `bf16=False`) via `TrainingArguments` + TRL's `SFTTrainer`
- Output: `outputs/function-calling-lora/` (adapter weights, tokenizer, model card, periodic checkpoints)

## 4. Sanity-check the adapter

```bash
uv run test_lora.py
```

Runs the adapter through several scenarios (single-turn per tool, noisy phrasing, chitchat, clarify,
multi-turn) and prints the raw completions for manual inspection.

## 5. Run automated evaluation

```bash
uv run eval/eval_json.py --adapter outputs/function-calling-lora
```

Reconstructs each sample's prompt (up to the final `<|assistant|>` tag), generates a completion, extracts
the tool call (handling all trained output formats), and reports accuracy broken down by sample type.
Useful flags: `--max-samples N` for a quick smoke test, `--eval-frac` to change the held-out fraction,
`--max-new-tokens` to adjust generation length.

## 6. Publish to Hugging Face (optional)

**Published adapter: [navenduk75/qwen2.5-3b-function-calling-lora](https://huggingface.co/navenduk75/qwen2.5-3b-function-calling-lora)**

```bash
hf auth login
hf upload navenduk75/qwen2.5-3b-function-calling-lora outputs/function-calling-lora . --exclude "checkpoint-*/*"
```

Excludes training checkpoints and pushes only the adapter files plus the model card in
`outputs/function-calling-lora/README.md`.
