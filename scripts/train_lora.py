from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from trl import SFTTrainer
from peft import LoraConfig

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
DATA_PATH = "data/train.jsonl"
OUTPUT_DIR = "outputs/function-calling-lora"

def main():
    # Load dataset
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        trust_remote_code=True
    )

    # LoRA config
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # macOS-safe training args
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=3,
        learning_rate=2e-4,
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        fp16=False,
        bf16=False,
        optim="adamw_torch",
        report_to="none"
    )

    # TRL 0.10+ API — ONLY these arguments are allowed
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=lora_config,
    )

    # Attach tokenizer manually (required)
    trainer.tokenizer = tokenizer

    # Train
    trainer.train()
    trainer.save_model()

    print("Training complete! LoRA saved to:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
