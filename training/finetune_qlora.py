"""Production QLoRA fine-tuning pipeline for open-source Text-to-SQL LLMs (Llama 3 / Mistral / Gemma).

Ingests curated historical SQL logs + continuous telemetry feedback JSONL exported from
GET /v1/telemetry/export-finetune and produces a PEFT LoRA adapter ready for vLLM GPU serving.

Usage:
    python training/finetune_qlora.py --config training/lora_config.yaml --dry-run
    python training/finetune_qlora.py --config training/lora_config.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def load_training_examples(
    historical_path: Path,
    telemetry_jsonl_path: Path | None,
    dialect: str,
) -> list[dict[str, Any]]:
    """Combine historical few-shot logs with human-verified telemetry feedback."""
    examples: list[dict[str, Any]] = []

    if historical_path.exists():
        raw_hist = json.loads(historical_path.read_text(encoding="utf-8"))
        for item in raw_hist:
            tables = ", ".join(item.get("tables", []))
            rule = item.get("business_rule", "")
            examples.append(
                {
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                f"You are an enterprise Text-to-SQL specialist for {dialect.upper()}. "
                                "Generate strictly read-only, schema-grounded SQL adhering to business logic."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Relevant tables: {tables}\n"
                                f"Business rule: {rule}\n"
                                f"Question: {item['question']}"
                            ),
                        },
                        {"role": "assistant", "content": item["sql"]},
                    ]
                }
            )

    if telemetry_jsonl_path and telemetry_jsonl_path.exists():
        for line in telemetry_jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                examples.append(json.loads(line))

    return examples


def run_qlora_training(config_path: Path, dry_run: bool = False) -> dict[str, Any]:
    """Execute 4-bit NF4 QLoRA SFT fine-tuning and save vLLM-compatible LoRA adapter weights."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]

    samples = load_training_examples(
        historical_path=Path(data_cfg["historical_queries_path"]),
        telemetry_jsonl_path=Path(data_cfg["telemetry_jsonl_path"]),
        dialect=data_cfg.get("target_dialect", "postgres"),
    )

    if not samples:
        raise ValueError("No training samples found. Seed historical queries or export telemetry first.")

    summary = {
        "base_model_id": model_cfg["base_model_id"],
        "sample_count": len(samples),
        "lora_r": lora_cfg["r"],
        "lora_alpha": lora_cfg["lora_alpha"],
        "output_dir": train_cfg["output_dir"],
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    # Heavy GPU training libraries imported lazily so CPU/CI environments remain lightweight
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import LoraConfig, prepare_model_for_kbit_training  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from trl import SFTTrainer  # type: ignore[import-not-found]

    compute_dtype = getattr(torch, model_cfg.get("bnb_4bit_compute_dtype", "bfloat16"))
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=model_cfg.get("load_in_4bit", True),
        bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=model_cfg.get("bnb_4bit_use_double_quant", True),
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["base_model_id"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model_id"],
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
        target_modules=lora_cfg["target_modules"],
    )

    dataset = Dataset.from_list(samples)
    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=float(train_cfg["learning_rate"]),
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_ratio=float(train_cfg["warmup_ratio"]),
        logging_steps=train_cfg["logging_steps"],
        save_strategy=train_cfg["save_strategy"],
        bf16=bool(train_cfg.get("bf16", True)),
        optim=train_cfg.get("optim", "paged_adamw_8bit"),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        peft_config=peft_config,
        args=training_args,
        max_seq_length=train_cfg.get("max_seq_length", 2048),
    )
    trainer.train()

    out_dir = Path(train_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning pipeline for Text-to-SQL LLMs")
    parser.add_argument("--config", type=Path, default=Path("training/lora_config.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="Validate config & dataset without GPU training.")
    args = parser.parse_args()
    result = run_qlora_training(args.config, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
