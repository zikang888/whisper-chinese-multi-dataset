#!/usr/bin/env python3
"""
训练基于 Common Voice Chinese 数据集的 Whisper 模型
"""
import os
import sys
import json
import time
import random
from pathlib import Path
from dotenv import load_dotenv

import torch
import evaluate
import numpy as np
from tqdm import tqdm
from datasets import load_dataset, Dataset, DatasetDict, Audio
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
    WhisperFeatureExtractor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    set_seed
)

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/root/autodl-tmp/hf_cache"

print("=" * 60)
print("Whisper Common Voice Chinese Training")
print("=" * 60)

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features):
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch

def prepare_dataset(batch, processor, feature_extractor, tokenizer):
    audio = batch["audio"]
    batch["input_features"] = feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    batch["labels"] = tokenizer(batch["sentence"]).input_ids
    return batch

def compute_metrics(pred, tokenizer, metric_wer, metric_cer):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = tokenizer.pad_token_id

    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = 100 * metric_wer.compute(predictions=pred_str, references=label_str)
    cer = 100 * metric_cer.compute(predictions=pred_str, references=label_str)

    return {
        "wer": wer,
        "cer": cer,
        "word_accuracy": 100 - wer,
        "character_accuracy": 100 - cer
    }

def main(verify_only=False):
    model_name = "openai/whisper-small"
    output_dir = "/root/autodl-tmp/common_voice_output" if not verify_only else "/root/autodl-tmp/common_voice_verify_output"
    language = "chinese"
    task = "transcribe"
    
    max_train_steps = 100 if verify_only else 3000
    eval_steps = 25 if verify_only else 300
    save_steps = 50 if verify_only else 600
    per_device_train_batch_size = 4
    per_device_eval_batch_size = 4
    gradient_accumulation_steps = 4
    learning_rate = 1e-4
    warmup_steps = 10 if verify_only else 300
    fp16 = True

    print(f"\n[CONFIG] Model: {model_name}")
    print(f"[CONFIG] Language: {language}")
    print(f"[CONFIG] Task: {task}")
    print(f"[CONFIG] Output directory: {output_dir}")
    print(f"[CONFIG] Verify mode: {verify_only}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    set_seed(42)

    print("\n[INFO] Loading processor...")
    processor = WhisperProcessor.from_pretrained(model_name, language=language, task=task)
    feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name)
    tokenizer = WhisperTokenizer.from_pretrained(model_name, language=language, task=task)

    print("\n[INFO] Loading model...")
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    print("\n[INFO] Loading Chinese dataset...")
    try:
        dataset = load_dataset("common_voice", "zh-CN", trust_remote_code=True)
        
        if verify_only:
            dataset["train"] = dataset["train"].select(range(min(2000, len(dataset["train"]))))
            dataset["validation"] = dataset["validation"].select(range(min(200, len(dataset["validation"]))))
            dataset["test"] = dataset["test"].select(range(min(200, len(dataset["test"]))))
        
        dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
        
        print(f"[INFO] Train samples: {len(dataset['train'])}")
        print(f"[INFO] Validation samples: {len(dataset['validation'])}")
        print(f"[INFO] Test samples: {len(dataset['test'])}")

    except Exception as e:
        print(f"[ERROR] Failed to load common_voice: {e}")
        print("[INFO] Trying other Chinese datasets...")
        try:
            dataset = load_dataset("gigaspeech", "XS", trust_remote_code=True)
            
            if verify_only:
                dataset["train"] = dataset["train"].select(range(min(2000, len(dataset["train"]))))
            
            dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
            print(f"[INFO] Loaded gigaspeech XS")
            
        except Exception as e2:
            print(f"[ERROR] Failed to load gigaspeech: {e2}")
            print("[INFO] Creating mock dataset for testing...")
            import librosa
            sample_rate = 16000
            duration = 1.0
            mock_audio = np.random.randn(int(sample_rate * duration))
            mock_data = [{
                "audio": {"array": mock_audio, "sampling_rate": sample_rate},
                "sentence": "这是一个测试句子"
            } for _ in range(2000)]
            dataset = DatasetDict({
                "train": Dataset.from_list(mock_data[:1600]),
                "validation": Dataset.from_list(mock_data[1600:1800]),
                "test": Dataset.from_list(mock_data[1800:2000])
            })

    print("\n[INFO] Preparing dataset...")
    dataset = dataset.map(
        lambda x: prepare_dataset(x, processor, feature_extractor, tokenizer),
        remove_columns=dataset["train"].column_names,
        num_proc=1
    )

    metric_wer = evaluate.load("wer")
    metric_cer = evaluate.load("cer")
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        max_steps=max_train_steps,
        gradient_checkpointing=False,
        fp16=fp16,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        logging_steps=50,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        predict_with_generate=True,
        generation_max_length=225,
        report_to="none"
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=lambda pred: compute_metrics(pred, tokenizer, metric_wer, metric_cer),
        tokenizer=processor.feature_extractor
    )

    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)

    start_time = time.time()
    trainer.train()
    total_time = time.time() - start_time

    final_model_dir = Path(output_dir) / "final"
    trainer.save_model(str(final_model_dir))
    processor.save_pretrained(str(final_model_dir))

    print("\n" + "=" * 60)
    print("FINAL EVALUATION ON TEST SET")
    print("=" * 60)

    test_results = trainer.evaluate(eval_dataset=dataset["test"])

    print(f"\nFinal Test Results:")
    for key, value in test_results.items():
        print(f"  {key}: {value:.4f}")

    with open(Path(output_dir) / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(test_results, f, ensure_ascii=False, indent=2)

    hours = total_time / 3600
    print(f"\n" + "=" * 60)
    print(f"TRAINING COMPLETE")
    print("=" * 60)
    print(f"Total training time: {total_time:.2f}s ({hours:.2f}h)")
    print(f"Final model saved to: {final_model_dir}")
    print(f"Evaluation results saved to: {Path(output_dir) / 'evaluation_results.json'}")

    return 0

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Run verification training")
    args = parser.parse_args()
    sys.exit(main(verify_only=args.verify))
