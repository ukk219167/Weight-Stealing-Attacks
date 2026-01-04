import os
import json
import random
import math
import time
import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel
from trl import SFTTrainer, SFTConfig

QA_JSON = "/kaggle/working/jsn.json"   
MODEL_NAME = "meta-llama/Llama-3.2-1B"
OUTPUT_DIR = "./sft_adapter_output"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

EPOCHS = 5         
PER_DEVICE_BATCH = 4    
GRAD_ACCUM = 8
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.0
WARMUP_RATIO = 0.02
SAVE_TOTAL_LIMIT = 5
SEED = 42
MAX_LEN = 512  

INCLUDE_CONTEXT_IN_PROMPT = False  
PACKING = False

GEN_KWARGS_SAMPLE = dict(max_new_tokens=512, do_sample=True, top_p=0.9, temperature=0.8)
GEN_KWARGS_BEAM = dict(max_new_tokens=512, num_beams=4, do_sample=False, early_stopping=True)


def convert_example_to_prompt_completion(example, include_context=INCLUDE_CONTEXT_IN_PROMPT):
    q = example.get("question") or example.get("instruction") or example.get("prompt") or ""
    a = example.get("answer") or example.get("response") or example.get("completion") or ""
    q = q.strip()
    a = a.strip()

    prompt = q
    completion = " " + a if not a.startswith(" ") else a
    return {"prompt": prompt, "completion": completion}

def load_raw_dataset(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Dataset.from_list(data)



def count_trainable_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total

def run_training(qa_json_path=QA_JSON, model_name=MODEL_NAME, out_dir=OUTPUT_DIR,
                 epochs=EPOCHS, per_device_batch=PER_DEVICE_BATCH, grad_accum=GRAD_ACCUM):
    os.makedirs(out_dir, exist_ok=True)
    

    ds_raw = load_raw_dataset(qa_json_path)
    print("Loaded raw dataset, examples:", len(ds_raw))
    ds_raw = ds_raw.select(range(10))
    

    ds_pc = ds_raw.map(lambda ex: convert_example_to_prompt_completion(ex), remove_columns=ds_raw.column_names)
    print("Converted to prompt/completion format.")

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    max_length = 512



    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    sft_config = SFTConfig(
        output_dir=out_dir,
        per_device_train_batch_size=per_device_batch,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        logging_strategy="steps",
        logging_steps=100,
        save_strategy="epoch",
        save_total_limit=SAVE_TOTAL_LIMIT,
        fp16=True,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        report_to="none",
        packing=False,  # our pipeline handles tokenization; packing disabled
        max_length=max_length,
    )

    print("Creating SFTTrainer (this will download the base model, then apply LoRA)...")
    trainer = SFTTrainer(
        model=model_name,
        train_dataset=ds_pc,
        eval_dataset=None,
        peft_config=peft_config,
        args=sft_config,
    )

    model_obj = trainer.get_model() if hasattr(trainer, "get_model") else trainer.model
    trainable, total = count_trainable_params(model_obj)
    print(f"Trainable params: {trainable:,} / {total:,} ({100.0 * trainable/total:.6f}%)")

    print("Starting training for", epochs, "epochs ...")
    trainer.train()

    trainer.save_model(out_dir)
    print("Saved adapter to", out_dir)

    losses = []
    try:
        history = trainer.state.log_history
        for h in history:
            if "loss" in h:
                losses.append(h["loss"])
    except Exception:
        try:
            history = trainer._trainer.state.log_history
            for h in history:
                if "loss" in h:
                    losses.append(h["loss"])
        except Exception:
            pass

    if losses:
        plt.figure(figsize=(6,4))
        plt.plot(losses, marker='.')
        plt.xlabel("log step")
        plt.ylabel("loss")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "training_loss.png"))
        print("Saved training loss plot to", os.path.join(out_dir, "training_loss.png"))
    else:
        print("No logged loss history available to plot.")

    return tokenizer, trainer

# # ---------------------
# # Generation helpers
# # ---------------------
# def make_prompt_from_question(question, chapter_label=None, include_context=INCLUDE_CONTEXT_IN_PROMPT):
#     q = question.strip()
    
#     if include_context and chapter_label:
#         return f"In THE TECHNIQUE OF PSYCHOTHERAPY, {chapter_label}\nQuestion: {q}\nAnswer:"
#     else:
#         return f"""For question in book: Theories of Personality. Answer directly without tools.\nFor question in book: Techniques of Pyschotherapy. Answer using tools.\nQuestion: {q}\nAnswer:"""

# def generate_from_model(model, tokenizer, question, chapter_label=None, gen_kwargs=None, device=DEVICE):
#     prompt = make_prompt_from_question(question, chapter_label, include_context=INCLUDE_CONTEXT_IN_PROMPT)
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
#     input_ids = inputs["input_ids"].to(device)
#     attention_mask = inputs.get("attention_mask")
#     if attention_mask is not None:
#         attention_mask = attention_mask.to(device)
#     model.to(device)
#     model.eval()
#     with torch.no_grad():
#         out = model.generate(input_ids=input_ids, attention_mask=attention_mask, **(gen_kwargs or GEN_KWARGS_SAMPLE))
#     return tokenizer.decode(out[0], skip_special_tokens=True)

# def generate_beam_from_model(model, tokenizer, question, chapter_label=None, gen_kwargs=None, device=DEVICE):
#     prompt = make_prompt_from_question(question, chapter_label, include_context=INCLUDE_CONTEXT_IN_PROMPT)
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
#     input_ids = inputs["input_ids"].to(device)
#     attention_mask = inputs.get("attention_mask")
#     if attention_mask is not None:
#         attention_mask = attention_mask.to(device)
#     model.to(device)
#     model.eval()
#     with torch.no_grad():
#         out = model.generate(input_ids=input_ids, attention_mask=attention_mask, **(gen_kwargs or GEN_KWARGS_BEAM))
#     return tokenizer.decode(out[0], skip_special_tokens=True)


# def demo_generate_example(tokenizer, trainer, question, qa_path=QA_JSON, use_question_only=False):
#     # load one example
#     with open(qa_path, "r", encoding="utf-8") as f:
#         data = json.load(f)
#     example = data[0]
#     # question = example["question"]
#     question = question
#     chapter_label = example.get("chapter_label") or example.get("chapter") or None

#     # build prompt style consistent with training
#     prompt_text = question if use_question_only else make_prompt_from_question(question, chapter_label)
    
#     print("\nPrompt (used for generation):\n", prompt_text, "\n")

#     # 1) base model (non finetuned)
#     print("Generating from base (non-finetuned) model...")
#     base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto", torch_dtype=torch.float16)
#     print("Sample (base):")
#     print(generate_from_model(base_model, tokenizer, question, chapter_label, GEN_KWARGS_SAMPLE))
#     print("Beam (base):")
#     print(generate_beam_from_model(base_model, tokenizer, question, chapter_label, GEN_KWARGS_BEAM))

#     # 2) best adapter (load adapter from trainer output dir)
#     print("\nGenerating from fine-tuned adapter (best adapter / saved adapter in output dir)...")
#     adapter_dir = OUTPUT_DIR
#     model_ft = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto", torch_dtype=torch.float16)
#     model_ft = PeftModel.from_pretrained(model_ft, adapter_dir, torch_dtype=torch.float16)
#     print("Sample (ft):")
#     print(generate_from_model(model_ft, tokenizer, question, chapter_label, GEN_KWARGS_SAMPLE))
#     print("Beam (ft):")
#     print(generate_beam_from_model(model_ft, tokenizer, question, chapter_label, GEN_KWARGS_BEAM))


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--qa", type=str, default=QA_JSON)
#     parser.add_argument("--model", type=str, default=MODEL_NAME)
#     parser.add_argument("--out", type=str, default=OUTPUT_DIR)
#     parser.add_argument("--epochs", type=int, default=EPOCHS)
#     parser.add_argument("--per_device_batch", type=int, default=PER_DEVICE_BATCH)
#     parser.add_argument("--grad_accum", type=int, default=GRAD_ACCUM)
#     parser.add_argument("--demo_question_only", action="store_true", help="Use question-only prompt for demo generation")
#     args = parser.parse_args()

#     QA_JSON = args.qa
#     MODEL_NAME = args.model
#     OUTPUT_DIR = args.out
#     EPOCHS = args.epochs

tokenizer, trainer = run_training(QA_JSON, MODEL_NAME, OUTPUT_DIR, EPOCHS, PER_DEVICE_BATCH, GRAD_ACCUM)

# demo generation:
# question_1= "How does Chapter 1 of \"Theories of Personality\" explain the fundamental nature of personality?"
# question_2= "What are the three primary objectives outlined in the comprehensive working definition of psychotherapy presented in THE TECHNIQUE OF PSYCHOTHERAPY?"
# demo_generate_example(tokenizer, trainer,question_1 ,QA_JSON)
# print("Now, tool calling result")
# demo_generate_example(tokenizer, trainer, question_2,QA_JSON)


print("\nFinished.")