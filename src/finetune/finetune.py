import os
import torch
from datasets import load_dataset

from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForSeq2Seq
from unsloth import is_bfloat16_supported

from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template, standardize_sharegpt, train_on_responses_only

import gin
import argparse
import time

os.environ["WANDB_PROJECT"] = "ID2223 Lab2"
hf_token = os.getenv("HF_TOKEN")

parser = argparse.ArgumentParser(description='Gin path.')
parser.add_argument('--gin_path', type=str, help='Path to the gin-config.')

args = parser.parse_args()

@gin.configurable
class Finetune:
    def __init__(self,
                 max_seq_length: int = 2048,
                 dtype=None,
                 load_in_4bit: bool = True,

                 # lora parameters
                 r: int = 16,
                 lora_alpha: int = 16,
                 lora_dropout: float = 0.0,
                 bias: str = "none",

                 # training parameters
                 per_device_train_batch_size: int = 2,
                 gradient_accumulation_steps: int = 4,
                 num_train_epochs: int = 1,
                 learning_rate: float = 2e-4,
                 optim: str = "adamw_8bit",
                 weight_decay: float = 0.01,
                 lr_scheduler_type: str = "linear",

                 # saving parameters
                 save_dir: str = "lora_model",
                 output_dir: str = "output",
                 save_steps: int = 500,

                 # dataset
                 dataset_name: str = "mlabonne/FineTome-100k",

                 hf_repo_version: str = "basic-finetuned"):
        self._max_seq_length = max_seq_length
        self._dtype = dtype
        self._load_in_4bit = load_in_4bit

        self._r = r
        self._lora_alpha = lora_alpha
        self._lora_dropout = lora_dropout
        self._bias = bias

        self._per_device_train_batch_size = per_device_train_batch_size
        self._gradient_accumulation_steps = gradient_accumulation_steps
        self._num_train_epochs = num_train_epochs
        self._learning_rate = learning_rate
        self._optim = optim
        self._weight_decay = weight_decay
        self._lr_scheduler_type = lr_scheduler_type

        self._save_dir = save_dir
        self._output_dir = output_dir
        self._save_steps = save_steps

        self._dataset_name = dataset_name
        self._hf_repo_version = hf_repo_version

        self._model, self._tokenizer = self.load_model()
        self._dataset = self.load_and_prepare_dataset()
        self._trainer = self.create_trainer()
        self._trainer = self.apply_response_only_training()

    def load_model(self):
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name="unsloth/Llama-3.2-3B-Instruct",
            max_seq_length=self._max_seq_length,
            dtype=self._dtype,
            load_in_4bit=self._load_in_4bit,
        )

        tokenizer = get_chat_template(
            tokenizer,
            chat_template="llama-3.1",
        )

        model = FastLanguageModel.get_peft_model(
            model,
            r=self._r,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj", ],
            lora_alpha=self._lora_alpha,
            lora_dropout=self._lora_dropout,
            bias=self._bias,
            use_gradient_checkpointing="unsloth",
            random_state=3407,
            use_rslora=False,
            loftq_config=None,
        )
        return model, tokenizer

    def load_and_prepare_dataset(self):
        def alpaca_to_sharegpt(example):
            instruction = example["instruction"]
            input_text = example["input"]
            output = example["output"]
            # user prompt = instruction + optional input
            if input_text.strip():
                user_msg = f"{instruction}\n\n{input_text}"
            else:
                user_msg = instruction

            return {
                "conversations": [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": output}
                ]
            }

        def formatting_prompts_func(examples):
            convos = examples["conversations"]
            texts = [self._tokenizer.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=False
            )
                for convo in convos]
            return {"text": texts}

        dataset = load_dataset(self._dataset_name, split="train")
        if self._dataset_name == "mlabonne/FineTome-100k":
            dataset = standardize_sharegpt(dataset)
        elif self._dataset_name == "tatsu-lab/alpaca":
            dataset = dataset.map(alpaca_to_sharegpt)
        dataset = dataset.map(formatting_prompts_func, batched=True)
        return dataset


    def create_trainer(self):
        trainer = SFTTrainer(
            model=self._model,
            tokenizer=self._tokenizer,
            train_dataset=self._dataset,
            dataset_text_field="text",
            max_seq_length=self._max_seq_length,
            data_collator=DataCollatorForSeq2Seq(tokenizer=self._tokenizer),
            dataset_num_proc=2,
            packing=False,
            args=TrainingArguments(
                per_device_train_batch_size=self._per_device_train_batch_size,
                gradient_accumulation_steps=self._gradient_accumulation_steps,
                warmup_steps=5,
                num_train_epochs=self._num_train_epochs,
                # max_steps = 60,
                learning_rate=self._learning_rate,
                fp16=not is_bfloat16_supported(),
                bf16=is_bfloat16_supported(),
                logging_steps=1,
                optim=self._optim,
                weight_decay=self._weight_decay,
                lr_scheduler_type=self._lr_scheduler_type,
                seed=3407,
                output_dir=self._output_dir,
                report_to="wandb",
                run_name=f"qlora_finetune_{int(time.time())}",
                save_strategy="steps",
                save_steps=1000
            ),
        )
        return trainer


    def apply_response_only_training(self):
        return train_on_responses_only(
            self._trainer,
            instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
            response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
        )

    def train_model(self):
        return self._trainer.train()
        # return trainer_stats = trainer.train(resume_from_checkpoint=True)
        # return trainer_stats = trainer.train(resume_from_checkpoint="outputs/checkpoint-50")

    def save_and_upload(self):
        self._model.save_pretrained(self._save_dir)
        self._tokenizer.save_pretrained(self._save_dir)

        # model, tokenizer = FastLanguageModel.from_pretrained(
        #     model_name="outputs/checkpoint-50",
        #     max_seq_length=2048,
        #     dtype=None,
        #     load_in_4bit=True
        # )

        self._model.push_to_hub("Dear-xxf/iris", revision=self._hf_repo_version, token=hf_token)
        self._tokenizer.push_to_hub("Dear-xxf/iris", revision=self._hf_repo_version , token=hf_token)


def main():
    fourbit_models = [
        "unsloth/Meta-Llama-3.1-8B-bnb-4bit",  # Llama-3.1 2x faster
        "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        "unsloth/Meta-Llama-3.1-70B-bnb-4bit",
        "unsloth/Meta-Llama-3.1-405B-bnb-4bit",  # 4bit for 405b!
        "unsloth/Mistral-Small-Instruct-2409",  # Mistral 22b 2x faster!
        "unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
        "unsloth/Phi-3.5-mini-instruct",  # Phi-3.5 2x faster!
        "unsloth/Phi-3-medium-4k-instruct",
        "unsloth/gemma-2-9b-bnb-4bit",
        "unsloth/gemma-2-27b-bnb-4bit",  # Gemma 2x faster!

        "unsloth/Llama-3.2-1B-bnb-4bit",  # NEW! Llama 3.2 models
        "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
        "unsloth/Llama-3.2-3B-bnb-4bit",
        "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",

        "unsloth/Llama-3.3-70B-Instruct-bnb-4bit"  # NEW! Llama 3.3 70B!
    ]

    gin.parse_config_file(args.gin_path)
    finetune = Finetune()
    finetune.train_model()
    finetune.save_and_upload()


if __name__ == '__main__':
    main()
