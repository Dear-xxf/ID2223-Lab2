## Project Overview

The project aims to build an intelligent dialogue system by customizing and fine-tuning the **Llama-3** series models. During the fine-tuning process, we primarily used the **unsloth** library to train the model.

```python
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
```

During fine-tuning, we experimented with two different optimization strategies to improve model performance:

Model-centric optimization: Directly fine-tuning the model by adjusting its structure and training parameters, including LoRA configuration and other hyperparameters.

Data-centric optimization: Fine-tuning the model by changing or expanding the training dataset, thereby improving its adaptability to different tasks.

A table can be used to compare the training settings and results of the two methods.

Final results can be seen in https://wandb.ai/finncao-kth/ID2223%20Lab2?nw=nwuserfinncao

|               | baseline               | model-centric          | data-centric     |
| ------------- | ---------------------- | ---------------------- | ---------------- |
| r             | 16                     | 32                     | 16               |
| lora_alpha    | 16                     | 32                     | 16               |
| lora_dropout  | 0                      | 0.1                    | 0                |
| learning_rate | 2e-4                   | 3e-4                   | 2e-4             |
| optim         | adamw_8bit             | adamw_torch            | adamw_8bit       |
| lr_scheduler  | linear                 | cosine                 | linear           |
| dataset       | mlabonne/FineTome-100k | mlabonne/FineTome-100k | tatsu-lab/alpaca |

## GGUF

In our project, we attempted to export the fine-tuned model as GGUF format for deployment, but encountered several issues:

Automatic Compilation: When using the tool's built-in automatic compilation method, `llama.cpp` was downloaded, but the complete build process was not executed, resulting in the inability to generate a valid GGUF model file.

Manual Compilation: Although manual compilation completed the build, an error occurred during use:

```python
AttributeError: 'dict' object has no attribute 'model_type'
```

After investigation, this may be related to the unsloth library's requirements for model format, causing GGUF compilation to fail.

Currently, this project still uses the Hugging Face native format model for application development; the GGUF compilation part is not yet complete.

## Application

To quickly implement interactive model applications, we used the Gradio library to build the front-end interface.

Below is a key code example:

```python
with gr.Blocks() as demo:
    gr.HTML(f"<style>{custom_css}</style>")

    gr.Markdown("# 🌿 Intelligent Medical Assistant\n### Welcome to the green-themed chat interface")

    chatbot = gr.Chatbot(label="Dialog window", height=500)

    with gr.Row():
        msg = gr.Textbox(
            placeholder="Enter your message...",
            show_label=False,
            scale=4,
        )
        submit = gr.Button("Send 📤", variant="primary", scale=1)

    with gr.Row():
        clear = gr.Button("Clear conversation 🗑️")
        retry = gr.Button("Regenerate 🔄")

    gr.Markdown("---\n💡 Tip: Type a message and press Enter or click Send.")
```

