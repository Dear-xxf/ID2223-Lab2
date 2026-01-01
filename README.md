# Intelligent Medical Assistant

LLM-based medical question-answering system

## Objective

This project focuses on developing an Intelligent Medical Assistant by fine-tuning the Llama-3 series models for specialized clinical dialogues.

Utilizing the Unsloth framework, we implemented a memory-efficient training pipeline. The objective is to create a reliable system capable of parsing multi-system clinical reports—including systemic symptoms, duration, and medical history—and providing structured medical analysis and departmental guidance. The system integrates advanced supervised fine-tuning (SFT) with a custom UI-to-Model protocol to ensure high-fidelity inference in real-world triage scenarios.

## Methodology

### Training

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

The image below shows the loss during training for model-centric training. The two different colors represent training with num_epoch=3 but in two relay stages. As you can see, the loss shows a clear decreasing trend.

![image-20260101202002353](E:\python_project\KTH_code\ID2223\Lab2\img\model-centric_loss.png)

## GGUF attempts

In our project, we attempted to export the fine-tuned model as GGUF format for deployment, but encountered several issues:

Automatic Compilation: When using the tool's built-in automatic compilation method, `llama.cpp` was downloaded, but the complete build process was not executed, resulting in the inability to generate a valid GGUF model file.

Manual Compilation: Although manual compilation completed the build, an error occurred during use:

```python
AttributeError: 'dict' object has no attribute 'model_type'
```

After investigation, this may be related to the unsloth library's requirements for model format, causing GGUF compilation to fail.

Currently, this project still uses the Hugging Face native format model for application development; the GGUF compilation part is not yet completed.

### Medical Data

We added a new medical dataset to the model-centric approach for training, in order to improve the professionalism of the llama-3.2-3B model in medical questions.（https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset) The main data source is MedQuAD (Medical Question Answering Dataset), which aggregates thousands of high-quality medical question-answer pairs from trusted NIH (National Institutes of Health) resources.



During training, we maintained the same parameter settings as model-centric.

## Application

The system leverages Gradio as the core front-end framework to create a professional, reactive, and hardware-accelerated medical interface.

The user interface is engineered to bridge the gap between casual conversation and structured clinical assessment, divided into two primary functional zones:

#### **1. Multi-System Triage Sidebar (The "Expert" Input)**

Unlike standard chatbots, this system features a structured input panel that allows for high-precision data injection:

- **Symptom Checklists**: Categorized into **General, Respiratory, Cardiovascular, and Digestive** systems, ensuring comprehensive coverage of patient status.
- **Clinical Context**: Includes a **Duration** selector and **Medical History** (e.g., Hypertension, Diabetes) to provide the model with essential risk-assessment variables.
- **One-Click Injection**: The `Inject Symptoms` button automatically synthesizes these selections into a formatted `【Clinical Triage Report】`, triggering the model’s professional diagnostic mode.

#### **2. Intelligent Dialogue Window (The "Consultant" Output)**

The main interaction area focuses on clarity and responsiveness:

- **Context-Aware Chat**: Powered by the fine-tuned Llama-3 model, it interprets the structured triage reports to provide department-specific recommendations.
- **Quick Case Templates**: Features pre-configured templates (e.g., Flu, Migraine, Allergy) for rapid testing and demonstration of the system's differential diagnosis capabilities.
- **Session Management**: Includes `Regenerate` and `Clear Conversation` tools to manage iterative medical inquiries and ensure privacy between sessions.

#### **3. Visual Identity & Accessibility**

- **Clinical Theme**: Uses a "Medical Green" gradient palette to reduce user anxiety and enhance professional credibility.
- **High-Contrast UI**: Optimized CSS ensures that critical medical text and input fields remain legible and accessible for diverse user groups.

![image-20260101202603943](E:\python_project\KTH_code\ID2223\Lab2\img\interface.png)
