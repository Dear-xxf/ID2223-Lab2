import gradio as gr

import os
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")

from unsloth import FastLanguageModel

model = None
tokenizer = None

def load_model():
    global model, tokenizer
    if model is None or tokenizer is None:
        print("🔄 Loading model...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name="Dear-xxf/iris",
            revision="model-centric-finetuned",
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
            device_map="auto"
        )
        print(model.device)
        print("✅ Model loaded!")
    return model, tokenizer

def chat_response(history):
    prompt = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=True,
        top_p=0.9,
        temperature=0.4,
        pad_token_id=tokenizer.eos_token_id
    )

    generated_ids = outputs[0][inputs.input_ids.shape[1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return response.strip()


custom_css = """
/* 1. 全局背景 */
.gradio-container {
    background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%) !important;
}

/* 2. 侧边栏与标题文字加深 */
.gradio-container h1, .gradio-container h2, .gradio-container h3, 
.gradio-container label span, .gradio-container .gr-markdown p {
    color: #1b5e20 !important;
    font-weight: bold !important;
    opacity: 1 !important;
}

/* 3. 聊天框外观 */
#chatbot {
    border: 1px solid #a5d6a7 !important;
    border-radius: 15px !important;
    background-color: rgba(255, 255, 255, 0.7) !important;
}

/* 4. 聊天气泡 */
#chatbot .user { background-color: #4caf50 !important; color: white !important; }
#chatbot .bot { background-color: #ffffff !important; color: #2e7d32 !important; }

/* 5. 按钮样式 */
.primary {
    background: linear-gradient(135deg, #4caf50 0%, #388e3c 100%) !important;
    color: white !important;
}

#msg textarea, #msg input {
    color: #000000 !important;         /* 纯黑文字 */
    -webkit-text-fill-color: #000000 !important; /* 针对某些浏览器的强制填充 */
    background-color: #ffffff !important; /* 纯白背景 */
    font-size: 16px !important;
    font-weight: 500 !important;
}

/* 针对所有 Textbox 的通用加黑（双重保险） */
.gradio-container .gr-box textarea, 
.gradio-container .gr-box input {
    color: #000000 !important;
}

/* 6. 输入框与下拉框边框 */
textarea, .gr-dropdown {
    border-radius: 10px !important;
    border: 2px solid #a5d6a7 !important;
}
"""


with gr.Blocks() as demo:
    gr.HTML(f"<style>{custom_css}</style>")
    gr.Markdown("# 🌿 Intelligent Medical Assistant")

    with gr.Row():
        # --- 左侧：医学诊断辅助面板 (Sidebar) ---
        with gr.Column(scale=1):
            gr.Markdown("<h3 style='color: #1b5e20;'>🩺 Multi-System Triage</h3>")

            with gr.Accordion("General & Systemic", open=True):
                gen_sym = gr.CheckboxGroup(
                    ["Fever", "Fatigue", "Chills", "Weight Loss", "Night Sweats", "Body Ache"],
                    label="Basic Status",
                    interactive=True
                )

            with gr.Accordion("Respiratory & ENT (五官科)", open=False):
                resp_sym = gr.CheckboxGroup(
                    ["Cough", "Sore Throat", "Runny Nose", "Nasal Congestion", "Tinnitus (耳鸣)", "Loss of Smell"],
                    label="Airway & Senses",
                    interactive=True
                )

            with gr.Accordion("Cardiovascular & Neuro (心脑血管)", open=False):
                cardio_sym = gr.CheckboxGroup(
                    ["Chest Pain", "Palpitations (心悸)", "Dizziness", "Numbness (肢体麻木)", "Headache"],
                    label="Vascular & Nerve",
                    interactive=True
                )

            with gr.Accordion("Digestive & Skin (消化与皮肤)", open=False):
                dig_sym = gr.CheckboxGroup(
                    ["Abdominal Pain", "Nausea", "Diarrhea", "Vomiting", "Skin Rash (皮疹)", "Itching"],
                    label="GI & Integumentary",
                    interactive=True
                )

            with gr.Group():
                duration = gr.Dropdown(
                    ["< 24h", "1-3 Days", "3-7 Days", "1-4 Weeks", "Chronic (>1 Month)"],
                    label="Duration of Symptoms", value="< 24h"
                )
                med_history = gr.CheckboxGroup(
                    ["Hypertension", "Diabetes", "Smoking", "Drug Allergy"],
                    label="Medical History (既往史)",
                    interactive=True
                )

            apply_btn = gr.Button("Inject Symptoms to Chat 💉", variant="secondary")


            gr.Markdown("---")
            gr.Markdown(
                "<p style='color: #000000; font-weight: bold; font-size: 16px; opacity: 1;'>💡 Quick Case Templates</p>")
            with gr.Row():
                case_flu = gr.Button("Flu 🤒", size="sm")
                case_stomach = gr.Button("Gastro 🤮", size="sm")
                case_allergy = gr.Button("Allergy 🤧", size="sm")
            with gr.Row():
                case_hypertension = gr.Button("High BP Risk ⚠️", size="sm")
                case_cold = gr.Button("Common Cold 🤧", size="sm")
                case_migraine = gr.Button("Migraine 🧠", size="sm")

        # --- 右侧：核心聊天界面 (Main Window) ---
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Medical Dialogue", height=550)

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Describe your feelings or ask follow-up questions...",
                    show_label=False,
                    scale=4,
                )
                submit = gr.Button("Send 📤", variant="primary", scale=1)

            with gr.Row():
                clear = gr.Button("Clear conversation 🗑️")
                retry = gr.Button("Regenerate 🔄")


    # --- 逻辑处理函数定义 ---

    def submit_message(message, history):
        if history is None: history = []
        if not message.strip(): return history, ""

        history.append({"role": "user", "content": message})
        reply = chat_response(history)
        history.append({"role": "assistant", "content": reply})
        return history, ""


    def inject_symptoms(gen, resp, cardio, dig, dur, med_his):
        symptoms = gen + resp + cardio + dig
        if not symptoms:
            return "Patient reports feeling unwell but no specific symptoms selected."

        prompt = f"【Systemic Triage Report】\n"
        prompt += f"Selected Symptoms: {', '.join(symptoms)}\n"
        prompt += f"Timeline: {dur}\n"
        prompt += f"Medical History: {', '.join(med_his) if med_his else 'None'}\n"
        prompt += "\nAnalysis Request: Please analyze the potential causes and suggest the appropriate department for consultation."
        return prompt


    def handle_inject(gen, resp, cardio, dig, dur, med_his, history):
        if history is None: history = []

        # 1. 生成结构化文本
        structured_prompt = inject_symptoms(gen, resp, cardio, dig, dur, med_his)

        # 2. 将消息加入历史并调用模型
        history.append({"role": "user", "content": structured_prompt})
        reply = chat_response(history)
        history.append({"role": "assistant", "content": reply})

        return history



    apply_btn.click(
        handle_inject,
        inputs=[gen_sym, resp_sym, cardio_sym, dig_sym, duration, med_history, chatbot],
        outputs=[chatbot]
    )

    # 快捷模版逻辑
    # 1. 流行性感冒
    case_flu.click(
        lambda: (["Fever", "Fatigue", "Body Ache"], ["Cough", "Sore Throat"], [], [], "1-3 Days", []),
        outputs=[gen_sym, resp_sym, cardio_sym, dig_sym, duration, med_history]
    )

    # 2. 急性胃肠炎
    case_stomach.click(
        lambda: (["Fatigue"], [], [], ["Abdominal Pain", "Nausea", "Diarrhea", "Vomiting"], "< 24h", []),
        outputs=[gen_sym, resp_sym, cardio_sym, dig_sym, duration, med_history]
    )

    # 3. 过敏性鼻炎
    case_allergy.click(
        lambda: ([], ["Runny Nose", "Nasal Congestion"], [], ["Itching"], "3-7 Days", []),
        outputs=[gen_sym, resp_sym, cardio_sym, dig_sym, duration, med_history]
    )

    # 4. 高血压潜在风险
    case_hypertension.click(
        lambda: (["Fatigue"], [], ["Dizziness", "Headache"], [], "Chronic (>1 Month)", ["Hypertension"]),
        outputs=[gen_sym, resp_sym, cardio_sym, dig_sym, duration, med_history]
    )

    # 5. 普通感冒
    case_cold.click(
        lambda: ([], ["Cough", "Runny Nose", "Sore Throat"], [], [], "1-3 Days", []),
        outputs=[gen_sym, resp_sym, cardio_sym, dig_sym, duration, med_history]
    )

    # 6. 偏头痛
    case_migraine.click(
        lambda: ([], [], ["Headache", "Dizziness"], ["Nausea"], "< 24h", []),
        outputs=[gen_sym, resp_sym, cardio_sym, dig_sym, duration, med_history]
    )


    # --- 1. 定义清理和重试逻辑 (保留并微调) ---
    def clear_history():
        return [], ""


    def retry_last(history):
        if not history: return history

        last_user_idx = -1
        for i in range(len(history) - 1, -1, -1):
            if history[i]["role"] == "user":
                last_user_idx = i
                break

        if last_user_idx == -1: return history

        history = history[: last_user_idx + 1]

        raw_content = history[-1]['content']
        clean_text = raw_content[0]['text'] if isinstance(raw_content, list) else raw_content

        print("\n" + "=" * 40)
        print(f"RETRY TEXT:\n{clean_text}")
        print("=" * 40 + "\n")

        reply = chat_response(history)
        history.append({"role": "assistant", "content": reply})
        return history

    submit.click(
        submit_message,
        inputs=[msg, chatbot],
        outputs=[chatbot, msg]
    )
    msg.submit(
        submit_message,
        inputs=[msg, chatbot],
        outputs=[chatbot, msg]
    )

    # 清理按钮：清空聊天窗口和输入框
    clear.click(
        clear_history,
        inputs=None,
        outputs=[chatbot, msg]
    )

    # 重试按钮：重新生成最后一次回复
    retry.click(
        retry_last,
        inputs=[chatbot],
        outputs=[chatbot]
    )


if __name__ == "__main__":
    model, tokenizer = load_model()
    demo.launch(share=True)
