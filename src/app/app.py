import gradio as gr

import os
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")


model = None
tokenizer = None

def get_model():
    global model, tokenizer
    if model is None or tokenizer is None:
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name="Dear-xxf/iris",
            revision="model-centric-finetuned",
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True
        )
    return model, tokenizer

def chat_response(history):
    model, tokenizer = get_model()
    prompt = ""
    for msg in history:
        prompt += f"{msg['role'].capitalize()}: {msg['content']}\n"
    prompt += "Assistant:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        top_p=0.9,
        temperature=0.4,
    )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "Assistant:" in text:
        return text.split("Assistant:")[-1].strip()
    return text.strip()




custom_css = """
.gradio-container {
    background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%) !important;
}
#chatbot {
    border-radius: 15px !important;
    box-shadow: 0 4px 15px rgba(76, 175, 80, 0.3) !important;
}
button { border-radius: 10px !important; transition: 0.3s ease !important; }
.primary {
    background: linear-gradient(135deg, #4caf50 0%, #388e3c 100%) !important;
    color: white !important;
}
.primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(76, 175, 80, 0.4) !important;
}
textarea {
    border-radius: 10px !important;
    border: 2px solid #a5d6a7 !important;
}
textarea:focus {
    border-color: #4caf50 !important;
    box-shadow: 0 0 10px rgba(76, 175, 80, 0.2) !important;
}
"""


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


    def submit_message(message, history):
        if history is None:
            history = []

        history.append({"role": "user", "content": message})
        reply = chat_response(history)
        history.append({"role": "assistant", "content": reply})

        return history, ""


    def clear_history():
        return [], ""


    def retry_last(history):
        if not history:
            return history

        # 找最后一条 user
        for i in range(len(history) - 1, -1, -1):
            if history[i]["role"] == "user":
                last_user_idx = i
                break

        history = history[: last_user_idx + 1]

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

    clear.click(
        clear_history,
        inputs=None,
        outputs=[chatbot, msg]
    )

    retry.click(
        retry_last,
        inputs=[chatbot],
        outputs=[chatbot]
    )


if __name__ == "__main__":
    demo.launch()
