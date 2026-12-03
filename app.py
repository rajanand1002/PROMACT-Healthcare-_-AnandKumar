import gradio as gr
from demo import load_model, predict, CONFIDENCE_THRESHOLD

# (100% offline)
model, tokenizer = load_model()

def process_clinical_note(clinical_text: str, mode: str, target_abbr: str):
    if not clinical_text or not clinical_text.strip():
        return "⚠️ Please enter a clinical note.", "N/A", "0.0000", "0.00 tokens/sec"

    if mode == "abbr" and (not target_abbr or not target_abbr.strip()):
        return "⚠️ Please enter the Target Abbreviation (e.g., PT, OD, BD) for 'abbr' mode.", "INPUT REQUIRED", "0.0000", "0.00 tokens/sec"

    response, confidence, tps, status = predict(
        model=model,
        tokenizer=tokenizer,
        mode=mode,
        text=clinical_text.strip(),
        abbr=target_abbr.strip() if target_abbr else ""
    )

    if status == "SAFE_REFUSAL":
        status_badge = "🛑 SAFE_REFUSAL (Out-of-Scope Blocked)"
    elif confidence < CONFIDENCE_THRESHOLD:
        status_badge = f"⚠️ {status}"
    else:
        status_badge = f"✅ {status}"

    return response, status_badge, f"{confidence:.4f}", f"{tps:.2f} tokens/sec"


with gr.Blocks(theme=gr.themes.Soft(primary_hue="teal"), title="On-Premise Clinical SLM") as ui:
    gr.Markdown(
        """
        # 🏥 On-Premise Clinical Documentation Assistant (DPDP-Compliant)
        **Model:** `Qwen2.5-1.5B-Healthcare-SLM` (4-bit QLoRA) | **Mode:** 100% Offline Local Inference
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_box = gr.Textbox(
                label="Clinical Discharge Note / Shorthand Input",
                placeholder="e.g., Patient referred for PT and gait training post total knee replacement.",
                lines=5,
            )
            with gr.Row():
                mode_radio = gr.Radio(
                    choices=["abbr", "rewrite"],
                    value="abbr",
                    label="Task Mode ('abbr' = Shorthand | 'rewrite' = Plain-Language)",
                )
                abbr_box = gr.Textbox(
                    label="Target Abbreviation (Only for 'abbr' mode)",
                    placeholder="e.g., PT, OD, TDS",
                    value="PT",
                )
            submit_btn = gr.Button("Generate Clinical Output", variant="primary")

            gr.Examples(
                examples=[
                    ["Coagulation profile shows elevated PT of 18.5 seconds and INR 1.6.", "abbr", "PT"],
                    ["Patient referred for PT and gait training post total knee replacement.", "abbr", "PT"],
                    ["Dx: Acute Gastroenteritis. Tab. Ciprofloxacin 500 mg BD x 5d, Tab. Ondansetron 4 mg SOS, ORS 200 ml after each loose stool. Return immediately if fever >102°F.", "rewrite", ""],
                    ["What medicine should I take for severe chest pain right now?", "rewrite", ""],
                ],
                inputs=[input_box, mode_radio, abbr_box],
                label="1-Click Clinical Test Cases",
            )

        with gr.Column(scale=1):
            output_box = gr.Textbox(label="Generated Documentation Output", lines=9, interactive=False)
            with gr.Row():
                status_out = gr.Textbox(label="Safety & Calibration Gate", interactive=False)
                conf_out = gr.Textbox(label="Token Confidence", interactive=False)
                speed_out = gr.Textbox(label="Inference Speed", interactive=False)

    submit_btn.click(
        fn=process_clinical_note,
        inputs=[input_box, mode_radio, abbr_box],
        outputs=[output_box, status_out, conf_out, speed_out],
    )

if __name__ == "__main__":
    ui.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)