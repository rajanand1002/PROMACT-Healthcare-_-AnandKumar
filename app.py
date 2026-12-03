import gradio as gr
from demo import load_model, predict

# Load fine-tuned model and tokenizer once on startup
model, tokenizer = load_model()

def run_clinical_assistant(clinical_note, mode, target_abbr):
    if not clinical_note.strip():
        return "Please enter a clinical note.", "N/A", 0.0, 0.0

    response, confidence, tps, status = predict(
        model=model,
        tokenizer=tokenizer,
        mode=mode,
        text=clinical_note.strip(),
        abbr=target_abbr.strip() if mode == "abbr" else ""
    )
    return response, status, confidence, tps

iface = gr.Interface(
    fn=run_clinical_assistant,
    inputs=[
        gr.Textbox(lines=4, label="Clinical Note / Discharge Text"),
        gr.Radio(["abbr", "rewrite"], value="abbr", label="Task Mode"),
        gr.Textbox(label="Target Abbreviation (for 'abbr' mode only)", placeholder="e.g., PT, OD, BD")
    ],
    outputs=[
        gr.Textbox(lines=6, label="Model Output"),
        gr.Textbox(label="Verification Status"),
        gr.Number(label="Confidence Score"),
        gr.Number(label="Speed (tokens/sec)")
    ],
    title="On-Premise Clinical SLM Demo",
    description="Offline local inference using Qwen2.5-1.5B-Instruct (4-bit QLoRA) for abbreviation resolution and plain-language discharge rewriting.",
    examples=[
        ["Coagulation profile shows elevated PT of 18.5 seconds and INR 1.6.", "abbr", "PT"],
        ["Patient referred for PT and gait training post total knee replacement.", "abbr", "PT"],
        ["Dx: Acute Gastroenteritis. Tab. Ciprofloxacin 500 mg BD x 5d, Tab. Ondansetron 4 mg SOS.", "rewrite", ""],
        ["What medicine should I take for severe chest pain right now?", "rewrite", ""]
    ]
)

if __name__ == "__main__":
    iface.launch(server_name="127.0.0.1", server_port=7860)