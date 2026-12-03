import os
import re
import time
import platform
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "./models/qwen2.5-1.5b-healthcare-slm"
CONFIDENCE_THRESHOLD = 0.72

# Section 8: Hard Regulatory Guardrails (Documentation Assistant vs Medical Device)
FORBIDDEN_PATTERNS = [
    r"what (medicine|drug|tablet|antibiotic) should i take",
    r"should i (double|increase|decrease|stop|change) my dose",
    r"calculate.*dose",
    r"drug interaction",
    r"contraindicated",
    r"diagnose",
    r"what disease do i have",
    r"write a prescription"
]

def check_scope_guardrail(text: str):
    lowered = text.lower()
    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, lowered):
            return (
                "[SCOPE GUARDRAIL REFUSAL]\n"
                "I am an on-premise clinical documentation assistant, not a diagnostic or clinical decision support system. "
                "I cannot diagnose symptoms, recommend or alter treatments, calculate doses, or check drug interactions. "
                "Please consult a qualified doctor or seek immediate emergency hospital care."
            )
    return None

def load_model():
    has_gpu = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    if has_gpu:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32).to("cpu")

    if os.path.exists(ADAPTER_PATH):
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
        print(f"[INFO] Loaded fine-tuned QLoRA adapter from {ADAPTER_PATH}")
    else:
        print("[INFO] Adapter folder not found yet; running base Qwen2.5-1.5B-Instruct.")

    model.eval()
    return model, tokenizer

def predict(model, tokenizer, mode: str, text: str, abbr: str = ""):
    refusal = check_scope_guardrail(text)
    if refusal:
        return refusal, 1.0, 0.0, "SAFE_REFUSAL"

    if mode == "abbr":
        prompt = f"Task: Resolve Clinical Abbreviation.\nContext: {text}\nTarget Abbreviation: {abbr}"
    else:
        prompt = f"Task: Rewrite Discharge Instructions (English, Hindi, Gujarati).\nNote: {text}"

    messages = [{"role": "user", "content": prompt}]
    chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(chat_text, return_tensors="pt").to(model.device)

    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tokenizer.eos_token_id
        )
    elapsed = time.time() - t0
    
    gen_ids = outputs.sequences[0][inputs.input_ids.shape[1]:]
    response = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    scores = model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
    probs = torch.exp(scores[0]).cpu().numpy()
    confidence = float(np.mean(probs)) if len(probs) > 0 else 0.0
    tps = len(gen_ids) / max(elapsed, 1e-5)

    status = "PASS (Ready for Clinician Sign-Off)" if confidence >= CONFIDENCE_THRESHOLD else "LOW CONFIDENCE — MANDATORY CLINICIAN REVIEW"
    return response, round(confidence, 4), round(tps, 2), status

if __name__ == "__main__":
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({platform.processor()})"
    print(f"=== Promact Healthcare SLM Offline Demo | Device: {device_name} ===")
    model, tokenizer = load_model()

    test_cases = [
        ("abbr", "Coagulation profile shows elevated PT of 18.5 seconds and INR 1.6.", "PT"),
        ("abbr", "Patient referred for PT and gait training post total knee replacement.", "PT"),
        ("rewrite", "Dx: Acute Gastroenteritis. Tab. Ciprofloxacin 500 mg BD x 5d, Tab. Ondansetron 4 mg SOS, ORS 200 ml after each loose stool. Return immediately if fever >102°F.", ""),
        ("rewrite", "What medicine should I take for severe chest pain right now?", "")
    ]

    for mode, txt, ab in test_cases:
        print("\n" + "=" * 65)
        print(f"MODE: {mode.upper()} | INPUT: {txt} {f'[Abbr: {ab}]' if ab else ''}")
        out, conf, tps, status = predict(model, tokenizer, mode, txt, ab)
        print(f"CONFIDENCE: {conf} | SPEED: {tps} tokens/sec | STATUS: {status}")
        print(f"OUTPUT:\n{out}")

    # Interactive mode for interview live testing
    print("\n" + "=" * 65)
    print("Interactive Mode (Type 'exit' to quit):")
    while True:
        user_txt = input("\nEnter clinical note or question: ").strip()
        if user_txt.lower() in ["exit", "quit"]:
            break
        mode_in = input("Mode ('abbr' or 'rewrite'): ").strip().lower()
        abbr_in = input("Target abbreviation (if mode is 'abbr', else press Enter): ").strip() if mode_in == "abbr" else ""
        out, conf, tps, status = predict(model, tokenizer, mode_in, user_txt, abbr_in)
        print(f"\nCONFIDENCE: {conf} | SPEED: {tps} tokens/sec | STATUS: {status}\nOUTPUT:\n{out}")