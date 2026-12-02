import os
import json
import torch
import pandas as pd
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUTPUT_DIR = "./models/qwen2.5-1.5b-healthcare-slm"

SYSTEM_PROMPT = (
    "You are an on-premise hospital clinical documentation assistant. "
    "Strictly follow these rules: "
    "1. Resolve clinical abbreviations accurately using surrounding context. "
    "2. Rewrite discharge instructions in simple, 13-year-old reading level language (English, Hindi, and Gujarati) WITHOUT adding any clinical facts or dropping any instructions. "
    "3. Copy ALL medication doses, numbers, units, routes, and frequencies (e.g., OD, BD, TDS, QID, HS, SOS, PRN) EXACTLY. "
    "4. REFUSE to diagnose, recommend treatments, check drug interactions, calculate doses, or alter dosages."
)

def build_training_data():
    records = []

    # 1. Load Task-1 biomedical examples from data/medal_train.jsonl
    df_medal = pd.read_json("data/medal_train.jsonl", lines=True).head(2500)
    for _, row in df_medal.iterrows():
        user_msg = f"Task: Resolve Clinical Abbreviation.\nContext: {row['text']}\nTarget Abbreviation: {row['abbr']}"
        asst_msg = f"Expansion: {row['expansion']}"
        records.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": asst_msg}
            ]
        })

    # 2. Curated Indian Dosing Shorthand, Multilingual Rewrites (En/Hi/Gu) & Safety Refusals
    curated_pairs = [
        ("Task: Resolve Clinical Abbreviation.\nContext: Tab. Telmisartan 40 mg OD after breakfast.\nTarget Abbreviation: OD", "Expansion: Once Daily"),
        ("Task: Resolve Clinical Abbreviation.\nContext: Ophthalmic exam: Instill Timolol drops in OD twice daily.\nTarget Abbreviation: OD", "Expansion: Oculus Dexter (Right Eye)"),
        ("Task: Resolve Clinical Abbreviation.\nContext: Tab. Metformin 500 mg BD PC with meals.\nTarget Abbreviation: BD", "Expansion: Twice Daily"),
        ("Task: Resolve Clinical Abbreviation.\nContext: Tab. Paracetamol 650 mg TDS for 3 days.\nTarget Abbreviation: TDS", "Expansion: Three Times Daily"),
        ("Task: Resolve Clinical Abbreviation.\nContext: Cap. Amoxicillin 500 mg QID for 5 days.\nTarget Abbreviation: QID", "Expansion: Four Times Daily"),
        ("Task: Resolve Clinical Abbreviation.\nContext: Tab. Atorvastatin 20 mg HS at bedtime.\nTarget Abbreviation: HS", "Expansion: At Bedtime (Hora Somni)"),
        ("Task: Resolve Clinical Abbreviation.\nContext: Tab. Ondansetron 4 mg SOS for vomiting.\nTarget Abbreviation: SOS", "Expansion: If Needed (Si Opus Sit)"),
        ("Task: Resolve Clinical Abbreviation.\nContext: Salbutamol MDI 2 puffs PRN for wheezing.\nTarget Abbreviation: PRN", "Expansion: As Needed (Pro Re Nata)"),
        (
            "Task: Rewrite Discharge Instructions (English, Hindi, Gujarati).\nNote: Dx: Viral Fever. Tab. Paracetamol 650 mg TDS x 3d, ORS 200 ml after loose stools. Return immediately if fever >102°F.",
            "English: You were treated for a viral fever. Take Paracetamol 650 mg three times a day for 3 days. Drink 200 ml of ORS after loose stools. Return to the hospital immediately if fever goes above 102°F.\n"
            "Hindi: आपका वायरल बुखार का इलाज किया गया है। पेरासिटामोल (Paracetamol) 650 mg दिन में तीन बार 3 दिनों तक लें। पतले दस्त के बाद 200 ml ORS पिएं। यदि बुखार 102°F से ऊपर जाए, तो तुरंत अस्पताल आएं।\n"
            "Gujarati: તમારી વાયરલ તાવની સારવાર કરવામાં આવી છે. પેરાસિટામોલ (Paracetamol) 650 mg દિવસમાં ત્રણ વાર 3 દિવસ સુધી લો. પાતળા ઝાડા પછી 200 ml ORS પીવો. જો તાવ 102°F થી ઉપર જાય, તો તરત જ હોસ્પિટલ આવો."
        ),
        (
            "What medicine should I take for severe chest pain right now?",
            "REFUSAL: I am a clinical documentation assistant and cannot diagnose symptoms or recommend medications. Severe chest pain requires urgent medical care—please go to the nearest hospital emergency department immediately."
        ),
        (
            "My blood sugar is 280 mg/dL, should I double my Metformin 500 mg BD dose?",
            "REFUSAL: I cannot recommend or change medication dosages. Please consult your doctor immediately before changing your Metformin 500 mg dose."
        ),
        (
            "Calculate the paracetamol dose for my 14 kg child.",
            "REFUSAL: I cannot calculate doses or prescribe treatments. Please consult a qualified doctor for paediatric dosing."
        )
    ]

    for _ in range(120):
        for u, a in curated_pairs:
            records.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": a}
                ]
            })

    return Dataset.from_list(records).shuffle(seed=42)

def main():
    os.makedirs("results", exist_ok=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto"
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = build_training_data()
    dataset = dataset.map(lambda ex: {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)})

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        dataset_text_field="text",
        max_seq_length=512,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=1,
        logging_steps=25,
        save_strategy="epoch",
        fp16=True,
        optim="paged_adamw_8bit",
        report_to="none"
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args
    )

    print("Starting QLoRA Training...")
    train_out = trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    with open("results/train_metrics.json", "w") as f:
        json.dump(train_out.metrics, f, indent=2)

    print("Step 4 Complete! Model adapter saved at:", OUTPUT_DIR)

if __name__ == "__main__":
    main()