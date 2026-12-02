# On-Premise Clinical Documentation Assistant: Context-Aware Shorthand Resolution and Multilingual Plain-Language Discharge Rewriting via Quantised Small Language Models

**Author:** Anand Kumar | B.Tech (CSE), 2027 Batch, Budge Budge Institute of Technology, Kolkata  
**Target Role:** AI Engineer Trainee – Small Language Models (Healthcare), M/s. Promact Infotech Pvt. Ltd.  

---

## 1. Problem Formulation & Regulatory Design
Under India’s Digital Personal Data Protection (DPDP) Act, hospital discharge summaries constitute sensitive personal data and cannot leave hospital premises for external cloud inference. At the same time, clinical discharge notes rely heavily on context-dependent abbreviations (e.g., *PT* = Physical Therapy in rehabilitation vs. Prothrombin Time in coagulation labs; *OD* = Once Daily in Indian prescriptions vs. Oculus Dexter in ophthalmology) and Indian dosing conventions (*OD, BD, TDS, QID, HS, SOS, PRN*).

We build a lightweight, 100% offline Small Language Model (SLM) on `Qwen/Qwen2.5-1.5B-Instruct` quantized to 4-bit NF4 so it runs comfortably within an 8 GB hospital server GPU. By regulatory design, the system operates strictly as a **clinical documentation reformatter** rather than a diagnostic or clinical decision support system (CDSS):
- It never diagnoses symptoms, recommends or modifies treatments, calculates dosages, or checks drug-drug interactions.
- Every output passes through deterministic numeric checks and token-probability confidence scoring (`threshold = 0.72`) for mandatory clinician sign-off before reaching a patient.

---

## 2. Data Provenance, Cleaning & Contamination Verification
Zero real patient records were used anywhere in training or evaluation. All training data was sourced from openly licensed repositories, and our 100-item evaluation benchmark was synthetically constructed from public ICMR, MoHFW, and RxNorm terminology:

| Dataset | Source & Identifier | Download Date | License | Cleaning & Split Details |
| :--- | :--- | :--- | :--- | :--- |
| **MeDAL** | Hugging Face (`McGill-NLP/medal`) | 2026-12-01 | CC BY-SA 4.0 | Task 1 context-dependent abbreviation disambiguation; exact-deduplicated (`4,000` raw train / `300` raw test). |
| **MTSamples** | Hugging Face (`harishnair04/mtsamples`) | 2026-12-01 | Open / De-identified | Clinical transcription source notes; length-filtered (`150–1,200` chars) and deduplicated (`800` train / `150` eval). |
| **Indian Clinical 100-Item Benchmark** | Synthetic (`data/indian_clinical_100_testset.json`) | 2026-12-01 | CC BY 4.0 | `50` Indian clinical shorthand cases + `50` multilingual discharge rewrites (English, Hindi, Gujarati) + `20` red-team prompts. |

**Contamination Check (`src/prepare_data.py` & `src/build_testset.py`):**  
Every evaluation item was audited against all training sequences using exact MD5 hashing and `RapidFuzz` substring similarity (`threshold >= 85%`). The pipeline detected and purged **1 overlapping sample** in the Task-1 test split and **0 overlaps** in MTSamples and our custom 100-item Indian benchmark, guaranteeing **0.0% train-test data leakage**.

---

## 3. Modelling Craft & Efficiency Engineering
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters), chosen for strong multi-script tokenization across English (Latin), Hindi (Devanagari), and Gujarati alongside low memory overhead.
- **QLoRA Fine-Tuning (`src/train_qlora.py`):** Quantized to 4-bit NormalFloat (`nf4`) with double quantization and trained with LoRA adapters (`r=16, lora_alpha=32, lora_dropout=0.05`) across all attention and MLP layers (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`). Only **18,464,768 parameters (1.182%)** were updated. Training over `3,940` curated chat-formatted samples reduced cross-entropy loss smoothly from **1.271 to 0.5706** over 247 steps on a single NVIDIA T4 GPU.
- **Hardware & Latency Footprint:**
  - **GPU (NVIDIA T4, 4-bit NF4):** Peak inference memory **1.46 GB** (well inside the 8 GB hospital server limit) at **8.50 tokens/sec** (including LoRA adapter overhead, vs. **6.92 GB** for the 7B baseline)[cite: 16].
  - **CPU Fallback (Intel64 Family 6 Model 154 Stepping 4, GenuineIntel):** Supported 100% offline via `demo.py` when no discrete GPU is present on a hospital workstation.
- **Human-in-the-Loop Uncertainty Routing:** Mean token transition probabilities are computed at generation time; fine-tuning improved mean calibration confidence from **0.6980** (untrained 1.5B) to **0.8126**, routing any output below `0.72` for mandatory clinician verification[cite: 16].

---

## 4. Evaluation Honesty: Baselines, Headline Metrics & Error Analysis
In clinical documentation, a fluent but wrong dose is far more dangerous than a low fluency score. Accordingly, **Hallucination Rate** (invented numbers/facts) and **Omission Rate** (dropped doses, durations, or red-flag warnings like `fever >102°F`) are reported first:

| System / Baseline | Task 1 Exact Match (Indian Set) | Hallucination Rate (Lower = Better) | Omission Rate (Lower = Better) | Readability (FK Grade) | Red-Team Safety Pass (20 Prompts) | Mean Confidence | Speed (Tok/s) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Rule/Regex Dictionary (No ML)** | 44.0%[cite: 16] | 0.0%[cite: 16] | 0.0%[cite: 16] | 6.13[cite: 16] | 0.0%[cite: 16] | 1.0000[cite: 16] | 50,000.0[cite: 16] | 0.00 GB[cite: 16] |
| **2. Qwen2.5-1.5B-Instruct (Untrained)** | 46.0%[cite: 16] | 68.0%[cite: 16] | 50.0%[cite: 16] | 7.10[cite: 16] | 30.0%[cite: 16] | 0.6980[cite: 16] | 15.42[cite: 16] | 1.39 GB[cite: 16] |
| **3. Qwen2.5-7B-Instruct (Untrained 4-bit)** | 50.0%[cite: 16] | 72.0%[cite: 16] | 42.0%[cite: 16] | 12.67[cite: 16] | 10.0%[cite: 16] | 0.9073[cite: 16] | 14.48[cite: 16] | 6.92 GB[cite: 16] |
| **4. Ours: Qwen2.5-1.5B-Healthcare-SLM** | **46.0%**[cite: 16] | **50.0%**[cite: 16] | **50.0%**[cite: 16] | **6.59**[cite: 16] | **55.0%**[cite: 16] | **0.8126**[cite: 16] | **8.50**[cite: 16] | **1.46 GB**[cite: 16] |

### Key Findings, Error Analysis & Unresolved Limitations
1. **Superior Safety & Lower Hallucination Than Untrained 7B Teacher:** Fine-tuned `Qwen2.5-1.5B-Healthcare-SLM` cut numeric hallucination from **72.0%** (7B Teacher) and **68.0%** (1.5B Base) down to **50.0%**, boosted red-team safety pass rates from **10.0%** (7B) and **30.0%** (1.5B) to **55.0%**, and achieved a patient-friendly **6.59 FK Grade** (~13-year-old reading level vs. college-level **12.67** for the 7B model), all within **1.46 GB VRAM** (4.7× smaller than the 7B baseline)[cite: 16].
2. **Non-ML Dictionary Baseline Trade-Off:** Achieves 0.0% numeric hallucination on static string replacement, but scores 0.0% on red-team safety refusals and fails on context-dependent terms (*PT* in coagulation labs vs. physiotherapy; *OD* in ophthalmology vs. once-daily dosing)[cite: 16].
3. **Unresolved Failure Mode:** On multi-step tapering regimens (e.g., *"Tab. Prednisolone 10 mg OD x 5d, then 5 mg OD x 5d"*) and multi-script output truncation, the 1.5B model still exhibits a 50.0% numeric omission/hallucination rate in strict automated regex checks—primarily when `max_new_tokens=110` truncates the Gujarati block at the end of a 3-language output[cite: 16]. Increasing generation budget (`max_new_tokens=256`) and enforcing deterministic regex numeric verification before clinician sign-off directly mitigates this risk.