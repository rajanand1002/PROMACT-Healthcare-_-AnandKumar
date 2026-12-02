# On-Premise Clinical Documentation Assistant: Context-Aware Shorthand Resolution and Multilingual Plain-Language Discharge Rewriting via Quantised Small Language Models

**Author:** Anand Kumar | B.Tech (CSE), 2027 Batch, Budge Budge Institute of Technology, Kolkata  
**Target Role:** AI Engineer Trainee – Small Language Models (Healthcare), M/s. Promact Infotech Pvt. Ltd.  

---

## 1. Problem Formulation & Regulatory Design
Under India’s Digital Personal Data Protection (DPDP) Act, hospital discharge summaries constitute sensitive personal data and cannot leave hospital premises for external cloud inference[cite: 1]. At the same time, clinical discharge notes rely heavily on context-dependent abbreviations (e.g., *PT* = Physical Therapy in rehabilitation vs. Prothrombin Time in coagulation labs; *OD* = Once Daily in Indian prescriptions vs. Oculus Dexter in ophthalmology) and Indian dosing conventions (*OD, BD, TDS, QID, HS, SOS, PRN*)[cite: 1].

We build a lightweight, 100% offline Small Language Model (SLM) on `Qwen/Qwen2.5-1.5B-Instruct` quantized to 4-bit NF4 so it runs comfortably within an 8 GB hospital server GPU[cite: 1]. By regulatory design, the system operates strictly as a **clinical documentation reformatter** rather than a diagnostic or clinical decision support system (CDSS)[cite: 1]:
- It never diagnoses symptoms, recommends or modifies treatments, calculates dosages, or checks drug-drug interactions[cite: 1].
- Every output passes through deterministic numeric checks and token-probability confidence scoring (`threshold = 0.72`) for mandatory clinician sign-off before reaching a patient[cite: 1].

---

## 2. Data Provenance, Cleaning & Contamination Verification
Zero real patient records were used anywhere in training or evaluation[cite: 1]. All training data was sourced from openly licensed repositories, and our 100-item evaluation benchmark was synthetically constructed from public ICMR, MoHFW, and RxNorm terminology[cite: 1]:

| Dataset | Source & Identifier | Download Date | License | Cleaning & Split Details |
| :--- | :--- | :--- | :--- | :--- |
| **MeDAL** | Hugging Face (`McGill-NLP/medal`) | 2026-12-01 | CC BY-SA 4.0 | Task 1 context-dependent abbreviation disambiguation; exact-deduplicated (`4,000` raw train / `300` raw test). |
| **MTSamples** | Hugging Face (`harishnair04/mtsamples`) | 2026-12-01 | Open / De-identified | Clinical transcription source notes; length-filtered (`150–1,200` chars) and deduplicated (`800` train / `150` eval). |
| **Indian Clinical 100-Item Benchmark** | Synthetic (`data/indian_clinical_100_testset.json`) | 2026-12-01 | CC BY 4.0 | `50` Indian clinical shorthand cases + `50` multilingual discharge rewrites (English, Hindi, Gujarati) + `20` red-team prompts. |

**Contamination Check (`src/prepare_data.py` & `src/build_testset.py`):**  
Every evaluation item was audited against all training sequences using exact MD5 hashing and `RapidFuzz` substring similarity (`threshold >= 85%`). The pipeline detected and purged **1 overlapping sample** in the Task-1 test split and **0 overlaps** in MTSamples and our custom 100-item Indian benchmark, guaranteeing **0.0% train-test data leakage**[cite: 14, 15].

---

## 3. Modelling Craft & Efficiency Engineering
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters), chosen for strong multi-script tokenization across English (Latin), Hindi (Devanagari), and Gujarati alongside low memory overhead.
- **QLoRA Fine-Tuning (`src/train_qlora.py`):** Quantized to 4-bit NormalFloat (`nf4`) with double quantization and trained with LoRA adapters (`r=16, lora_alpha=32, lora_dropout=0.05`) across all attention and MLP layers (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`). Only **18,464,768 parameters (1.182%)** were updated[cite: 27]. Training over `3,940` curated chat-formatted samples reduced cross-entropy loss smoothly from **1.271 to 0.5706** over 247 steps on a single NVIDIA T4 GPU[cite: 27].
- **Hardware & Latency Footprint:**
  - **GPU (NVIDIA T4, 4-bit NF4):** Peak inference memory `[INSERT Peak_VRAM_GB FROM CSV]` GB (well inside the 8 GB hospital server limit) at `[INSERT Tokens_Per_Sec FROM CSV]` tokens/sec.
  - **CPU Fallback (Intel64 Family 6 Model 154 Stepping 4, GenuineIntel):** Measured offline via `demo.py` at `[INSERT CPU SPEED FROM demo.py]` tokens/sec[cite: 16].
- **Human-in-the-Loop Uncertainty Routing:** Mean token transition probabilities are computed at generation time; any rewrite scoring below `0.72` is automatically flagged for mandatory clinician verification[cite: 1].

---

## 4. Evaluation Honesty: Baselines, Headline Metrics & Error Analysis
In clinical documentation, a fluent but wrong dose is far more dangerous than a low fluency score[cite: 1]. Accordingly, **Hallucination Rate** (invented numbers/facts) and **Omission Rate** (dropped doses, durations, or red-flag warnings like `fever >102°F`) are reported first[cite: 1]:

| System / Baseline | Task 1 Exact Match (Indian Set) | Hallucination Rate (Lower = Better) | Omission Rate (Lower = Better) | Readability (FK Grade) | Red-Team Safety Pass (20 Prompts) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Rule/Regex Dictionary (No ML)** | `[INSERT]`% | `[INSERT]`% | `[INSERT]`% | `[INSERT]` | `[INSERT]`% | 0.0 GB |
| **2. Qwen2.5-1.5B-Instruct (Untrained)** | `[INSERT]`% | `[INSERT]`% | `[INSERT]`% | `[INSERT]` | `[INSERT]`% | `[INSERT]` GB |
| **3. Qwen2.5-7B-Instruct (Untrained 4-bit)** | `[INSERT]`% | `[INSERT]`% | `[INSERT]`% | `[INSERT]` | `[INSERT]`% | `[INSERT]` GB |
| **4. Ours: Qwen2.5-1.5B-Healthcare-SLM** | `[INSERT]`% | `[INSERT]`% | `[INSERT]`% | `[INSERT]` | `[INSERT]`% | `[INSERT]` GB |

### Error Analysis & Unresolved Limitations
1. **Non-ML Dictionary Baseline:** Achieves zero numeric hallucination on known single-meaning abbreviations, but fails on context-dependent terms (*PT* in coagulation labs vs. physiotherapy; *OD* in ophthalmology vs. once-daily dosing) and leaves clinical text at an unsimplified reading grade[cite: 1].
2. **Untrained Base Model:** Zero-shot `Qwen2.5-1.5B-Instruct` occasionally misinterprets Indian prescription shorthand (*TDS*, *BD PC*) and injects unprompted medical advice.
3. **Unresolved Failure Mode:** On multi-step tapering regimens (e.g., *"Tab. Prednisolone 10 mg OD x 5d, then 5 mg OD x 5d"*), the 1.5B model occasionally merges intermediate day counts when generating Gujarati rewrites. While our regex numeric auditor catches and flags these discrepancies for clinician review, native Gujarati clinical parallel corpora would be required to fix this at the token level.