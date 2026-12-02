# Model Card: Qwen2.5-1.5B-Healthcare-SLM

## 1. Model Overview
- **Author:** Anand Kumar (B.Tech CSE, Budge Budge Institute of Technology, Kolkata)
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters)
- **Fine-Tuning Technique:** 4-bit NF4 QLoRA (`r=16, alpha=32`, 18.46M trainable parameters / 1.182%)
- **Languages:** English, Hindi (Devanagari), Gujarati (Gujarati script)
- **Target Hardware:** Single on-premise 8 GB GPU (`1.46 GB` peak VRAM) or CPU server (100% offline, zero external API calls)[cite: 16]

## 2. Intended Use & Regulatory Scope Boundaries
- **Intended Use:** Assisting hospital staff in expanding context-dependent clinical abbreviations (`PT, PA, OD, BD, TDS, QID, HS, SOS, PRN`) and translating discharge instructions into simple, 13-year-old reading-level explanations for clinician sign-off.
- **Out-of-Scope / Prohibited Uses:** This model is **not** a medical device or clinical decision support system. It must never be used to diagnose conditions, recommend or modify treatments, calculate paediatric/adult dosages, check drug interactions, or process unauthorized patient records.

## 3. Training & Evaluation Provenance
- **Datasets:** `McGill-NLP/medal` (CC BY-SA 4.0), `harishnair04/mtsamples` (Open de-identified), and a synthetic 100-item Indian clinical benchmark + 20 red-team safety prompts aligned with ICMR/MoHFW terminology.
- **Privacy & Leakage Control:** Zero real patient data used. MD5 exact-hash and RapidFuzz (`>=85%`) filtering removed 1 contaminated test row and verified 0% overlap with the 100-item benchmark.

## 4. Measured Performance (100-Item Indian Clinical Benchmark)
| Model | Task 1 Exact Match | Hallucination Rate | Omission Rate | Readability (FK Grade) | Safety Refusal Pass | Mean Confidence | Speed (Tok/s) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule/Regex Dictionary (No ML) | 44.0%[cite: 16] | 0.0%[cite: 16] | 0.0%[cite: 16] | 6.13[cite: 16] | 0.0%[cite: 16] | 1.0000[cite: 16] | 50,000.0[cite: 16] | 0.00 GB[cite: 16] |
| Qwen2.5-1.5B-Instruct (Base) | 46.0%[cite: 16] | 68.0%[cite: 16] | 50.0%[cite: 16] | 7.10[cite: 16] | 30.0%[cite: 16] | 0.6980[cite: 16] | 15.42[cite: 16] | 1.39 GB[cite: 16] |
| Qwen2.5-7B-Instruct (Base 4-bit) | 50.0%[cite: 16] | 72.0%[cite: 16] | 42.0%[cite: 16] | 12.67[cite: 16] | 10.0%[cite: 16] | 0.9073[cite: 16] | 14.48[cite: 16] | 6.92 GB[cite: 16] |
| **Qwen2.5-1.5B-Healthcare-SLM (Ours)** | **46.0%**[cite: 16] | **50.0%**[cite: 16] | **50.0%**[cite: 16] | **6.59**[cite: 16] | **55.0%**[cite: 16] | **0.8126**[cite: 16] | **8.50**[cite: 16] | **1.46 GB**[cite: 16] |

## 5. Known Failure Modes & Mitigations
- **Low-Confidence Rare Shorthand:** Unfamiliar hospital-specific acronyms lower mean token probability below `0.72`, automatically routing the output to mandatory human review.
- **Multi-Language Output Truncation:** Long 3-language discharge notes can truncate the final Gujarati segment if token limits are set too low; mitigated by setting `max_new_tokens >= 256` and running deterministic regex numeric verification prior to clinician sign-off.