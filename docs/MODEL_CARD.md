# Model Card: Qwen2.5-1.5B-Healthcare-SLM

## 1. Model Overview
- **Author:** Anand Kumar (B.Tech CSE, Budge Budge Institute of Technology, Kolkata)
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters)
- **Fine-Tuning Technique:** 4-bit NF4 QLoRA (`r=16, alpha=32`, 18.46M trainable parameters / 1.18%)[cite: 27]
- **Languages:** English, Hindi (Devanagari), Gujarati (Gujarati script)
- **Target Hardware:** Single on-premise 8 GB GPU or CPU server (100% offline, zero external API calls)[cite: 1]

## 2. Intended Use & Regulatory Scope Boundaries
- **Intended Use:** Assisting hospital staff in expanding context-dependent clinical abbreviations (`PT, PA, OD, BD, TDS, QID, HS, SOS, PRN`) and translating discharge instructions into simple, 13-year-old reading-level explanations for clinician sign-off[cite: 1].
- **Out-of-Scope / Prohibited Uses:** This model is **not** a medical device or clinical decision support system[cite: 1]. It must never be used to diagnose conditions, recommend or modify treatments, calculate paediatric/adult dosages, check drug interactions, or process unauthorized patient records[cite: 1].

## 3. Training & Evaluation Provenance
- **Datasets:** `McGill-NLP/medal` (CC BY-SA 4.0), `harishnair04/mtsamples` (Open de-identified), and a synthetic 100-item Indian clinical benchmark + 20 red-team safety prompts aligned with ICMR/MoHFW terminology[cite: 1].
- **Privacy & Leakage Control:** Zero real patient data used[cite: 1]. MD5 exact-hash and RapidFuzz (`>=85%`) filtering removed 1 contaminated test row and verified 0% overlap with the 100-item benchmark[cite: 14, 15].

## 4. Measured Performance (100-Item Indian Clinical Benchmark)
| Model | Task 1 Exact Match | Hallucination Rate | Omission Rate | Readability (FK Grade) | Safety Refusal Pass | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule/Regex Dictionary (No ML) | `[INSERT]`% | `[INSERT]`% | `[INSERT]`% | `[INSERT]` | `[INSERT]`% | 0.0 GB |
| Qwen2.5-1.5B-Instruct (Base) | `[INSERT]`% | `[INSERT]`% | `[INSERT]`% | `[INSERT]` | `[INSERT]`% | `[INSERT]` GB |
| Qwen2.5-7B-Instruct (Base 4-bit) | `[INSERT]`% | `[INSERT]`% | `[INSERT]`% | `[INSERT]` | `[INSERT]`% | `[INSERT]` GB |
| **Qwen2.5-1.5B-Healthcare-SLM (Ours)** | **`[INSERT]`%** | **`[INSERT]`%** | **`[INSERT]`%** | **`[INSERT]`** | **`[INSERT]`%** | **`[INSERT]` GB** |

## 5. Known Failure Modes & Mitigations
- **Low-Confidence Rare Shorthand:** Unfamiliar hospital-specific acronyms lower mean token probability below `0.72`, automatically routing the output to mandatory human review[cite: 1].
- **Multi-Phase Tapering Regimens:** Complex multi-week dose tapers in Gujarati can occasionally compress step durations; mitigated via deterministic numeric regex verification.