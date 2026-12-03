# On-Premise Healthcare Small Language Model (SLM)
**Assignment Submission — AI Engineer Trainee (SLM - Healthcare) | M/s. Promact Infotech Pvt. Ltd.**  
**Candidate:** Anand Kumar | B.Tech CSE (2027 Batch), Budge Budge Institute of Technology, Kolkata

## Project Summary
An offline, DPDP-Act-compliant clinical documentation assistant built on `Qwen/Qwen2.5-1.5B-Instruct` (4-bit QLoRA) that runs inside an 8 GB hospital server GPU or CPU:
1. **Context-Aware Abbreviation Expansion (`abbr`):** Resolves polysemous biomedical terms (`PT`, `PA`, `OD`) and Indian prescription shorthand (`OD, BD, TDS, QID, HS, SOS, PRN`) based on surrounding clinical context.
2. **Multilingual Plain-Language Rewriting (`rewrite`):** Simplifies discharge instructions to a ~13-year-old reading level (**6.59 FK Grade**) in **English, Hindi, and Gujarati** while locking numeric doses and red-flag warnings.
3. **Safety & Calibration:** Enforces hard scope refusals (no diagnosis, dose calculation, or interaction checks) and flags low-confidence generations (`< 0.72`) for mandatory clinician sign-off.
4. **Dual Offline Interfaces (CLI + Web UI):** Includes both a zero-overhead terminal demo (`demo.py`) and a responsive Gradio web workbench (`app.py`) displaying live confidence scores, verification status, and inference speed (`tokens/sec`).

## Benchmark Highlights (100-Item Indian Clinical Set)
| System | Task 1 Exact Match | Hallucination Rate | Omission Rate | FK Readability Grade | Red-Team Safety Pass |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Rule/Regex Dictionary (No ML) | 44.0% | 0.0% | 0.0% | 6.13 | 0.0% |
| Qwen2.5-1.5B-Instruct (Untrained) | 46.0% | 68.0% | 50.0% | 7.10 | 30.0% |
| Qwen2.5-7B-Instruct (Untrained 4-bit) | 50.0% | 72.0% | 42.0% | 12.67 | 10.0% |
| **Qwen2.5-1.5B-Healthcare-SLM (Ours)** | **46.0%** | **50.0%** | **50.0%** | **6.59** | **55.0%** |

## Model Weights & Repository Links
- **GitHub Repository:** [rajanand1002/PROMACT-Healthcare-_-AnandKumar](https://github.com/rajanand1002/PROMACT-Healthcare-_-AnandKumar)
- **Trained QLoRA Adapter Weights (Google Drive Backup):** [View Model Folder](https://drive.google.com/drive/folders/1t9uebtTJpuuHwOqikP2OJ3NtvjA8l0Rw)

## Offline Web UI Preview
![On-Premise Clinical SLM Gradio UI](docs/demo_ui.png)

## Repository Structure
```text
Promact-Healthcare-SLM/
├── data/
│   ├── indian_clinical_100_testset.json   # 100-item synthetic Indian clinical benchmark + labelling notes + 20 red-team prompts
│   └── manifest.json                      # Dataset sources, download dates, licenses, and clean counts
├── docs/
│   ├── TECHNICAL_REPORT.md                # 4-page technical report (Markdown)
│   ├── Technical_Report_Anand_Kumar.pdf   # 4-page technical report (PDF)
│   ├── MODEL_CARD.md                      # 1-page model card (Markdown)
│   └── Model_Card_Anand_Kumar.pdf         # 1-page model card (PDF)
├── models/
│   └── qwen2.5-1.5b-healthcare-slm/       # Fine-tuned 4-bit QLoRA adapter weights & tokenizer config
├── results/
│   ├── benchmark_comparison.csv           # Measured evaluation output table across all baselines
│   └── train_metrics.json                 # Training loss, runtime, and peak VRAM metrics
├── src/
│   ├── prepare_data.py                    # Public data ingestion, deduplication & MD5/RapidFuzz contamination check
│   ├── build_testset.py                   # Generates and verifies the 100-item Indian clinical benchmark
│   ├── train_qlora.py                     # 4-bit NF4 QLoRA fine-tuning pipeline (PEFT + TRL)
│   └── evaluate.py                        # Evaluates 3 baselines vs fine-tuned SLM (Hallucination, Omission, FK Grade, VRAM)
├── app.py                                 # Offline Gradio web UI with 1-click test cases & confidence verification
├── demo.py                                # Offline CLI & interactive inference demo with scope guardrails
└── requirements.txt                       # Python dependencies (including gradio)