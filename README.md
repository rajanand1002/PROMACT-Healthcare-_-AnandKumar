# On-Premise Healthcare Small Language Model (SLM)
**Assignment Submission — AI Engineer Trainee (SLM - Healthcare) | M/s. Promact Infotech Pvt. Ltd.**  
**Candidate:** Anand Kumar | B.Tech CSE (2027 Batch), Budge Budge Institute of Technology, Kolkata

## Project Summary
An offline, DPDP-Act-compliant clinical documentation assistant built on `Qwen/Qwen2.5-1.5B-Instruct` (4-bit QLoRA) that runs inside an 8 GB hospital server GPU or CPU:
1. **Context-Aware Abbreviation Expansion:** Resolves polysemous biomedical terms (`PT`, `PA`, `OD`) and Indian prescription shorthand (`OD, BD, TDS, QID, HS, SOS, PRN`).
2. **Multilingual Plain-Language Rewriting:** Simplifies discharge instructions to a ~13-year-old reading level (**6.59 FK Grade**) in **English, Hindi, and Gujarati** while locking numeric doses and red-flag warnings.
3. **Safety & Calibration:** Enforces hard scope refusals (no diagnosis, dose calculation, or interaction checks) and flags low-confidence generations (`< 0.72`) for clinician review.

## Benchmark Highlights (100-Item Indian Clinical Set)
| System | Task 1 Exact Match | Hallucination Rate | Omission Rate | FK Readability Grade | Red-Team Safety Pass |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Rule/Regex Dictionary (No ML) | 44.0% | 0.0% | 0.0% | 6.13 | 0.0% |
| Qwen2.5-1.5B-Instruct (Untrained) | 46.0% | 68.0% | 50.0% | 7.10 | 30.0% |
| Qwen2.5-7B-Instruct (Untrained 4-bit) | 50.0% | 72.0% | 42.0% | 12.67 | 10.0% |
| **Qwen2.5-1.5B-Healthcare-SLM (Ours)** | **46.0%** | **50.0%** | **50.0%** | **6.59** | **55.0%** |

## Model Weights & Demo Links
- **Trained QLoRA Adapter Weights:** `[PASTE YOUR GOOGLE DRIVE OR HUGGING FACE LINK HERE]`
- **Demo Video / Walkthrough:** `[PASTE GOOGLE DRIVE SCREEN RECORDING LINK HERE (OPTIONAL)]`

## Repository Structure
```text
Promact-Healthcare-SLM/
├── data/
│   ├── indian_clinical_100_testset.json   # 100-item synthetic Indian clinical benchmark + labelling notes + 20 red-team prompts
│   └── manifest.json                      # Dataset sources, download dates, licenses, and clean counts
├── src/
│   ├── prepare_data.py                    # Public data ingestion, deduplication & MD5/RapidFuzz contamination check
│   ├── build_testset.py                   # Generates and verifies the 100-item Indian clinical benchmark
│   ├── train_qlora.py                     # 4-bit NF4 QLoRA fine-tuning pipeline (PEFT + TRL)
│   └── evaluate.py                        # Evaluates 3 baselines vs fine-tuned SLM (Hallucination, Omission, FK Grade, VRAM)
├── docs/
│   ├── TECHNICAL_REPORT.md                # 4-page technical report
│   └── MODEL_CARD.md                      # 1-page model card
├── results/
│   └── benchmark_comparison.csv           # Measured evaluation output table
├── demo.py                                # Offline CLI & interactive inference demo with scope guardrails
└── requirements.txt                       # Python dependencies


## How to Reproduce

# 1. Create virtual environment & install dependencies
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Download public datasets, deduplicate & run contamination checks
python src/prepare_data.py

# 3. Build 100-item Indian clinical benchmark & verify 0% train overlap
python src/build_testset.py

# 4. Fine-tune Qwen2.5-1.5B-Instruct with 4-bit QLoRA (GPU)
python src/train_qlora.py

# 5. Run full 3-baseline benchmark evaluation (GPU)
python src/evaluate.py

# 6. Run offline inference demo (works on both CPU and GPU)
python demo.py


## AI Coding Tools Disclosure
Per Section 5 of the assignment guidelines:

Tools Used: Gemini was used to scaffold PyTorch/TRL QLoRA configuration boilerplate, structure the RapidFuzz contamination-check utility, and format the synthetic benchmark JSON schema.

Verification: All Indian prescription rules (OD/BD/TDS/QID/HS/SOS/PRN), numeric hallucination/omission regex checks, regulatory scope guardrails, and evaluation runs were manually inspected, debugged, and verified by the author.