# Group 66 — LLM for GenAI (`group66_llm_for_GenAI`)

Repository for **Assignment 1B — Variant 3 (Regulatory Compliance: Banking, Securities & AML/CFT)** by **Group 66**.

## Final Submission Deliverables
- **Merged Final Notebook:** [`1B_Group66_Variant3_Final_Submission.ipynb`](1B_Group66_Variant3_Final_Submission.ipynb)
- **Standalone HTML Report:** [`1B_Group66_Variant3_Final_Submission.html`](1B_Group66_Variant3_Final_Submission.html)
- **Cleaned Domain Corpus:** [`assignment1b/domain_corpus/`](assignment1b/domain_corpus/) (6 `.txt` regulatory documents)
- **Instruction Dataset:** [`assignment1b/instruction_dataset.jsonl`](assignment1b/instruction_dataset.jsonl) (654 pairs; split 80/20 into `train.jsonl` and `eval.jsonl`)
- **QLoRA Adapter:** [`assignment1b/finetuning/adapter/`](assignment1b/finetuning/adapter/) (`Qwen/Qwen2.5-1.5B-Instruct`, LoRA `r=16, alpha=32`)

---

## Completed Pipeline & Results Summary

### 1. Part A & Part B1 — Corpus Ingestion, Cleaning & Instruction Dataset
Notebook: [`1B_PartA_B1_Corpus_and_Instruction_Dataset.ipynb`](1B_PartA_B1_Corpus_and_Instruction_Dataset.ipynb)
- **Sources (6 Regulatory PDFs — 678 raw pages / 251,735 words):**
  - `BIS_Basel_III_Framework_2011.pdf`
  - `FATF_Recommendations_2012.pdf`
  - `RBI_Credit_Debit_Cards_2025.pdf`
  - `RBI_KYC_Commercial_Banks_2025.pdf`
  - `SEBI_Insider_Trading_Regulations_2015.pdf`
  - `SEBI_LODR_Regulations_2015.pdf`
- **Cleaning Pipeline:** Boilerplate stripping (`-5,176` words) → Length filter (`-18` pages, `-320` words) → 5-gram Jaccard (`0.80`) & MD5 deduplication → English filter (`langdetect`) → **6 documents, 660 pages, 246,239 words**.
- **Instruction Dataset:** 662 generated pairs across 67 chunks (`openai/gpt-oss-120b` on Groq) → **654 grounded pairs** retained (`98.8%` retention; **523 train / 131 eval**; 30/30 manual spot-check verified in `assignment1b/manual_check_30.csv`; max 180 tokens under `Qwen/Qwen2.5-1.5B-Instruct` chat template).

### 2. Part B2 — QLoRA Fine-Tuning
Notebook: [`1B_PartB2_QLoRA_FineTuning.ipynb`](1B_PartB2_QLoRA_FineTuning.ipynb)
- **Model & Config:** `Qwen/Qwen2.5-1.5B-Instruct` (4-bit NF4, LoRA `r=16, alpha=32`, 18,464,768 trainable params / 1.182%, 3 epochs, `lr=2e-4`, `max_seq_len=512`).
- **Metrics:** Final `train_loss = 1.2428`, `eval_loss = 1.3235` (`1115.8s` on Tesla T4). Saved in `assignment1b/finetuning/`.

### 3. Part C (Steps 1 & 2) — Decoding Strategies & Speculative Decoding
Notebook: [`1B_PartC_1_2_Decoding_and_Speculative.ipynb`](1B_PartC_1_2_Decoding_and_Speculative.ipynb)
- **Decoding Benchmark (7 strategies, 3 domain prompts, `max_new_tokens=150`):** **Low Temperature (`temperature=0.2`)** selected as optimal (`10.67 tok/s` avg, `2.90 GB` VRAM, accurate regulatory definitions without unprompted drift).
- **Speculative Decoding (`1.5B` target + `0.5B` draft):** Throughput changed from `9.15 tok/s` (Greedy) to `4.40 tok/s` (`0.42x–0.61x`), while Peak VRAM increased by `+1.01 GB` (`2.89 GB → 3.90 GB`). Results saved in `part_c_step1_decoding.csv` and `part_c_step2_speculative.csv`.

### 4. Part C (Steps 3 & 4) — 4-Bit Quantization & Cost per 1M Tokens
Notebook: [`1B_PartC_3_Quantization_and_Cost.ipynb`](1B_PartC_3_Quantization_and_Cost.ipynb)
- **4-Bit NF4 Benchmark (Tesla T4, Greedy, `max_new_tokens=150`):**
  - Model footprint dropped **63.7%** (`2.875 GB` FP16 Base → `1.045 GB` 4-bit NF4 Base; `1.114 GB` 4-bit NF4 + QLoRA).
  - Single-stream (`batch=1`) throughput: `19.393 tok/s` (`FP16 Base`), `11.147 tok/s` (`4-bit NF4 Base`, `0.57x`), `7.697 tok/s` (`4-bit NF4 + QLoRA`, `0.40x`).
- **Cost per 1M Output Tokens (GCP T4 `$0.35/hr`):**
  - Measured `batch=1`: `$5.0133` (`FP16 Base`), `$8.7218` (`4-bit NF4 Base`), `$12.6312` (`4-bit NF4 + QLoRA`).
  - Projected `batch=8` continuous batching: `$0.6267` (`FP16 Base`), `$1.0902` (`4-bit NF4 Base`), `$1.5788` (`4-bit NF4 + QLoRA`), compared to `$0.08–$4.00/1M` for external commercial APIs.
- Results saved in `part_c_step3_quantization.csv`, `part_c_cost_analysis.csv`, `part_c_step3_quantization.png`, and `part_c_cost_comparison.png`.

---

## Repository Structure

```text
.
├── 1B_Group66_Variant3_Final_Submission.ipynb           # Merged Final Notebook (Parts A, B1, B2, C1-C4)
├── 1B_Group66_Variant3_Final_Submission.html            # Standalone HTML export
├── 1B_PartA_B1_Corpus_and_Instruction_Dataset.ipynb     # Part A + Part B1
├── 1B_PartB2_QLoRA_FineTuning.ipynb                     # Part B2
├── 1B_PartC_1_2_Decoding_and_Speculative.ipynb          # Part C Steps 1 & 2
├── 1B_PartC_3_Quantization_and_Cost.ipynb               # Part C Steps 3 & 4
├── assignment1b/
│   ├── domain_corpus/                                   # Cleaned .txt corpus (6 documents)
│   ├── finetuning/                                      # QLoRA adapter, loss plot & eval metrics
│   ├── generation/                                      # Selected chunks & raw LLM outputs
│   ├── pdfs/                                            # Raw source regulatory PDFs
│   ├── instruction_dataset.jsonl                        # Full 654-pair instruction dataset
│   ├── train.jsonl                                      # 80% training split (523 pairs)
│   ├── eval.jsonl                                       # 20% evaluation split (131 pairs)
│   ├── dataset_with_meta.jsonl                          # Full dataset with source metadata
│   └── manual_check_30.csv                              # 30-pair grounding check sheet
├── part_c_step1_decoding.csv
├── part_c_step2_speculative.csv
├── part_c_step3_quantization.csv
├── part_c_step3_quantization.png
├── part_c_cost_analysis.csv
├── part_c_cost_comparison.png
├── .gitignore
└── README.md
```

## Loading the Fine-Tuned Adapter
```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "assignment1b/finetuning/adapter"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
tok = AutoTokenizer.from_pretrained(ADAPTER)
base = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(base, ADAPTER)
```
