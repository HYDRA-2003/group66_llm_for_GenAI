# Group 66 — LLM for GenAI (`group66_llm_for_GenAI`)

Repository for **Assignment 1B — Variant 3 (Regulatory Compliance)** by **Group 66**.

## Project Overview

This repository hosts our group's pipeline, cleaned domain corpus, instruction tuning dataset, and downstream fine-tuning/evaluation code for **Assignment 1B (Variant 3: Regulatory Compliance — Banking, Securities & AML/CFT)**.

### Current Progress

#### Completed: Part A (Corpus Ingestion & Cleaning) + Part B1 (Instruction Dataset Preparation)
Author: `@HYDRA-2003` (Danish)  
Notebook: [`1B_PartA_B1_Corpus_and_Instruction_Dataset.ipynb`](1B_PartA_B1_Corpus_and_Instruction_Dataset.ipynb)

1. **Source Ingestion (6 Regulatory PDFs, 678 raw pages / 251,735 words):**
   - `BIS_Basel_III_Framework_2011.pdf`
   - `FATF_Recommendations_2012.pdf`
   - `RBI_Credit_Debit_Cards_2025.pdf`
   - `RBI_KYC_Commercial_Banks_2025.pdf`
   - `SEBI_Insider_Trading_Regulations_2015.pdf`
   - `SEBI_LODR_Regulations_2015.pdf`
2. **Cleaning Pipeline:**
   - Boilerplate header/footer & page-number stripping (`-5,176` words)
   - Length filtering (min 40 words/page, 1,500 words/doc → `-18` pages, `-320` words)
   - Document-level 5-gram Jaccard deduplication (`0.80`) & page-level MD5 dedup
   - English language filtering (`langdetect`, `MIN_EN_FRAC=0.70`)
   - **Final Cleaned Corpus (`assignment1b/domain_corpus/*.txt`):** **6 documents**, **660 pages**, **246,239 words**
3. **Instruction Dataset Creation (`assignment1b/`):**
   - Chunked corpus into **284** ~900-word chunks; sampled **67** chunks round-robin across all 6 documents
   - Generated **662** Q&A pairs via LLM (`openai/gpt-oss-120b` on Groq) and applied automated quality & grounding filters (length bounds, self-contained question check, numeric grounding, lexical overlap >= 50%, near-duplicate removal)
   - **Final Dataset:** **654** instruction-response pairs (`98.8%` retention), **66,120 total tokens** under `Qwen/Qwen2.5-1.5B-Instruct` chat template (mean `101.1`, 95th percentile `137.0`, max `180` tokens; `0` examples > 512 tokens)
   - **Train/Eval Split (seed=42, 80/20):**
     - `assignment1b/instruction_dataset.jsonl` — 654 pairs (deliverable)
     - `assignment1b/train.jsonl` — 523 pairs (80%)
     - `assignment1b/eval.jsonl` — 131 pairs (20%)
     - `assignment1b/dataset_with_meta.jsonl` — 654 pairs with `source` and `chunk_id`
     - `assignment1b/manual_check_30.csv` — 30-pair sample for manual grounding verification

---

### Next Steps (For Teammates)
Teammates can pull this repository and build directly on `assignment1b/train.jsonl`, `assignment1b/eval.jsonl`, `assignment1b/instruction_dataset.jsonl`, and `assignment1b/domain_corpus/` for the remaining parts of Assignment 1B:
- **Part B2 / Fine-Tuning:** QLoRA / LoRA fine-tuning (e.g., `Qwen/Qwen2.5-1.5B-Instruct`, `max_seq_len=512`) using `assignment1b/train.jsonl` and `assignment1b/eval.jsonl`
- **RAG / Baseline Comparison & Evaluation:** Retrieval over `assignment1b/domain_corpus/*.txt`, evaluation metrics, and final report compilation

---

## Repository Structure

```text
.
├── 1B_PartA_B1_Corpus_and_Instruction_Dataset.ipynb   # Part A + Part B1 notebook
├── assignment1b/
│   ├── domain_corpus/                                 # Cleaned .txt corpus (6 documents)
│   ├── generation/                                    # Selected chunks & raw LLM outputs
│   ├── pdfs/                                          # Raw source regulatory PDFs
│   ├── instruction_dataset.jsonl                      # Full 654-pair instruction dataset
│   ├── train.jsonl                                    # 80% training split (523 pairs)
│   ├── eval.jsonl                                     # 20% evaluation split (131 pairs)
│   ├── dataset_with_meta.jsonl                        # Full dataset with source metadata
│   └── manual_check_30.csv                            # 30-pair grounding check sheet
├── .gitignore
└── README.md
```

## Setup Notes (Windows / Local)
- Required packages: `pymupdf`, `langdetect`, `pandas`, `tqdm`, `requests`, `transformers`, `matplotlib`, `truststore`
- If running behind a campus/corporate SSL proxy on Windows, `truststore.inject_into_ssl()` is already included in the notebook so `requests` uses the Windows certificate store.
- Set your API key via environment variable (`GROQ_API_KEY`, `GEMINI_API_KEY`, or `ANTHROPIC_API_KEY`)—never hardcode keys in notebooks.




The repo has only the LoRA adapter (71 MB), not the base model. They download Qwen from Hugging Face automatically and attach your adapter. 
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "assignment1b/finetuning/adapter"

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(ADAPTER)
base = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(base, ADAPTER)

# Need a GPU runtime (Colab T4 works) and pip install transformers peft bitsandbytes accelerate.
