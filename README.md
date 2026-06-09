# AtlasLegalAI - Fine-Tuning Pipeline

Fine-tuning pipeline for [AtlasLegalAI](https://github.com/tarik-boukaidi/Judiciaire-model), a Retrieval-Augmented Generation (RAG) system specialized in Moroccan law. This repo covers **data preparation**, **model fine-tuning**, and **evaluation** of the Qwen 2.5-3B-Instruct model using LoRA via Unsloth.

> The full application (frontend, backend, RAG pipeline) lives at [tarik-boukaidi/Judiciaire-model](https://github.com/tarik-boukaidi/Judiciaire-model).

## What's Here

| Folder | Contents |
|---|---|
| `data/` | Training datasets: 5,312 raw QA pairs + 1,155 multilingual (French/Arabic) examples covering family law, criminal law, nationality, civil status, and more |
| `scripts/` | Fine-tuning notebooks (Google Colab / Unsloth), data formatting script, HuggingFace push pipeline |
| `evaluation/` | Gold evaluation set builder, candidate eval questions (100 balanced across 3 languages and 8 legal domains), model comparison framework |
| `results/` | Model comparison outputs (base vs. fine-tuned) |
| `report/` | Research paper and methodology diagram |
| `azure/` | Azure ML environment config |

## Model

- **Base**: `Qwen/Qwen2.5-3B-Instruct` (4-bit quantized via Unsloth)
- **Method**: LoRA (Low-Rank Adaptation) with `r=16`, targeting attention layers
- **Training**: ~4,780 examples, 90/10 train/val split, chat-formatted with a Moroccan legal system prompt

## Reproducing

1. Open any notebook in `scripts/` in Google Colab (GPU runtime required)
2. The all-in-one pipeline is `scripts/train_and_clean_pipeline.ipynb`
3. For step-by-step:
   - Format data: `python scripts/format_dataset.py`
   - Train: `scripts/train_lora.ipynb` or `scripts/train_lora_with_checkpoints.ipynb`
   - Evaluate: `evaluation/evaluate_model.ipynb`
   - Push to HF: `scripts/push_to_huggingface.ipynb`

## Evaluation

The evaluation pipeline (`evaluation/build_gold_eval_set.py`) samples 100 balanced questions from the training data across:
- **Languages**: Arabic, French, English
- **Domains**: Family law, criminal law, civil law, nationality, labor, commercial, administrative, civil status

Questions are filtered by quality score, article references, and bad-pattern detection. All candidates are marked `needs_human_legal_review`.

## Tech Stack

Python, PyTorch, Transformers, Unsloth, PEFT, TRL, BitsAndBytes
