# AtlasLegalAI - Moroccan Legal Assistant

AtlasLegalAI is an advanced, robust Retrieval-Augmented Generation (RAG) system specialized in Moroccan law. By integrating a fine-tuned Qwen 2.5 foundation model (via Unsloth) and FAISS-based vector retrieval, AtlasLegalAI aims to provide highly accurate, legally-focused answers relying exclusively on validated Moroccan legal texts.

> **This repo** covers the **fine-tuning pipeline**: data preparation, model training, and evaluation. The full application (frontend + backend + RAG) lives at [tarik-boukaidi/Judiciaire-model](https://github.com/tarik-boukaidi/Judiciaire-model). The fine-tuned LoRA adapter is published at [brahX/Qwen2.5-3B-lora](https://huggingface.co/brahX/Qwen2.5-3B-lora) on HuggingFace.

---

## Key Features
- **Moroccan Legal Expertise:** Responses are strictly constrained to Moroccan legal knowledge context.
- **Efficient Local LLM:** Fast 4-bit inference optimized using Unsloth, running a `Qwen2.5-3B-Instruct` model fine-tuned via LoRA.
- **Multilingual RAG Pipeline:** Supports contextual grounding in French and Arabic, utilizing Semantic Vector Search via `FAISS` and multilingual E5 embeddings.
- **Modern Web Interface:** A sleek and responsive React application powered by Vite and Tailwind CSS.
- **Scalable Backend:** Standardized API endpoints built with FastAPI.

---

## Architecture & Pipeline

### System Architecture

```mermaid
graph LR
    User([User]) -->|HTTP Request| Frontend[React Frontend UI]
    Frontend -->|JSON/REST API| FastAPI[FastAPI Backend]
    FastAPI --> RAG[RAG Engine]
    RAG --> LORA[Unsloth / LoRA Model]
    RAG --> DB[(FAISS Vector DB)]
```

### RAG Data Pipeline

```mermaid
flowchart TD
    subgraph DataIngestion [Data Ingestion]
        A[JSONL Dataset] --> B[LangChain Text Splitter]
        B -->|Chunks| C[Multilingual E5 Embeddings]
        C --> D[(FAISS Vector Store)]
    end

    subgraph InferenceWorkflow [Inference Workflow]
        Q([User Question]) --> V[Embed Question]
        V --> D
        D -->|Top-K Retrieved| E[Prompt Formatter]
        E --> LLM[Qwen 2.5 + LoRA Inference]
        LLM --> R([Final Answer])
    end
```

---

## Tech Stack
- **Backend:** Python 3.10+, FastAPI, Unsloth, Transformers, LangChain, FAISS, PyTorch
- **Frontend:** Node.js, React 19, Vite, Tailwind CSS 4
- **Models:**
  - Base LLM: `unsloth/Qwen2.5-3B-Instruct-bnb-4bit`
  - Embeddings: `intfloat/multilingual-e5-large`

---

## Repository Structure

This repo focuses on the **fine-tuning and evaluation pipeline**:

| Folder | Contents |
|---|---|
| `data/` | Training datasets: 5,312 raw QA pairs + 1,155 multilingual (French/Arabic) examples covering family law, criminal law, nationality, civil status, and more |
| `scripts/` | Fine-tuning notebooks (Google Colab / Unsloth), data formatting script, HuggingFace push pipeline |
| `evaluation/` | Gold evaluation set builder, candidate eval questions (100 balanced across 3 languages and 8 legal domains), model comparison framework |
| `report/` | Research paper |
| `azure/` | Azure ML environment config |

---

## Model

- **Base**: `Qwen/Qwen2.5-3B-Instruct` (4-bit quantized via Unsloth)
- **Method**: LoRA (Low-Rank Adaptation) with `r=16`, targeting attention layers
- **Training**: ~4,780 examples, 90/10 train/val split, chat-formatted with a Moroccan legal system prompt
- **Published adapter**: [brahX/Qwen2.5-3B-lora](https://huggingface.co/brahX/Qwen2.5-3B-lora)

---

## Reproducing the Fine-Tuning

### Prerequisites
- **Python 3.10+**
- **NVIDIA GPU** with CUDA drivers (required for Unsloth and 4-bit inference)
- Google Colab with GPU runtime works out of the box

### Quick Start (All-in-One)
Open `scripts/train_and_clean_pipeline.ipynb` in Google Colab — it handles data cleaning, training, and testing in a single notebook.

### Step-by-Step
```bash
# 1. Format raw QA data into chat-template format
python scripts/format_dataset.py

# 2. Train (open in Colab with GPU)
#    - scripts/train_lora.ipynb                   (core training)
#    - scripts/train_lora_with_checkpoints.ipynb   (with Google Drive saves)

# 3. Evaluate
#    - evaluation/evaluate_model.ipynb             (BERTScore + metrics)
#    - evaluation/compare_models.ipynb             (base vs fine-tuned)

# 4. Push merged model to HuggingFace
#    - scripts/push_to_huggingface.ipynb

# 5. Test inference from saved adapter
#    - scripts/test_inference.ipynb
```

---

## Evaluation

The evaluation pipeline (`evaluation/build_gold_eval_set.py`) builds a candidate golden evaluation set by sampling 100 balanced questions from the training data across:
- **Languages**: Arabic, French, English
- **Domains**: Family law, criminal law, civil law, nationality, labor, commercial, administrative, civil status

Questions are filtered by quality score, article references, and bad-pattern detection. All candidates are marked `needs_human_legal_review`.

---

## Running the Full Application

For the complete app with frontend and backend, see the [main project repo](https://github.com/tarik-boukaidi/Judiciaire-model):

```bash
# Backend
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py  # API at http://0.0.0.0:8000

# Frontend
cd frontend
npm install
npm run dev  # UI at http://localhost:5173
```

---

*Disclaimer: AtlasLegalAI provides AI-generated responses based on retrieved legal documents. It is designed to assist with navigating legal contexts but does not replace professional legal counsel.*
