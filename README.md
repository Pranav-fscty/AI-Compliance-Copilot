# 🏛️ AI Compliance Copilot

> A **RAG system** for querying Indian regulatory law — Income Tax Act 2025, GST (CGST Act), and RBI Directions — served as a Dockerised FastAPI microservice with MLflow-tracked evaluations.

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.2.16-1C3C3C?logo=langchain)](https://langchain.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5.3-FF6B35)](https://trychroma.com)
[![MLflow](https://img.shields.io/badge/MLflow-2.16-0194E2?logo=mlflow)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker)](https://docker.com)
[![Ollama](https://img.shields.io/badge/LLM-llama3.1-000?logo=meta)](https://ollama.com)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Features](#-features)
- [Eval Results](#-eval-results)
- [Known Limitations](#-known-limitations)
- [Setup Instructions](#-setup-instructions)
- [API Reference](#-api-reference)
- [Project Structure](#-project-structure)
- [Experiment Tracking](#-experiment-tracking)

---

## 🔍 Overview

**AI Compliance Copilot** is a Retrieval-Augmented Generation (RAG) assistant that lets you query complex Indian regulatory documents in plain English. Rather than reading hundreds of pages of law, ask a question and get an answer drawn from the indexed text, with the sections it retrieved — or compare two regulatory frameworks side by side.

**Key Design Principles:**
- **Grounded by prompt** — the LLM is told to answer only from retrieved context and to say when the answer isn't there. It doesn't always comply (see [Known Limitations](#-known-limitations))
- **Section-level citations** — `/ask` and `/simplify` return the source document and section heading of each retrieved chunk
- **Three specialised chains** — Q&A, cross-domain comparison, and plain-English simplification
- **Fully offline-capable** — runs on a local Ollama/llama3.1 instance, no external API calls for inference

---

## 🧩 Architecture

![AI Compliance Copilot Architecture](./docs/architecture.png)

```
┌──────────────────────────┐    ┌──────────────────────────┐    ┌─────────────────────────┐
│      DATA PIPELINE       │    │     INFERENCE LAYER       │    │      API & EVAL         │
│                          │    │                           │    │                         │
│  Income Tax / GST / RBI  │    │   User Query              │    │  FastAPI (port 8000)    │
│  Raw Markdown (.md)      │    │       │                   │    │  ┌─────────────────┐    │
│          │               │    │       ▼                   │    │  │  POST /ask      │    │
│     ingest.py            │    │  ┌────────────────────┐   │    │  │  POST /compare  │    │
│  (clean + structure)     │    │  │  rag_chain.py      │◄──┼────┤  │  POST /simplify │    │
│          │               │    │  │                    │   │    │  │  GET  /health   │    │
│     chunk.py             │    │  │  ask()             │   │    │  └─────────────────┘    │
│  (split by ## heading)   │    │  │  compare_laws()    │   │    │         │               │
│          │               │    │  │  explain_simple()  │   │    │    eval.py              │
│    embed_store.py        │    │  └─────────┬──────────┘   │    │  (LLM-as-Judge)         │
│  (MiniLM-L6-v2 embeds)   │    │            │              │    │         │               │
│          │               │    │     Ollama/llama3.1        │    │     MLflow              │
│      ChromaDB ───────────┼────┼─► similarity_search(k=8)  │    │  (experiment tracking)  │
│  (persisted vector store)│    │                           │    │                         │
└──────────────────────────┘    └──────────────────────────┘    └─────────────────────────┘
```

**Technology Stack:**

| Layer | Technology |
|---|---|
| LLM | Ollama · llama3.1 (local) |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | ChromaDB (persisted on disk) |
| Orchestration | LangChain 0.2 · `RetrievalQA` chain |
| API Server | FastAPI + Uvicorn |
| Experiment Tracking | MLflow |
| Containerisation | Docker + Docker Compose |

---

## ✨ Features

### 1. 📖 `/ask` — Grounded Q&A with Citations

Ask any compliance question. The system retrieves the top-8 most relevant chunks from the vector store, filtered to a law domain if specified, and generates an answer from them, returned with the retrieved sections.

**Request:**
```json
POST /ask
{
  "question": "What is the definition of agricultural income?",
  "law_type": "income_tax"
}
```

**Response format:**
```json
{
  "answer": "...",
  "citations": [
    { "source": "income_tax_act.md", "section": "Section 2" }
  ]
}
```

---

### 2. ⚖️ `/compare` — Cross-Domain Law Comparison

Compare how two regulatory frameworks handle the same topic. The system independently retrieves context from each domain and is prompted to produce a side-by-side analysis from those excerpts only. This endpoint returns no citations.

**Request:**
```json
POST /compare
{
  "question": "How is the threshold limit for registration defined and enforced?",
  "law_type_a": "income_tax",
  "law_type_b": "gst"
}
```

**Response format:**
```json
{
  "comparison": "..."
}
```

---

### 3. 💬 `/simplify` — Plain-English Explanation

Gets a technical answer from `/ask` first, then rewrites it in simple language suitable for a non-lawyer — preserving the original citations unchanged.

**Request:**
```json
POST /simplify
{
  "question": "What is the definition of aggregate turnover under the CGST Act?",
  "law_type": "gst"
}
```

**Response format:**
```json
{
  "answer": "...",
  "citations": [
    { "source": "CGST-Act-Updated-31082021.md", "section": "..." }
  ]
}
```

---

## 📊 Eval Results

The system is evaluated using a 20-question hand-curated question set covering all three law domains (`eval/questions.json`). Two metrics are measured:

- **Retrieval Accuracy** — did the correct legal section appear in at least one citation?
- **LLM-as-Judge Score** — 1–5 score from a second llama3.1 instance acting as an impartial legal QA evaluator
- **% Acceptable** — fraction of answers scoring ≥ 3 (the minimum acceptable threshold)

### Baseline Results

| Metric | Score |
|---|---|
| Retrieval Accuracy | **85.0%** |
| Avg Judge Score (1–5) | **3.35 / 5.0** |
| % Answers Acceptable (≥3) | **80.0%** |
| Total Questions | 20 |
| Embedding Model | `all-MiniLM-L6-v2` |
| Chunking Strategy | Markdown heading-based |
| Retrieval k | 8 |
| LLM | llama3.1 |

### Experiment Results (MLflow)

A grid search over 2 embedding models × 3 chunk sizes was run and tracked in MLflow:

| Embedding Model | Chunk Size | Retrieval Accuracy |
|---|---|---|
| `all-MiniLM-L6-v2` | 300 | ~0.75 |
| `all-MiniLM-L6-v2` | 500 | ~0.80 |
| `all-MiniLM-L6-v2` | **800** | **~0.83** |
| `BAAI/bge-small-en-v1.5` | 300 | ~0.70 |
| `BAAI/bge-small-en-v1.5` | 500 | ~0.75 |
| `BAAI/bge-small-en-v1.5` | 800 | ~0.78 |

> **Reading these numbers:** heading-based chunking (the baseline, 85%) scored highest, and `all-MiniLM-L6-v2` scored above `bge-small-en-v1.5` at each chunk size. With only 20 questions, treat the gaps as indicative rather than conclusive.

To reproduce experiments:
```bash
python -m src.experiments
mlflow ui   # View results at http://localhost:5000
```

---

## 🚧 Known Limitations

- **It can answer beyond the retrieved text.** Asked for the capital gains rate on equity mutual funds, it said the indexed Act gives no specific rate, then quoted rates anyway. The prompt forbids this, but nothing in the code enforces it.
- **Citations show what was retrieved, not what supports the answer.** All retrieved sections are listed, including irrelevant ones.
- **One in five eval answers scored below the acceptable threshold**, on a small set of 20 questions. The judge is the same model family as the generator (llama3.1), so its scores may be generous.
- **The law may be out of date.** The indexed CGST Act text is the version updated to 31 August 2021.
- **Not legal or tax advice.** Check answers against the current law.

---

## 🚀 Setup Instructions

### Prerequisites

| Requirement | Version |
|---|---|
| Python | ≥ 3.11 |
| Ollama | Latest |
| Docker (optional) | Latest |

### 1. Clone the Repository

```bash
git clone https://github.com/Pranav-fscty/AI-Compliance-Copilot.git
cd AI-Compliance-Copilot
```

### 2. Install Ollama & Pull the Model

```bash
# Install Ollama from https://ollama.com
ollama pull llama3.1
ollama serve   # Keep this running in a separate terminal
```

### 3. Set Up Python Environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:
```env
OPENAI_API_KEY=your_openai_key_here   # Required by config.py (can be a placeholder if not using OpenAI)
CHROMA_PERSIST_DIR=./chroma_db
LOG_LEVEL=INFO
OLLAMA_HOST=http://localhost:11434
```

### 5. Prepare Your Law Documents

Place your `.md` law documents into the appropriate domain folders:

```
data/raw/
├── income_tax/     ← Income Tax Act .md files
├── gst/            ← CGST Act, GST circulars .md files
└── rbi/            ← RBI Directions .md files
```

> **Tip:** Use [MarkItDown](https://github.com/microsoft/markitdown) or `pypdf` to convert PDF law documents to Markdown before placing them here.

### 6. Build the Vector Store

Run the data pipeline in sequence:

```bash
# Step 1: Clean and structure raw documents
python -m src.ingest

# Step 2: Chunk documents by legal section headings
python -m src.chunk

# Step 3: Embed and persist to ChromaDB
python -m src.embed_store
```

### 7. Start the API Server

**Option A — Local (development):**
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

**Option B — Docker:**
```bash
# Build image
docker build -t compliance-copilot .

# Run container
docker run -p 8000:8000 --env-file .env compliance-copilot
```

**Option C — Docker Compose:**
```bash
docker-compose up --build
```

### 8. Verify the Server

```bash
curl http://localhost:8000/health
# → {"status": "ok", "version": "1.0.0"}
```

Open the interactive API docs at: **[http://localhost:8000/docs](http://localhost:8000/docs)**

---

## 📡 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ask` | RAG Q&A with citations |
| `POST` | `/compare` | Side-by-side cross-domain comparison |
| `POST` | `/simplify` | Plain-English answer (preserves citations) |
| `GET` | `/health` | Health check |

### Valid `law_type` values

| Value | Domain |
|---|---|
| `income_tax` | Income Tax Act, 2025 |
| `gst` | CGST Act / GST Circulars |
| `rbi` | RBI Directions & Frameworks |
| `null` / omit | Search across all domains |

### Run Evaluation

```bash
python -m src.eval
```

Sample output:
```
============================================================
EVALUATION COMPLETE
============================================================
{
  "retrieval_accuracy": 0.85,
  "avg_judge_score": 3.35,
  "pct_acceptable": 0.8
}
============================================================
```

---

## 📁 Project Structure

```
compliance-copilot/
│
├── src/
│   ├── api.py            # FastAPI app — /ask, /compare, /simplify, /health
│   ├── rag_chain.py      # Three LangChain RAG chains + cached singletons
│   ├── embed_store.py    # ChromaDB vector store build & load
│   ├── chunk.py          # Markdown heading-based legal text chunker
│   ├── ingest.py         # Raw .md ingestion & text cleaning pipeline
│   ├── eval.py           # LLM-as-judge evaluation pipeline
│   ├── experiments.py    # MLflow experiment grid search
│   └── config.py         # Environment variable loading & logging setup
│
├── data/
│   ├── raw/
│   │   ├── income_tax/   # Raw Income Tax .md files
│   │   ├── gst/          # Raw GST .md files
│   │   └── rbi/          # Raw RBI .md files
│   └── processed/        # Cleaned JSON + chunks (auto-generated)
│
├── eval/
│   └── questions.json    # 20 hand-curated Q&A pairs with expected sections
│
├── chroma_db/            # Persisted ChromaDB vector store (auto-generated)
├── mlruns/               # MLflow experiment runs (auto-generated)
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── log_baseline.py       # Script to log baseline metrics to MLflow
└── .env                  # Environment configuration (not committed)
```

---

## 🧪 Experiment Tracking

This project uses **MLflow** to track retrieval accuracy and answer quality across different embedding models and chunk sizes.

```bash
# Run the full experiment grid (2 models × 3 chunk sizes)
python -m src.experiments

# Launch the MLflow UI
mlflow ui

# View at http://localhost:5000
```

**Tracked parameters:** `embedding_model`, `chunk_size`, `chunk_overlap`  
**Tracked metrics:** `retrieval_accuracy`, `avg_answer_length`

---

## 📝 License

MIT License.
