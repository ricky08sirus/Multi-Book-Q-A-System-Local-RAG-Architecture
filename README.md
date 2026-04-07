# 📚 Multi-Book Q&A System

> A fully local, privacy-first RAG (Retrieval-Augmented Generation) system that lets you query multiple books using natural language — no internet, no API keys, everything runs on your machine.

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?style=flat-square&logo=fastapi)
![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-orange?style=flat-square)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-purple?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)

---

## 📖 Table of Contents

- [How It Works](#-how-it-works)
- [Project Structure](#-project-structure)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
- [Running the Server](#-running-the-server)
- [Usage — Step by Step](#-usage--step-by-step)
- [API Reference](#-api-reference)
- [Troubleshooting](#-troubleshooting)
- [Tech Stack](#-tech-stack)

---

## 🧠 How It Works

```
PDF / EPUB / TXT
      │
      ▼
  [Parser]  ──── extracts text, detects chapters
      │
      ▼
[Chapter Chunker] ── splits into chunks + adds metadata
      │
      ▼
[Embedding Model] ── converts chunks → 768-dim vectors (nomic-embed-text)
      │
      ▼
 [Vector Store] ── stores vectors + metadata (ChromaDB)


  User Question
      │
      ▼
  [Retriever] ── embeds question → similarity search → top-k chunks
      │
      ▼
[Prompt Builder] ── question + chunks → context window
      │
      ▼
     [LLM] ── Llama 3.2 / Mistral via Ollama → grounded answer
```

---

## 📁 Project Structure

```
multi-book-qa/
├── parser/
│   ├── __init__.py
│   ├── embedder.py          # Embedding logic (nomic-embed-text)
│   ├── vector_store.py      # ChromaDB read/write
│   ├── llm.py               # Ollama LLM caller
│   ├── query_pipeline.py    # Full RAG query pipeline
│   └── a.pdf                # Sample book (your test file)
├── main.py                  # FastAPI server + endpoints
├── requirements.txt
└── README.md
```

---

## ✅ Prerequisites

Before starting, make sure you have:

- **Python 3.9+** → [Download](https://www.python.org/downloads/)
- **Ollama** → [Download](https://ollama.com/download)
- **curl** (pre-installed on Linux/macOS, use Git Bash on Windows)

---

## 🛠 Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/multi-book-qa.git
cd multi-book-qa
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Activate it:
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**macOS:**
```bash
# Download from https://ollama.com/download and run the installer
```

**Windows:**
```
Download the installer from https://ollama.com/download
```

### 5. Start Ollama and pull required models

```bash
# Start Ollama (runs in background)
ollama serve

# In a new terminal — pull the LLM
ollama pull llama3.2

# Pull the embedding model (required for indexing)
ollama pull nomic-embed-text
```

Verify everything is working:
```bash
curl http://localhost:11434
# Expected output: Ollama is running
```

---

## 🚀 Running the Server

```bash
# Make sure your virtual environment is active
source venv/bin/activate

# Start the FastAPI server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

You should see:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete.
```

Open your browser and go to **http://localhost:8000/docs** to see the interactive API.

---

## 📋 Usage — Step by Step

### Step 1 — Ingest a Book

Place your PDF inside the `parser/` directory. Here we use `a.pdf` as an example.

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "file_path": "parser/a.pdf",
    "book_name": "a"
  }'
```

**Expected response:**
```json
{
  "status": "success",
  "message": "Book 'a' ingested successfully",
  "chunks_indexed": 42
}
```

> ⏳ This may take 1–2 minutes on first run as it embeds all chunks locally.

---

### Step 2 — List All Ingested Books

```bash
curl http://localhost:8000/books
```

**Expected response:**
```json
{
  "books": ["a"]
}
```

---

### Step 3 — Ask a Question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What databases has this person worked with?"
  }'
```

**Expected response:**
```json
{
  "question": "What databases has this person worked with?",
  "answer": "Based on the document, the person has worked with MySQL, PostgreSQL, and MongoDB...",
  "retrieved_chunks": 5
}
```

---

### Step 4 — Query with Filters (Optional)

Narrow your search to a specific book or chapter:

```bash
# Filter by book
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What skills are mentioned?",
    "filter_book": "a"
  }'
```

```bash
# Filter by book AND chapter
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What projects are listed?",
    "filter_book": "a",
    "filter_chapter": "PROJECTS"
  }'
```

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/ingest` | Ingest a PDF/EPUB/TXT file into the vector store |
| `POST` | `/query` | Ask a question across all ingested books |
| `GET` | `/books` | List all ingested books |

### POST `/ingest` — Request Body

```json
{
  "file_path": "parser/a.pdf",
  "book_name": "a"
}
```

### POST `/query` — Request Body

```json
{
  "question": "Your question here",
  "filter_book": "a",           
  "filter_chapter": "Chapter 1",
  "top_k": 5                    
}
```

> `filter_book`, `filter_chapter`, and `top_k` are all optional.

---

## 🔧 Troubleshooting

### ❌ `Read timed out` when querying

Ollama is running but the LLM is too slow on CPU. Fix:

```bash
# Use a smaller, faster model
ollama pull llama3.2:1b
```

Then update `parser/llm.py`:
```python
DEFAULT_MODEL = "llama3.2:1b"
```

Or increase the timeout in `parser/llm.py`:
```python
timeout=300  # increase from 120 to 300 seconds
```

---

### ❌ `Connection refused` on port 11434

Ollama is not running. Start it:
```bash
ollama serve
```

---

### ❌ Embedding is slow

Make sure `nomic-embed-text` is pulled:
```bash
ollama pull nomic-embed-text
ollama list   # verify it appears
```

---

### ❌ `ModuleNotFoundError`

Your virtual environment may not be active:
```bash
source venv/bin/activate    # Linux/macOS
venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

---

## 🧰 Tech Stack

| Component | Technology |
|-----------|------------|
| REST API | FastAPI (Python) |
| PDF Parsing | PyMuPDF, ebooklib |
| Text Chunking | LlamaIndex SentenceSplitter |
| Embeddings | nomic-embed-text via Ollama |
| Vector Store | ChromaDB |
| LLM | Llama 3.2 / Mistral 7B via Ollama |
| Optional Frontend | Rust CLI / Tauri Desktop |

---

## 🔒 Privacy

Everything runs **100% locally** on your machine:
- No data is sent to any external server
- No API keys required
- Works fully offline after setup

---

## 📄 License

MIT License — feel free to use, modify, and distribute.

---

<p align="center">Made with ❤️ — fully local, fully private</p>
