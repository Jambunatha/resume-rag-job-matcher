# Resume RAG Job Matching Engine

A Python project implementing document processing, embeddings, FAISS vector search, semantic retrieval, keyword matching and resume ranking.

## Features
- PDF and DOCX resume validation and extraction
- Section-aware metadata on chunks
- all-MiniLM-L6-v2 embeddings
- FAISS vector database
- Semantic and keyword hybrid search
- Top-K retrieval
- Match score from 0 to 100
- Experience requirement filtering
- JSON matching output
- Evaluation metrics: Precision@10, Recall@10, Hit Rate@10, MRR and latency

## Setup (Python 3.11 recommended)
```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run
Build index:
```powershell
python main.py --build-index
```

Match a job:
```powershell
python main.py --job data/job_descriptions/jd_001.txt
```

Evaluate:
```powershell
python main.py --evaluate
```

Notebook:
```powershell
jupyter notebook
```

## Important
No OpenAI, Cohere, OpenRouter or API key is required. Embeddings use the local HuggingFace sentence-transformers model after the initial model download.
