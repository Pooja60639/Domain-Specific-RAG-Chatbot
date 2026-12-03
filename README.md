# Domain-Specific RAG Chatbot for PDF Question Answering

A local Retrieval-Augmented Generation (RAG) application that lets users upload PDF documents, ask natural-language questions, and receive answers grounded in retrieved passages with source document and page references.

## Features
- Upload multiple PDF files (20 MB maximum per file)
- Extract text page-by-page and preserve page metadata
- Split text into overlapping chunks
- Generate embeddings with `all-MiniLM-L6-v2`
- Store and retrieve vectors using FAISS
- Generate answers using Ollama and `llama3.2:1b`
- Display source document names, page numbers, and excerpts
- Return a fixed fallback when no relevant context is retrieved
- Streamlit chat interface

## Requirements
- Windows 10/11
- Python 3.10 (recommended)
- Ollama installed
- Internet connection for the first installation and embedding-model download

## Setup on Windows PowerShell

```powershell
# 1. Move into the project folder
cd path\to\domain_rag_chatbot

# 2. Create and activate a virtual environment
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, run this for the current terminal only:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
# Then activate again.

# 3. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Check Ollama and download the model
ollama --version
ollama pull llama3.2:1b

# 5. Start Ollama if it is not already running
ollama serve

# Open another PowerShell terminal, activate the venv again, then:
streamlit run app.py
```

Streamlit will print a local URL, normally `http://localhost:8501`. Open it in your browser.

## How to use
1. Upload one or more text-based PDFs in the sidebar.
2. Select **Process Documents** and wait for indexing to finish.
3. Enter a question in the chat box.
4. Read the answer and expand **Sources** to see document names, page numbers, and retrieved excerpts.
5. Use **Clear Chat** to clear the conversation, or **Clear Documents** to remove the current in-memory index.

## Important limitations
- This starter version extracts selectable text. Scanned/image-only PDFs need OCR, which can be added later.
- The FAISS index is built in memory when documents are processed; it is not persisted between application restarts.
- A RAG system can still make mistakes. Verify important information against the original document.
- Do not upload confidential documents unless you have permission. The local Ollama model keeps answer generation on your computer; the first embedding-model download requires internet access.

## Suggested evaluation
Prepare at least 15 questions:
- 5 questions whose answers are clearly present
- 5 questions requiring information from more than one passage
- 5 questions whose answers are absent from the uploaded PDFs

Record the expected source/page, retrieved source/page, answer correctness, groundedness, and response time.

## GitHub safety
Never commit `.env`, API keys, private PDFs, or confidential documents. Keep sample PDFs only when you have permission to share them.
