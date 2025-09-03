# Employee Handbook AI Bot Backend

A showcase project demonstrating an AI-powered backend for querying an Employee Handbook, built with Python, LangChain, Google Embeddings, and Pinecone, orchestrated via UV for fast local execution.

---

## 🏗️ Project Overview

This backend ingests a PDF employee handbook, processes it into searchable vectors, and allows intelligent AI-powered queries against the document.

Key Features:

- PDF text extraction with **pypdf**
- Intelligent text chunking using **LangChain RecursiveCharacterTextSplitter**
- Semantic embeddings with **Google Generative AI Embeddings (embedding-001)**
- Vector storage and retrieval with **Pinecone**
- Quick setup and execution using **UV**

---

## 💡 Tech Stack

- **Python 3.11+**
- **LangChain** for text splitting and vector management
- **Google Generative AI Embeddings** for semantic understanding
- **Pinecone** for vector database storage and semantic search
- **UV** for seamless execution and dependency management

---

## 📝 Features Showcase

### 1. Document Ingestion Pipeline

**Step 1: PDF Reading**

- Uses `pypdf` to extract text from the employee handbook.
- Adds page context to preserve structure.

**Step 2: Text Chunking**

- Splits the document into larger, context-aware chunks (1500 characters with overlap).
- Preserves continuity for better AI understanding.

**Step 3: Embeddings Generation**

- Each chunk is converted into a 768-dimensional vector using **Google's embedding-001**.
- Captures semantic meaning for search and AI responses.

**Step 4: Vector Database Storage**

- Chunks are stored in **Pinecone** with metadata for easy retrieval.

### 2. Intelligent Query System

**Step 1: Question Processing**

- User questions are converted into vectors using the same embedding model.

**Step 2: Semantic Search**

- Pinecone searches for top 3-5 chunks most relevant to the question.

**Step 3: AI Response Generation**

- Feeds relevant chunks to **Gemini 1.5 Flash** for a coherent, context-aware answer.

---

## ⚡ Quick Setup with UV

1. Clone the repository:

```bash
git clone https://github.com/dnlatt/employee-handbook-bot-backend
cd employee-handbook-bot-backend
```

2. Add your API keys to a `.env` file:

```env
PINECONE_API_KEY=your_pinecone_api_key
GOOGLE_API_KEY=your_google_api_key
```

3. Run the ingestion and server with a single command:

```bash
uv sync ingest.py
```

This will automatically install dependencies, read the PDF, generate embeddings, and upload to Pinecone.

---

## 🔑 Getting API Keys

**Pinecone**:

1. Sign up at [https://www.pinecone.io/](https://www.pinecone.io/)
2. Create a new project and generate an API key

**Google AI Embeddings**:

1. Sign up at [https://developers.generativeai.google](https://developers.generativeai.google)
2. Create an API key for `embedding-001` model

Add both keys to your `.env` as shown above.

---

## 🎯 Why This Project

This project demonstrates:

- Building a robust backend AI system
- Leveraging vector embeddings for semantic search
- Integrating cutting-edge Google AI services and Pinecone
- Seamless developer experience using UV

---

## 📂 Project Structure

```
employee-handbook-bot-backend/
├─ src/
│  ├─ data/employee-handbook.pdf
│  ├─ handbook_bot/ingest.py  # PDF ingestion and Pinecone upload
│  ├─ handbook_bot/query.py # Query
├─ .env
└─ README.md
```

---

Built as a portfolio showcase for AI backend development with Python, LangChain, Google Embeddings, Pinecone, and UV.
