# PageIndex — Vectorless RAG Demo

A Streamlit demo showing reasoning-based document retrieval without vector embeddings.

## Setup

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd page_index
pip install -r requirements.txt
```

### 2. Configure your API key

Copy the example env file and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env`:

```env
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://your-api-base-url/v1
```

### 3. Run the demo

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

## What's inside

| Tab                | Description                                                          |
|--------------------|----------------------------------------------------------------------|
| Document Explorer  | Browse the hierarchical document tree built by PageIndex             |
| Reasoning RAG      | Watch the LLM navigate the tree step-by-step to answer your question |
| vs Naive Chunking  | Side-by-side comparison with traditional fixed-size chunking         |

## Preview

![Demo screenshot](image.png)

## How it works

Instead of embedding documents into vectors, PageIndex builds a hierarchical tree of summaries (like a Table of Contents). At query time, the LLM reads the ToC, selects the most relevant section, extracts information, and repeats until it has enough to answer — no vector database required.
