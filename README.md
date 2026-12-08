# Chat With Docs

A small Retrieval-Augmented Generation (RAG) project: it indexes your PDF documents into a FAISS vector store and answers questions about them using an OpenAI model.

## How it works

1. **Load**: reads all PDFs from the `data/` folder (`data_loader.py`).
2. **Chunk and embed**: splits text into overlapping chunks and embeds them with `all-MiniLM-L6-v2` from sentence-transformers (`embeddings.py`).
3. **Store**: saves the vectors in a FAISS index under `faiss_store/` (`vectorstore.py`).
4. **Search and answer**: finds the chunks closest to your question and asks `gpt-4o-mini` to summarize them (`search.py`).

## Project structure

```
├── app.py                  # Entry point
├── data/                   # Put your PDFs here
├── faiss_store/            # Generated vector index
└── src/chat_with_docs/
    ├── data_loader.py
    ├── embeddings.py
    ├── vectorstore.py
    └── search.py
```

## Setup

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ridf25/Agentic-AI.git
cd Agentic-AI
uv sync
```

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-key-here
```

## Usage

1. Put your PDF files in `data/`.
2. Run:

   ```bash
   uv run python app.py
   ```

To ask a different question, change the `query` variable in `app.py`.

If you add or change PDFs, delete the `faiss_store/` folder so the index is rebuilt on the next run.

## Tech stack

LangChain · FAISS · sentence-transformers · OpenAI
