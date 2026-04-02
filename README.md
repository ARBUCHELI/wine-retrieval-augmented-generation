# Retrieval-Augmented Generation (RAG) - Wine Search

This project is a simple, working RAG pipeline using:

- `sentence-transformers` for embeddings
- `Qdrant` (in-memory) for vector search
- optional `OpenAI` for final grounded answer generation

## 1) Install dependencies

```bash
pip install -r requirements.txt
```

## 2) Run retrieval only

```bash
python main.py --query "A high-rated red wine from Argentina" --top-k 3
```

## 3) Run full RAG (retrieval + generation)

Set your API key first:

```bash
set OPENAI_API_KEY=your_key_here
```

Then run:

```bash
python main.py --query "Recommend a bold Napa red with aging potential" --top-k 3 --llm
```

## Notes

- The vector DB is in-memory, so indexing happens each run.
- Data source is `top_rated_wines.csv`.
- Retrieval context includes wine name, region, variety, rating, and notes.
