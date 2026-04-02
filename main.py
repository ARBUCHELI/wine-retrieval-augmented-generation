import argparse
import os
from pathlib import Path
from typing import List, Sequence

import pandas as pd
from openai import OpenAI
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


COLLECTION_NAME = "top_wines"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def load_wine_data(csv_path: Path) -> List[dict]:
    """Load and sanitize the wine CSV as serializable records."""
    df = pd.read_csv(csv_path)
    df = df[df["variety"].notna()].copy()
    df = df.fillna("")

    # Build a richer retrieval text than only notes.
    df["document"] = df.apply(
        lambda row: (
            f"Name: {row['name']}\n"
            f"Region: {row['region']}\n"
            f"Variety: {row['variety']}\n"
            f"Rating: {row['rating']}\n"
            f"Notes: {row['notes']}"
        ),
        axis=1,
    )
    return df.to_dict("records")


def build_vector_store(records: Sequence[dict], encoder: SentenceTransformer) -> QdrantClient:
    """Create an in-memory Qdrant collection and upload records."""
    qdrant = QdrantClient(":memory:")
    vector_size = encoder.get_sentence_embedding_dimension()

    qdrant.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
    )

    vectors = encoder.encode([record["document"] for record in records], show_progress_bar=True)
    points = [
        models.PointStruct(id=idx, vector=vector.tolist(), payload=record)
        for idx, (record, vector) in enumerate(zip(records, vectors))
    ]
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    return qdrant


def retrieve(
    qdrant: QdrantClient,
    encoder: SentenceTransformer,
    query: str,
    top_k: int = 3,
):
    """Retrieve top-k similar wines for a natural language query."""
    query_vector = encoder.encode(query).tolist()
    return qdrant.search(collection_name=COLLECTION_NAME, query_vector=query_vector, limit=top_k)


def format_context(hits) -> str:
    chunks = []
    for idx, hit in enumerate(hits, start=1):
        payload = hit.payload
        chunks.append(
            (
                f"[{idx}] score={hit.score:.4f}\n"
                f"Name: {payload.get('name', '')}\n"
                f"Region: {payload.get('region', '')}\n"
                f"Variety: {payload.get('variety', '')}\n"
                f"Rating: {payload.get('rating', '')}\n"
                f"Notes: {payload.get('notes', '')}"
            )
        )
    return "\n\n".join(chunks)


def answer_with_llm(query: str, context: str, model: str = "gpt-4o-mini") -> str:
    """Generate a grounded answer with OpenAI if API key exists."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            "OPENAI_API_KEY is not set, so only retrieval results are shown.\n"
            "Set OPENAI_API_KEY to generate a final RAG answer."
        )

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model,
        input=(
            "You are a wine recommendation assistant. Answer using only the retrieved context.\n"
            "If context is insufficient, say so explicitly.\n\n"
            f"User query:\n{query}\n\n"
            f"Retrieved context:\n{context}"
        ),
    )
    return response.output_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple end-to-end RAG demo on wine data.")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path(__file__).resolve().parent / "top_rated_wines.csv",
        help="Path to top_rated_wines.csv",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="A wine from Mendoza Argentina",
        help="Natural language query for retrieval",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of retrieved results")
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Generate a final answer with OpenAI (requires OPENAI_API_KEY)",
    )
    args = parser.parse_args()

    records = load_wine_data(args.csv_path)
    encoder = SentenceTransformer(EMBED_MODEL_NAME)
    qdrant = build_vector_store(records, encoder)

    hits = retrieve(qdrant, encoder, args.query, args.top_k)
    context = format_context(hits)

    print("\n=== Retrieved Results ===")
    print(context)

    if args.llm:
        print("\n=== RAG Answer ===")
        print(answer_with_llm(args.query, context))


if __name__ == "__main__":
    main()