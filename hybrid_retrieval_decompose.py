
import re

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

import query_router
# -----------------------------
# 1. Load existing database/models
# -----------------------------

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="my_books_semantic")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# -----------------------------
# 2. Load chunks for BM25
# -----------------------------

# Suitable for your current two-book project.
# For a much larger corpus, use an indexed search engine instead.
stored = collection.get(
    include=["documents", "metadatas"]
)

documents = stored["documents"]
metadatas = stored["metadatas"]
ids = stored["ids"]

if not documents:
    raise RuntimeError("The Chroma collection contains no documents.")

# Each document, metadata entry and ID shares the same list position.
records = {
    doc_id: {
        "document": document,
        "metadata": metadata,
    }
    for doc_id, document, metadata in zip(ids, documents, metadatas)
}


def tokenize(text):
    """Basic lowercase word tokenizer for BM25."""
    return re.findall(r"\b\w+\b", text.lower())


tokenized_documents = [tokenize(doc) for doc in documents]
bm25 = BM25Okapi(tokenized_documents)


# -----------------------------
# 3. Vector search
# -----------------------------

def vector_search(question, top_k=20):
    query_embedding = embedding_model.encode(
        question
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    hits = []

    for i, doc_id in enumerate(results["ids"][0]):
        hits.append({
            "id": doc_id,
            "document": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "score": results["distances"][0][i],
        })

    return hits


# -----------------------------
# 4. BM25 keyword search
# -----------------------------

def keyword_search(question, top_k=10):
    query_tokens = tokenize(question)
    scores = bm25.get_scores(query_tokens)

    # Sort indices from highest BM25 score to lowest.
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )

    hits = []

    for i in ranked_indices:
        # Skip zero-score results: none of the query terms matched.
        if scores[i] <= 0:
            continue

        hits.append({
            "id": ids[i],
            "document": documents[i],
            "metadata": metadatas[i],
            "score": float(scores[i]),
        })

        if len(hits) >= top_k:
            break

    return hits


# -----------------------------
# 5. Reciprocal Rank Fusion
# -----------------------------

def reciprocal_rank_fusion(
    result_lists,
    k=60,
    top_k=15,
):
    fused_scores = {}
    hit_lookup = {}

    for result_list in result_lists:
        for rank, hit in enumerate(result_list, start=1):
            doc_id = hit["id"]

            fused_scores[doc_id] = (
                fused_scores.get(doc_id, 0.0)
                + 1.0 / (k + rank)
            )

            # Keep the chunk and metadata for later stages.
            hit_lookup[doc_id] = hit

    ranked_ids = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True,
    )

    fused = []

    for doc_id in ranked_ids[:top_k]:
        hit = hit_lookup[doc_id].copy()
        hit["rrf_score"] = fused_scores[doc_id]
        fused.append(hit)

    return fused


# -----------------------------
# 6. Cross-encoder reranking (using cross-encoder model, not usual ranking)
# -----------------------------

def rerank(question, candidates, top_k=5):
    if not candidates:
        return []

    pairs = [
        (question, hit["document"])
        for hit in candidates
    ]

    scores = reranker.predict(
        pairs,
        batch_size=8,
        show_progress_bar=False,
    )

    ranked = []

    for hit, score in zip(candidates, scores):
        item = hit.copy()
        item["rerank_score"] = float(score)
        ranked.append(item)

    ranked.sort(
        key=lambda hit: hit["rerank_score"],
        reverse=True,
    )

    return ranked[:top_k]


# -----------------------------
# 7. Test the complete pipeline
# -----------------------------

def routed_hybrid_search(question):
    sub_queries = query_router.generate_queries(question)

    all_results={}
    parent_counts = {}
    for query in sub_queries:
        vector_hits = vector_search(query, top_k=20)
        keyword_hits = keyword_search(query, top_k=20)

        fused_hits = reciprocal_rank_fusion(
            [vector_hits, keyword_hits],
            k=60,
            top_k=20
        )
        candidates = rerank(question, fused_hits, top_k=3)    #chunks per sub-query
        # combine and deduplicate
        position = 1
        for hit in candidates:
            doc_id = (
                hit["metadata"]["source"],
                hit["metadata"].get("chapter", ""),
                hit["metadata"].get("section", "")
            )

            if parent_counts.get(doc_id, 0) >= 2:   ### consider limiting to 2 chunks per parent section, to avoid too many chunks from the same section
                continue

            if doc_id not in all_results:
                all_results[doc_id] = {
                    "rerank_score": hit["rerank_score"],
                    "position": position
                }
            parent_counts[doc_id] = parent_counts.get(doc_id, 0) + 1


            position += 1

    return all_results


if __name__ == "__main__":
    question = input("Ask a question about your books: ")

    vector_hits, keyword_hits, fused_hits, final_hits = (
        routed_hybrid_search(question)
    )

    for label, hits, score_name in [
        ("VECTOR SEARCH", vector_hits, "score"),
        ("KEYWORD SEARCH (BM25)", keyword_hits, "score"),
        ("RANK FUSION (RRF)", fused_hits, "rrf_score"),
        ("CROSS-ENCODER RERANKING", final_hits, "rerank_score"),
    ]:
        print(f"\n{'=' * 20} {label} {'=' * 20}")

        for rank, hit in enumerate(hits, start=1):
            metadata = hit["metadata"]

            print(
                f"\nRank: {rank}"
                f" | Score: {hit[score_name]:.4f}"
                f" | Source: {metadata.get('source')}"
                f" | Page: {metadata.get('start_page')}"
            )

            print(hit["document"][:350].replace("\n", " "))
