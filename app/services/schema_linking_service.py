import re

from sklearn.metrics.pairwise import cosine_similarity

from shared.voyage import EMBEDDING_MODEL


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "of", "in", "on", "at", "for", "to", "from",
    "and", "or", "with", "by", "as",
    "what", "which", "who", "how",
    "show", "list", "find", "get",
    "me", "all", "please",
    "have", "has", "does", "do",
}

NAME_WEIGHT = 3
SYNONYM_WEIGHT = 2
DESCRIPTION_WEIGHT = 1


def tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())

    return {
        token
        for token in tokens
        if token not in STOP_WORDS
    }


def score_schema_item(
    query_tokens: set[str],
    name: str,
    description: str | None = None,
    synonyms: list[str] | None = None,
) -> dict:

    name_tokens = tokenize(name)
    description_tokens = tokenize(description or "")

    synonym_tokens = tokenize(
        " ".join(synonyms or [])
    )

    score = 0
    matched_tokens = set()

    for token in query_tokens:
        if token in name_tokens:
            score += NAME_WEIGHT

        elif token in synonym_tokens:
            score += SYNONYM_WEIGHT

        elif token in description_tokens:
            score += DESCRIPTION_WEIGHT

        else:
            continue

        matched_tokens.add(token)

    return {
        "score": score,
        "matched_tokens": sorted(matched_tokens),
    }


def rank_columns(
    query_tokens: set[str],
    columns: list[dict],
) -> list[dict]:

    results = []

    for column in columns:
        match = score_schema_item(
            query_tokens=query_tokens,
            name=column["name"],
            description=column.get("description"),
            synonyms=column.get("synonyms"),
        )

        if match["score"] > 0:
            results.append({
                "column_name": column["name"],
                "score": match["score"],
                "matched_tokens": match["matched_tokens"],
            })

    return sorted(
        results,
        key=lambda item: (
            -item["score"],
            item["column_name"],
        ),
    )


def lexical_schema_linking(
    question: str,
    catalog: dict,
    top_k_tables: int = 5,
    top_k_columns: int = 5,
) -> list[dict]:

    if top_k_tables < 1 or top_k_columns < 1:
        raise ValueError("Top-k values must be positive.")

    query_tokens = tokenize(question)

    if not query_tokens:
        return []

    results = []

    for table_name, table in catalog.items():

        table_match = score_schema_item(
            query_tokens=query_tokens,
            name=table_name,
            description=table.get("description"),
            synonyms=table.get("synonyms"),
        )

        ranked_columns = rank_columns(
            query_tokens,
            table["columns"],
        )

        best_column_score = (
            ranked_columns[0]["score"]
            if ranked_columns
            else 0
        )

        total_score = (
            table_match["score"] + best_column_score
        )

        if total_score == 0:
            continue

        results.append({
            "table_name": table_name,
            "score": total_score,
            "table_score": table_match["score"],
            "matched_tokens": table_match["matched_tokens"],
            "matched_columns": ranked_columns[:top_k_columns],
        })

    results.sort(
        key=lambda item: (
            -item["score"],
            item["table_name"],
        ),
    )

    return results[:top_k_tables]


def rank_schema_documents(
    query_embedding: list[float],
    vector_index: dict
) -> list[dict]:
    if vector_index["model"] != EMBEDDING_MODEL:
        raise ValueError("Embedding model mismatch.")

    if len(query_embedding) != vector_index["dimensions"]:
        raise ValueError("Embedding dimensions mismatch.")

    documents = vector_index["documents"]

    if not documents:
        return []

    document_embeddings = [
        document["embedding"]
        for document in documents
    ]

    scores = cosine_similarity(
        [query_embedding],
        document_embeddings
    )[0]

    ranked_documents = []

    for document, score in zip(documents, scores, strict=True):
        ranked_documents.append({
            key: value
            for key, value in document.items()
            if key != "embedding"
        } | {
            "score": float(score)
        })

    return sorted(
        ranked_documents,
        key=lambda document: (
            -document["score"],
            document["id"]
        )
    )
