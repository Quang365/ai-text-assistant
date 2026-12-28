import math
import os

import voyageai
from voyageai.error import VoyageError
from dotenv import load_dotenv

from shared.openrouter import LLMError


load_dotenv()

EMBEDDING_MODEL = os.getenv(
    "VOYAGE_EMBEDDING_MODEL",
    "voyage-4-lite",
)

DEFAULT_BATCH_SIZE = 16


async def generate_embeddings(
    texts: list[str],
    input_type: str = "document",
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:

    if input_type not in {"query", "document"}:
        raise ValueError(
            "Input type must be 'query' or 'document'."
        )

    if batch_size < 1 or batch_size > 1000:
        raise ValueError(
            "Batch size must be between 1 and 1000."
        )

    if not texts:
        return []

    if any(not text.strip() for text in texts):
        raise ValueError(
            "Embedding texts must not be empty."
        )

    api_key = os.getenv("VOYAGE_API_KEY")

    if not api_key:
        raise LLMError(
            "VOYAGE_API_KEY is not configured."
        )

    client = voyageai.AsyncClient(
        api_key=api_key,
        max_retries=3,
        timeout=30,
    )

    embeddings = []
    expected_dimensions = None

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        try:
            response = await client.embed(
                texts=batch,
                model=EMBEDDING_MODEL,
                input_type=input_type,
                truncation=False,
            )

        except VoyageError as exc:
            raise LLMError(
                "Voyage AI embedding generation failed."
            ) from exc

        if len(response.embeddings) != len(batch):
            raise LLMError(
                "Embedding response count does not match input count."
            )

        for vector in response.embeddings:

            if not vector:
                raise LLMError(
                    "Empty embedding returned."
                )

            if not all(
                math.isfinite(value)
                for value in vector
            ):
                raise LLMError(
                    "Invalid embedding values."
                )

            if not any(value != 0 for value in vector):
                raise LLMError(
                    "Zero vector returned."
                )

            if expected_dimensions is None:
                expected_dimensions = len(vector)

            elif len(vector) != expected_dimensions:
                raise LLMError(
                    "Inconsistent embedding dimensions."
                )

            embeddings.append(vector)

    return embeddings