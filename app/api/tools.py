from fastapi import APIRouter
from pydantic import BaseModel

from app.services.mcp_service import count_words, summarize_text, generate_embedding

router = APIRouter(prefix="/tools", tags=["Tools"])


class CountWordsRequest(BaseModel):
    text: str

@router.post("/count-words")
async def count_words_endpoint(request: CountWordsRequest):
    result = await count_words(request.text)
    return result

class SummarizeTextRequest(BaseModel):
    text: str

@router.post("/summarize")
async def summarize_text_endpoint(request: SummarizeTextRequest):
    result = await summarize_text(request.text)
    return result

class EmbeddingRequest(BaseModel):
    text: str

@router.post("/embeddings")
async def create_embedding(request: EmbeddingRequest):
    result = await generate_embedding(request.text)
    return result