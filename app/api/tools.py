from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.services.exceptions import MCPError, MCPConnectionError
from app.services.mcp_service import count_words, summarize_text, generate_embedding

router = APIRouter(prefix="/tools", tags=["Tools"])

class TextRequest(BaseModel):
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str):
        if not value.strip():
            raise ValueError("Text cannot contain only whitespace.")
        return value
    
class CountWordsRequest(TextRequest):
    text: str = Field(
        min_length=1,
        description="Text to count"
    )

@router.post("/count-words")
async def count_words_endpoint(request: CountWordsRequest):
    result = await count_words(request.text)
    return result

class SummarizeTextRequest(TextRequest):
    text: str = Field(
        min_length=1,
        description="Text to summarize"
    )

@router.post("/summarize")
async def summarize_text_endpoint(request: SummarizeTextRequest):
    try:
        return await summarize_text(request.text)
    except MCPError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    except MCPConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

class EmbeddingRequest(TextRequest):
    text: str = Field(
        min_length=1,
        description="Text to generate an embedding for"
    )

@router.post("/embeddings")
async def create_embedding(request: EmbeddingRequest):
    try:
        return await generate_embedding(request.text)
    except MCPError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    except MCPConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc))