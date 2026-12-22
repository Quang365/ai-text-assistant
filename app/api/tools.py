from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.services.exceptions import MCPError, MCPConnectionError
from app.services.mcp_service import count_words, summarize_text, generate_embedding

router = APIRouter(prefix="/tools", tags=["Tools"])

class TextRequest(BaseModel):
    text: str = Field(
        min_length=1,
        description="The text to be processed.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "text": "Artificial intelligence is transforming technology."
                }
            ]
        }
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str):
        if not value.strip():
            raise ValueError("Text cannot contain only whitespace.")
        return value

class ErrorResponse(BaseModel):
    detail: str
    
class CountWordsRequest(TextRequest):
    text: str = Field(
        min_length=1,
        description="Text to count"
    )

class WordCountResponse(BaseModel):
    word_count: int

@router.post(
        "/count-words",
        response_model=WordCountResponse,
        responses={
            502: {
                "model": ErrorResponse,
                "description": "MCP tool execution failed"
            },
            503: {
                "model": ErrorResponse,
                "description": "MCP server unavailable"
            }
        }
        )
async def count_words_endpoint(request: CountWordsRequest):
    result = await count_words(request.text)
    return result

class SummarizeTextRequest(TextRequest):
    text: str = Field(
        min_length=1,
        description="Text to summarize"
    )

class SummarizeTextResponse(BaseModel):
    result: str

@router.post(
        "/summarize",
        response_model=SummarizeTextResponse,
        responses={
            502: {
                "model": ErrorResponse,
                "description": "MCP tool execution failed"
            },
            503: {
                "model": ErrorResponse,
                "description": "MCP server unavailable"
            }
        }
        )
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

class EmbeddingResponse(BaseModel):
    model: str = Field(
        description="The embedding model used."
    )
    dimensions: int = Field(
        description="The number of embedding dimensions."
    )
    embedding: list[float] = Field(
        description="The generated embedding vector."
    )

@router.post(
        "/embeddings",
        response_model=EmbeddingResponse,
        responses={
        502: {
                "model": ErrorResponse,
                "description": "MCP tool execution failed"
            },
            503: {
                "model": ErrorResponse,
                "description": "MCP server unavailable"
            }
        }
        )
async def create_embedding(request: EmbeddingRequest):
    try:
        return await generate_embedding(request.text)
    except MCPError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    except MCPConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc))