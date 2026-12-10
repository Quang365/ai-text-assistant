from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator

from app.services.agent_service import run_agent


router = APIRouter(tags=["Chat"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Message must not be empty.")

        return value


class ChatResponse(BaseModel):
    response: str


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        500: {"description": "Agent execution failed"},
        502: {"description": "Upstream service error"},
        503: {"description": "MCP service unavailable"},
    }
)
async def chat(request: ChatRequest):
    response = await run_agent(request.message)

    return ChatResponse(response=response)