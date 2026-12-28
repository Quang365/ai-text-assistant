from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator

from app.services.agent_service import (
    run_agent,
    AgentMode,
)


router = APIRouter(tags=["Chat"])


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1,
        description="User message or question"
    )

    mode: AgentMode = Field(
        default="default",
        description=(
            "Agent execution mode. "
            "'default' uses existing MCP tools. "
            "'text_to_sql' generates SQL dynamically "
            "against the banking database. "
            "'schema_linking' uses custom schema discovery "
            "and join path tools to generate SQL."
        )
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "Message must not be empty."
            )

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
    response = await run_agent(
        request.message,
        mode=request.mode
    )

    return ChatResponse(response=response)