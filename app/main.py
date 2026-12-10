from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from app.api import health, tools, chat
from app.services.exceptions import MCPError, MCPConnectionError

app = FastAPI(
    title="AI Text Assistant",
    description="An AI-powered text processing API",
    version="0.1.0"
)

@app.exception_handler(MCPError)
async def mcp_error_handler(request: Request, exc: MCPError):
    return JSONResponse(
        status_code=502,
        content={"detail": str(exc)}
    )


@app.exception_handler(MCPConnectionError)
async def mcp_connection_error_handler(
    request: Request,
    exc: MCPConnectionError
):
    return JSONResponse(
        status_code=503,
        content={"detail": str(exc)}
    )

app.include_router(health.router)
app.include_router(tools.router)
app.include_router(chat.router)


@app.get("/")
async def root():
    return {"message": "AI Text Assistant API"}