from fastapi import FastAPI
from app.api import health, tools

app = FastAPI(
    title="AI Text Assistant",
    description="An AI-powered text processing API",
    version="0.1.0"
)

app.include_router(health.router)
app.include_router(tools.router)


@app.get("/")
async def root():
    return {"message": "AI Text Assistant API"}