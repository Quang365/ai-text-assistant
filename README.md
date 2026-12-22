# AI Text Assistant

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![MCP](https://img.shields.io/badge/Protocol-MCP-555555) ![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white) ![Testing](https://img.shields.io/badge/Testing-pytest-0A9EDC)

An agent-centric text assistant built with FastAPI, the Model Context Protocol (MCP), and OpenRouter. The application accepts natural-language requests, discovers available tools at runtime, and lets an LLM decide which tools to invoke before producing a final response.

The project demonstrates how an LLM-powered agent can integrate local functions and external services through a common tool interface while retaining conventional REST endpoints for direct tool execution.

## Features

- Natural-language interaction through a unified `/chat` endpoint.
- Dynamic MCP tool discovery and conversion to OpenAI-compatible function schemas.
- LLM-driven tool selection, multiple tool calls, and iterative execution.
- Text summarization, word counting, embedding generation, and live weather retrieval.
- Direct REST endpoints for text-processing operations.
- Shared OpenRouter retry logic and centralized API error handling.
- Interactive Swagger documentation, automated tests, and Docker deployment.

## System Architecture

```mermaid
flowchart TD
    U[User / Swagger UI] --> F[FastAPI]
    F -->|POST /chat| A[Agent Host]
    F -->|Direct tool endpoints| C[MCP Client]
    A <-->|Chat completions and tool calls| L[OpenRouter Chat Model]
    A <-->|Discover and execute tools| C
    C <-->|MCP over stdio| S[Python MCP Server]
    S --> W[Word Count]
    S --> T[Text Summarization]
    S --> E[Embedding Generation]
    S --> H[Weather Tool]
    T --> O[OpenRouter API]
    E --> O
    H --> M[Open-Meteo API]
```

| Component | Responsibility |
| --- | --- |
| FastAPI | Request validation, REST endpoints, and HTTP error responses |
| Agent Host | Conversation state within a request, tool selection loop, and result formatting |
| LLM Service | OpenRouter chat completions and MCP-to-function schema conversion |
| MCP Client | Server initialization, tool discovery, invocation, and session cleanup |
| MCP Server | Tool registration and execution |
| Shared OpenRouter module | Retry policy and upstream error abstraction |

The LLM selects tools but does not execute them directly. The Agent Host validates tool names and arguments, invokes the MCP Client, and returns tool results to the model.

### Agent Execution Workflow

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent Host
    participant L as OpenRouter LLM
    participant M as MCP Server
    U->>A: Natural-language request
    A->>M: Initialize and list tools
    M-->>A: Tool schemas
    loop Until final response or iteration limit
        A->>L: Messages and tool definitions
        L-->>A: Assistant message
        opt Tool calls requested
            A->>M: Execute selected tools
            M-->>A: Tool results
            Note over A: Append results to message history
        end
    end
    A-->>U: Final response
```

A request can be answered directly without tools, or require one or more tool calls. The agent uses a bounded execution loop (five iterations in the current implementation). Embedding vectors are reduced to metadata before being returned to the LLM, avoiding unnecessary context consumption. The direct embedding endpoint returns the full vector.

## Available MCP Tools

| Tool | Input | Description |
| --- | --- | --- |
| `count_words` | `text` | Counts whitespace-separated words locally |
| `summarize_text` | `text` | Generates a concise summary using OpenRouter |
| `generate_embedding` | `text`, optional `input_type` | Generates a numerical embedding using the configured embedding model |
| `get_weather` | `city` | Resolves a city and retrieves current weather through Open-Meteo |

## Technology Stack

Python 3.13 · FastAPI · Uvicorn · MCP Python SDK · OpenAI Python SDK · OpenRouter · HTTPX · Open-Meteo · pytest · Docker · GitHub Actions

## Project Structure

```text
ai-text-assistant/
├── app/
│   ├── api/                 # Health, chat, and direct tool routes
│   ├── services/            # Agent, LLM, MCP, and exception handling
│   └── main.py              # FastAPI application
├── mcp_server/
│   ├── tools/               # External API tools
│   └── server.py            # MCP tool registration
├── shared/
│   └── openrouter.py        # Shared retry and error handling
├── scripts/
│   └── agent_demo.py        # Interactive terminal demo
├── tests/                   # Automated tests
├── .github/workflows/       # CI configuration
├── Dockerfile
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.13
- Git
- An OpenRouter API key with access to a tool-capable chat model and an embedding model
- Docker (optional, for container deployment)

### Installation

```powershell
git clone https://github.com/Quang365/ai-text-assistant.git
cd ai-text-assistant
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use a branch containing the agent implementation if it has not yet been merged into the default branch.

### Configuration

Create a `.env` file in the project root:

```dotenv
OPENROUTER_API_KEY=your-api-key
OPENROUTER_MODEL=your-chat-model-id
OPENROUTER_EMBEDDING_MODEL=your-embedding-model-id
```

Select valid model IDs from [OpenRouter](https://openrouter.ai/models). The chat model must support tool calling, and the embedding model must support the embeddings endpoint. Both operations use the same API key. Never commit `.env` or expose API credentials.

### Run the API

```powershell
python -m uvicorn app.main:app --reload
```

- Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

### Run the interactive agent demo

```powershell
python -m scripts.agent_demo
```

Enter a natural-language request at the `User:` prompt.

## API Reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Application entry point |
| GET | `/health` | Health check |
| POST | `/chat` | Agent-driven natural-language interaction |
| POST | `/tools/count-words` | Direct word count |
| POST | `/tools/summarize` | Direct text summarization |
| POST | `/tools/embeddings` | Direct embedding generation |

### Agent chat

`POST /chat`

```json
{"message": "Count the words in 'Hello world'."}
```

Illustrative response:

```json
{"response": "The text contains 2 words."}
```

### Direct word count

`POST /tools/count-words`

```json
{"text": "Hello world"}
```

```json
{"word_count": 2}
```

### Direct summarization

`POST /tools/summarize`

```json
{"text": "MCP provides a standardized interface for connecting AI applications to external tools and services."}
```

Illustrative response:

```json
{"result": "MCP standardizes how AI applications connect to tools and services."}
```

### Direct embeddings

`POST /tools/embeddings`

```json
{"text": "Hello world"}
```

The response contains `model`, `dimensions`, and `embedding` (the full numerical vector). Dimensions depend on the configured model.

### Example agent prompts

| Scenario | Prompt |
| --- | --- |
| Direct conversation | Hello, how are you? |
| Local tool | Count the words in 'Model Context Protocol'. |
| Summarization | Summarize this text: MCP connects AI applications to external tools. |
| Embeddings | Generate an embedding for 'Hello world'. |
| External API | What is the weather in Brisbane? |
| Multiple tools | Count the words in 'Hello world' and tell me the weather in Brisbane. |

Tool selection and natural-language responses may vary with the configured LLM.

## Error Handling and Reliability

- Request validation rejects empty or whitespace-only input.
- The agent validates tool names and parses tool arguments before invocation.
- Tool errors are returned to the agent so it can attempt recovery or explain the failure.
- OpenRouter transient errors are retried with exponential backoff, up to three attempts per request.
- Authentication errors and non-retryable status codes are surfaced without retrying.
- MCP sessions are closed after execution.

| HTTP status | Meaning |
| --- | --- |
| 422 | Invalid API input |
| 500 | Agent execution failure |
| 502 | Upstream LLM or MCP tool error |
| 503 | MCP communication failure |

A successful `/chat` response does not necessarily mean every requested tool succeeded; the response may explain a tool failure.

## Docker Deployment

Build the image:

```powershell
docker build -t ai-text-assistant:latest .
```

Run the container:

```powershell
docker run --rm -p 8000:8000 --env-file .env ai-text-assistant:latest
```

Open http://localhost:8000/docs to interact with the API. The MCP server runs as a subprocess inside the application container. Environment variables are supplied at runtime; changing `.env` requires restarting the container, not rebuilding the image.

## Testing and Continuous Integration

```powershell
python -m pytest -v
```

The automated test suite covers API validation, health checks, agent execution, MCP discovery and invocation, OpenRouter retry behavior, and weather integration. External services are mocked in unit tests so real API credentials are not required for those tests.

The CI workflow runs automated tests and builds the Docker image. Live end-to-end verification is performed separately with valid OpenRouter credentials.

## Development Workflow

```mermaid
flowchart LR
    F[Feature / Fix branch] -->|Pull request| D[dev]
    D -->|Integration testing| U[uat]
    U -->|Acceptance testing| M[main]
```

Create feature branches from `dev`, commit changes incrementally, and open pull requests for review. Verify automated checks and relevant live API behavior before promoting changes to `uat` and `main`.

## Troubleshooting

| Issue | Suggested action |
| --- | --- |
| OpenRouter 400 | Check model IDs, supported parameters, and provider error details |
| OpenRouter 401 | Verify the API key |
| OpenRouter 429 | Check account quota and rate limits |
| Embedding provider degraded | Try an available embedding model or wait for provider recovery |
| MCP connection closed | Check server startup, dependencies, and environment configuration |
| Docker environment changes not applied | Stop and recreate the container with `--env-file .env` |

## Current Scope and Limitations

This project is a stateless, single-agent implementation. It does not yet include persistent conversation memory, authentication, streaming, database integration, or multi-agent orchestration. Live LLM and embedding requests depend on provider availability, model capabilities, and account limits. The weather tool uses city-name geocoding, which may be ambiguous for cities with identical names.

## References

- [Model Context Protocol](https://modelcontextprotocol.io/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [OpenRouter](https://openrouter.ai/docs)
- [Open-Meteo](https://open-meteo.com/)
- [Docker](https://docs.docker.com/)
