# AI Text Assistant

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![MCP](https://img.shields.io/badge/Protocol-MCP-555555) ![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white) ![Testing](https://img.shields.io/badge/Testing-pytest-0A9EDC)

An LLM-driven assistant and Text-to-SQL agent built with FastAPI, the Model Context Protocol (MCP), Google MCP Toolbox for Databases, and PostgreSQL. The project explores how an agent can discover tools, retrieve relevant database schemas, generate read-only SQL, and answer natural-language questions using actual query results.

The banking database contains synthetic data for demonstration and evaluation, not real customer records.

## Features

- Iterative LLM-driven tool selection, dynamic discovery, multi-server routing and session cleanup using the MCP Python SDK.
- Local text-processing and weather tools, plus parameterized banking query tools.
- Dynamic Text-to-SQL using selected built-in PostgreSQL tools from Google MCP Toolbox.
- Custom schema-linking tools for lexical, semantic and hybrid retrieval, detailed schema inspection, and foreign-key join path discovery.
- SQL syntax-tree validation, automatic result limits, and a read-only PostgreSQL role.
- Swagger UI, direct REST endpoints, automated tests, Docker Compose deployment and evaluation scripts.

## Architecture

```mermaid
flowchart TD
    U[User / Swagger UI] --> F[FastAPI]
    F -->|POST /chat| A[Agent Host]
    F -->|Direct tool endpoints| C[MCP Client]
    A <-->|Messages and tool calls| L[OpenRouter chat model]
    A <-->|Discover and invoke tools| C
    C <-->|stdio| P[Python MCP Server]
    C <-->|Streamable HTTP| T[Google MCP Toolbox]
    P --> W[Text and weather tools]
    P --> S[Schema linking tools]
    W --> V[Voyage AI embeddings]
    W --> L
    W --> M[Open-Meteo]
    S --> V
    S --> G[Schema catalog and FK graph]
    G -->|list_tables via MCP| T
    T --> B[(PostgreSQL)]
    A -->|Validate and rewrite generated SQL| Q[SQL guard]
    Q --> C
```

The LLM chooses a tool but does not execute it directly. The Agent Host validates the tool call, routes it to the appropriate MCP session, appends the result to the message history, and requests the next LLM response. A bounded loop prevents indefinite execution (five iterations by default; ten in schema-linking mode).

### Agent modes

| Mode | Available tools | Purpose |
| --- | --- | --- |
| `default` | Python MCP tools and six predefined banking tools | General assistance and predefined database queries |
| `text_to_sql` | `list_tables`, `execute_sql` | Baseline dynamic SQL generation |
| `schema_linking` | `search_schema`, `get_table_schema`, `find_schema_join_paths`, `execute_sql` | Schema-aware dynamic SQL generation |

The two Text-to-SQL modes use the same database and SQL execution guard. The difference is how the agent discovers relevant schema information.

### Schema-aware workflow

```mermaid
flowchart LR
    Q[Question] --> S[search_schema]
    S --> I[get_table_schema]
    I --> J{Join path unclear?}
    J -->|Yes| P[find_schema_join_paths]
    J -->|No| L[Generate SQL]
    P --> L
    L --> V[Validate and limit SQL]
    V --> E[execute_sql]
    E --> R[Answer from results]
```

The diagram shows the intended workflow, not a fixed chain: the agent decides when to call tools, can inspect additional tables, and can retry a failed query.

## MCP tools

### Python MCP server

| Tool | Purpose |
| --- | --- |
| `count_words` | Count whitespace-separated words |
| `summarize_text` | Summarize text using OpenRouter |
| `generate_embedding` | Generate vectors using Voyage AI |
| `get_weather` | Retrieve current weather via Open-Meteo |
| `search_schema` | Rank relevant tables and columns using lexical, semantic or hybrid retrieval |
| `get_table_schema` | Inspect enriched columns, keys and constraints |
| `find_schema_join_paths` | Discover candidate foreign-key paths and bridge tables |

### Google MCP Toolbox

The toolsets are configured in `toolbox/tools.yaml`.

| Toolset | Tools |
| --- | --- |
| `banking-tools` | `search_customers`, `get_customer_accounts`, `get_account_transactions`, `get_customer_loans`, `get_branch_statistics`, `get_customer_financial_summary` |
| `text-to-sql-tools` | `list_tables` (built-in schema discovery), `execute_sql` (built-in SQL execution) |

The predefined banking tools use parameterized SQL. The dynamic tools are configured selectively rather than exposing the entire prebuilt PostgreSQL toolset.

## Schema linking

The synthetic banking schema consists of 12 tables, 49 columns and 13 foreign-key relationships.

| Technique | Implementation |
| --- | --- |
| Schema catalog and business metadata | `schema_service.py`, `app/metadata/banking_schema_metadata.json` |
| Lexical retrieval | Weighted token matching in `schema_linking_service.py` |
| Semantic retrieval | Voyage AI embeddings and cosine similarity in `schema_linking_service.py` |
| Hybrid retrieval | Reciprocal Rank Fusion (RRF) in `schema_linking_service.py` |
| Schema vector index | Table and column documents, batch embeddings and fingerprint-based cache in `schema_index_service.py` |
| Graph-based schema linking | NetworkX multigraph, join paths and graph expansion in `schema_graph_service.py` |
| Custom MCP tools | `mcp_server/tools/schema.py` |

The vector index contains 61 schema documents (one per table or column). With the configured default model, `voyage-4-lite`, the tested embeddings have 1,024 dimensions. Schema documents are embedded as documents and user questions as queries. The local cache at `.cache/schema_embeddings.json` avoids re-embedding unchanged schema documents. Query embeddings still require Voyage AI calls.

The custom MCP search defaults to semantic retrieval. The agent inspects full table metadata before SQL generation and can request join paths when necessary. Graph paths are candidates; the shortest path is not always the correct business relationship.

## SQL safeguards

- Parse generated SQL with `pglast`; allow a single SELECT statement and read-only CTEs.
- Reject SELECT INTO, locking clauses, disallowed function calls and explicit non-public relation schemas.
- Rewrite the outer result limit to at most 100 rows, retaining smaller valid limits.
- Use `toolbox_user` with SELECT grants, read-only transaction defaults, a 10-second statement timeout and a 2-second lock timeout.
- Use actual tool results rather than fabricated records and flag potentially truncated results.

The SQL guard is implemented in `app/services/sql_guard.py` and enforced by the agent before invoking `execute_sql`. Database permissions in `database/03_permissions.sql` provide an independent protection layer. The raw Toolbox endpoint is intended for local trusted development, not public exposure. These safeguards are not a substitute for production authentication, authorization and security review.

## Project structure

```text
ai-text-assistant/
├── app/
│   ├── api/                 # Health, chat and direct tool endpoints
│   ├── metadata/            # Banking business descriptions and synonyms
│   ├── services/            # Agent, LLM, MCP, schema linking and SQL guard
│   └── main.py
├── mcp_server/
│   ├── tools/               # Schema and weather tools
│   └── server.py
├── shared/                  # OpenRouter and Voyage AI clients
├── database/                # Schema, synthetic seed data and permissions
├── toolbox/tools.yaml       # Google MCP Toolbox sources, tools and toolsets
├── evaluation/              # Evaluation dataset and local results
├── scripts/                 # Interactive demos and evaluation
├── tests/
├── .github/workflows/ci.yml
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Getting started

### Prerequisites

- Docker with Docker Compose, Git and Python 3.13 for local development and evaluation scripts.
- An [OpenRouter](https://openrouter.ai/) API key and a chat model that supports tool calling.
- A [Voyage AI](https://www.voyageai.com/) API key for embeddings and semantic/hybrid schema linking.

### Configuration

Clone the repository if needed and switch to the branch containing the current implementation:

```powershell
git clone https://github.com/Quang365/ai-text-assistant.git
cd ai-text-assistant
```

From the repository root (PowerShell):

```powershell
Copy-Item .env.example .env
```

Edit `.env` before running the application:

```dotenv
OPENROUTER_API_KEY=your-openrouter-api-key
OPENROUTER_MODEL=your-tool-capable-chat-model
VOYAGE_API_KEY=your-voyage-api-key
VOYAGE_EMBEDDING_MODEL=voyage-4-lite

POSTGRES_DB=banking_db
POSTGRES_USER=banking_admin
POSTGRES_PASSWORD=your-local-db-password
TOOLBOX_DB_USER=toolbox_user
TOOLBOX_DB_PASSWORD=your-local-toolbox-password

POSTGRES_HOST=localhost
POSTGRES_PORT=5433
MCP_TOOLBOX_URL=http://localhost:5000/mcp/banking-tools
MCP_TEXT_TO_SQL_URL=http://localhost:5000/mcp/text-to-sql-tools
```

Keep the database and Toolbox role names as shown for the supplied initialization SQL. Choose actual model IDs and passwords, and never commit real credentials. OpenRouter is used for chat and summarization; Voyage AI is used for embeddings. Do not send real banking or confidential data to external model providers.

### Option A: Run the full stack in Docker

```powershell
docker compose up -d --build
docker compose ps
docker compose logs --tail 100 app
```

- Swagger UI: http://localhost:8000/docs
- Health check: http://localhost:8000/health
- Toolbox: http://localhost:5000
- PostgreSQL: `localhost:5433` (default host port)

Within Docker, Toolbox connects to `postgres:5432` and the app connects to `toolbox:5000`. The two MCP URLs for the app container are overridden by Compose, while host-side scripts use the URLs from `.env`.

Stop the stack with `docker compose down`. PostgreSQL data is retained in its named volume. Database initialization scripts run on first creation of that volume, not every restart.

After changing environment values, recreate the affected containers with `docker compose up -d`. The schema embedding cache lives inside the application container unless a persistent mount is configured.

### Option B: Run the API locally

Start only the database and Toolbox containers:

```powershell
docker compose stop app
docker compose up -d postgres toolbox
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Open http://localhost:8000/docs. Do not run the Docker app and local Uvicorn on port 8000 at the same time.

## API reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Application entry point |
| GET | `/health` | Application health check |
| POST | `/chat` | Agent-driven natural-language interaction |
| POST | `/tools/count-words` | Direct word count |
| POST | `/tools/summarize` | Direct summarization |
| POST | `/tools/embeddings` | Direct embedding generation |

### Example chat requests

Send the following JSON bodies to `POST /chat` in Swagger UI:

```json
{"message": "Find the customer named 'Customer 12' and list their accounts.", "mode": "default"}
```

```json
{"message": "How many active bank accounts are there?", "mode": "text_to_sql"}
```

```json
{"message": "Which five customers have the highest total outstanding loan balance?", "mode": "schema_linking"}
```

Responses contain a `response` string. Direct text endpoints accept `{"text": "Hello world"}`; the direct embedding endpoint returns the model, dimensions and full vector, whereas the agent receives compact embedding metadata.

## Terminal demos

With PostgreSQL and Toolbox running and the Python environment activated:

```powershell
python -m scripts.agent_demo
python -m scripts.agent_demo --mode text_to_sql
python -m scripts.agent_demo --mode schema_linking
```

Additional demonstrations:

```powershell
python -m scripts.multi_mcp_demo
python -m scripts.toolbox_mcp_demo
python -m scripts.text_to_sql_demo
python -m scripts.schema_catalog_demo
python -m scripts.schema_embedding_demo
python -m scripts.semantic_schema_linking_demo
python -m scripts.schema_graph_demo
python -m scripts.schema_mcp_demo
```

## Evaluation

The dataset `evaluation/banking_text_to_sql_eval.json` includes 20 natural-language questions, relevant tables and columns, and reference SQL.

```powershell
python -m scripts.schema_linking_eval
python -m scripts.schema_graph_eval
python -m scripts.text_to_sql_eval --limit 2
```

- Schema-linking evaluation compares lexical, semantic and hybrid retrieval across Top-K settings using precision, recall, MRR and schema coverage.
- Graph evaluation consumes the schema-linking baseline results and measures coverage gains and additional context from graph expansion.
- End-to-end evaluation compares the two Text-to-SQL modes using execution accuracy (EX), execution success rate (ESR), latency, tool calls and iterations. Reference SQL and generated SQL are executed using the same database and result comparison logic. Extra output columns can count as incorrect even when the requested values are present.

Run `python -m scripts.text_to_sql_eval` for the full dataset (40 agent runs). Full end-to-end evaluation was not completed due to model-provider quota limits; no definitive accuracy comparison is claimed. API failures, rate limits and incomplete runs must be distinguished from SQL generation errors when interpreting results.

Reports are written under `evaluation/results/` and excluded from Git.

## Testing and continuous integration

```powershell
python -m pytest -q
```

CI runs on pushes and pull requests using Python 3.13 on Ubuntu. It installs pinned dependencies, runs the mocked test suite, validates the Compose configuration and builds the application Docker image. Live provider calls and full evaluation are not part of CI; dummy credentials are sufficient for the automated tests.

Tests cover API validation, agent modes and routing, MCP communication, OpenRouter retry behavior, SQL guard, schema catalog, embeddings, schema retrieval, graph operations and retrieval evaluation.

## Reliability and limitations

- Input validation, bounded agent iterations, session cleanup and provider error handling.
- HTTP 422 for invalid requests, 500 for agent failures, 502 for upstream/tool failures and 503 for MCP connection failures. A natural-language response can also report a tool failure.
- The implementation is stateless and single-agent, with no persistent conversation history, authentication or production access-control system.
- Live results depend on model capability, availability and rate limits. Schema retrieval is approximate and SQL validity does not guarantee semantic correctness.

## Troubleshooting

| Issue | Suggested action |
| --- | --- |
| OpenRouter 400/404 | Check model ID and tool-calling support |
| OpenRouter 429 | Check quota; run a smaller evaluation or wait for the quota to recover |
| Voyage AI 429 | Check provider request/token limits |
| MCP connection error | Check Toolbox status, URLs and server logs |
| Port already in use | Stop conflicting containers/processes or change the host port |
| PostgreSQL authentication failure | Check passwords and the initialized role; changing environment variables alone does not update existing database passwords |

## Development workflow

Feature/fix branch → pull request to `dev` → `uat` → `main`. Run automated tests and relevant live smoke tests before promotion.

## References

- [Model Context Protocol](https://modelcontextprotocol.io/)
- [Google MCP Toolbox for Databases](https://github.com/googleapis/genai-toolbox)
- [FastAPI](https://fastapi.tiangolo.com/)
- [OpenRouter](https://openrouter.ai/docs)
- [Voyage AI](https://docs.voyageai.com/)
- [PostgreSQL](https://www.postgresql.org/docs/)
- [NetworkX](https://networkx.org/)
- [Docker](https://docs.docker.com/)
