# AI Text Assistant

## 1. Setup

### Create and activate virtual environment (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
pip install -r requirements.txt
pip install pytest pytest-asyncio httpx
```

### Configure environment variables

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=your-api-key
OPENROUTER_MODEL=your-chat-model
OPENROUTER_EMBEDDING_MODEL=your-embedding-model
```

## 2. Run Application

```powershell
python -m uvicorn app.main:app --reload
```

- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

Press `Ctrl + C` to stop the application.

## 3. Run Tests

```powershell
pytest -v
```

## 4. Docker

### Build image

```powershell
docker build -t ai-text-assistant:latest .
```

### Run container

```powershell
docker run --rm -p 8000:8000 --env-file .env ai-text-assistant:latest
```

- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

