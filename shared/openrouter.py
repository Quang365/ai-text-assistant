import asyncio

from openai import (
    APIStatusError,
    APIConnectionError,
    AuthenticationError,
)


class LLMError(RuntimeError):
    """Raised when an OpenRouter API operation fails."""
    pass


RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


async def call_with_retry(request_func, max_retries=3):
    if max_retries < 1:
        raise ValueError("At least one attempt is required.")

    for attempt in range(max_retries):
        try:
            return await request_func()

        except AuthenticationError as exc:
            raise LLMError(
                "Invalid OpenRouter API key."
            ) from exc

        except APIStatusError as exc:
            if exc.status_code not in RETRYABLE_STATUS_CODES:

                print("OpenRouter error details:", exc.body)

                raise LLMError(
                    f"OpenRouter API error: {exc.status_code}"
                ) from exc

            if attempt == max_retries - 1:
                raise LLMError(
                    "OpenRouter service is unavailable."
                ) from exc

        except APIConnectionError as exc:
            if attempt == max_retries - 1:
                raise LLMError(
                    "Could not connect to OpenRouter."
                ) from exc

        await asyncio.sleep(2 ** attempt)