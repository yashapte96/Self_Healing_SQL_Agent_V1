"""Provider-independent LLM client with automatic Groq -> Hugging Face fallback.

All providers expose OpenAI-compatible chat-completion APIs. Credentials are
read exclusively from environment variables and are never logged.
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import ValidationError

from src.schemas import SQLGenerationResponse

logger = logging.getLogger(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
HF_BASE_URL = "https://router.huggingface.co/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class LLMError(Exception):
    """Base error for LLM client failures."""


class LLMResponseError(LLMError):
    """The provider returned a response that could not be parsed/validated."""


class AllProvidersFailedError(LLMError):
    """Every configured provider failed; message is actionable and secret-free."""


@dataclass(frozen=True)
class ProviderConfig:
    """Static configuration for one OpenAI-compatible provider."""

    name: str
    base_url: str
    api_key_env: str
    model_env: str
    default_model: str


@dataclass
class ProviderAttempt:
    """Outcome of a single provider attempt (used for tests and logging)."""

    provider: str
    model: str
    success: bool
    error: str | None = None


@dataclass
class GenerationResult:
    """Validated LLM output plus the provider metadata that produced it."""

    response: SQLGenerationResponse
    provider: str
    model: str
    attempts: list[ProviderAttempt] = field(default_factory=list)


PROVIDERS: dict[str, ProviderConfig] = {
    "groq": ProviderConfig(
        name="groq",
        base_url=GROQ_BASE_URL,
        api_key_env="GROQ_API_KEY",
        model_env="GROQ_MODEL",
        default_model="openai/gpt-oss-120b",
    ),
    "huggingface": ProviderConfig(
        name="huggingface",
        base_url=HF_BASE_URL,
        api_key_env="HF_TOKEN",
        model_env="HF_MODEL",
        default_model="deepseek-ai/DeepSeek-V3.2",
    ),
    "gemini": ProviderConfig(
        name="gemini",
        base_url=GEMINI_BASE_URL,
        api_key_env="GEMINI_API_KEY",
        model_env="GEMINI_MODEL",
        default_model="gemini-2.5-flash",
    ),
}

# Errors that justify trying the fallback provider.
RETRYABLE_ERRORS = (
    RateLimitError,          # HTTP 429
    InternalServerError,     # HTTP 5xx
    APIConnectionError,      # network / connection failures
    APITimeoutError,         # request timeouts
)

WRITE_MODE_INSTRUCTIONS = (
    "WRITE MODE ACTIVE: the target database is whitelisted for writes. If "
    "the question requires modifying data or creating tables, output the "
    "needed SQL in sql_query - SELECT for reads, or INSERT/UPDATE/DELETE/"
    "CREATE TABLE/DROP/ALTER/CREATE INDEX/PRAGMA etc. when the question "
    "explicitly requires it. When a request needs several operations (e.g. "
    "creating multiple tables), output them as separate statements "
    "separated by semicolons IN THE CORRECT DEPENDENCY ORDER (parents "
    "before children when CREATING so foreign keys resolve; children "
    "before parents when DROPPING so FK constraints don't block). Every "
    "non-SELECT statement "
    "requires explicit human confirmation before it executes. INSERT and "
    "UPDATE statements must reference ONLY column names present in the "
    "schema - never invent columns. For IDENTITY/auto-increment primary "
    "key columns, OMIT them from INSERT column lists so the engine "
    "generates values; never insert explicit identity values. When "
    "inserting rows into related tables, put parent tables FIRST in the "
    "batch and load child rows with INSERT ... SELECT that joins back to "
    "the parent on a unique column (e.g. INSERT INTO Orders (CustomerID, "
    "OrderDate) SELECT CustomerID, GETDATE() FROM Customers WHERE Email "
    "= 'a@b.c') instead of hardcoding IDs - hardcoded IDs fail when "
    "parents are empty or IDs differ. String "
    "literals use single quotes exactly once (e.g. 'Active'), never "
    "doubled quotes (''Active'') - doubled quotes are a syntax error in "
    "most engines."
)

SYSTEM_PROMPT = (
    "You are an expert relational database query generator. Given a database "
    "schema and a "
    "natural-language question, respond with ONLY a JSON object containing "
    'exactly these keys: "sql_query" (SQL text - normally a single '
    "statement; when the question has multiple independent parts you MAY "
    "return several SELECT/WITH statements separated by semicolons, each "
    "answering one part - never mix reads with writes), "
    '"reasoning" (a short explanation), and "tables_used" (a non-empty list '
    "of real table names from the schema). Never output anything outside "
    "the JSON object. Never "
    "generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, ATTACH "
    "or any other non-SELECT statement unless WRITE MODE instructions "
    "explicitly permit it. Use only tables and columns present in the "
    "provided schema."
)


def _is_retryable(exc: Exception) -> bool:
    """Return True for transient provider failures worth falling back on."""
    if isinstance(exc, RETRYABLE_ERRORS):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code >= 500
    if isinstance(exc, APIError):
        # Some SDK versions surface 429/5xx as generic APIError.
        status = getattr(exc, "status_code", None)
        return status is not None and (status == 429 or status >= 500)
    return False


class LLMClient:
    """Generates structured SQL responses with provider fallback."""

    def __init__(
        self,
        primary: str = "auto",
        timeout: float | None = None,
        max_retries: int = 2,
    ) -> None:
        if primary != "auto" and primary not in PROVIDERS:
            raise ValueError(
                f"Unknown provider '{primary}'. Choose from: auto, "
                f"{', '.join(PROVIDERS)}"
            )
        self.primary = primary
        self.timeout = timeout if timeout is not None else float(
            os.getenv("LLM_TIMEOUT_SECONDS", "60")
        )
        self.max_retries = max_retries
        self._clients: dict[str, OpenAI] = {}
        self.attempts: list[ProviderAttempt] = []

    # ------------------------------------------------------------------
    # Client construction
    # ------------------------------------------------------------------
    def _get_client(self, provider_name: str) -> OpenAI:
        if provider_name in self._clients:
            return self._clients[provider_name]
        cfg = PROVIDERS[provider_name]
        api_key = os.getenv(cfg.api_key_env)
        if not api_key:
            raise LLMError(
                f"Missing API key for provider '{provider_name}'. "
                f"Set the {cfg.api_key_env} environment variable."
            )
        client = OpenAI(
            base_url=cfg.base_url,
            api_key=api_key,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        self._clients[provider_name] = client
        return client

    def _model_for(self, provider_name: str) -> str:
        cfg = PROVIDERS[provider_name]
        return os.getenv(cfg.model_env) or cfg.default_model

    # ------------------------------------------------------------------
    # Ordered provider list: primary first, the other as fallback
    # ------------------------------------------------------------------
    def _provider_order(self) -> list[str]:
        others = [p for p in PROVIDERS if p != self.primary]
        return [self.primary, *others]

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def build_prompt(self, user_question: str, database_schema: str, *,
                     previous_sql: str | None = None,
                     error_message: str | None = None,
                     write_mode: bool = False,
                     dialect: str = "SQLite",
                     conversation_history: list[dict[str, Any]] | None = None
                     ) -> str:
        """Build the user prompt, including repair context on retries."""
        parts = [
            f"Target database dialect: {dialect}",
            "Database schema:\n" + database_schema,
        ]
        if conversation_history:
            lines = [
                f"Q: {h.get('question', '')} -> SQL: {h.get('sql', '')}"
                for h in conversation_history[-5:]
            ]
            parts.append(
                "Previous conversation (for context only - answer the "
                "latest question):\n" + "\n".join(lines)
            )
        parts.append(f"Question: {user_question}")
        if write_mode:
            parts.append(WRITE_MODE_INSTRUCTIONS)
        if previous_sql is not None and error_message:
            parts += [
                "A previous attempt produced this SQL:",
                previous_sql,
                f"It failed with this feedback: {error_message}",
                "Generate a corrected query that fixes this error while still "
                "answering the original question. Do not change the intent.",
            ]
        return "\n\n".join(parts)

    def generate(
        self,
        user_question: str,
        database_schema: str,
        *,
        previous_sql: str | None = None,
        error_message: str | None = None,
        write_mode: bool = False,
        dialect: str = "SQLite",
        conversation_history: list[dict[str, Any]] | None = None,
    ) -> GenerationResult:
        """Generate a validated SQLGenerationResponse, falling back on retryable errors."""
        prompt = self.build_prompt(
            user_question, database_schema,
            previous_sql=previous_sql, error_message=error_message,
            write_mode=write_mode, dialect=dialect,
            conversation_history=conversation_history,
        )
        if self.primary == "auto":
            return self._generate_race(prompt)
        errors: list[str] = []
        response_errors = 0
        for provider_name in self._provider_order():
            model = self._model_for(provider_name)
            result = None
            last_exc: LLMResponseError | None = None
            try:
                # One immediate resubmit absorbs transient malformed output.
                for _ in range(2):
                    try:
                        result = self._generate_with_provider(
                            provider_name, model, prompt)
                        break
                    except LLMResponseError as exc:
                        last_exc = exc
                if result is None:
                    raise last_exc or LLMResponseError(
                        "malformed structured output")
                self.attempts.append(
                    ProviderAttempt(provider=provider_name, model=model, success=True)
                )
                return result
            except LLMResponseError as exc:
                # Malformed structured output is a provider-quality failure:
                # worth trying the fallback provider before giving up.
                response_errors += 1
                logger.warning(
                    "Provider %s returned invalid structured output: %s",
                    provider_name, exc,
                )
                self.attempts.append(
                    ProviderAttempt(
                        provider=provider_name, model=model,
                        success=False, error="LLMResponseError",
                    )
                )
                errors.append(f"{provider_name}: malformed response")
            except Exception as exc:
                if not _is_retryable(exc):
                    raise
                logger.warning(
                    "Provider %s failed with retryable error: %s",
                    provider_name, type(exc).__name__,
                )
                self.attempts.append(
                    ProviderAttempt(
                        provider=provider_name, model=model,
                        success=False, error=type(exc).__name__,
                    )
                )
                errors.append(f"{provider_name}: {type(exc).__name__}")
        if response_errors and response_errors == len(errors):
            raise LLMResponseError(
                "All providers returned malformed structured output. "
                "Failures: " + "; ".join(errors)
            )
        raise AllProvidersFailedError(
            "All LLM providers failed. Check your API keys, quotas and network "
            "connection, then retry. Failures: " + "; ".join(errors)
        )

    def _generate_race(self, prompt: str) -> GenerationResult:
        """Race all configured providers in parallel; first valid wins.

        Both providers are free-tier, so cost is $0 - this purely minimizes
        latency. Providers without an API key are skipped. Any provider
        failure (including auth) only eliminates that provider; the race is
        lost only when every provider fails.
        """
        candidates = [
            name for name in PROVIDERS
            if os.getenv(PROVIDERS[name].api_key_env)
        ]
        if not candidates:
            raise LLMError(
                "Auto mode needs at least one provider key. Set "
                "GROQ_API_KEY, HF_TOKEN and/or GEMINI_API_KEY."
            )
        # Pre-build clients so lazy init doesn't race inside threads.
        usable = []
        for name in candidates:
            try:
                self._get_client(name)
                usable.append(name)
            except LLMError:
                continue
        candidates = usable
        if not candidates:
            raise LLMError("No usable LLM provider credentials found.")

        futures = {}
        with ThreadPoolExecutor(max_workers=len(candidates)) as pool:
            for name in candidates:
                futures[pool.submit(
                    self._generate_with_provider, name,
                    self._model_for(name), prompt,
                )] = name
            pending = set(futures)
            errors: list[str] = []
            resubmits: dict[str, int] = {}
            max_resubmits = 2
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    name = futures[fut]
                    model = self._model_for(name)
                    try:
                        result = fut.result()
                    except LLMResponseError:
                        # Malformed output is often transient - resubmit a
                        # couple of times before eliminating this provider.
                        if resubmits.get(name, 0) < max_resubmits:
                            resubmits[name] = resubmits.get(name, 0) + 1
                            new_fut = pool.submit(
                                self._generate_with_provider, name, model, prompt,
                            )
                            futures[new_fut] = name
                            pending.add(new_fut)
                            continue
                        logger.warning(
                            "Provider %s failed in race: malformed output", name
                        )
                        self.attempts.append(ProviderAttempt(
                            provider=name, model=model, success=False,
                            error="LLMResponseError",
                        ))
                        errors.append(f"{name}: malformed response")
                        continue
                    except Exception as exc:  # any failure eliminates provider
                        logger.warning(
                            "Provider %s failed in race: %s", name, type(exc).__name__
                        )
                        self.attempts.append(ProviderAttempt(
                            provider=name, model=model, success=False,
                            error=type(exc).__name__,
                        ))
                        errors.append(f"{name}: {type(exc).__name__}")
                        continue
                    self.attempts.append(ProviderAttempt(
                        provider=name, model=model, success=True,
                    ))
                    logger.info("Race won by provider %s (%s)", name, model)
                    return result
        raise AllProvidersFailedError(
            "All LLM providers failed in auto mode. Failures: "
            + "; ".join(errors)
        )

    def _chat_content(
        self, provider_name: str, model: str, messages: list[dict[str, str]]
    ) -> str:
        """Raw chat completion returning message content (JSON mode)."""
        client = self._get_client(provider_name)
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
        except BadRequestError:
            # Some routed models reject response_format; retry without it.
            completion = client.chat.completions.create(
                model=model, messages=messages, temperature=0.0,
            )
        content = completion.choices[0].message.content
        if not content:
            raise LLMResponseError("Provider returned an empty response.")
        return content

    def _generate_with_provider(
        self, provider_name: str, model: str, prompt: str
    ) -> GenerationResult:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        content = self._chat_content(provider_name, model, messages)
        try:
            data: dict[str, Any] = json.loads(self._extract_json(content))
            parsed = SQLGenerationResponse.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise LLMResponseError(
                f"Provider returned malformed or invalid structured output: {exc}"
            ) from exc
        return GenerationResult(response=parsed, provider=provider_name, model=model)

    # ------------------------------------------------------------------
    # Auxiliary structured calls (verification, summarization)
    # ------------------------------------------------------------------
    def chat_json(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[dict[str, Any], str, str]:
        """Generic JSON-mode call with provider fallback.

        Returns (parsed_dict, provider_used, model_used).
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        order = (list(PROVIDERS) if self.primary == "auto"
                 else self._provider_order())
        errors: list[str] = []
        for provider_name in order:
            model = self._model_for(provider_name)
            try:
                content = self._chat_content(provider_name, model, messages)
                return json.loads(self._extract_json(content)), provider_name, model
            except LLMResponseError as exc:
                logger.warning("Provider %s malformed aux output: %s",
                               provider_name, exc)
                errors.append(f"{provider_name}: malformed")
            except Exception as exc:
                if not _is_retryable(exc):
                    raise
                logger.warning("Provider %s aux call failed: %s",
                               provider_name, type(exc).__name__)
                errors.append(f"{provider_name}: {type(exc).__name__}")
        raise AllProvidersFailedError(
            "All providers failed for auxiliary call. " + "; ".join(errors)
        )

    def verify_sql(
        self,
        question: str,
        sql: str,
        schema: str,
        sample_rows: list[list[Any]],
        columns: list[str],
    ) -> dict[str, Any]:
        """Semantic check: does the SQL actually answer the question?

        Returns {"verdict": "pass"|"fail", "explanation": str}.
        """
        system = (
            "You are a meticulous SQL reviewer. Decide whether the given SQL "
            "correctly answers the user's question about the schema. "
            'Respond with ONLY JSON: {"verdict": "pass" or "fail", '
            '"explanation": "one sentence"}.'
        )
        user = (
            f"Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:\n{sql}\n\n"
            f"Columns: {columns}\nSample rows: {sample_rows[:5]}"
        )
        data, provider, model = self.chat_json(system, user)
        verdict = str(data.get("verdict", "pass")).lower()
        return {
            "verdict": "fail" if verdict == "fail" else "pass",
            "explanation": str(data.get("explanation", "")),
            "provider": provider,
            "model": model,
        }

    def summarize_results(
        self, question: str, sql: str, columns: list[str],
        rows: list[list[Any]], row_count: int,
    ) -> dict[str, Any]:
        """Plain-English summary of query results.

        Returns {"summary": str, "provider": str, "model": str}.
        """
        system = (
            "You are a data analyst. Summarize the query results in 1-3 "
            "plain-English sentences focused on what matters to the user. "
            'Respond with ONLY JSON: {"summary": "..."}.'
        )
        sample = rows[:10]
        user = (
            f"Question: {question}\nSQL:\n{sql}\n\n"
            f"Columns: {columns}\nRows ({row_count} total, showing "
            f"{len(sample)}): {sample}"
        )
        data, provider, model = self.chat_json(system, user)
        return {
            "summary": str(data.get("summary", "")),
            "provider": provider,
            "model": model,
        }

    @staticmethod
    def _extract_json(content: str) -> str:
        """Extract a JSON object from content, tolerating markdown fences."""
        text = content.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(
                line for line in lines if not line.strip().startswith("```")
            ).strip()
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return text[start : end + 1]
        return text
