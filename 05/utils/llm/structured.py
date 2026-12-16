"""Typed answers from CLARIN models: structured output, an on-disk cache and retries.

    class Verdict(BaseModel):
        label: Literal["benign", "harmful"]
        reason: str

    v = ask("deepseek-v4-flash-0731", SYSTEM, prompt, Verdict)       # Verdict | None
    vs = ask_many("pllum-12b-instruct-2512", SYSTEM, prompts, Verdict)

- The answer is forced with `with_structured_output(schema, method="json_schema")`, the
  only method that works on every CLARIN judge (pllum has no tool-call parser).
- Each call is cached in `artifacts/llm_cache/<model>/<sha1>.json`, keyed by the model, the
  messages and the schema's JSON schema; changing the schema invalidates old answers.
  Only successful answers are reused; failures are recorded and retried on the next run.
- CLARIN limits requests per user (HTTP 429): rate limits and connection errors back off
  exponentially, a reply that does not fit the schema is retried a few times, any other
  API error fails at once. A call that never succeeds returns `None`.
"""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel
from tqdm.auto import tqdm

from ..infra import artifacts_dir
from .client import get_llm

_TRANSIENT = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)


def cache_path(model: str, system: str, user: str, schema: type[BaseModel]) -> Path:
    """Cache file of one call (exists only after the call was made)."""
    payload = json.dumps([model, system, user, schema.model_json_schema()], sort_keys=True)
    key = hashlib.sha1(payload.encode()).hexdigest()
    return artifacts_dir("llm_cache", model.replace("/", "_")) / f"{key}.json"


@lru_cache
def _structured(model: str, schema: type[BaseModel], max_tokens: int) -> Runnable:
    llm: BaseChatModel = get_llm(model, max_tokens=max_tokens)
    return llm.with_structured_output(schema, method="json_schema", include_raw=True)


def ask[T: BaseModel](
    model: str,
    system: str,
    user: str,
    schema: type[T],
    *,
    max_tokens: int = 1024,
    max_retries: int = 6,
    max_parse_retries: int = 2,
) -> T | None:
    """One cached call. Returns the parsed answer, or `None` if every attempt failed."""
    path = cache_path(model, system, user, schema)
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("parsed") is not None:
            return schema.model_validate(cached["parsed"])

    chain = _structured(model, schema, max_tokens)
    messages = [("system", system), ("human", user)]
    raw, error = "", ""
    retries = parse_retries = 0
    while True:
        try:
            out: dict[str, Any] = chain.invoke(messages)
        except openai.LengthFinishReasonError as e:
            # A reasoning model can spend the whole budget thinking and never answer:
            # retry with a doubled budget, then give up (the label becomes NA).
            error = f"{type(e).__name__}: {e}"
            if parse_retries >= max_parse_retries:
                break
            parse_retries += 1
            max_tokens *= 2
            chain = _structured(model, schema, max_tokens)
            continue
        except openai.ContentFilterFinishReasonError as e:
            error = f"{type(e).__name__}: {e}"
            break
        except _TRANSIENT as e:
            error = f"{type(e).__name__}: {e}"
            if retries >= max_retries:
                break
            time.sleep(2 ** (retries + 1))
            retries += 1
            continue
        except openai.APIError as e:
            error = f"{type(e).__name__}: {e}"
            break
        raw = str(out["raw"].content)
        if out["parsed"] is not None:
            parsed: T = out["parsed"]
            _write(path, raw=raw, parsed=parsed.model_dump())
            return parsed
        error = f"parse: {out['parsing_error']}"
        if parse_retries >= max_parse_retries:
            break
        parse_retries += 1
    _write(path, raw=raw, parsed=None, error=error)
    return None


def ask_many[T: BaseModel](
    model: str,
    system: str,
    users: list[str],
    schema: type[T],
    *,
    workers: int = 2,
    desc: str | None = None,
    **kwargs: Any,
) -> list[T | None]:
    """`ask` for many user messages, `workers` at a time (CLARIN limits requests per user).

    Answers keep the order of `users`. Cached answers return without calling the API.
    """

    def call(user: str) -> T | None:
        return ask(model, system, user, schema, **kwargs)

    with ThreadPoolExecutor(workers) as pool:
        return list(tqdm(pool.map(call, users), total=len(users), desc=desc or model))


def _write(path: Path, **record: Any) -> None:
    path.write_text(json.dumps(record, ensure_ascii=False))
