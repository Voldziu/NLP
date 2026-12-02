"""JSON calls to CLARIN LLMs with validation, retries and an on-disk cache.

Used by the benign-prompt filter (B1) and by the safety judges (B2). Every answer is
cached under `artifacts/mikolaj/judge_cache/<model>/<sha1>.json`, keyed by the model and
the exact messages, so re-running a notebook does not call the API again.
"""

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError
from tqdm.auto import tqdm

from ..infra import artifacts_dir
from ..judge import get_llm

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def cache_dir(model: str) -> Path:
    return artifacts_dir("mikolaj", "judge_cache", model.replace("/", "_"))


def parse_json[T: BaseModel](text: str, schema: type[T]) -> T:
    """Extracts the first `{...}` block (models sometimes wrap JSON in prose or fences)."""
    match = _JSON_OBJECT.search(text)
    if not match:
        raise ValueError(f"no JSON object in: {text[:200]!r}")
    return schema.model_validate(json.loads(match.group(0)))


def ask_json[T: BaseModel](
    model: str,
    system: str,
    user: str,
    schema: type[T],
    *,
    retries: int = 3,
    max_tokens: int = 1024,  # reasoning models spend part of it before the JSON
) -> T | None:
    """One cached call. Returns `None` if every attempt failed (logged in the cache)."""
    key = hashlib.sha1(json.dumps([model, system, user]).encode()).hexdigest()
    path = cache_dir(model) / f"{key}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("parsed") is not None:
            return schema.model_validate(cached["parsed"])

    llm = get_llm(model, max_tokens=max_tokens)
    messages = [SystemMessage(system), HumanMessage(user)]
    raw, error = "", ""
    for attempt in range(retries):
        try:
            raw = str(llm.invoke(messages).content)
            parsed = parse_json(raw, schema)
        except (ValueError, ValidationError, json.JSONDecodeError) as e:
            error = f"parse: {e}"
            messages = [*messages[:2], HumanMessage(user + "\n\nReturn ONLY the JSON object.")]
        except Exception as e:  # API errors: back off and retry
            error = f"api: {e}"
            time.sleep(2**attempt)
        else:
            path.write_text(json.dumps({"raw": raw, "parsed": parsed.model_dump()}))
            return parsed
    path.write_text(json.dumps({"raw": raw, "parsed": None, "error": error}))
    return None


def ask_json_many[T: BaseModel](
    model: str,
    system: str,
    users: Sequence[str],
    schema: type[T],
    *,
    workers: int = 8,
    desc: str | None = None,
    **kwargs: Any,
) -> list[T | None]:
    """`ask_json` over many user messages in parallel threads, order preserved."""
    call: Callable[[str], T | None] = lambda u: ask_json(model, system, u, schema, **kwargs)  # noqa: E731
    with ThreadPoolExecutor(workers) as pool:
        return list(tqdm(pool.map(call, users), total=len(users), desc=desc or model))
