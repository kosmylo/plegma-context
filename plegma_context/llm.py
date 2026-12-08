"""Ollama client: the native /api/generate endpoint without streaming, settings from .env, answers cached on disk."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests


def _server_ids(value: str) -> dict:
    """One serverId for every model, or `model=id` pairs separated by commas."""
    value = value.strip()
    if "=" not in value:
        return {"*": value} if value else {}
    return dict(pair.strip().split("=", 1) for pair in value.split(",") if "=" in pair)


def _endpoint(url: str, server_id: str | None) -> str:
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    if not path.endswith("/generate"):
        path += "/api/generate"
    query = dict(parse_qsl(parts.query))
    if server_id:
        query["serverId"] = server_id
    return urlunsplit((parts.scheme, parts.netloc, path, urlencode(query), ""))


class LLMError(RuntimeError):
    """A request that the Ollama server did not answer, or a model outside the whitelist."""


class Ollama:
    """Settings in .env: OLLAMA_URL, OLLAMA_KEY, OLLAMA_SERVER_ID, MODEL_NAME, ALLOWED_MODELS, LLM_TEMPERATURE."""

    def __init__(self, cfg: dict):
        llm = cfg["llm"]
        self.url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        self.key = os.getenv("OLLAMA_KEY", "")
        self.server_ids = _server_ids(os.getenv("OLLAMA_SERVER_ID", ""))
        self.default_model = os.getenv("MODEL_NAME", "mistral-nemo:12b")
        self.allowed = [m.strip() for m in os.getenv("ALLOWED_MODELS", "").split(",") if m.strip()]
        self.temperature = float(os.getenv("LLM_TEMPERATURE", "0.0"))
        self.format, self.think, self.seed = llm["format"], llm.get("think"), llm["seed"]
        self.max_tokens = llm.get("max_tokens")
        self.timeout, self.retries = llm["timeout_s"], llm["retries"]
        self.requests = 0
        self._lock = threading.Lock()
        self._file = Path(cfg["paths"]["work_dir"]) / "llm_cache.jsonl"
        self._cache = {}
        if self._file.exists():
            with open(self._file, encoding="utf-8") as fh:
                for line in fh:
                    item = json.loads(line)
                    self._cache[item["key"]] = item["response"]

    def model(self, name: str | None = None) -> str:
        name = name or self.default_model
        if self.allowed and name not in self.allowed:
            raise LLMError(f"Model {name} is outside ALLOWED_MODELS ({', '.join(self.allowed)}).")
        return name

    def generate(self, prompt: str, system: str = "", model: str | None = None, schema: dict | None = None) -> str:
        """The model's answer to one prompt. A JSON schema asks for JSON output."""
        body = {"model": self.model(model), "prompt": prompt, "system": system, "stream": False,
                "options": {"temperature": self.temperature, "seed": self.seed}}
        if schema is not None and self.format != "none":
            body["format"] = schema if self.format == "schema" else "json"
        level = self.think.get(body["model"]) if isinstance(self.think, dict) else self.think
        if level is not None:  # Ollama refuses a thinking level for a model without thinking
            body["think"] = level
        limit = self.max_tokens.get(body["model"]) if isinstance(self.max_tokens, dict) else self.max_tokens
        if limit:  # ends an answer that runs on, such as endless whitespace inside JSON
            body["options"]["num_predict"] = int(limit)
        key = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        answer = self._post(body)
        with self._lock:
            self._cache[key] = answer
            self.requests += 1
            self._file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "model": body["model"], "response": answer}, ensure_ascii=False) + "\n")
        return answer

    def _post(self, body: dict) -> str:
        url = _endpoint(self.url, self.server_ids.get(body["model"], self.server_ids.get("*")))
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        problem = ""
        for attempt in range(self.retries + 1):
            try:
                r = requests.post(url, json=body, headers=headers, timeout=self.timeout)
            except requests.RequestException as err:
                problem = type(err).__name__
            else:
                if r.ok:
                    return r.json().get("response", "")
                problem = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code < 500 and r.status_code not in (408, 429):
                    break
            if attempt < self.retries:
                time.sleep(2 ** attempt)
        raise LLMError(f"Ollama request to {url.split('?')[0]} failed. {problem}")
