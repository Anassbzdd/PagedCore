"""Check the pinned vLLM completion contract against PagedCore's public fixtures."""

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from transformers import AutoTokenizer

from pagedcore.config import MODEL_ID, MODEL_REVISION
from pagedcore.service import _tokenize_prompt

VLLM_VERSION = "0.21.0"
FIXTURES = Path(__file__).resolve().parents[1] / "tests/fixtures/reference_prompts.json"


def request(port: int, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    query = Request(
        f"http://127.0.0.1:{port}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(query, timeout=60) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise RuntimeError(f"Expected a JSON object from {path}")
    return result


def verify(port: int) -> None:
    if request(port, "/version").get("version") != VLLM_VERSION:
        raise RuntimeError(f"Expected vLLM {VLLM_VERSION}")
    fixtures = json.loads(FIXTURES.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    eos = fixtures["tokenizer"]["eos_token_id"]
    if tokenizer.eos_token_id != eos:
        raise RuntimeError("PagedCore tokenizer EOS ID differs from the fixture")

    for fixture in fixtures["prompts"]:
        name, prompt = fixture["name"], fixture["prompt"]
        expected_ids = fixture["input_ids"]
        if _tokenize_prompt(tokenizer, prompt) != tuple(expected_ids):
            raise RuntimeError(f"PagedCore prompt ID mismatch for {name}")
        completion = {
            "model": MODEL_ID,
            "prompt": prompt,
            "add_special_tokens": True,
            "temperature": 0.0,
            "max_tokens": 2,
            "stream": False,
            "return_token_ids": True,
            # Force EOS so the probe exercises both stopping paths.
            "allowed_token_ids": [eos],
        }
        for ignore_eos, finish_reason, count in ((False, "stop", 1), (True, "length", 2)):
            result = request(port, "/v1/completions", {**completion, "ignore_eos": ignore_eos})
            (choice,) = result["choices"]
            if choice["prompt_token_ids"] != expected_ids:
                raise RuntimeError(f"vLLM prompt ID mismatch for {name}")
            if (
                choice["finish_reason"] != finish_reason
                or choice["token_ids"] != [eos] * count
                or result["usage"]["completion_tokens"] != count
            ):
                raise RuntimeError(f"vLLM EOS policy mismatch for {name}, ignore_eos={ignore_eos}")

    print(f"Verified prompt IDs and vLLM EOS policy for {len(fixtures['prompts'])} fixtures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8001)
    verify(parser.parse_args().port)
