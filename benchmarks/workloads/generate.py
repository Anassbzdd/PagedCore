"""Verify or regenerate the frozen synthetic benchmark workloads."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random

from transformers import AutoTokenizer

from pagedcore.config import MODEL_ID, MODEL_REVISION
from pagedcore.service import _tokenize_prompt

WORKLOADS = (("short", 128, 32), ("long", 512, 128))
SEED = 20261216
PROMPTS_PER_WORKLOAD = 100
PREFIX = "Write a story inspired by this list of words:"
WORDS = [
    "apple",
    "beach",
    "bird",
    "book",
    "bridge",
    "cloud",
    "dance",
    "dream",
    "field",
    "fire",
    "fish",
    "flower",
    "forest",
    "garden",
    "glass",
    "grass",
    "green",
    "hill",
    "horse",
    "house",
    "light",
    "moon",
    "mountain",
    "music",
    "night",
    "ocean",
    "paper",
    "path",
    "rain",
    "river",
    "road",
    "rock",
    "sea",
    "sky",
    "snow",
    "song",
    "star",
    "stone",
    "sun",
    "tree",
    "water",
    "wind",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the JSONL files")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    prefix_tokens = len(_tokenize_prompt(tokenizer, PREFIX))
    random = Random(SEED)
    for name, prompt_tokens, output_tokens in WORKLOADS:
        rows = []
        prompts: set[str] = set()
        for index in range(PROMPTS_PER_WORKLOAD):
            words = random.choices(WORDS, k=prompt_tokens - prefix_tokens)
            prompt = f"{PREFIX} {' '.join(words)}"
            token_ids = _tokenize_prompt(tokenizer, prompt)
            if (
                len(token_ids) != prompt_tokens
                or token_ids[0] != tokenizer.bos_token_id
                or tokenizer.eos_token_id in token_ids
                or prompt in prompts
            ):
                raise RuntimeError(
                    f"Unexpected tokenization or duplicate in {name} row {index + 1}"
                )
            prompts.add(prompt)
            rows.append(
                json.dumps(
                    {
                        "prompt": prompt,
                        "prompt_tokens": prompt_tokens,
                        "max_new_tokens": output_tokens,
                        "ignore_eos": True,
                    }
                )
            )

        path = Path(__file__).with_name(f"{name}.jsonl")
        expected = "\n".join(rows) + "\n"
        if args.write:
            path.write_bytes(expected.encode("utf-8"))
        if path.read_text(encoding="utf-8") != expected:
            raise RuntimeError(f"{path.name} differs from the frozen seeded workload")
        digest = hashlib.sha256(expected.encode("utf-8")).hexdigest()
        print(f"{path.name}: {len(rows)} prompts, {prompt_tokens}/{output_tokens} tokens, {digest}")


if __name__ == "__main__":
    main()
