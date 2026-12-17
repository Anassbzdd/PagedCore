from collections.abc import AsyncIterable, AsyncIterator

from benchmarks.client import Frame, Observation, ScheduledRequest, StreamFailure

from pagedcore.config import MODEL_ID


def _usage(value: object) -> tuple[int, int]:
    if not isinstance(value, dict):
        raise StreamFailure("missing_usage")
    prompt = value.get("prompt_tokens")
    output = value.get("completion_tokens")
    if type(prompt) is not int or type(output) is not int:
        raise StreamFailure("missing_usage")
    return prompt, output


class VLLMAdapter:
    path = "/v1/completions"

    def payload(self, request: ScheduledRequest) -> dict[str, object]:
        return {
            "model": MODEL_ID,
            "prompt": request.prompt,
            "add_special_tokens": True,
            "temperature": 0,
            "ignore_eos": True,
            "max_tokens": request.max_new_tokens,
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        }

    async def observations(self, frames: AsyncIterable[Frame]) -> AsyncIterator[Observation]:
        finish_reason: str | None = None
        finish_count: int | None = None
        final_usage = False
        async for frame in frames:
            if frame.data == "[DONE]":
                if finish_reason is None:
                    raise StreamFailure("incomplete_stream")
                if not final_usage:
                    raise StreamFailure("missing_usage")
                yield Observation(finish_reason=finish_reason)
                return
            data = frame.json_object()
            if "error" in data:
                raise StreamFailure("server_stream_error")
            choices = data.get("choices")
            if not isinstance(choices, list) or final_usage:
                raise StreamFailure("invalid_stream")
            usage = data.get("usage")
            if not choices and finish_reason is not None:
                prompt, output = _usage(usage)
                if finish_count is not None and finish_count != output:
                    raise StreamFailure("output_count_mismatch")
                final_usage = True
                yield Observation(output_tokens=output, prompt_tokens=prompt)
                continue
            if len(choices) != 1 or not isinstance(choices[0], dict) or finish_reason is not None:
                raise StreamFailure("invalid_stream")
            choice = choices[0]
            index = choice.get("index")
            delta = choice.get("text")
            reason = choice.get("finish_reason")
            if (
                type(index) is not int
                or index != 0
                or not isinstance(delta, str)
                or (reason is not None and not isinstance(reason, str))
            ):
                raise StreamFailure("invalid_stream")
            prompt_count, output_count = _usage(usage) if usage is not None else (None, None)
            if reason is not None:
                finish_reason, finish_count = reason, output_count
            yield Observation(
                has_output=bool(delta), output_tokens=output_count, prompt_tokens=prompt_count
            )
