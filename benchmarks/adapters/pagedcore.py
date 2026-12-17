from collections.abc import AsyncIterable, AsyncIterator

from benchmarks.client import Frame, Observation, ScheduledRequest, StreamFailure


class PagedCoreAdapter:
    path = "/v1/generate"

    def payload(self, request: ScheduledRequest) -> dict[str, object]:
        return {
            "prompt": request.prompt,
            "max_new_tokens": request.max_new_tokens,
            "ignore_eos": True,
        }

    async def observations(self, frames: AsyncIterable[Frame]) -> AsyncIterator[Observation]:
        count = 0
        request_id: str | None = None
        async for frame in frames:
            if frame.event == "error":
                raise StreamFailure("server_stream_error")
            data = frame.json_object()
            current_id = data.get("request_id")
            delta = data.get("text_delta")
            if (
                not isinstance(current_id, str)
                or not current_id
                or (request_id is not None and current_id != request_id)
                or not isinstance(delta, str)
            ):
                raise StreamFailure("invalid_stream")
            request_id = current_id
            if frame.event == "token":
                index = data.get("index")
                if type(index) is not int or index != count:
                    raise StreamFailure("invalid_token_index")
                count += 1
                yield Observation(has_output=bool(delta), output_tokens=count)
            elif frame.event == "done":
                reason = data.get("finish_reason")
                total = data.get("output_tokens")
                if type(total) is not int or total != count:
                    raise StreamFailure("output_count_mismatch")
                if not isinstance(reason, str):
                    raise StreamFailure("invalid_stream")
                yield Observation(has_output=bool(delta), output_tokens=count, finish_reason=reason)
                return
            else:
                raise StreamFailure("invalid_stream")
