"""Model worker and ordered scheduling over admitted paged requests."""

from __future__ import annotations

from threading import current_thread
from typing import Protocol

import torch

from pagedcore.decoder import decode_paged, prefill_paged
from pagedcore.engine_types import FinishReason, RequestId, RequestState
from pagedcore.kv_cache import KVAllocator
from pagedcore.requests import ActiveRequests, GenerationRequest, PendingRequests
from pagedcore.weights import TinyLlamaWeights


class TokenModel(Protocol):
    def prefill(self, request: GenerationRequest, allocator: KVAllocator) -> int: ...

    def decode(
        self,
        requests: tuple[GenerationRequest, ...],
        tokens: tuple[int, ...],
        allocator: KVAllocator,
    ) -> tuple[int, ...]: ...


class PagedTokenModel:
    def __init__(self, weights: TinyLlamaWeights) -> None:
        self._weights = weights

    def prefill(self, request: GenerationRequest, allocator: KVAllocator) -> int:
        ids = torch.tensor(
            [request.inputs.prompt_ids], dtype=torch.int64, device=self._weights.embedding.device
        )
        logits = prefill_paged(ids, self._weights, allocator, request.request_id)
        return int(logits[0, -1].argmax().item())

    def decode(
        self,
        requests: tuple[GenerationRequest, ...],
        tokens: tuple[int, ...],
        allocator: KVAllocator,
    ) -> tuple[int, ...]:
        ids = torch.tensor(tokens, dtype=torch.int64, device=self._weights.embedding.device)[
            :, None
        ]
        logits = decode_paged(
            ids, self._weights, allocator, tuple(request.request_id for request in requests)
        )
        return tuple(int(token) for token in logits[:, -1].argmax(dim=-1).tolist())


class WorkerIteration:
    """Run one boundary: cleanup, one FIFO prefill, then one active decode batch."""

    def __init__(
        self,
        pending: PendingRequests,
        active: ActiveRequests,
        allocator: KVAllocator,
        model: TokenModel,
    ) -> None:
        pending.bind_worker()
        self._worker = current_thread()
        self._pending = pending
        self._active = active
        self._allocator = allocator
        self._model = model
        self._last_tokens: dict[RequestId, int] = {}

    def run_forever(self) -> None:
        while True:
            self.run_once()
            if not self._active.snapshot():
                self._pending.wait_for_work()

    def run_once(self) -> None:
        if current_thread() is not self._worker:
            raise RuntimeError("Worker iteration belongs to the model worker")
        for request in self._pending.remove_cancelled():
            reason = request.cancellation_reason
            if reason is not None:
                request.finish(reason)

        for request in self._active.snapshot():
            reason = request.cancellation_reason
            if reason is not None:
                request.finish(reason)
            if request.state in (
                RequestState.COMPLETED,
                RequestState.CANCELLED,
                RequestState.FAILED,
            ):
                self._allocator.release_all(request.request_id)
                self._active.remove(request.request_id)
                self._last_tokens.pop(request.request_id, None)

        admitted = self._active.try_admit_next(self._pending, self._allocator)
        if admitted is not None:
            if admitted.start_prefill():
                first_token = self._model.prefill(admitted, self._allocator)
                self._publish_choice(admitted, first_token)
                if admitted.state is RequestState.PREFILLING:
                    admitted.start_decode()
            else:
                reason = admitted.cancellation_reason
                if reason is not None:
                    admitted.finish(reason)

        batch = tuple(
            request
            for request in self._active.snapshot()
            if request.state is RequestState.DECODING and request.cancellation_reason is None
        )
        if batch:
            tokens = tuple(self._last_tokens[request.request_id] for request in batch)
            choices = self._model.decode(batch, tokens, self._allocator)
            if len(choices) != len(batch):
                raise ValueError("Model returned an unexpected decode batch size")
            for request, token in zip(batch, choices, strict=True):
                self._publish_choice(request, token)

    def _publish_choice(self, request: GenerationRequest, token: int) -> None:
        reason = request.cancellation_reason
        if reason is not None:
            request.finish(reason)
        elif token == 2 and not request.inputs.ignore_eos:
            request.finish(FinishReason.EOS)
        elif request.publish_token(token):
            if request.output_tokens == request.inputs.max_new_tokens:
                request.finish(FinishReason.LENGTH)
            else:
                self._last_tokens[request.request_id] = token
        else:
            reason = request.cancellation_reason
            if reason is not None:
                request.finish(reason)
