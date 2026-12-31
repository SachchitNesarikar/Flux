from __future__ import annotations

from collections import deque
from typing import Callable, Iterable

from engine.request import RequestState


class InferenceEngine:
    """Single-request-forward FIFO inference engine with chunked prefill.

    Each step:
      1. Enqueue newly released requests and admit FIFO up to max_active.
      2. Advance already-decoding requests by one token, in admission order
         (at most max_decodes_per_step of them, if set).
      3. Advance exactly one prefill chunk for the oldest active prefill request.

    A completed prompt's final prefill logits produce its first generated token.
    EOS is treated as an ordinary token: the full output budget is always emitted.
    """

    def __init__(self, target, device: str, max_active: int = 8,
                 prefill_chunk_size: int = 128, eos_id: int | None = None,
                 max_decodes_per_step: int | None = None):
        if prefill_chunk_size <= 0:
            raise ValueError("prefill_chunk_size must be positive")
        max_active = int(max_active)
        if not 1 <= max_active <= 8:
            raise ValueError("max_active must be in [1, 8]")
        if max_decodes_per_step is not None and max_decodes_per_step < 1:
            raise ValueError("max_decodes_per_step must be positive")
        self.max_decodes_per_step = max_decodes_per_step
        self.last_token_logits_only = False
        self.target = target
        self.device = device
        self.max_active = max_active
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.eos_id = eos_id
        self.pending: deque[RequestState] = deque()
        self.active: list[RequestState] = []
        self.seen_ids: set[str] = set()

    def _forward(self, input_ids: list[int], past_key_values, cache_position: int):
        """Return (last-position logits, updated cache) for one request.

        Lazy torch import keeps scheduling and canary tests runnable without CUDA.
        Qwen2 uses cache_position and position_ids for exact absolute positions.
        """
        import torch

        ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        positions = torch.arange(
            cache_position, cache_position + len(input_ids),
            dtype=torch.long, device=self.device,
        ).unsqueeze(0)
        logits_options = {"logits_to_keep": 1} if self.last_token_logits_only else {}
        with torch.inference_mode():
            outputs = self.target(
                input_ids=ids,
                past_key_values=past_key_values,
                use_cache=True,
                cache_position=positions[0],
                position_ids=positions,
                **logits_options,
            )
        return outputs.logits[0, -1], outputs.past_key_values

    @staticmethod
    def _argmax_lowest(logits) -> int:
        """Greedy argmax with the lowest token ID winning ties."""
        try:
            import torch
            if isinstance(logits, torch.Tensor):
                return int(torch.argmax(logits, dim=-1).item())
        except ImportError:
            pass
        values = list(logits)
        if not values:
            raise ValueError("logits cannot be empty")
        best_id = 0
        best_value = values[0]
        for token_id, value in enumerate(values[1:], start=1):
            if value > best_value:
                best_id, best_value = token_id, value
        return int(best_id)

    def _commit(self, state: RequestState, token_id: int, emit: Callable[[str, int], None]):
        if state.completed:
            raise RuntimeError("cannot commit to a completed request")
        if len(state.generated) >= state.output_tokens:
            raise RuntimeError("request exceeded its output budget")
        token_id = int(token_id)
        state.generated.append(token_id)
        emit(state.request_id, token_id)
        if len(state.generated) == state.output_tokens:
            state.completed = True
            state.phase = "done"

    def _admit(self):
        while self.pending and len(self.active) < self.max_active:
            self.active.append(self.pending.popleft())

    def _prefill_forward(self, input_ids, past_key_values, cache_position, final):
        return self._forward(input_ids, past_key_values, cache_position)

    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        for request in arrivals:
            state = RequestState.from_request(request)
            if state.request_id in self.seen_ids:
                raise ValueError(f"duplicate request_id: {state.request_id}")
            self.seen_ids.add(state.request_id)
            self.pending.append(state)

        self._admit()

        # Decode all requests that were already in decode phase at step entry.
        # self.active is in admission order, so a cap favours the oldest streams;
        # younger ones wait until an older stream finishes.
        decoding = [s for s in self.active if s.phase == "decode"]
        for state in decoding[:self.max_decodes_per_step]:
            token_to_feed = state.generated[-1]
            logits, cache = self._forward(
                [token_to_feed], state.past_key_values, state.cache_length
            )
            state.past_key_values = cache
            state.cache_length += 1
            self._commit(state, self._argmax_lowest(logits), emit)

        # One FIFO prefill chunk per step, after all existing decode work.
        prefill_state = next(
            (s for s in self.active if not s.completed and s.phase == "prefill"),
            None,
        )
        if prefill_state is not None:
            start = prefill_state.prompt_cursor
            end = min(start + self.prefill_chunk_size, len(prefill_state.prompt_ids))
            chunk = prefill_state.prompt_ids[start:end]
            logits, cache = self._prefill_forward(
                chunk, prefill_state.past_key_values, prefill_state.cache_length,
                end == len(prefill_state.prompt_ids),
            )
            prefill_state.past_key_values = cache
            prefill_state.cache_length += len(chunk)
            prefill_state.prompt_cursor = end
            if end == len(prefill_state.prompt_ids):
                prefill_state.phase = "decode"
                first_token = self._argmax_lowest(logits)
                self._commit(prefill_state, first_token, emit)

        self.active = [s for s in self.active if not s.completed]
        self._admit()

    def has_pending_work(self) -> bool:
        return bool(self.pending or self.active)

    def completed_count(self) -> int:
        return len(self.seen_ids) - len(self.pending) - len(self.active)
