"""Independent per-request greedy oracle for public practice traces.

The oracle runs each request alone through the target model using the prescribed
128-token prefill chunking. Oracle execution is outside all timed replays.
"""
from __future__ import annotations

from engine.inference import InferenceEngine


def generate_oracle(target, device: str, requests: list[dict], max_active: int = 1,
                    prefill_chunk_size: int = 128) -> dict[str, list[int]]:
    expected: dict[str, list[int]] = {}
    for request in requests:
        request_id = str(request["request_id"])
        engine = InferenceEngine(
            target=target,
            device=device,
            max_active=max_active,
            prefill_chunk_size=prefill_chunk_size,
            eos_id=None,
        )
        tokens: list[int] = []

        def collect(rid: str, token_id: int) -> None:
            if str(rid) != request_id:
                raise RuntimeError(f"oracle emitted unexpected request id {rid!r}")
            tokens.append(int(token_id))

        engine.step([{
            "request_id": request_id,
            "arrival_ms": float(request.get("arrival_ms", 0.0)),
            "prompt_ids": list(request["prompt_ids"]),
            "output_tokens": int(request["output_tokens"]),
        }], collect)
        while engine.has_pending_work():
            engine.step([], collect)

        if len(tokens) != int(request["output_tokens"]):
            raise RuntimeError(
                f"oracle request {request_id!r} emitted {len(tokens)} tokens; "
                f"expected {request['output_tokens']}"
            )
        expected[request_id] = tokens
    return expected
