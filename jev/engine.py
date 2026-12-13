"""What the HTTP layer needs from a model: raw probabilities for a request, and a token counter."""
from __future__ import annotations

import threading
from typing import Any, Protocol


class TooLong(ValueError):
    """The request does not fit the model's context."""


class Overloaded(RuntimeError):
    """The server cannot take this request right now (out of memory on a shared GPU)."""


class Engine(Protocol):
    def count(self, text: str) -> int: ...
    def answer(self, state: Any, questions: dict[str, dict]) -> dict[str, dict]: ...


class TorchEngine:
    """The distilled decision model (jev.model.JevModel) behind a lock: one request at a time on the GPU."""

    def __init__(self, base: str, checkpoint: str, device: str = "cuda", gpu_fraction: float | None = 0.38, max_state: int = 262144):
        import torch

        from .model import JevModel

        if not device.startswith("cuda"):
            import sys

            sys.modules.setdefault("fla", None)   # the fast linear-attention kernels are GPU-only; use the reference path
        if device.startswith("cuda") and gpu_fraction:
            torch.cuda.set_per_process_memory_fraction(gpu_fraction)   # shared GPU: stay inside our share
        self._torch = torch
        self.model = JevModel.load(base, checkpoint, device=device, dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
                                   max_state=max_state)
        self.lock = threading.Lock()
        self.cuda = device.startswith("cuda")

    def count(self, text: str) -> int:
        return len(self.model.tok(text, add_special_tokens=False).input_ids)

    def answer(self, state, questions):
        from .vendor.kev.model import ContextOverflow

        with self.lock:
            try:
                if self.cuda:
                    with self._torch.autocast("cuda", dtype=self._torch.bfloat16):
                        return self.model.answer(state, questions)
                return self.model.answer(state, questions)
            except ContextOverflow as e:
                raise TooLong(str(e)) from None
            except self._torch.OutOfMemoryError:
                self._torch.cuda.empty_cache()
                raise Overloaded("out of GPU memory") from None
