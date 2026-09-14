from __future__ import annotations

from torch import nn


class Stage[In, Out](nn.Module):
    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def forward(self, x: In) -> Out:
        raise NotImplementedError

    def __call__(self, x: In, *args: object, **kwargs: object) -> Out:
        return super().__call__(x, *args, **kwargs)
