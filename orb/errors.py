from __future__ import annotations

from dataclasses import dataclass


class OrbError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class InvalidPanoramaError(OrbError):
    shape: tuple[int, ...]

    def __str__(self) -> str:
        return f"panorama must be (H, W, 3) with W == 2 * H, got {self.shape}"


@dataclass(frozen=True, slots=True)
class UnsupportedInputError(OrbError):
    received: type

    def __str__(self) -> str:
        return f"cannot read a panorama from {self.received.__qualname__}"


@dataclass(frozen=True, slots=True)
class CudaRequiredError(OrbError):
    stage: str

    def __str__(self) -> str:
        return f"{self.stage} needs a CUDA device"


@dataclass(frozen=True, slots=True)
class ImageWriteError(OrbError):
    path: str

    def __str__(self) -> str:
        return f"could not write image {self.path}"


@dataclass(frozen=True, slots=True)
class SkyShellRequiredError(OrbError):
    kind: str

    def __str__(self) -> str:
        return f"point cloud kind '{self.kind}' places sky points and needs a sky_shell"


@dataclass(frozen=True, slots=True)
class ExportNotImplementedError(OrbError):
    name: str

    def __str__(self) -> str:
        return f"export '{self.name}' is not implemented yet"
