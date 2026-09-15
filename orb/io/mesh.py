from __future__ import annotations

from pathlib import Path
from typing import Literal

from orb.errors import ExportNotImplementedError

from orb.types.output import OrbOutput

MeshKind = Literal["erp", "erp_filled"]


def export_mesh(out: OrbOutput, path: str | Path, kind: MeshKind = "erp") -> Path:
    raise ExportNotImplementedError(f"mesh:{kind}")
