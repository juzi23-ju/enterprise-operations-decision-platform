"""Tool contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class RiskLevel(StrEnum):
    READ = "read"
    WRITE = "write"
    APPLY = "apply"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict
    risk: RiskLevel
    required_permissions: tuple[str, ...] = ()
    version: str = "1.0"
    wired: bool = True
    timeout_seconds: float = 30.0
    estimated_cost: str = "low"
    idempotency: str = "idempotent"
    dependencies: tuple[str, ...] = ()
    available: bool = True

    def to_metadata(self) -> dict:
        """Return JSON-serialisable metadata for tool listing / discovery."""
        risk = self.risk.value if isinstance(self.risk, RiskLevel) else str(self.risk)
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "risk": risk,
            "timeout_seconds": self.timeout_seconds,
            "estimated_cost": self.estimated_cost,
            "idempotency": self.idempotency,
            "required_permissions": list(self.required_permissions),
            "dependencies": list(self.dependencies),
            "available": self.available,
            "wired": self.wired,
        }
