"""Motorlar arasında paylaşılan veri tipleri."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class MotorSonucu:
    """Bir motorun tek maç ve tek pazar için çıktısı.

    ``mevcut`` yalnızca olasılık dağılımının hesaplanabildiğini söyler.
    İşlem için ayrıca ``dogrulandi`` ve ``oran_gecerli`` gerekir.
    """

    motor: str
    mevcut: bool
    match_id: str
    market: str
    outcomes: tuple[str, ...] = ()
    probabilities: dict[str, float] = field(default_factory=dict)
    neden: str | None = None
    kaynak: str | None = None
    dogrulandi: bool = False
    oran_gecerli: bool = False
    tazelik: str = "YOK"
    guncelleme_zamani: datetime | None = None
    kickoff: datetime | None = None
    likidite_yeterli: bool | None = None
    detay: dict[str, Any] = field(default_factory=dict)

    def olasilik_toplami(self) -> float | None:
        if not self.probabilities:
            return None
        return sum(self.probabilities.values())
