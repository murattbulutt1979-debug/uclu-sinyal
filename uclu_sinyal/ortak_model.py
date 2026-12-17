"""Üç motorun çıktısını aynı pazar ve sonuç tanımı üzerinde birleştirir.

Farklı maçlar, farklı pazarlar veya farklı sonuç kümeleri karşılaştırılmaz.
Olasılık toplamı 1 değilse birleştirme başarısız olur.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .matematik import olasilik_toplami
from .pazar import pazar_outcome_listesi
from .tipler import MotorSonucu

MOTORLAR = ("oran888", "bet365", "polymarket")


@dataclass
class OrtakOlasilik:
    mevcut: bool
    match_id: str
    market: str
    outcomes: tuple[str, ...] = ()
    dagilimlar: dict[str, dict[str, float]] = field(default_factory=dict)
    toplamlar: dict[str, float] = field(default_factory=dict)
    neden: str | None = None
    motor_sonuclari: dict[str, MotorSonucu] = field(default_factory=dict)


def ortak_olasilik(
    sonuclar: Sequence[MotorSonucu],
    *,
    beklenen_match_id: str | None = None,
    beklenen_market: str | None = None,
) -> OrtakOlasilik:
    """Üç motor sonucunu doğrular ve ortak dağılımları döndürür."""
    motorlar: dict[str, MotorSonucu] = {}
    for s in sonuclar:
        if s.motor in motorlar:
            return OrtakOlasilik(False, "", "", neden=f"YINELENEN_MOTOR:{s.motor}")
        motorlar[s.motor] = s

    if set(motorlar.keys()) != set(MOTORLAR):
        eksik = sorted(set(MOTORLAR) - set(motorlar.keys()))
        return OrtakOlasilik(
            False, "", "", neden="EKSIK_MOTOR:" + ",".join(eksik), motor_sonuclari=motorlar
        )

    ilk = motorlar[MOTORLAR[0]]
    match_id = ilk.match_id
    market = ilk.market
    if not match_id:
        return OrtakOlasilik(False, match_id, market, neden="MAC_KIMLIGI_YOK", motor_sonuclari=motorlar)
    if beklenen_match_id is not None and match_id != beklenen_match_id:
        return OrtakOlasilik(
            False, match_id, market, neden="MAC_ESLESMEDI", motor_sonuclari=motorlar
        )
    if beklenen_market is not None and market != beklenen_market:
        return OrtakOlasilik(
            False, match_id, market, neden="PAZAR_ESLESMEDI", motor_sonuclari=motorlar
        )
    try:
        outcomes = pazar_outcome_listesi(market)
    except ValueError:
        return OrtakOlasilik(False, match_id, market, neden="DESTEKLENMEYEN_PAZAR", motor_sonuclari=motorlar)

    for ad, s in motorlar.items():
        if s.match_id != match_id:
            return OrtakOlasilik(
                False, match_id, market, (outcomes), neden=f"MAC_ESLESMEDI:{ad}:{s.match_id}",
                motor_sonuclari=motorlar,
            )
        if s.market != market:
            return OrtakOlasilik(
                False, match_id, market, outcomes, neden=f"PAZAR_ESLESMEDI:{ad}:{s.market}",
                motor_sonuclari=motorlar,
            )
        if not s.mevcut:
            return OrtakOlasilik(
                False, match_id, market, outcomes, neden=f"VERI_YETERSIZ:{ad}:{s.neden}",
                motor_sonuclari=motorlar,
            )
        if set(s.probabilities.keys()) != set(outcomes):
            return OrtakOlasilik(
                False, match_id, market, outcomes, neden=f"SONUC_ESLESMEDI:{ad}",
                motor_sonuclari=motorlar,
            )
        toplam = olasilik_toplami(s.probabilities)
        if abs(toplam - 1.0) > 1e-6:
            return OrtakOlasilik(
                False, match_id, market, outcomes, neden=f"OLASILIK_TOPLAMI_1_DEGIL:{ad}:{toplam}",
                toplamlar={ad: toplam}, motor_sonuclari=motorlar,
            )

    dagilimlar: dict[str, dict[str, float]] = {}
    toplamlar: dict[str, float] = {}
    for ad in MOTORLAR:
        s = motorlar[ad]
        dagilimlar[ad] = {o: float(s.probabilities[o]) for o in outcomes}
        toplamlar[ad] = float(sum(dagilimlar[ad].values()))
    return OrtakOlasilik(
        True, match_id, market, outcomes, dagilimlar, toplamlar, None, motorlar
    )
