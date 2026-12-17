"""Ortak pazar ve sonuç tanımları.

Üç motor aynı anahtar ve aynı sonuç adlarını kullanır. Farklı pazar
anahtarları karşılaştırılmaz. Çifte şans olasılıkları MS 1X2
dağılımından türetilir.
"""

from __future__ import annotations

from typing import Mapping, Sequence

PAZARLAR: dict[str, tuple[str, ...]] = {
    "MS_1X2": ("HOME", "DRAW", "AWAY"),
    "KG": ("YES", "NO"),
    "AU_2_5": ("OVER", "UNDER"),
    "IY_1X2": ("HOME", "DRAW", "AWAY"),
    "DC_1X": ("HOME_OR_DRAW", "AWAY"),
    "DC_12": ("HOME_OR_AWAY", "DRAW"),
    "DC_X2": ("DRAW_OR_AWAY", "HOME"),
}

BAGIMSIZ_MODEL_PAZARLARI = ("MS_1X2", "KG", "AU_2_5", "IY_1X2")
CIFTE_SANS_PAZARLARI = ("DC_1X", "DC_12", "DC_X2")

PAZAR_ADLARI: dict[str, str] = {
    "MS_1X2": "Maç Sonucu 1X2",
    "KG": "Karşılıklı Gol Var/Yok",
    "AU_2_5": "Alt/Üst 2.5",
    "IY_1X2": "İlk Yarı 1X2",
    "DC_1X": "Çifte Şans 1X",
    "DC_12": "Çifte Şans 12",
    "DC_X2": "Çifte Şans X2",
}

SONUC_ADLARI: dict[str, str] = {
    "HOME": "Ev Sahibi (1)",
    "DRAW": "Beraberlik (X)",
    "AWAY": "Deplasman (2)",
    "YES": "Var",
    "NO": "Yok",
    "OVER": "Üst",
    "UNDER": "Alt",
    "HOME_OR_DRAW": "1X",
    "HOME_OR_AWAY": "12",
    "DRAW_OR_AWAY": "X2",
}


def pazar_outcome_listesi(market: str) -> tuple[str, ...]:
    try:
        return PAZARLAR[market]
    except KeyError as exc:
        raise ValueError(f"Desteklenmeyen pazar: {market}") from exc


def pazar_dogrula(market: str, outcomes: Sequence[str]) -> None:
    beklenen = pazar_outcome_listesi(market)
    if tuple(outcomes) != beklenen:
        raise ValueError(
            f"Pazar {market} için sonuçlar {beklenen} olmalı; gelen {tuple(outcomes)}"
        )


def olasilik_dogrula(
    market: str,
    probabilities: Mapping[str, float],
    tolerans: float = 1e-6,
) -> None:
    """Anahtarları, aralığı ve toplamı kontrol eder."""
    beklenen = pazar_outcome_listesi(market)
    if set(probabilities.keys()) != set(beklenen):
        raise ValueError(
            f"Pazar {market} olasılık anahtarları {beklenen} olmalı; gelen {tuple(probabilities.keys())}"
        )
    toplam = 0.0
    for anahtar in beklenen:
        deger = probabilities[anahtar]
        if not isinstance(deger, (int, float)) or deger != deger:  # NaN kontrolü
            raise ValueError(f"{market}/{anahtar} olasılığı sayı değil")
        if not 0.0 <= float(deger) <= 1.0:
            raise ValueError(f"{market}/{anahtar} olasılığı 0-1 dışında")
        toplam += float(deger)
    if abs(toplam - 1.0) > tolerans:
        raise ValueError(f"{market} olasılık toplamı 1 değil: {toplam}")


def cift_sans_uret(ms_olasiliklari: Mapping[str, float]) -> dict[str, dict[str, float]]:
    """MS 1X2 dağılımından üç çifte şans pazarını türetir."""
    olasilik_dogrula("MS_1X2", ms_olasiliklari)
    ev = float(ms_olasiliklari["HOME"])
    beraberlik = float(ms_olasiliklari["DRAW"])
    dep = float(ms_olasiliklari["AWAY"])
    return {
        "DC_1X": {"HOME_OR_DRAW": ev + beraberlik, "AWAY": dep},
        "DC_12": {"HOME_OR_AWAY": ev + dep, "DRAW": beraberlik},
        "DC_X2": {"DRAW_OR_AWAY": beraberlik + dep, "HOME": ev},
    }
