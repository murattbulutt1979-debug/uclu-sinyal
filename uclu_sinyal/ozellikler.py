"""Bağımsız tahmin motoru için özellik çıkarımı.

Girdi, maç kaydının ``features`` sözlüğüdür. Zorunlu alanlar eksikse
``VeriYetersiz`` yükseltilir. Kadro/sakatlık alanları doğrulanamadığında
boş bırakılabilir; model bunları eğitim medyanı ve eksik göstergesiyle
işler. Bu modül ağ üzerinden veri çekmez.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from .xg import XGVeriHatasi, xg_ozellikleri

ZORUNLU_ALANLAR: tuple[str, ...] = (
    "home_elo",
    "away_elo",
    "home_xg_avg",
    "home_xga_avg",
    "away_xg_avg",
    "away_xga_avg",
    "home_form_ppg",
    "away_form_ppg",
    "home_home_ppg",
    "away_away_ppg",
    "home_matches_14d",
    "away_matches_14d",
    "home_rest_days",
    "away_rest_days",
    "home_goals_for_avg",
    "home_goals_against_avg",
    "away_goals_for_avg",
    "away_goals_against_avg",
    "home_first_half_goal_diff",
    "away_first_half_goal_diff",
    "home_second_half_goal_diff",
    "away_second_half_goal_diff",
)

OPSIYONEL_ALANLAR: tuple[str, ...] = (
    "home_availability",
    "away_availability",
    "home_injuries",
    "away_injuries",
)

XG_ALANLARI: tuple[str, ...] = (
    "home_xg_avg",
    "home_xga_avg",
    "away_xg_avg",
    "away_xga_avg",
)

# Çıktı vektörünün sabit sırası.
FEATURE_NAMES: tuple[str, ...] = (
    "home_elo",
    "away_elo",
    "elo_diff",
    "home_xg_avg",
    "home_xga_avg",
    "away_xg_avg",
    "away_xga_avg",
    "xg_diff",
    "xga_diff",
    "home_form_ppg",
    "away_form_ppg",
    "form_diff",
    "home_home_ppg",
    "away_away_ppg",
    "home_matches_14d",
    "away_matches_14d",
    "congestion_diff",
    "home_rest_days",
    "away_rest_days",
    "rest_diff",
    "home_goals_for_avg",
    "home_goals_against_avg",
    "away_goals_for_avg",
    "away_goals_against_avg",
    "goals_for_diff",
    "goals_against_diff",
    "home_first_half_goal_diff",
    "away_first_half_goal_diff",
    "first_half_diff",
    "home_second_half_goal_diff",
    "away_second_half_goal_diff",
    "second_half_diff",
    "home_availability",
    "away_availability",
    "availability_diff",
    "home_availability_missing",
    "away_availability_missing",
    "home_injuries",
    "away_injuries",
    "injuries_diff",
    "home_injuries_missing",
    "away_injuries_missing",
)


class VeriYetersiz(ValueError):
    """Zorunlu özellik eksik veya geçersiz."""


def _sayi(deger: Any, ad: str) -> float:
    try:
        x = float(deger)
    except (TypeError, ValueError) as exc:
        raise VeriYetersiz(f"Özellik sayı değil: {ad}") from exc
    if not math.isfinite(x):
        raise VeriYetersiz(f"Özellik sonlu değil: {ad}")
    return x


def _opsiyonel(deger: Any, ad: str) -> tuple[float, int]:
    if deger is None:
        return float("nan"), 1
    if isinstance(deger, str) and deger.strip() == "":
        return float("nan"), 1
    try:
        x = float(deger)
    except (TypeError, ValueError) as exc:
        raise VeriYetersiz(f"Özellik sayı değil: {ad}") from exc
    if not math.isfinite(x):
        return float("nan"), 1
    return x, 0


def ozellik_vektoru(record: Mapping[str, Any]) -> list[float]:
    """Maç kaydından sabit sıralı özellik vektörü üretir.

    ``features`` içinde xG alanları yoksa ve kayıtta ``shots`` / ``sutlar``
    şut listesi varsa xG değerleri şut mesafesi ve açısından hesaplanıp
    kullanılır. Bu değerler maç bazındadır; kayan ortalama çağıranın
    sorumluluğundadır.
    """
    ham_kaynak = record.get("features")
    if not isinstance(ham_kaynak, Mapping):
        raise VeriYetersiz("Maç kaydında 'features' sözlüğü yok")
    ham = dict(ham_kaynak)
    if any(ad not in ham or ham[ad] is None for ad in XG_ALANLARI):
        shots = record.get("shots", record.get("sutlar"))
        if shots:
            try:
                hesaplanan = xg_ozellikleri(shots)  # type: ignore[arg-type]
            except XGVeriHatasi as exc:
                raise VeriYetersiz(f"Şut verisinden xG hesaplanamadı: {exc}") from exc
            for ad, deger in hesaplanan.items():
                if ad not in ham or ham[ad] is None:
                    ham[ad] = deger
    eksik = [ad for ad in ZORUNLU_ALANLAR if ad not in ham or ham[ad] is None]
    if eksik:
        raise VeriYetersiz("Zorunlu özellikler eksik: " + ", ".join(eksik))
    f = {ad: _sayi(ham[ad], ad) for ad in ZORUNLU_ALANLAR}

    o: dict[str, float] = {}
    for ad in OPSIYONEL_ALANLAR:
        o[ad], o[f"{ad}_missing"] = _opsiyonel(ham.get(ad), ad)

    degerler: dict[str, float] = {
        "home_elo": f["home_elo"],
        "away_elo": f["away_elo"],
        "elo_diff": f["home_elo"] - f["away_elo"],
        "home_xg_avg": f["home_xg_avg"],
        "home_xga_avg": f["home_xga_avg"],
        "away_xg_avg": f["away_xg_avg"],
        "away_xga_avg": f["away_xga_avg"],
        "xg_diff": f["home_xg_avg"] - f["away_xg_avg"],
        "xga_diff": f["home_xga_avg"] - f["away_xga_avg"],
        "home_form_ppg": f["home_form_ppg"],
        "away_form_ppg": f["away_form_ppg"],
        "form_diff": f["home_form_ppg"] - f["away_form_ppg"],
        "home_home_ppg": f["home_home_ppg"],
        "away_away_ppg": f["away_away_ppg"],
        "home_matches_14d": f["home_matches_14d"],
        "away_matches_14d": f["away_matches_14d"],
        "congestion_diff": f["home_matches_14d"] - f["away_matches_14d"],
        "home_rest_days": f["home_rest_days"],
        "away_rest_days": f["away_rest_days"],
        "rest_diff": f["home_rest_days"] - f["away_rest_days"],
        "home_goals_for_avg": f["home_goals_for_avg"],
        "home_goals_against_avg": f["home_goals_against_avg"],
        "away_goals_for_avg": f["away_goals_for_avg"],
        "away_goals_against_avg": f["away_goals_against_avg"],
        "goals_for_diff": f["home_goals_for_avg"] - f["away_goals_for_avg"],
        "goals_against_diff": f["home_goals_against_avg"] - f["away_goals_against_avg"],
        "home_first_half_goal_diff": f["home_first_half_goal_diff"],
        "away_first_half_goal_diff": f["away_first_half_goal_diff"],
        "first_half_diff": f["home_first_half_goal_diff"] - f["away_first_half_goal_diff"],
        "home_second_half_goal_diff": f["home_second_half_goal_diff"],
        "away_second_half_goal_diff": f["away_second_half_goal_diff"],
        "second_half_diff": f["home_second_half_goal_diff"] - f["away_second_half_goal_diff"],
        "home_availability": o["home_availability"],
        "away_availability": o["away_availability"],
        "availability_diff": o["home_availability"] - o["away_availability"],
        "home_availability_missing": float(o["home_availability_missing"]),
        "away_availability_missing": float(o["away_availability_missing"]),
        "home_injuries": o["home_injuries"],
        "away_injuries": o["away_injuries"],
        "injuries_diff": o["home_injuries"] - o["away_injuries"],
        "home_injuries_missing": float(o["home_injuries_missing"]),
        "away_injuries_missing": float(o["away_injuries_missing"]),
    }
    return [degerler[ad] for ad in FEATURE_NAMES]
