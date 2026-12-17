"""Sentetik örnek veri ve örnek karar ekranı üretici.

Buradaki tüm kayıtlar, oranlar, piyasalar ve kalibrasyon örnekleri
SENTETİKTİR. Gerçek maç, gerçek bahis oranı veya gerçek Polymarket verisi
değildir. Amaç yalnızca modüllerin uçtan uca çalıştığını göstermektir.
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

from .bagimsiz_motor import BagimsizMotor
from .bet365_motor import bet365_analiz
from .config import VARSAYILAN_AYARLAR, Ayarlar
from .karar import NihaiKarar, karar_uret
from .kelly import HesapDurumu
from .kalibrasyon import KalibrasyonOzet, kalibrasyon_hesapla
from .pazar import PAZARLAR, pazar_outcome_listesi
from .polymarket_motor import polymarket_analiz


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    toplam = sum(exps)
    return [x / toplam for x in exps]


def _sinirla(x: float, alt: float, ust: float) -> float:
    return max(alt, min(ust, x))


def _sec(rng: random.Random, outcomes: tuple[str, ...], probs: list[float]) -> str:
    return rng.choices(list(outcomes), weights=probs, k=1)[0]


def sentetik_kayitlar(n: int = 90, seed: int = 7) -> list[dict[str, Any]]:
    """Özellikleri ve tüm pazar sonuçları olan sentetik maç kayıtları."""
    if n <= 0:
        raise ValueError("n pozitif olmalı")
    rng = random.Random(seed)
    baslangic = datetime(2025, 1, 1, 18, 0, tzinfo=timezone.utc)
    kayitlar: list[dict[str, Any]] = []
    for i in range(n):
        kickoff = baslangic + timedelta(days=3 * i)
        elo_home = _sinirla(rng.gauss(1500, 120), 1200, 1800)
        elo_away = _sinirla(rng.gauss(1500, 120), 1200, 1800)
        ev_guc = (elo_home - elo_away) / 400.0

        xg_home = _sinirla(1.35 + 0.55 * ev_guc + rng.gauss(0, 0.22), 0.25, 3.2)
        xg_away = _sinirla(1.20 - 0.55 * ev_guc + rng.gauss(0, 0.22), 0.25, 3.2)
        xga_home = _sinirla(1.20 - 0.45 * ev_guc + rng.gauss(0, 0.2), 0.25, 3.0)
        xga_away = _sinirla(1.35 + 0.45 * ev_guc + rng.gauss(0, 0.2), 0.25, 3.0)
        form_home = _sinirla(1.4 + 0.55 * ev_guc + rng.gauss(0, 0.4), 0.2, 3.0)
        form_away = _sinirla(1.4 - 0.55 * ev_guc + rng.gauss(0, 0.4), 0.2, 3.0)
        home_ppg = _sinirla(1.6 + 0.45 * ev_guc + rng.gauss(0, 0.3), 0.3, 3.0)
        away_ppg = _sinirla(1.2 - 0.45 * ev_guc + rng.gauss(0, 0.3), 0.1, 2.8)
        gf_home = _sinirla(xg_home + rng.gauss(0, 0.12), 0.2, 3.5)
        ga_home = _sinirla(xga_home + rng.gauss(0, 0.12), 0.2, 3.5)
        gf_away = _sinirla(xg_away + rng.gauss(0, 0.12), 0.2, 3.5)
        ga_away = _sinirla(xga_away + rng.gauss(0, 0.12), 0.2, 3.5)
        fh_home = _sinirla(0.25 * ev_guc + rng.gauss(0, 0.28), -1.5, 1.5)
        fh_away = _sinirla(-0.25 * ev_guc + rng.gauss(0, 0.28), -1.5, 1.5)
        sh_home = _sinirla(0.35 * ev_guc + rng.gauss(0, 0.32), -1.5, 1.5)
        sh_away = _sinirla(-0.35 * ev_guc + rng.gauss(0, 0.32), -1.5, 1.5)
        # Bazı kayıtlarda kadro/sakatlık verisi doğrulanamıyor: boş bırak.
        availability_yok = rng.random() < 0.15
        injuries_yok = rng.random() < 0.15
        features: dict[str, Any] = {
            "home_elo": round(elo_home, 2),
            "away_elo": round(elo_away, 2),
            "home_xg_avg": round(xg_home, 3),
            "home_xga_avg": round(xga_home, 3),
            "away_xg_avg": round(xg_away, 3),
            "away_xga_avg": round(xga_away, 3),
            "home_form_ppg": round(form_home, 3),
            "away_form_ppg": round(form_away, 3),
            "home_home_ppg": round(home_ppg, 3),
            "away_away_ppg": round(away_ppg, 3),
            "home_matches_14d": rng.randint(2, 5),
            "away_matches_14d": rng.randint(2, 5),
            "home_rest_days": rng.randint(2, 8),
            "away_rest_days": rng.randint(2, 8),
            "home_goals_for_avg": round(gf_home, 3),
            "home_goals_against_avg": round(ga_home, 3),
            "away_goals_for_avg": round(gf_away, 3),
            "away_goals_against_avg": round(ga_away, 3),
            "home_first_half_goal_diff": round(fh_home, 3),
            "away_first_half_goal_diff": round(fh_away, 3),
            "home_second_half_goal_diff": round(sh_home, 3),
            "away_second_half_goal_diff": round(sh_away, 3),
            "home_availability": None if availability_yok else round(rng.uniform(0.72, 1.0), 3),
            "away_availability": None if availability_yok else round(rng.uniform(0.72, 1.0), 3),
            "home_injuries": None if injuries_yok else rng.randint(0, 4),
            "away_injuries": None if injuries_yok else rng.randint(0, 4),
        }

        guc = (
            0.95 * (elo_home - elo_away) / 120.0
            + 0.55 * (xg_home - xg_away)
            - 0.20 * (xga_home - xga_away)
            + 0.25 * (form_home - form_away)
            + 0.10
        )
        ms_logits = [1.15 * guc + 0.12, 0.0, -1.15 * guc + 0.12]
        ms_p = _softmax(ms_logits)
        ms_secim = _sec(rng, PAZARLAR["MS_1X2"], ms_p)

        beklenen_toplam = xg_home + xg_away
        p_kg = _sigmoid(-0.55 + 0.62 * (beklenen_toplam - 2.35) + 0.15 * (min(xg_home, xg_away) - 1.0))
        kg_secim = _sec(rng, PAZARLAR["KG"], [p_kg, 1.0 - p_kg])
        p_ust = _sigmoid(-0.5 + 0.7 * (beklenen_toplam - 2.5))
        au_secim = _sec(rng, PAZARLAR["AU_2_5"], [p_ust, 1.0 - p_ust])

        iy_logits = [1.0 * (guc + 0.35 * (fh_home - fh_away)) + 0.08, 0.0, -1.0 * (guc + 0.35 * (fh_home - fh_away)) + 0.08]
        iy_p = _softmax(iy_logits)
        iy_secim = _sec(rng, PAZARLAR["IY_1X2"], iy_p)

        kayitlar.append(
            {
                "match_id": f"SENTETIK-{i + 1:04d}",
                "kickoff": kickoff.isoformat(),
                "home_team": f"Sentetik Ev {i + 1}",
                "away_team": f"Sentetik Deplasman {i + 1}",
                "features": features,
                "results": {
                    "MS_1X2": ms_secim,
                    "KG": kg_secim,
                    "AU_2_5": au_secim,
                    "IY_1X2": iy_secim,
                },
                "veri_turu": "SENTETIK",
                "uyari": "Sentetik örnek veri; gerçek maç değildir.",
            }
        )
    return kayitlar


def _bet365_oranlari(probs: Mapping[str, float], outcomes: tuple[str, ...], tilt: float, overround: float) -> dict[str, float]:
    """Model olasılığından sentetik, marjlı Bet365 oranları üretir."""
    en_yuksek = max(outcomes, key=lambda o: probs[o])
    digerler = [o for o in outcomes if o != en_yuksek]
    diger_toplam = sum(probs[o] for o in digerler)
    no_vig: dict[str, float] = {}
    no_vig[en_yuksek] = max(0.02, probs[en_yuksek] - tilt)
    for o in digerler:
        if diger_toplam > 0:
            no_vig[o] = probs[o] + tilt * probs[o] / diger_toplam
        else:
            no_vig[o] = (1.0 - no_vig[en_yuksek]) / max(1, len(digerler))
    toplam = sum(no_vig.values())
    no_vig = {o: v / toplam for o, v in no_vig.items()}
    oranlar: dict[str, float] = {}
    for o in outcomes:
        ham = min(0.97, no_vig[o] * overround)
        oranlar[o] = round(1.0 / max(ham, 0.01), 4)
    return oranlar


def sentetik_snapshotlar(
    record: Mapping[str, Any],
    market: str,
    model_probs: Mapping[str, float],
    *,
    simdi: datetime,
    kickoff: datetime | None = None,
    updated_at: datetime | None = None,
    kaynak_dogrulandi: bool = True,
    overround: float = 1.05,
    tilt: float = 0.07,
) -> dict[str, dict[str, Any]]:
    """Bet365 ve Polymarket için SENTETİK anlık görüntüler üretir.

    Oranlar model olasılığından türetilir; gerçek piyasa verisi değildir.
    """
    outcomes = pazar_outcome_listesi(market)
    probs = {o: float(model_probs[o]) for o in outcomes}
    if kickoff is None:
        ham = record.get("kickoff")
        if isinstance(ham, str):
            kickoff = datetime.fromisoformat(ham.replace("Z", "+00:00"))
        elif isinstance(ham, datetime):
            kickoff = ham
        else:
            kickoff = simdi + timedelta(hours=3)
    guncelleme = updated_at or (simdi - timedelta(minutes=2))
    match_id = str(record.get("match_id", "SENTETIK-MAC"))
    guncel = _bet365_oranlari(probs, outcomes, tilt, overround)
    acilis = _bet365_oranlari(probs, outcomes, max(0.005, tilt - 0.012), overround + 0.01)
    b365 = {
        "match_id": match_id,
        "market": market,
        "source": "bet365",
        "source_verified": bool(kaynak_dogrulandi),
        "source_ref": "SENTETIK-BET365-ORNEK",
        "updated_at": guncelleme.isoformat(),
        "kickoff": kickoff.isoformat(),
        "opening_odds": acilis,
        "current_odds": guncel,
        "live_odds": None,
        "veri_turu": "SENTETIK",
    }

    # Polymarket mid dağılımı: model olasılığından küçük bir kaydırma.
    poly_tilt = 0.015
    en_yuksek = max(outcomes, key=lambda o: probs[o])
    digerler = [o for o in outcomes if o != en_yuksek]
    diger_toplam = sum(probs[o] for o in digerler)
    mid: dict[str, float] = {en_yuksek: max(0.02, probs[en_yuksek] - poly_tilt)}
    for o in digerler:
        mid[o] = probs[o] + (poly_tilt * probs[o] / diger_toplam if diger_toplam > 0 else poly_tilt / len(digerler))
    toplam = sum(mid.values())
    mid = {o: v / toplam for o, v in mid.items()}
    yayilim = 0.02
    quotes: dict[str, dict[str, Any]] = {}
    for o in outcomes:
        bid = round(max(0.001, min(0.98, mid[o] - yayilim / 2.0)), 4)
        ask = round(min(0.999, max(bid + 0.001, mid[o] + yayilim / 2.0)), 4)
        quotes[o] = {
            "bid": bid,
            "ask": ask,
            "liquidity_usd": 5000.0,
            "volume_usd": 20000.0,
            "depth_usd": 1500.0,
            "updated_at": guncelleme.isoformat(),
            "price_history": [
                {"timestamp": (guncelleme - timedelta(hours=1)).isoformat(), "price": round(max(0.001, mid[o] - 0.012), 4)},
                {"timestamp": guncelleme.isoformat(), "price": round(mid[o], 4)},
            ],
        }
    poly = {
        "match_id": match_id,
        "market": market,
        "source": "polymarket",
        "source_verified": bool(kaynak_dogrulandi),
        "source_ref": "SENTETIK-POLYMARKET-ORNEK",
        "updated_at": guncelleme.isoformat(),
        "kickoff": kickoff.isoformat(),
        "quotes": quotes,
        "fee_rate": 0.0,
        "fixed_cost_per_trade": 0.10,
        "slippage_bps": 5.0,
        "veri_turu": "SENTETIK",
    }
    return {"bet365": b365, "polymarket": poly}


def sentetik_kalibrasyon(
    motor: BagimsizMotor,
    market: str,
    *,
    n: int = 130,
    seed: int = 123,
    ayarlar: Ayarlar | None = None,
) -> KalibrasyonOzet:
    """Sentetik ileriye dönük kayıt üretip kalibrasyon raporu hesaplar.

    Sonuçlar modelin kendi olasılığından örneklenir; bu nedenle rapor
    gerçek performans kanıtı değildir, yalnızca örnek ekran içindir.
    """
    cfg = ayarlar or VARSAYILAN_AYARLAR
    rng = random.Random(seed)
    kayitlar = sentetik_kayitlar(n, seed=seed)
    outcomes = pazar_outcome_listesi(market)
    kalibrasyon_kayitlari: list[dict[str, Any]] = []
    for r in kayitlar:
        sonuc = motor.tahmin(r, market)
        if not sonuc.mevcut:
            continue
        probs = sonuc.probabilities
        actual = rng.choices(list(outcomes), weights=[probs[o] for o in outcomes], k=1)[0]
        en_yuksek = max(outcomes, key=lambda o: probs[o])
        adil_oran = 1.0 / max(probs[en_yuksek], 1e-6)
        kalibrasyon_kayitlari.append(
            {
                "probabilities": probs,
                "actual": actual,
                "odds": max(1.01, adil_oran),
                "veri_turu": "SENTETIK",
            }
        )
    return kalibrasyon_hesapla(kalibrasyon_kayitlari, market, ayarlar=cfg)


def ornek_karar_uret(
    *,
    seed: int = 7,
    ayarlar: Ayarlar | None = None,
    bankroll: float = 1000.0,
) -> tuple[NihaiKarar, KalibrasyonOzet]:
    """Uçtan uca SENTETİK örnek karar üretir."""
    cfg = ayarlar or VARSAYILAN_AYARLAR
    kayitlar = sentetik_kayitlar(90, seed=seed)
    egitim = kayitlar[:84]
    hedef = dict(kayitlar[84])
    hedef["veri_turu"] = "SENTETIK_ORNEK"

    motor = BagimsizMotor(cfg)
    motor.egit(egitim, "MS_1X2")
    bagimsiz = motor.tahmin(hedef, "MS_1X2")
    if not bagimsiz.mevcut or not bagimsiz.probabilities:
        raise RuntimeError(f"Örnek bağımsız tahmin üretilemedi: {bagimsiz.neden}")

    kickoff = datetime.fromisoformat(str(hedef["kickoff"]).replace("Z", "+00:00"))
    if kickoff.tzinfo is None:
        kickoff = kickoff.replace(tzinfo=timezone.utc)
    simdi = kickoff - timedelta(minutes=30)
    guncelleme = kickoff - timedelta(minutes=40)
    snapshotlar = sentetik_snapshotlar(
        hedef, "MS_1X2", bagimsiz.probabilities, simdi=simdi, kickoff=kickoff, updated_at=guncelleme
    )
    b365 = bet365_analiz(snapshotlar["bet365"], simdi=simdi, ayarlar=cfg)
    poly = polymarket_analiz(snapshotlar["polymarket"], simdi=simdi, ayarlar=cfg)

    kalibrasyon = sentetik_kalibrasyon(motor, "MS_1X2", n=130, seed=seed + 100, ayarlar=cfg)
    karar = karar_uret(
        [bagimsiz, b365, poly],
        kalibrasyon=kalibrasyon,
        hesap=HesapDurumu(bankroll=bankroll),
        simdi=simdi,
        ayarlar=cfg,
        mac_adi=f"{hedef['home_team']} - {hedef['away_team']}",
        baslama_zamani=kickoff,
        ornek_mi=True,
    )
    return karar, kalibrasyon
