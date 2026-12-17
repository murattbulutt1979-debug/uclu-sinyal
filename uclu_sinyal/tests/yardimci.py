"""Testler için sentetik motor sonuçları ve karar kurucu."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

from uclu_sinyal.bet365_motor import bet365_analiz
from uclu_sinyal.config import VARSAYILAN_AYARLAR, Ayarlar
from uclu_sinyal.kalibrasyon import KalibrasyonOzet
from uclu_sinyal.karar import NihaiKarar, karar_uret
from uclu_sinyal.kelly import HesapDurumu
from uclu_sinyal.polymarket_motor import polymarket_analiz
from uclu_sinyal.tipler import MotorSonucu

UTC = timezone.utc
SIMDI = datetime(2025, 6, 1, 12, 0, tzinfo=UTC)
KICKOFF = datetime(2025, 6, 1, 15, 0, tzinfo=UTC)
OUT3 = ("HOME", "DRAW", "AWAY")


def kal_ok(**degisiklik: Any) -> KalibrasyonOzet:
    veri: dict[str, Any] = dict(
        market="MS_1X2", orneklem_sayisi=150, brier=0.20, log_loss=0.55, ece=0.03,
        durum="OK", esik_ornek=100, esik_ece=0.10, neden=None,
    )
    veri.update(degisiklik)
    return KalibrasyonOzet(**veri)


def kal_yetersiz(**degisiklik: Any) -> KalibrasyonOzet:
    veri: dict[str, Any] = dict(
        market="MS_1X2", orneklem_sayisi=40, brier=0.22, log_loss=0.60, ece=0.04,
        durum="GUVEN_BELIRSIZ", esik_ornek=100, esik_ece=0.10, neden="ORNEKLEM_YETERSIZ:40<100",
    )
    veri.update(degisiklik)
    return KalibrasyonOzet(**veri)


def b365_snapshot(
    match_id: str,
    no_vig: Mapping[str, float],
    *,
    market: str = "MS_1X2",
    overround: float = 1.01,
    updated_at: datetime | None = None,
    kickoff: datetime = KICKOFF,
    verified: bool = True,
    source: str = "bet365",
    opening_no_vig: Mapping[str, float] | None = None,
    live_no_vig: Mapping[str, float] | None = None,
    include_updated_at: bool = True,
) -> dict[str, Any]:
    outcomes = tuple(no_vig.keys())

    def oranlar(probs: Mapping[str, float]) -> dict[str, float]:
        return {o: round(1.0 / (probs[o] * overround), 6) for o in outcomes}

    acilis = opening_no_vig if opening_no_vig is not None else no_vig
    snap: dict[str, Any] = {
        "match_id": match_id,
        "market": market,
        "source": source,
        "source_verified": verified,
        "source_ref": "TEST-B365",
        "kickoff": kickoff.isoformat(),
        "opening_odds": oranlar(acilis),
        "current_odds": oranlar(no_vig),
        "live_odds": oranlar(live_no_vig) if live_no_vig is not None else None,
    }
    if include_updated_at:
        snap["updated_at"] = (updated_at or (SIMDI - timedelta(minutes=5))).isoformat()
    return snap


def poly_snapshot(
    match_id: str,
    mid: Mapping[str, float],
    *,
    market: str = "MS_1X2",
    spread: float = 0.02,
    updated_at: datetime | None = None,
    kickoff: datetime = KICKOFF,
    verified: bool = True,
    source: str = "polymarket",
    liquidity: float = 5000.0,
    depth: float = 1500.0,
    fee_rate: float = 0.0,
    fixed_cost: float = 0.10,
    slippage_bps: float = 5.0,
    include_costs: bool = True,
    include_updated_at: bool = True,
) -> dict[str, Any]:
    quotes: dict[str, Any] = {}
    for o, p in mid.items():
        bid = round(max(0.001, p - spread / 2.0), 6)
        ask = round(min(0.999, p + spread / 2.0), 6)
        quotes[o] = {
            "bid": bid,
            "ask": ask,
            "liquidity_usd": liquidity,
            "volume_usd": 15000.0,
            "depth_usd": depth,
            "price_history": [
                {"timestamp": (SIMDI - timedelta(hours=2)).isoformat(), "price": round(max(0.001, p - 0.01), 4)},
                {"timestamp": (SIMDI - timedelta(minutes=10)).isoformat(), "price": round(p, 4)},
            ],
        }
    snap: dict[str, Any] = {
        "match_id": match_id,
        "market": market,
        "source": source,
        "source_verified": verified,
        "source_ref": "TEST-POLY",
        "kickoff": kickoff.isoformat(),
        "quotes": quotes,
    }
    if include_costs:
        snap.update({"fee_rate": fee_rate, "fixed_cost_per_trade": fixed_cost, "slippage_bps": slippage_bps})
    if include_updated_at:
        snap["updated_at"] = (updated_at or (SIMDI - timedelta(minutes=3))).isoformat()
    return snap


def bagimsiz_sonucu(
    probs: Mapping[str, float],
    *,
    match_id: str = "M1",
    market: str = "MS_1X2",
    kickoff: datetime = KICKOFF,
    mevcut: bool = True,
    neden: str | None = None,
) -> MotorSonucu:
    outcomes = tuple(probs.keys())
    return MotorSonucu(
        motor="oran888", mevcut=mevcut, match_id=match_id, market=market, outcomes=outcomes,
        probabilities={k: float(v) for k, v in probs.items()} if mevcut else {},
        neden=neden, kaynak="oran888_bagimsiz_model", dogrulandi=mevcut, oran_gecerli=False,
        kickoff=kickoff, detay={"model_surumu": "test-1.0.0", "algoritmalar": {}},
    )


def karar_kur(
    model_probs: Mapping[str, float],
    b365_no_vig: Mapping[str, float] | None,
    poly_mid: Mapping[str, float] | None,
    *,
    overround: float = 1.01,
    poly_spread: float = 0.02,
    poly_fee_rate: float = 0.0,
    poly_fixed_cost: float = 0.10,
    poly_slippage_bps: float = 5.0,
    poly_liquidity: float = 5000.0,
    poly_depth: float = 1500.0,
    verified_b365: bool = True,
    verified_poly: bool = True,
    b365_updated: datetime | None = None,
    poly_updated: datetime | None = None,
    b365_kickoff: datetime = KICKOFF,
    poly_kickoff: datetime = KICKOFF,
    bagimsiz_kickoff: datetime = KICKOFF,
    simdi: datetime = SIMDI,
    kalibrasyon: KalibrasyonOzet | None = ...,  # type: ignore[assignment]
    hesap: HesapDurumu | None = None,
    ayarlar: Ayarlar | None = None,
    match_id: str = "M1",
    b365_market: str = "MS_1X2",
    poly_market: str = "MS_1X2",
    b365_source: str = "bet365",
    poly_source: str = "polymarket",
    b365_missing: bool = False,
    poly_missing: bool = False,
    b365_mevcut_override: bool | None = None,
) -> tuple[NihaiKarar, list[MotorSonucu]]:
    cfg = ayarlar or VARSAYILAN_AYARLAR
    kal = kal_ok() if kalibrasyon is ... else kalibrasyon
    hesap = hesap if hesap is not None else HesapDurumu(bankroll=1000.0)
    bag = bagimsiz_sonucu(model_probs, match_id=match_id, kickoff=bagimsiz_kickoff)

    if b365_missing:
        b365 = MotorSonucu(
            motor="bet365", mevcut=False, match_id=match_id, market=b365_market,
            outcomes=OUT3, neden="VERI_YOK", kaynak=b365_source, oran_gecerli=False, tazelik="YOK",
            kickoff=b365_kickoff,
        )
    else:
        assert b365_no_vig is not None
        snap_b = b365_snapshot(
            match_id if b365_market == "MS_1X2" else match_id, b365_no_vig,
            market=b365_market, overround=overround, updated_at=b365_updated,
            kickoff=b365_kickoff, verified=verified_b365, source=b365_source,
        )
        b365 = bet365_analiz(snap_b, simdi=simdi, ayarlar=cfg)
        if b365_mevcut_override is not None:
            b365.mevcut = b365_mevcut_override

    if poly_missing:
        poly = MotorSonucu(
            motor="polymarket", mevcut=False, match_id=match_id, market=poly_market,
            outcomes=OUT3, neden="PAZAR_BULUNAMADI", kaynak=poly_source, oran_gecerli=False,
            tazelik="YOK", kickoff=poly_kickoff,
        )
    else:
        assert poly_mid is not None
        snap_p = poly_snapshot(
            match_id, poly_mid, market=poly_market, spread=poly_spread, updated_at=poly_updated,
            kickoff=poly_kickoff, verified=verified_poly, source=poly_source,
            liquidity=poly_liquidity, depth=poly_depth, fee_rate=poly_fee_rate,
            fixed_cost=poly_fixed_cost, slippage_bps=poly_slippage_bps,
        )
        poly = polymarket_analiz(snap_p, simdi=simdi, ayarlar=cfg)

    sonuclar = [bag, b365, poly]
    karar = karar_uret(
        sonuclar,
        kalibrasyon=kal,
        hesap=hesap,
        simdi=simdi,
        ayarlar=cfg,
        mac_adi="Test Ev - Test Deplasman",
        baslama_zamani=KICKOFF if simdi < KICKOFF else None,
    )
    return karar, sonuclar
