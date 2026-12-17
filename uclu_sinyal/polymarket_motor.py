"""Polymarket piyasa motoru.

Girdi bir anlık görüntüdür. Bu modül ağdan veri çekmez. İlgili pazar
veya sonuç bulunamazsa ``mevcut=False`` döner. Kaynak ``polymarket``
değilse veri kabul edilmez. Alış/satış, derinlik, likidite, hacim,
fiyat geçmişi ve işlem maliyetleri ayrı raporlanır.

Piyasa olasılığı orta fiyatların (mid) toplamı 1 olacak şekilde
normalleştirilmesiyle bulunur. Evrensel olasılık karşılaştırması için
kullanılır; gerçek işlem EV'si her zaman ``ask`` fiyatı ve maliyetlerle
hesaplanır.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Mapping

from .config import VARSAYILAN_AYARLAR, Ayarlar
from .pazar import olasilik_dogrula, pazar_outcome_listesi
from .tipler import MotorSonucu


def _zaman(deger: Any) -> datetime | None:
    if isinstance(deger, datetime):
        dt = deger
    elif isinstance(deger, str) and deger.strip():
        try:
            dt = datetime.fromisoformat(deger.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


def _sayi(ham: Any, ad: str, *, min_: float | None = None, max_: float | None = None) -> float:
    try:
        x = float(ham)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{ad} sayı değil") from exc
    if not math.isfinite(x):
        raise ValueError(f"{ad} sonlu değil")
    if min_ is not None and x < min_:
        raise ValueError(f"{ad} en az {min_} olmalı")
    if max_ is not None and x > max_:
        raise ValueError(f"{ad} en fazla {max_} olmalı")
    return x


def _fiyat_gecmisi(ham: Any) -> dict[str, Any]:
    if not isinstance(ham, list) or not ham:
        return {"durum": "YOK", "nokta_sayisi": 0}
    noktalar: list[dict[str, Any]] = []
    for parca in ham:
        if not isinstance(parca, Mapping):
            continue
        t = _zaman(parca.get("timestamp"))
        try:
            fiyat = _sayi(parca.get("price"), "price", min_=0.0, max_=1.0)
        except ValueError:
            continue
        if t is None:
            continue
        noktalar.append({"timestamp": t, "price": fiyat})
    if not noktalar:
        return {"durum": "GECERSIZ", "nokta_sayisi": 0}
    noktalar.sort(key=lambda x: x["timestamp"])
    ilk = noktalar[0]["price"]
    son = noktalar[-1]["price"]
    return {
        "durum": "VAR",
        "nokta_sayisi": len(noktalar),
        "ilk_fiyat": ilk,
        "son_fiyat": son,
        "degisim": son - ilk,
        "ilk_zaman": noktalar[0]["timestamp"].isoformat(),
        "son_zaman": noktalar[-1]["timestamp"].isoformat(),
    }


class PolymarketProviderYok:
    """Gerçek Polymarket veri kaynağı olmadığında kullanılan sağlayıcı."""

    def snapshot(self, match_id: str, market: str, simdi: datetime) -> dict[str, Any]:
        return {
            "match_id": match_id,
            "market": market,
            "source": "YOK",
            "source_verified": False,
            "updated_at": None,
            "quotes": None,
            "veri_yok": True,
        }


def polymarket_analiz(
    snapshot: Mapping[str, Any] | None,
    *,
    market: str | None = None,
    simdi: datetime | None = None,
    ayarlar: Ayarlar | None = None,
) -> MotorSonucu:
    """Polymarket anlık görüntüsünü analiz eder."""
    cfg = ayarlar or VARSAYILAN_AYARLAR
    simdi_dt = simdi or datetime.now(timezone.utc)
    if simdi_dt.tzinfo is None:
        raise ValueError("simdi saat dilimli olmalı")
    simdi_dt = simdi_dt.astimezone(timezone.utc)

    if not isinstance(snapshot, Mapping):
        return MotorSonucu(
            motor="polymarket", mevcut=False, match_id="", market=market or "",
            neden="VERI_YOK", kaynak="polymarket", oran_gecerli=False, tazelik="YOK",
        )

    match_id = str(snapshot.get("match_id", ""))
    pazar = market or str(snapshot.get("market", ""))
    try:
        outcomes = pazar_outcome_listesi(pazar)
    except ValueError:
        return MotorSonucu(
            motor="polymarket", mevcut=False, match_id=match_id, market=pazar,
            neden="DESTEKLENMEYEN_PAZAR", kaynak=str(snapshot.get("source", "")),
            oran_gecerli=False, tazelik="YOK",
        )

    def bos(neden: str, **detay: Any) -> MotorSonucu:
        return MotorSonucu(
            motor="polymarket", mevcut=False, match_id=match_id, market=pazar,
            outcomes=outcomes, neden=neden, kaynak=str(snapshot.get("source", "YOK")),
            dogrulandi=False, oran_gecerli=False, tazelik="YOK", detay=detay,
        )

    if snapshot.get("market") not in (None, "", pazar):
        return bos("PAZAR_ESLESMEDI", snapshot_market=snapshot.get("market"))

    kaynak = str(snapshot.get("source", "")).strip().lower()
    dogrulandi_bayragi = bool(snapshot.get("source_verified", False))
    if kaynak != "polymarket":
        return bos("POLYMARKET_KAYNAGI_DEGIL", gelen_kaynak=snapshot.get("source"))

    quotes_ham = snapshot.get("quotes")
    if not isinstance(quotes_ham, Mapping) or not quotes_ham:
        return bos("PAZAR_BULUNAMADI")
    if set(quotes_ham.keys()) != set(outcomes):
        return bos(
            "SONUC_ESLESMEDI",
            beklenen=list(outcomes),
            gelen=list(quotes_ham.keys()),
        )

    # İşlem maliyetleri bilinmiyorsa sıfır varsayma; veri eksik say.
    try:
        fee_rate = _sayi(snapshot.get("fee_rate"), "fee_rate", min_=0.0, max_=1.0)
        fixed_cost = _sayi(snapshot.get("fixed_cost_per_trade"), "fixed_cost_per_trade", min_=0.0)
        slippage_bps = _sayi(snapshot.get("slippage_bps"), "slippage_bps", min_=0.0)
    except ValueError as exc:
        return bos("ISLEM_MALIYETI_YOK", hata=str(exc))

    quote_ozet: dict[str, dict[str, Any]] = {}
    mid_ham: list[float] = []
    try:
        for o in outcomes:
            q = quotes_ham[o]
            if not isinstance(q, Mapping):
                raise ValueError(f"{o} kotasyonu sözlük değil")
            bid = _sayi(q.get("bid"), f"{o}.bid", min_=0.0, max_=1.0)
            ask = _sayi(q.get("ask"), f"{o}.ask", min_=0.0, max_=1.0)
            if bid <= 0.0 or ask >= 1.0 or bid > ask:
                raise ValueError(f"{o} için geçersiz bid/ask: {bid}/{ask}")
            mid = (bid + ask) / 2.0
            quote_ozet[o] = {
                "bid": bid,
                "ask": ask,
                "spread": ask - bid,
                "mid": mid,
                "liquidity_usd": _sayi(q.get("liquidity_usd"), f"{o}.liquidity_usd", min_=0.0),
                "volume_usd": _sayi(q.get("volume_usd"), f"{o}.volume_usd", min_=0.0),
                "depth_usd": _sayi(q.get("depth_usd"), f"{o}.depth_usd", min_=0.0),
                "price_history": _fiyat_gecmisi(q.get("price_history")),
                "updated_at": _zaman(q.get("updated_at")),
            }
            mid_ham.append(mid)
    except ValueError as exc:
        return bos("KOTASYON_GECERSIZ", hata=str(exc))

    mid_toplam = sum(mid_ham)
    if mid_toplam <= 0.0:
        return bos("KOTASYON_GECERSIZ", hata="Orta fiyat toplamı sıfır")
    probs = {o: q["mid"] / mid_toplam for o, q in zip(outcomes, quote_ozet.values())}
    olasilik_dogrula(pazar, probs)

    guncelleme = _zaman(snapshot.get("updated_at"))
    if guncelleme is None:
        # Sonuç bazlı zaman damgası varsa en eskisini kullan.
        zamanlar = [q["updated_at"] for q in quote_ozet.values() if q["updated_at"] is not None]
        guncelleme = min(zamanlar) if zamanlar else None
    kickoff = _zaman(snapshot.get("kickoff"))

    tazelik = "GUNCEL"
    oran_gecerli = True
    nedenler: list[str] = []
    if not dogrulandi_bayragi:
        oran_gecerli = False
        tazelik = "DOGRULANMADI"
        nedenler.append("KAYNAK_DOGRULANMADI")
    if guncelleme is None:
        oran_gecerli = False
        if tazelik == "GUNCEL":
            tazelik = "ZAMAN_YOK"
        nedenler.append("GUNCELLEME_ZAMANI_YOK")
    else:
        yas_dk = (simdi_dt - guncelleme).total_seconds() / 60.0
        if yas_dk < -1e-6:
            oran_gecerli = False
            tazelik = "GELECEKTE"
            nedenler.append("GUNCELLEME_ZAMANI_GELECEKTE")
        elif yas_dk > float(cfg.polymarket_max_yas_dk):
            oran_gecerli = False
            tazelik = "BAYAT"
            nedenler.append(f"FIYAT_BAYAT:{yas_dk:.1f}dk")
    if kickoff is not None and simdi_dt >= kickoff:
        oran_gecerli = False
        tazelik = "MAC_BASLADI"
        nedenler.append("MAC_BASLADI_PREMATCH_DEGIL")

    min_likidite = min(q["liquidity_usd"] for q in quote_ozet.values())
    min_derinlik = min(q["depth_usd"] for q in quote_ozet.values())
    likidite_yeterli = (
        min_likidite >= float(cfg.min_liquidity_usd) and min_derinlik >= float(cfg.min_depth_usd)
    )
    if not likidite_yeterli:
        nedenler.append("LIKIDITE_YETERSIZ")

    for q in quote_ozet.values():
        if q["updated_at"] is not None:
            q["updated_at"] = q["updated_at"].isoformat()

    return MotorSonucu(
        motor="polymarket",
        mevcut=True,
        match_id=match_id,
        market=pazar,
        outcomes=outcomes,
        probabilities=probs,
        neden=";".join(nedenler) if nedenler else None,
        kaynak="polymarket",
        dogrulandi=dogrulandi_bayragi,
        oran_gecerli=oran_gecerli,
        tazelik=tazelik,
        guncelleme_zamani=guncelleme,
        kickoff=kickoff,
        likidite_yeterli=likidite_yeterli,
        detay={
            "kaynak_dogrulandi": dogrulandi_bayragi,
            "kaynak_referansi": snapshot.get("source_ref"),
            "guncelleme_zamani": guncelleme.isoformat() if guncelleme else None,
            "tazelik": tazelik,
            "quotes": quote_ozet,
            "mid_toplami": mid_toplam,
            "fee_rate": fee_rate,
            "fixed_cost_per_trade": fixed_cost,
            "slippage_bps": slippage_bps,
            "min_liquidity_usd": min_likidite,
            "min_depth_usd": min_derinlik,
            "toplam_likidite_usd": float(sum(q["liquidity_usd"] for q in quote_ozet.values())),
            "toplam_hacim_usd": float(sum(q["volume_usd"] for q in quote_ozet.values())),
            "toplam_derinlik_usd": float(sum(q["depth_usd"] for q in quote_ozet.values())),
            "likidite_yeterli": likidite_yeterli,
            "islem_maliyeti_bilgisi": True,
            "yas_dk": ((simdi_dt - guncelleme).total_seconds() / 60.0) if guncelleme else None,
        },
    )


def polymarket_saglayicidan(
    provider: Any,
    *,
    match_id: str,
    market: str,
    simdi: datetime | None = None,
    ayarlar: Ayarlar | None = None,
) -> MotorSonucu:
    """Dış sağlayıcıdan snapshot alıp analiz eder."""
    an = simdi or datetime.now(timezone.utc)
    if hasattr(provider, "snapshot"):
        snap = provider.snapshot(match_id, market, an)
    elif callable(provider):
        snap = provider(match_id, market, an)
    else:
        raise TypeError("Sağlayıcı 'snapshot' metodu veya çağrılabilir olmalı")
    return polymarket_analiz(snap, market=market, simdi=an, ayarlar=ayarlar)
