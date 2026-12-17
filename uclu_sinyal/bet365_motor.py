"""Bet365 piyasa motoru.

Girdi bir anlık görüntüdür (snapshot). Bu modül ağdan veri çekmez.
Kaynak ``bet365`` değilse veri Bet365 olarak kabul edilmez. Açılış,
güncel ve canlı oranlar ayrı tutulur. Pre-match olasılık ve fiyat yalnızca
``current_odds`` üzerinden üretilir; canlı oranlar pre-match fiyatı yerine
kullanılmaz.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Mapping

from .config import VARSAYILAN_AYARLAR, Ayarlar
from .matematik import bahis_marji, kar_payi_temizle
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


def _oran_sozlugu(ham: Any, market: str) -> dict[str, float] | None:
    if not isinstance(ham, Mapping):
        return None
    try:
        outcomes = pazar_outcome_listesi(market)
    except ValueError:
        return None
    if set(ham.keys()) != set(outcomes):
        return None
    sonuc: dict[str, float] = {}
    for o in outcomes:
        try:
            deger = float(ham[o])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(deger) or deger <= 1.0:
            return None
        sonuc[o] = deger
    return sonuc


def _marj_ozeti(oranlar: dict[str, float] | None, yontem: str) -> dict[str, Any] | None:
    if oranlar is None:
        return None
    olasilik = kar_payi_temizle(oranlar, yontem=yontem)
    return {
        "odds": dict(oranlar),
        "marj": bahis_marji(oranlar),
        "no_vig": {o: p for o, p in zip(oranlar.keys(), olasilik)},
        "no_vig_yontemi": str(yontem),
    }


class Bet365ProviderYok:
    """Gerçek Bet365 veri kaynağı olmadığında kullanılan sağlayıcı."""

    def snapshot(self, match_id: str, market: str, simdi: datetime) -> dict[str, Any]:
        return {
            "match_id": match_id,
            "market": market,
            "source": "YOK",
            "source_verified": False,
            "updated_at": None,
            "current_odds": None,
            "veri_yok": True,
        }


def bet365_analiz(
    snapshot: Mapping[str, Any] | None,
    *,
    market: str | None = None,
    simdi: datetime | None = None,
    ayarlar: Ayarlar | None = None,
) -> MotorSonucu:
    """Bet365 anlık görüntüsünden olasılık, marj ve hareket analizi üretir."""
    cfg = ayarlar or VARSAYILAN_AYARLAR
    simdi_dt = simdi or datetime.now(timezone.utc)
    if simdi_dt.tzinfo is None:
        raise ValueError("simdi saat dilimli olmalı")
    simdi_dt = simdi_dt.astimezone(timezone.utc)

    if not isinstance(snapshot, Mapping):
        return MotorSonucu(
            motor="bet365", mevcut=False, match_id="", market=market or "",
            neden="VERI_YOK", kaynak="bet365", oran_gecerli=False, tazelik="YOK",
        )

    match_id = str(snapshot.get("match_id", ""))
    pazar = market or str(snapshot.get("market", ""))
    try:
        outcomes = pazar_outcome_listesi(pazar)
    except ValueError:
        return MotorSonucu(
            motor="bet365", mevcut=False, match_id=match_id, market=pazar,
            neden="DESTEKLENMEYEN_PAZAR", kaynak=str(snapshot.get("source", "")),
            oran_gecerli=False, tazelik="YOK",
        )

    def bos(neden: str, **detay: Any) -> MotorSonucu:
        return MotorSonucu(
            motor="bet365", mevcut=False, match_id=match_id, market=pazar,
            outcomes=outcomes, neden=neden, kaynak=str(snapshot.get("source", "YOK")),
            dogrulandi=False, oran_gecerli=False, tazelik="YOK", detay=detay,
        )

    if snapshot.get("market") not in (None, "", pazar):
        return bos("PAZAR_ESLESMEDI", snapshot_market=snapshot.get("market"))

    kaynak = str(snapshot.get("source", "")).strip().lower()
    dogrulandi_bayragi = bool(snapshot.get("source_verified", False))
    if kaynak != "bet365":
        # Başka bir kaynağı Bet365 olarak gösterme.
        return bos("BET365_KAYNAGI_DEGIL", gelen_kaynak=snapshot.get("source"))

    kickoff = _zaman(snapshot.get("kickoff"))
    guncelleme = _zaman(snapshot.get("updated_at"))
    guncel = _oran_sozlugu(snapshot.get("current_odds"), pazar)
    acilis = _oran_sozlugu(snapshot.get("opening_odds"), pazar)
    canli = _oran_sozlugu(snapshot.get("live_odds"), pazar)

    if guncel is None:
        return bos(
            "GUNCEL_ORAN_YOK",
            acilis_var=acilis is not None,
            canli_var=canli is not None,
            not_="Canlı veya açılış oranı güncel pre-match oran yerine kullanılmaz.",
        )

    # Güncel oranlardan olasılık her durumda hesaplanır; işlem uygunluğu ayrıdır.
    # Kâr payı burada temizlenir; KL karşılaştırması temiz olasılıklarla yapılır.
    yontem = str(cfg.bet365_vig_yontemi)
    no_vig_list = kar_payi_temizle(guncel, yontem=yontem)
    probs = {o: p for o, p in zip(outcomes, no_vig_list)}
    olasilik_dogrula(pazar, probs)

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
        elif yas_dk > float(cfg.bet365_max_yas_dk):
            oran_gecerli = False
            tazelik = "BAYAT"
            nedenler.append(f"ORAN_BAYAT:{yas_dk:.1f}dk")
        elif tazelik == "GUNCEL":
            tazelik = "GUNCEL"
    if kickoff is not None and simdi_dt >= kickoff:
        oran_gecerli = False
        tazelik = "MAC_BASLADI"
        nedenler.append("MAC_BASLADI_GUNCEL_PREMATCH_DEGIL")

    acilis_ozet = _marj_ozeti(acilis, yontem)
    guncel_ozet = _marj_ozeti(guncel, yontem)
    canli_ozet = _marj_ozeti(canli, yontem)

    hareket: dict[str, Any] = {}
    if acilis is not None and guncel_ozet is not None and acilis_ozet is not None:
        for o in outcomes:
            oran_fark = guncel[o] - acilis[o]
            olasilik_fark = guncel_ozet["no_vig"][o] - acilis_ozet["no_vig"][o]
            if abs(oran_fark) < 1e-12:
                yon = "SABIT"
            elif oran_fark > 0:
                yon = "ORAN_YUKARI_OLASILIK_ASAGI"
            else:
                yon = "ORAN_ASAGI_OLASILIK_YUKARI"
            hareket[o] = {
                "acilis_orani": acilis[o],
                "guncel_oran": guncel[o],
                "oran_degisimi": oran_fark,
                "olasilik_degisimi": olasilik_fark,
                "yon": yon,
            }

    return MotorSonucu(
        motor="bet365",
        mevcut=True,
        match_id=match_id,
        market=pazar,
        outcomes=outcomes,
        probabilities=probs,
        neden=";".join(nedenler) if nedenler else None,
        kaynak="bet365",
        dogrulandi=dogrulandi_bayragi,
        oran_gecerli=oran_gecerli,
        tazelik=tazelik,
        guncelleme_zamani=guncelleme,
        kickoff=kickoff,
        detay={
            "acilis": acilis_ozet,
            "guncel": guncel_ozet,
            "canli": canli_ozet,
            "canli_prematch_icin_kullanilmadi": canli is not None,
            "hareket": hareket,
            "veri_kaynagi": snapshot.get("source"),
            "vig_yontemi": yontem,
            "kaynak_dogrulandi": dogrulandi_bayragi,
            "kaynak_referansi": snapshot.get("source_ref"),
            "guncelleme_zamani": guncelleme.isoformat() if guncelleme else None,
            "tazelik": tazelik,
            "oran_gecerli": oran_gecerli,
            "yas_dk": ((simdi_dt - guncelleme).total_seconds() / 60.0) if guncelleme else None,
        },
    )


def bet365_saglayicidan(
    provider: Any,
    *,
    match_id: str,
    market: str,
    simdi: datetime | None = None,
    ayarlar: Ayarlar | None = None,
) -> MotorSonucu:
    """Dış sağlayıcıdan snapshot alıp analiz eder.

    Sağlayıcı gerçek Bet365 verisi döndürmek zorundadır; bu paket varsayılan
    olarak veri olmayan bir sağlayıcı kullanır.
    """
    an = simdi or datetime.now(timezone.utc)
    if hasattr(provider, "snapshot"):
        snap = provider.snapshot(match_id, market, an)
    elif callable(provider):
        snap = provider(match_id, market, an)
    else:
        raise TypeError("Sağlayıcı 'snapshot' metodu veya çağrılabilir olmalı")
    return bet365_analiz(snap, market=market, simdi=an, ayarlar=ayarlar)
