"""Gerçek beklenen değer (EV) hesabı.

Bahis şirketi tarafında EV gerçek (marjlı) ondalık oranla:
    EV = p*(O-1) - (1-p)
Polymarket tarafında alış fiyatı, slipaj, komisyon ve sabit işlem maliyeti
dahil edilir. Dağılım farkı (KL/JS) burada kullanılmaz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .config import VARSAYILAN_AYARLAR, Ayarlar
from .matematik import beklenen_deger_bahis, polymarket_islem
from .ortak_model import OrtakOlasilik


@dataclass
class Firsat:
    market: str
    outcome: str
    kaynak: str  # "bet365" veya "polymarket"
    model_olasiligi: float
    piyasa_olasiligi: float
    avantaj: float
    islem_orani: float | None
    win_profit_per_unit: float
    loss_per_unit: float
    ev: float
    oran_gecerli: bool
    dogrulandi: bool
    likidite_yeterli: bool | None
    nedenler: list[str] = field(default_factory=list)
    guncelleme_zamani: datetime | None = None
    detay: dict[str, Any] = field(default_factory=dict)

    @property
    def gecerli(self) -> bool:
        return bool(self.oran_gecerli and self.dogrulandi)

    @property
    def islem_uygun(self) -> bool:
        """Oran doğrulanmış, güncel ve (Polymarket ise) likidite yeterli."""
        if not self.gecerli:
            return False
        if self.kaynak == "polymarket" and not self.likidite_yeterli:
            return False
        return True


def firsatlari_hesapla(
    ortak: OrtakOlasilik,
    *,
    ayarlar: Ayarlar | None = None,
) -> list[Firsat]:
    """Aynı pazarın her sonucu ve her işlem kaynağı için EV hesaplar.

    Dönen liste pozitif EV filtresinden geçirilmemiştir; karar motoru
    pozitif EV ve eşik kontrolünü yapar.
    """
    cfg = ayarlar or VARSAYILAN_AYARLAR
    if not ortak.mevcut:
        return []
    sonuclar = ortak.motor_sonuclari
    model = ortak.dagilimlar["oran888"]
    sonuc_listesi: list[Firsat] = []

    bet365 = sonuclar.get("bet365")
    if bet365 is not None and bet365.mevcut:
        guncel = (bet365.detay or {}).get("guncel") or {}
        oranlar = guncel.get("odds") or {}
        for o in ortak.outcomes:
            if o not in oranlar:
                continue
            O = float(oranlar[o])
            p = float(model[o])
            b = O - 1.0
            a = 1.0
            ev = beklenen_deger_bahis(p, b, a)
            nedenler: list[str] = []
            if not bet365.dogrulandi:
                nedenler.append("KAYNAK_DOGRULANMADI")
            if not bet365.oran_gecerli:
                nedenler.append("ORAN_GECERLI_DEGIL")
            if bet365.tazelik != "GUNCEL":
                nedenler.append(f"TAZELIK:{bet365.tazelik}")
            piyasa_p = float(bet365.probabilities[o])
            sonuc_listesi.append(
                Firsat(
                    market=ortak.market,
                    outcome=o,
                    kaynak="bet365",
                    model_olasiligi=p,
                    piyasa_olasiligi=piyasa_p,
                    avantaj=p - piyasa_p,
                    islem_orani=O,
                    win_profit_per_unit=b,
                    loss_per_unit=a,
                    ev=float(ev),
                    oran_gecerli=bool(bet365.oran_gecerli),
                    dogrulandi=bool(bet365.dogrulandi),
                    likidite_yeterli=None,
                    nedenler=nedenler,
                    guncelleme_zamani=bet365.guncelleme_zamani,
                    detay={"kaynak": "bet365", "guncel_oran": O, "marj": guncel.get("marj")},
                )
            )

    poly = sonuclar.get("polymarket")
    if poly is not None and poly.mevcut:
        quotes = (poly.detay or {}).get("quotes") or {}
        fee_rate = float((poly.detay or {}).get("fee_rate", 0.0))
        fixed_cost = float((poly.detay or {}).get("fixed_cost_per_trade", 0.0))
        slippage_bps = float((poly.detay or {}).get("slippage_bps", 0.0))
        stake = float(cfg.referans_islem_tutari)
        for o in ortak.outcomes:
            q = quotes.get(o)
            if not isinstance(q, dict):
                continue
            ask = float(q["ask"])
            p = float(model[o])
            islem = polymarket_islem(
                p,
                ask,
                stake=stake,
                fee_rate=fee_rate,
                fixed_cost=fixed_cost,
                slippage_bps=slippage_bps,
            )
            nedenler = []
            if not poly.dogrulandi:
                nedenler.append("KAYNAK_DOGRULANMADI")
            if not poly.oran_gecerli:
                nedenler.append("ORAN_GECERLI_DEGIL")
            if poly.tazelik != "GUNCEL":
                nedenler.append(f"TAZELIK:{poly.tazelik}")
            if not poly.likidite_yeterli:
                nedenler.append("LIKIDITE_YETERSIZ")
            piyasa_p = float(poly.probabilities[o])
            sonuc_listesi.append(
                Firsat(
                    market=ortak.market,
                    outcome=o,
                    kaynak="polymarket",
                    model_olasiligi=p,
                    piyasa_olasiligi=piyasa_p,
                    avantaj=p - piyasa_p,
                    islem_orani=None,
                    win_profit_per_unit=float(islem["kazanma_kari_birim"]),
                    loss_per_unit=float(islem["kayip_maliyeti_birim"]),
                    ev=float(islem["ev_birim"]),
                    oran_gecerli=bool(poly.oran_gecerli),
                    dogrulandi=bool(poly.dogrulandi),
                    likidite_yeterli=poly.likidite_yeterli,
                    nedenler=nedenler,
                    guncelleme_zamani=poly.guncelleme_zamani,
                    detay={
                        "kaynak": "polymarket",
                        "bid": float(q["bid"]),
                        "ask": ask,
                        "spread": float(q["spread"]),
                        "referans_islem_tutari": stake,
                        **islem,
                    },
                )
            )
    return sonuc_listesi


def en_yuksek_ev(firsatlar: list[Firsat], *, sadece_gecerli: bool = False) -> Firsat | None:
    secili = [f for f in firsatlar if (f.gecerli if sadece_gecerli else True)]
    if not secili:
        return None
    return max(secili, key=lambda f: (f.ev, -["bet365", "polymarket"].index(f.kaynak)))
