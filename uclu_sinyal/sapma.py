"""Üç motor arasındaki dağılım farkları: KL ve Jensen-Shannon.

KL tek başına bahis avantajı değildir. Bu modül yalnızca dağılım farkını
ölçer; parasal EV hesabı ``deger`` ve ``karar`` modüllerinde ayrı yapılır.
Tarihsel kârlılık ancak yeterli sayıda gerçekleşmiş kayıt varsa raporlanır.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Mapping, Sequence

from .matematik import guvenli_kl, jensen_shannon
from .ortak_model import MOTORLAR, OrtakOlasilik

IKILI_ADLAR = {
    ("oran888", "bet365"): "model_bet365",
    ("oran888", "polymarket"): "model_polymarket",
    ("bet365", "polymarket"): "bet365_polymarket",
}


@dataclass
class SapmaAnalizi:
    mevcut: bool
    match_id: str
    market: str
    outcomes: tuple[str, ...] = ()
    ikili: dict[str, dict[str, float]] = field(default_factory=dict)
    js_max: float | None = None
    js_ortalama: float | None = None
    kl_max: float | None = None
    kl_ortalama: float | None = None
    uc_sonuc_ozeti: dict[str, Any] = field(default_factory=dict)
    sonuc_bazli: dict[str, dict[str, Any]] = field(default_factory=dict)
    ayrilan_motor: str | None = None
    neden: str | None = None


def sapma_analizi(ortak: OrtakOlasilik) -> SapmaAnalizi:
    """Üç dağılım için ikili KL (iki yön) ve simetrik JS hesaplar."""
    if not ortak.mevcut:
        return SapmaAnalizi(False, ortak.match_id, ortak.market, ortak.outcomes, neden=ortak.neden)

    outcomes = ortak.outcomes
    ikili: dict[str, dict[str, float]] = {}
    js_degerleri: list[float] = []
    kl_degerleri: list[float] = []
    motor_js_toplam = {m: 0.0 for m in MOTORLAR}

    for a, b in combinations(MOTORLAR, 2):
        pa = [ortak.dagilimlar[a][o] for o in outcomes]
        pb = [ortak.dagilimlar[b][o] for o in outcomes]
        kl_ab = guvenli_kl(pa, pb)
        kl_ba = guvenli_kl(pb, pa)
        js = jensen_shannon(pa, pb)
        ikili[IKILI_ADLAR[(a, b)]] = {
            "a": a,
            "b": b,
            "kl_a_b": float(kl_ab),  # D_KL(a || b)
            "kl_b_a": float(kl_ba),  # D_KL(b || a)
            "js": float(js),
        }
        js_degerleri.append(js)
        kl_degerleri.extend([kl_ab, kl_ba])
        motor_js_toplam[a] += js
        motor_js_toplam[b] += js

    # Hangi motor diğer ikisinden ortalama olarak en çok ayrılıyor?
    en_yuksek = max(motor_js_toplam.values())
    ayrilan: str | None = None
    if en_yuksek > 1e-12:
        ayrilan = max(MOTORLAR, key=lambda m: motor_js_toplam[m])

    sonuc_bazli: dict[str, dict[str, Any]] = {}
    for o in outcomes:
        degerler = {m: ortak.dagilimlar[m][o] for m in MOTORLAR}
        sirali = sorted(MOTORLAR, key=lambda m: (-degerler[m], MOTORLAR.index(m)))
        en_yuksek_m = sirali[0]
        en_dusuk_m = sirali[-1]
        fark = degerler[en_yuksek_m] - degerler[en_dusuk_m]
        if fark <= 1e-12:
            yon = "FARK_YOK"
        else:
            yon = " > ".join(f"{m}({degerler[m]:.6f})" for m in sirali)
        sonuc_bazli[o] = {
            "motor_olasiliklari": degerler,
            "aralik": float(fark),
            "en_yuksek": en_yuksek_m,
            "en_dusuk": en_dusuk_m,
            "yon": yon,
        }

    # Üç sonucun tamamı tek dağılım vektörü olarak karşılaştırılır; ayrıca
    # sonuç bazında aralıklar ve en çok ayrışan sonuç raporlanır.
    kl_ortalama = float(sum(kl_degerleri) / len(kl_degerleri)) if kl_degerleri else None
    uc_ozet: dict[str, Any] = {
        "outcomes": list(outcomes),
        "dagilimlar": {m: {o: float(ortak.dagilimlar[m][o]) for o in outcomes} for m in MOTORLAR},
        "toplamlar": {m: float(sum(ortak.dagilimlar[m][o] for o in outcomes)) for m in MOTORLAR},
        "araliklar": {o: float(sonuc_bazli[o]["aralik"]) for o in outcomes},
        "en_cok_ayrisma": (
            max(outcomes, key=lambda o: (sonuc_bazli[o]["aralik"], -outcomes.index(o)))
            if outcomes else None
        ),
        "kl_ortalama": kl_ortalama,
        "js_max": float(max(js_degerleri)) if js_degerleri else None,
    }

    return SapmaAnalizi(
        mevcut=True,
        match_id=ortak.match_id,
        market=ortak.market,
        outcomes=outcomes,
        ikili=ikili,
        js_max=uc_ozet["js_max"],
        js_ortalama=float(sum(js_degerleri) / len(js_degerleri)) if js_degerleri else None,
        kl_max=float(max(kl_degerleri)) if kl_degerleri else None,
        kl_ortalama=kl_ortalama,
        uc_sonuc_ozeti=uc_ozet,
        sonuc_bazli=sonuc_bazli,
        ayrilan_motor=ayrilan,
    )


def tarihsel_sapma_degeri(
    kayitlar: Sequence[Mapping[str, Any]],
    *,
    motor: str | None = None,
    min_ornek: int = 30,
    js_esigi: float = 0.05,
) -> dict[str, Any]:
    """Gerçekleşmiş kayıtlarda yüksek sapmanın kârlılıkla ilişkisini özetler.

    Her kayıt ``js`` (JS değeri), ``roi`` (birim bahis getirisi) ve isteğe
    bağlı ``motor`` alanlarını taşımalıdır. Örnek yetersizse sonuç açıkça
    ``TARİHSEL VERİ YETERSİZ`` olur; tahmin üretilmez.
    """
    if motor is not None and motor not in MOTORLAR:
        raise ValueError(f"Bilinmeyen motor: {motor}")
    secili: list[float] = []
    for kayit in kayitlar:
        try:
            js = float(kayit.get("js"))  # type: ignore[arg-type]
            roi = float(kayit.get("roi"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if js != js or roi != roi:  # NaN
            continue
        if motor is not None and kayit.get("motor") != motor:
            continue
        if js >= js_esigi:
            secili.append(roi)
    if len(secili) < min_ornek:
        return {
            "durum": "TARİHSEL VERİ YETERSİZ",
            "ornek_sayisi": len(secili),
            "min_ornek": int(min_ornek),
            "ortalama_roi": None,
            "karli_mi": None,
        }
    ortalama = sum(secili) / len(secili)
    return {
        "durum": "YETERLİ",
        "ornek_sayisi": len(secili),
        "min_ornek": int(min_ornek),
        "ortalama_roi": float(ortalama),
        "karli_mi": bool(ortalama > 0),
    }
