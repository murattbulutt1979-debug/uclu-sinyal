"""Olasılık, bahis marjı, EV ve sapma matematiği.

Kurallar:
- Tüm olasılık dağılımları pozitif ve toplamı 1 olan vektörlerdir.
- KL ve JS doğal logaritma kullanır.
- Sıfır olasılık, ``EPS`` tabanı ve yeniden normalleştirme ile güvenli
  biçimde ele alınır.
- Beklenen değer, bahis şirketi marjını içeren gerçek fiyat üzerinden
  hesaplanır. Marjdan arındırılmış olasılık yalnızca karşılaştırma
  içindir; EV hesabında kullanılmaz.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

EPS = 1e-12


def _sonlu_sayi(deger: float, ad: str) -> float:
    try:
        sayi = float(deger)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{ad} sayı olmalı") from exc
    if not math.isfinite(sayi):
        raise ValueError(f"{ad} sonlu olmalı")
    return sayi


def normalize_olasilik(degerler: Sequence[float]) -> list[float]:
    """Pozitif olasılıkları doğrular ve toplamı 1 yapar."""
    if not degerler:
        raise ValueError("Olasılık listesi boş olamaz")
    sonuc: list[float] = []
    for i, ham in enumerate(degerler):
        x = _sonlu_sayi(ham, f"olasilik[{i}]")
        if x < 0:
            raise ValueError("Olasılık negatif olamaz")
        sonuc.append(x)
    toplam = sum(sonuc)
    if toplam <= 0:
        raise ValueError("Olasılıkların toplamı sıfırdan büyük olmalı")
    return [x / toplam for x in sonuc]


def olasilik_toplami(probs: Mapping[str, float] | Sequence[float]) -> float:
    degerler = probs.values() if isinstance(probs, Mapping) else probs
    return float(sum(degerler))


def olasilik_toplami_dogru(
    probs: Mapping[str, float] | Sequence[float], tolerans: float = 1e-6
) -> bool:
    try:
        return abs(olasilik_toplami(probs) - 1.0) <= tolerans
    except TypeError:
        return False


def _guvenli_dagilim(degerler: Iterable[float], eps: float = EPS) -> list[float]:
    """Sıfır olasılığa karşı taban uygular ve yeniden normalleştirir."""
    ham = [_sonlu_sayi(x, "olasilik") for x in degerler]
    if not ham:
        raise ValueError("Dağılım boş olamaz")
    if any(x < 0 for x in ham):
        raise ValueError("Olasılık negatif olamaz")
    if sum(ham) <= 0:
        raise ValueError("Dağılımın toplamı sıfırdan büyük olmalı")
    tabanli = [max(x, eps) for x in ham]
    toplam = sum(tabanli)
    return [x / toplam for x in tabanli]


def guvenli_kl(
    p: Sequence[float] | Mapping[str, float],
    q: Sequence[float] | Mapping[str, float],
    eps: float = EPS,
) -> float:
    """D_KL(P || Q) = sum p_i * ln(p_i / q_i), sıfır güvenli."""
    p_list = list(p.values()) if isinstance(p, Mapping) else list(p)
    q_list = list(q.values()) if isinstance(q, Mapping) else list(q)
    if len(p_list) != len(q_list):
        raise ValueError("Dağılımların uzunluğu eşit olmalı")
    gp = _guvenli_dagilim(p_list, eps=eps)
    gq = _guvenli_dagilim(q_list, eps=eps)
    return float(sum(a * math.log(a / b) for a, b in zip(gp, gq)))


def jensen_shannon(
    p: Sequence[float] | Mapping[str, float],
    q: Sequence[float] | Mapping[str, float],
    eps: float = EPS,
) -> float:
    """JS(P, Q) = 0.5 KL(P||M) + 0.5 KL(Q||M), M = (P+Q)/2."""
    p_list = list(p.values()) if isinstance(p, Mapping) else list(p)
    q_list = list(q.values()) if isinstance(q, Mapping) else list(q)
    if len(p_list) != len(q_list):
        raise ValueError("Dağılımların uzunluğu eşit olmalı")
    gp = _guvenli_dagilim(p_list, eps=eps)
    gq = _guvenli_dagilim(q_list, eps=eps)
    orta = [(a + b) / 2.0 for a, b in zip(gp, gq)]
    return float(0.5 * guvenli_kl(gp, orta, eps=eps) + 0.5 * guvenli_kl(gq, orta, eps=eps))


def bahis_marji(ondalik_oranlar: Sequence[float] | Mapping[str, float]) -> float:
    """Overround - 1. Örn. [2.0, 4.0, 4.0] -> 0.0; [1.9, 3.8, 3.8] -> 0.0526."""
    oranlar = list(ondalik_oranlar.values()) if isinstance(ondalik_oranlar, Mapping) else list(ondalik_oranlar)
    if not oranlar:
        raise ValueError("Oran listesi boş olamaz")
    toplam = 0.0
    for oran in oranlar:
        o = _sonlu_sayi(oran, "ondalik_oran")
        if o <= 1.0:
            raise ValueError("Ondalık oran 1'den büyük olmalı")
        toplam += 1.0 / o
    return float(toplam - 1.0)


def marjdan_arindirilmis(ondalik_oranlar: Sequence[float] | Mapping[str, float]) -> list[float]:
    """1/oran değerlerini toplam 1 olacak şekilde ölçekler."""
    oranlar = list(ondalik_oranlar.values()) if isinstance(ondalik_oranlar, Mapping) else list(ondalik_oranlar)
    if not oranlar:
        raise ValueError("Oran listesi boş olamaz")
    ham: list[float] = []
    for oran in oranlar:
        o = _sonlu_sayi(oran, "ondalik_oran")
        if o <= 1.0:
            raise ValueError("Ondalık oran 1'den büyük olmalı")
        ham.append(1.0 / o)
    toplam = sum(ham)
    return [x / toplam for x in ham]


def shin_marjdan_arindirilmis(
    ondalik_oranlar: Sequence[float] | Mapping[str, float],
    *,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> list[float]:
    """Shin (1992) yöntemiyle bahisçi kâr payını temizler.

    Bahisçi oranlarının içindeki kâr payı sonuçlara eşit dağılmaz; favori
    dışı sonuçlara daha çok yüklenir. Shin yöntemi, "içeriden bilen"
    oyuncu oranını (z) çözerek gerçek olasılıkları tahmin eder. Oranların
    toplamı 1 veya daha azsa (kâr payı yoksa) oransal yönteme düşer.
    """
    oranlar = list(ondalik_oranlar.values()) if isinstance(ondalik_oranlar, Mapping) else list(ondalik_oranlar)
    if not oranlar:
        raise ValueError("Oran listesi boş olamaz")
    ham: list[float] = []
    for oran in oranlar:
        o = _sonlu_sayi(oran, "ondalik_oran")
        if o <= 1.0:
            raise ValueError("Ondalık oran 1'den büyük olmalı")
        ham.append(1.0 / o)
    toplam_oran = sum(ham)
    if toplam_oran <= 1.0 + tol:
        return [x / toplam_oran for x in ham]

    def olasiliklar(z: float) -> list[float]:
        payda = 2.0 * (1.0 - z)
        sonuc: list[float] = []
        for p in ham:
            ic = z * z + 4.0 * (1.0 - z) * (p * p / toplam_oran)
            sonuc.append((math.sqrt(max(ic, 0.0)) - z) / payda)
        return sonuc

    # z=0'da toplam sqrt(overround) > 1; z büyüdükçe toplam azalır.
    alt, ust = 0.0, 1.0 - 1e-9
    if sum(olasiliklar(ust)) > 1.0:
        return [x / toplam_oran for x in ham]
    for _ in range(int(max_iter)):
        orta = (alt + ust) / 2.0
        if sum(olasiliklar(orta)) > 1.0:
            alt = orta
        else:
            ust = orta
        if ust - alt <= tol:
            break
    sonuc = olasiliklar((alt + ust) / 2.0)
    return normalize_olasilik(sonuc)


def kar_payi_temizle(
    ondalik_oranlar: Sequence[float] | Mapping[str, float],
    yontem: str = "oransal",
) -> list[float]:
    """Bahisçi oranlarından kâr payını temizleyip toplamı 1 yapar.

    ``yontem``: ``"oransal"`` (1/oran değerlerini ölçekler) veya ``"shin"``.
    """
    ad = str(yontem).strip().lower()
    if ad in ("oransal", "orantili", "proportional"):
        return marjdan_arindirilmis(ondalik_oranlar)
    if ad == "shin":
        return shin_marjdan_arindirilmis(ondalik_oranlar)
    raise ValueError(f"Bilinmeyen kâr payı temizleme yöntemi: {yontem}")


def beklenen_deger_bahis(
    p: float,
    kazanma_kari_birim: float,
    kayip_maliyeti_birim: float,
) -> float:
    """Birim bahis başına EV: p*b - (1-p)*a.

    Klasik ondalık oran O için b = O-1, a = 1 alınır ve
    EV = p*(O-1) - (1-p) elde edilir.
    """
    p_s = _sonlu_sayi(p, "p")
    b = _sonlu_sayi(kazanma_kari_birim, "kazanma_kari_birim")
    a = _sonlu_sayi(kayip_maliyeti_birim, "kayip_maliyeti_birim")
    if not 0.0 <= p_s <= 1.0:
        raise ValueError("p 0 ile 1 arasında olmalı")
    if a <= 0:
        raise ValueError("Kayıp maliyeti sıfırdan büyük olmalı")
    return float(p_s * b - (1.0 - p_s) * a)


def bahis_sirketi_ev(p: float, ondalik_oran: float) -> float:
    """EV = p*(O-1) - (1-p). O gerçek (marjlı) fiyattır."""
    o = _sonlu_sayi(ondalik_oran, "ondalik_oran")
    if o <= 1.0:
        raise ValueError("Ondalık oran 1'den büyük olmalı")
    return beklenen_deger_bahis(p, o - 1.0, 1.0)


def polymarket_islem(
    p: float,
    ask_fiyati: float,
    *,
    stake: float,
    fee_rate: float = 0.0,
    fixed_cost: float = 0.0,
    slippage_bps: float = 0.0,
) -> dict[str, float]:
    """Polymarket YES/NO alış işleminin maliyetli EV'si.

    Fiyat 0-1 arasıdır ve 1 payın kazanç ödemesidir. Alış fiyatı ``ask``
    üzerine slipaj uygulanır. Komisyon işlem tutarı üzerinden alınır;
    sabit maliyet işlem başına düşülür. Kayıpta da komisyon ve sabit
    maliyet ödenir.
    """
    p_s = _sonlu_sayi(p, "p")
    ask = _sonlu_sayi(ask_fiyati, "ask_fiyati")
    s = _sonlu_sayi(stake, "stake")
    fr = _sonlu_sayi(fee_rate, "fee_rate")
    fc = _sonlu_sayi(fixed_cost, "fixed_cost")
    slip = _sonlu_sayi(slippage_bps, "slippage_bps")
    if not 0.0 <= p_s <= 1.0:
        raise ValueError("p 0 ile 1 arasında olmalı")
    if not 0.0 < ask < 1.0:
        raise ValueError("Polymarket alış fiyatı 0 ile 1 arasında olmalı")
    if s <= 0:
        raise ValueError("stake sıfırdan büyük olmalı")
    if fr < 0 or fc < 0 or slip < 0:
        raise ValueError("Maliyetler negatif olamaz")

    efektif_fiyat = ask * (1.0 + slip / 10_000.0)
    if efektif_fiyat >= 1.0:
        raise ValueError("Slipaj sonrası fiyat 1 veya üzeri olamaz")
    pay = s / efektif_fiyat
    komisyon = fr * s
    kazanirsa_net = pay - s - komisyon - fc
    kaybederse_net = -s - komisyon - fc
    ev_toplam = p_s * kazanirsa_net + (1.0 - p_s) * kaybederse_net
    ev_birim = ev_toplam / s
    kazanma_kari = kazanirsa_net / s
    kayip_maliyeti = -kaybederse_net / s
    return {
        "efektif_fiyat": float(efektif_fiyat),
        "pay": float(pay),
        "komisyon": float(komisyon),
        "sabit_maliyet": float(fc),
        "kazanirsa_net": float(kazanirsa_net),
        "kaybederse_net": float(kaybederse_net),
        "ev_toplam": float(ev_toplam),
        "ev_birim": float(ev_birim),
        "kazanma_kari_birim": float(kazanma_kari),
        "kayip_maliyeti_birim": float(kayip_maliyeti),
    }


def wilson_guven_araligi(basarili: int, toplam: int, z: float = 1.96) -> tuple[float, float] | None:
    """Kazanma oranı için %95 Wilson güven aralığı."""
    if toplam <= 0:
        return None
    if basarili < 0 or basarili > toplam:
        raise ValueError("başarılı sayısı 0 ile toplam arasında olmalı")
    p = basarili / toplam
    payda = 1.0 + z * z / toplam
    merkez = (p + z * z / (2.0 * toplam)) / payda
    yari = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * toplam)) / toplam) / payda
    return (max(0.0, merkez - yari), min(1.0, merkez + yari))


def ortalamaya_guven_araligi(degerler: Sequence[float], z: float = 1.96) -> tuple[float, float] | None:
    """Ortalama için normal yaklaşımlı %95 güven aralığı."""
    n = len(degerler)
    if n < 2:
        return None
    ortalama = sum(degerler) / n
    varyans = sum((x - ortalama) ** 2 for x in degerler) / (n - 1)
    standart_hata = math.sqrt(varyans / n)
    return (ortalama - z * standart_hata, ortalama + z * standart_hata)
