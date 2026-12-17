"""Kalibrasyon ve örneklem dışı performans raporu.

Kayıt şeması (sözlük):
    {"probabilities": {outcome: p, ...}, "actual": outcome, "odds": ondalik_oran}

``odds`` isteğe bağlıdır. Varsa, en yüksek olasılıklı sonuca 1 birim bahis
stratejisi için ROI, yield ve drawdown hesaplanır. Örneklem eşiğin altındaysa
durum ``GUVEN_BELIRSIZ`` olur ve model kalibre sayılmaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from .config import VARSAYILAN_AYARLAR, Ayarlar
from .matematik import ortalamaya_guven_araligi, wilson_guven_araligi
from .pazar import olasilik_dogrula, pazar_outcome_listesi


@dataclass
class KalibrasyonOzet:
    market: str
    orneklem_sayisi: int
    brier: float | None
    log_loss: float | None
    ece: float | None
    egri: list[dict[str, float]] = field(default_factory=list)
    roi: float | None = None
    yield_orani: float | None = None
    max_drawdown: float | None = None
    kazanma_orani: float | None = None
    kazanma_orani_ga: tuple[float, float] | None = None
    roi_ga: tuple[float, float] | None = None
    durum: str = "VERI_YOK"  # OK | GUVEN_BELIRSIZ | VERI_YOK
    neden: str | None = None
    esik_ornek: int = 100
    esik_ece: float = 0.10
    bahis_sayisi: int = 0
    dislanan_sayisi: int = 0  # Maç başladıktan sonra oluşturulmuş veya geçersiz zamanlı kayıtlar

    @property
    def kalibre(self) -> bool:
        if self.durum != "OK" or self.orneklem_sayisi < self.esik_ornek:
            return False
        if self.ece is None or self.ece > self.esik_ece:
            return False
        return True


def _kayit_alanlari(kayit: Mapping[str, Any], market: str) -> tuple[dict[str, float], str, float | None]:
    probs_ham = kayit.get("probabilities", kayit.get("olasiliklar"))
    if not isinstance(probs_ham, Mapping):
        raise ValueError("Kalibrasyon kaydında olasılık sözlüğü yok")
    probs = {o: float(probs_ham[o]) for o in pazar_outcome_listesi(market)}
    olasilik_dogrula(market, probs)
    actual = kayit.get("actual", kayit.get("actual_outcome", kayit.get("gerceklesen_sonuc")))
    if actual not in pazar_outcome_listesi(market):
        raise ValueError(f"Geçersiz gerçekleşen sonuç: {actual}")
    odds_ham = kayit.get("odds", kayit.get("kullanilan_oran"))
    odds: float | None = None
    if odds_ham is not None:
        odds = float(odds_ham)
        if not math.isfinite(odds) or odds <= 1.0:
            raise ValueError("Kalibrasyon kaydında ondalık oran 1'den büyük olmalı")
    return probs, str(actual), odds


def _zaman_gecerli(kayit: Mapping[str, Any]) -> bool:
    """Zaman damgası varsa tahminin maç başlamadan önce kilitlendiğini doğrular.

    Zaman damgası hiç yoksa kayıt dışarıdan gelmiş kabul edilir (geriye dönük
    uyumluluk). Varsa ve tahmin zamanı >= başlama zamanı ise kayıt dışlanır.
    """
    t_ham = kayit.get("tahmin_zamani")
    k_ham = kayit.get("baslama_zamani", kayit.get("kickoff"))
    if t_ham is None and k_ham is None:
        return True
    if t_ham is None or k_ham is None:
        return False  # Yarım zaman damgası güvenilir değil

    def cevir(x: Any) -> datetime | None:
        if isinstance(x, datetime):
            dt = x
        elif isinstance(x, str) and x.strip():
            try:
                dt = datetime.fromisoformat(x.replace("Z", "+00:00"))
            except ValueError:
                return None
        else:
            return None
        return dt.astimezone(timezone.utc) if dt.tzinfo is not None else None

    t = cevir(t_ham)
    k = cevir(k_ham)
    if t is None or k is None:
        return False
    return t < k


def kalibrasyon_hesapla(
    kayitlar: Sequence[Mapping[str, Any]],
    market: str,
    *,
    ayarlar: Ayarlar | None = None,
    bin_sayisi: int = 10,
) -> KalibrasyonOzet:
    cfg = ayarlar or VARSAYILAN_AYARLAR
    outcomes = pazar_outcome_listesi(market)
    if bin_sayisi < 1:
        raise ValueError("bin_sayisi en az 1 olmalı")

    esik_n = int(cfg.kalibrasyon_min_ornek)
    esik_ece = float(cfg.kalibrasyon_max_ece)
    # Maç başladıktan sonra oluşturulmuş tahminler geçmiş başarıya girmez.
    gecerli_kayitlar = [k for k in kayitlar if _zaman_gecerli(k)]
    dislanan = len(kayitlar) - len(gecerli_kayitlar)
    kayitlar = gecerli_kayitlar
    n = len(kayitlar)
    if n == 0:
        return KalibrasyonOzet(
            market=market, orneklem_sayisi=0, brier=None, log_loss=None, ece=None,
            durum="VERI_YOK",
            neden="KALIBRASYON_ORNEKLEMI_YOK" if dislanan == 0 else f"TUM_KAYITLAR_DISLANDI:{dislanan}",
            esik_ornek=esik_n, esik_ece=esik_ece, dislanan_sayisi=dislanan,
        )

    brier_toplam = 0.0
    log_toplam = 0.0
    guvenler: list[float] = []
    dogrular: list[int] = []
    kazanc_serisi: list[float] = []
    bahis_sayisi = 0
    kazanan = 0

    for kayit in kayitlar:
        probs, actual, odds = _kayit_alanlari(kayit, market)
        brier_toplam += sum((probs[o] - (1.0 if o == actual else 0.0)) ** 2 for o in outcomes)
        log_toplam += -math.log(max(probs[actual], 1e-15))
        # En yüksek olasılıklı sonuç; eşitlikte pazar sırası esas alınır.
        tahmin = max(outcomes, key=lambda o: (probs[o], -outcomes.index(o)))
        guvenler.append(probs[tahmin])
        dogrular.append(1 if tahmin == actual else 0)
        if odds is not None:
            bahis_sayisi += 1
            if tahmin == actual:
                kazanan += 1
                kazanc_serisi.append(odds - 1.0)
            else:
                kazanc_serisi.append(-1.0)

    brier = brier_toplam / n
    log_loss = log_toplam / n

    # ECE: en yüksek güvenilirlik için eşit genişlikli kutular.
    kutu_toplamlari: list[dict[str, float]] = [
        {"alt": i / bin_sayisi, "ust": (i + 1) / bin_sayisi, "adet": 0.0, "guven_toplam": 0.0, "dogru_toplam": 0.0}
        for i in range(bin_sayisi)
    ]
    for guven, dogru in zip(guvenler, dogrular):
        indeks = min(int(guven * bin_sayisi), bin_sayisi - 1)
        if guven >= 1.0:
            indeks = bin_sayisi - 1
        k = kutu_toplamlari[indeks]
        k["adet"] += 1.0
        k["guven_toplam"] += guven
        k["dogru_toplam"] += dogru
    ece = 0.0
    egri: list[dict[str, float]] = []
    for k in kutu_toplamlari:
        if k["adet"] <= 0:
            continue
        ort_guven = k["guven_toplam"] / k["adet"]
        ort_dogruluk = k["dogru_toplam"] / k["adet"]
        ece += (k["adet"] / n) * abs(ort_dogruluk - ort_guven)
        egri.append(
            {
                "alt": float(k["alt"]),
                "ust": float(k["ust"]),
                "adet": int(k["adet"]),
                "ort_guven": float(ort_guven),
                "ort_dogruluk": float(ort_dogruluk),
            }
        )

    kazanma_orani = sum(dogrular) / n
    kazanma_ga = wilson_guven_araligi(sum(dogrular), n)

    roi: float | None = None
    yield_orani: float | None = None
    max_drawdown: float | None = None
    roi_ga: tuple[float, float] | None = None
    if bahis_sayisi > 0:
        toplam_kar = sum(kazanc_serisi)
        roi = toplam_kar / bahis_sayisi
        yield_orani = toplam_kar / bahis_sayisi  # Birim bahis; toplam yatırılan = bahis sayısı
        zirve = 0.0
        kumulatif = 0.0
        dd = 0.0
        for k in kazanc_serisi:
            kumulatif += k
            zirve = max(zirve, kumulatif)
            dd = max(dd, zirve - kumulatif)
        max_drawdown = dd
        roi_ga = ortalamaya_guven_araligi(kazanc_serisi)

    if n < esik_n:
        durum = "GUVEN_BELIRSIZ"
        neden = f"ORNEKLEM_YETERSIZ:{n}<{esik_n}"
    elif ece > esik_ece:
        durum = "OK"
        neden = f"ECE_ESIGI_ASILDI:{ece:.4f}>{esik_ece}"
    else:
        durum = "OK"
        neden = None

    return KalibrasyonOzet(
        market=market,
        orneklem_sayisi=n,
        brier=float(brier),
        log_loss=float(log_loss),
        ece=float(ece),
        egri=egri,
        roi=roi,
        yield_orani=yield_orani,
        max_drawdown=max_drawdown,
        kazanma_orani=float(kazanma_orani),
        kazanma_orani_ga=kazanma_ga,
        roi_ga=roi_ga,
        durum=durum,
        neden=neden,
        esik_ornek=esik_n,
        esik_ece=esik_ece,
        bahis_sayisi=bahis_sayisi,
        dislanan_sayisi=dislanan,
    )
