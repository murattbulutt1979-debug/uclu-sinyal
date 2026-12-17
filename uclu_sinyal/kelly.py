"""Kesirli Kelly ve sermaye limitleri.

Varsayılan kesir 1/4'tür. Kalibrasyon yoksa, EV negatifse veya bir risk
limiti aşılırsa önerilen tutar sıfırdır.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import VARSAYILAN_AYARLAR, Ayarlar


@dataclass(frozen=True)
class HesapDurumu:
    bankroll: float
    gunluk_zarar: float = 0.0  # Bugünkü net zarar, pozitif sayı
    acik_pozisyon: float = 0.0  # Açık pozisyonların toplam tutarı


@dataclass
class KellySonucu:
    onerilen_tutar: float
    tam_kelly: float
    kesirli_kelly: float
    kesir: float
    neden: str
    limitler: dict[str, float] = field(default_factory=dict)


def kelly_hesapla(
    *,
    p: float,
    kazanma_kari_birim: float,
    kayip_maliyeti_birim: float,
    hesap: HesapDurumu,
    ayarlar: Ayarlar | None = None,
    kalibre: bool,
) -> KellySonucu:
    """Genel ikili Kelly: f* = (p*b - (1-p)*a) / (a*b).

    Klasik ondalık oran O için b=O-1, a=1 alınır. Negatif EV'de sonuç sıfırdır.
    """
    cfg = ayarlar or VARSAYILAN_AYARLAR
    kesir = float(cfg.kelly_fraction)
    if not 0.0 < kesir <= 1.0:
        raise ValueError("kelly_fraction 0'dan büyük ve 1'den küçük/eşit olmalı")

    def sifir(
        neden: str,
        tam: float = 0.0,
        kesirli: float = 0.0,
        limitler: dict[str, float] | None = None,
    ) -> KellySonucu:
        return KellySonucu(0.0, max(0.0, tam), max(0.0, kesirli), kesir, neden, limitler or {})

    if not kalibre:
        return sifir("KALIBRASYON_YOK")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p 0 ile 1 arasında olmalı")
    b = float(kazanma_kari_birim)
    a = float(kayip_maliyeti_birim)
    if a <= 0 or b <= 0:
        return sifir("GECERSIZ_ODUL_RISK")
    if not (hesap.bankroll > 0):
        return sifir("SERMAYE_YOK")
    if hesap.gunluk_zarar < 0 or hesap.acik_pozisyon < 0:
        raise ValueError("Zarar ve açık pozisyon negatif olamaz")

    ev = p * b - (1.0 - p) * a
    if ev <= 0:
        return sifir("NEGATIF_EV")

    tam = ev / (a * b)
    kesirli = kesir * tam
    ham_tutar = hesap.bankroll * kesirli

    max_bet = min(float(cfg.max_bet_amount), hesap.bankroll * float(cfg.max_bet_fraction))
    kalan_gunluk_kayip = max(0.0, float(cfg.max_daily_loss) - hesap.gunluk_zarar)
    kalan_acik_pozisyon = max(0.0, float(cfg.max_open_exposure) - hesap.acik_pozisyon)
    kullanilabilir_nakit = max(0.0, hesap.bankroll - hesap.acik_pozisyon)
    limitler = {
        "ham_tutar": ham_tutar,
        "max_bet": max_bet,
        "kalan_gunluk_kayip": kalan_gunluk_kayip,
        "kalan_acik_pozisyon": kalan_acik_pozisyon,
        "kullanilabilir_nakit": kullanilabilir_nakit,
    }
    tutar = min(ham_tutar, max_bet, kalan_gunluk_kayip, kalan_acik_pozisyon, kullanilabilir_nakit)
    if tutar <= 0:
        if hesap.gunluk_zarar >= float(cfg.max_daily_loss):
            neden = "GUNLUK_KAYIP_LIMITI"
        elif hesap.acik_pozisyon >= float(cfg.max_open_exposure):
            neden = "ACIK_POZISYON_LIMITI"
        elif kullanilabilir_nakit <= 0:
            neden = "SERMAYE_YOK"
        else:
            neden = "LIMIT_SIFIR"
        return sifir(neden, tam, kesirli, limitler)

    neden = "UYGULANDI" if tutar == ham_tutar else "LIMIT_UYGULANDI"
    return KellySonucu(float(tutar), float(tam), float(kesirli), kesir, neden, limitler)
