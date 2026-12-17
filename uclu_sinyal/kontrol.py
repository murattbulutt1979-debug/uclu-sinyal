"""İşlem öncesi kontrol katmanı.

Bu pakette Claude API istemcisi yoktur; API anahtarı veya sözleşme olmadan
Claude entegrasyonu eklenmez. ``claude_durumu`` bunu açıkça bildirir ve
hiçbir LLM yorumu üretmez. Aşağıdaki ``yerel_kontroller`` tamamen
deterministiktir; psikolojik değerlendirme içermez.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .config import VARSAYILAN_AYARLAR, Ayarlar
from .deger import firsatlari_hesapla
from .karar import NIHAI_KARARLAR, NihaiKarar
from .ortak_model import MOTORLAR, ortak_olasilik
from .tipler import MotorSonucu


@dataclass
class KontrolBulgu:
    kod: str
    seviye: str  # HATA | UYARI | BILGI
    mesaj: str
    detay: dict[str, Any] = field(default_factory=dict)


def claude_durumu() -> dict[str, Any]:
    """Claude entegrasyonunun bu pakette bulunmadığını bildirir."""
    return {
        "durum": "CLAUDE_ENTEGRASYONU_YOK",
        "api_istemcisi": False,
        "llm_yorumu_uretilir": False,
        "neden": "Bu pakette Claude API istemcisi, anahtarı ve kullanım sözleşmesi yok.",
        "not": "Yerel kontroller deterministiktir; Claude yorumu yerine geçmez.",
    }


def yerel_kontroller(
    motor_sonuclari: Sequence[MotorSonucu],
    *,
    karar: NihaiKarar | None = None,
    ayarlar: Ayarlar | None = None,
    hesap: Any | None = None,
) -> list[KontrolBulgu]:
    """Pazar eşleşmesi, veri tutarlılığı, zaman, oran ve risk kontrolleri."""
    cfg = ayarlar or VARSAYILAN_AYARLAR
    bulgular: list[KontrolBulgu] = []
    motorlar = {s.motor: s for s in motor_sonuclari}

    for ad in MOTORLAR:
        if ad not in motorlar:
            bulgular.append(KontrolBulgu("EKSIK_MOTOR", "HATA", f"{ad} motor sonucu yok", {"motor": ad}))
    if len(motorlar) != len(motor_sonuclari):
        bulgular.append(KontrolBulgu("YINELENEN_MOTOR", "HATA", "Aynı motor birden fazla kez verilmiş"))

    ilk = motor_sonuclari[0] if motor_sonuclari else None
    if ilk is not None:
        for s in motor_sonuclari:
            if s.match_id != ilk.match_id:
                bulgular.append(
                    KontrolBulgu("MAC_ESLESMEDI", "HATA", f"{s.motor} farklı maç kimliği taşıyor",
                                 {"beklenen": ilk.match_id, "gelen": s.match_id})
                )
            if s.market != ilk.market:
                bulgular.append(
                    KontrolBulgu("PAZAR_ESLESMEDI", "HATA", f"{s.motor} farklı pazar taşıyor",
                                 {"beklenen": ilk.market, "gelen": s.market})
                )

    for s in motor_sonuclari:
        if s.motor == "bet365" and s.mevcut and str(s.kaynak or "").lower() != "bet365":
            bulgular.append(KontrolBulgu("YANLIS_KAYNAK", "HATA", "Bet365 motoru başka kaynağı Bet365 olarak gösteriyor"))
        if s.motor == "polymarket" and s.mevcut and str(s.kaynak or "").lower() != "polymarket":
            bulgular.append(KontrolBulgu("YANLIS_KAYNAK", "HATA", "Polymarket motoru başka kaynağı Polymarket olarak gösteriyor"))
        if not s.mevcut:
            bulgular.append(KontrolBulgu("VERI_EKSIK", "UYARI", f"{s.motor} verisi yok: {s.neden}"))
            continue
        if set(s.probabilities.keys()) != set(ilk.outcomes if ilk else ()):
            bulgular.append(KontrolBulgu("SONUC_ESLESMEDI", "HATA", f"{s.motor} sonuç anahtarları uyuşmuyor"))
            continue
        toplam = sum(float(v) for v in s.probabilities.values())
        if any((float(v) < 0.0 or float(v) > 1.0) for v in s.probabilities.values()):
            bulgular.append(KontrolBulgu("OLASILIK_ARALIGI", "HATA", f"{s.motor} olasılığı 0-1 dışında"))
        if abs(toplam - 1.0) > 1e-6:
            bulgular.append(KontrolBulgu("OLASILIK_TOPLAMI", "HATA", f"{s.motor} olasılık toplamı 1 değil: {toplam}"))
        if s.guncelleme_zamani is None and s.motor in ("bet365", "polymarket"):
            bulgular.append(KontrolBulgu("EKSIK_ZAMAN_DAMGASI", "UYARI", f"{s.motor} güncelleme zamanı yok"))
        if s.kickoff is None:
            bulgular.append(KontrolBulgu("EKSIK_BASLAMA_ZAMANI", "UYARI", f"{s.motor} başlama zamanı yok"))

    ortak = ortak_olasilik(motor_sonuclari)
    if not ortak.mevcut:
        bulgular.append(KontrolBulgu("ORTAK_MODEL_YOK", "UYARI", f"Ortak olasılık yok: {ortak.neden}"))
    else:
        # Fiyatı yeniden hesapla ve kararın seçtiği fiyatla kaynak eşleşmesini kontrol et.
        firsatlar = firsatlari_hesapla(ortak, ayarlar=cfg)
        if karar is not None and karar.secilen_firsat is not None:
            eslesen = [
                f for f in firsatlar
                if f.kaynak == karar.secilen_firsat.kaynak and f.outcome == karar.secilen_firsat.outcome
            ]
            if not eslesen:
                bulgular.append(KontrolBulgu("YANLIS_ORAN", "HATA", "Kararın seçtiği fiyat güncel piyasa verisinde yok"))
            elif abs(eslesen[0].ev - karar.secilen_firsat.ev) > 1e-9:
                bulgular.append(KontrolBulgu("YANLIS_ORAN", "HATA", "Kararın EV değeri güncel fiyatla uyuşmuyor"))

    if karar is not None:
        if karar.nihai_karar not in NIHAI_KARARLAR:
            bulgular.append(KontrolBulgu("GECERSIZ_KARAR", "HATA", f"Bilinmeyen nihai karar: {karar.nihai_karar}"))
        if karar.kelly_onerisi > 0 and karar.nihai_karar != "DEĞER_DOGRULANDI":
            bulgular.append(KontrolBulgu("MANTIK_HATASI", "HATA", "DEĞER_DOGRULANDI dışında Kelly tutarı sıfırdan büyük"))
        if karar.nihai_karar == "DEĞER_DOGRULANDI":
            if karar.secilen_firsat is None or not karar.secilen_firsat.gecerli:
                bulgular.append(KontrolBulgu("MANTIK_HATASI", "HATA", "Doğrulanmış değer için geçerli fiyat yok"))
            if karar.kalibrasyon_durumu != "OK":
                bulgular.append(KontrolBulgu("MANTIK_HATASI", "HATA", "Kalibrasyon OK olmadan değer doğrulanamaz"))
            if not (0.0 < karar.kelly_onerisi <= float(cfg.max_bet_amount) + 1e-9):
                bulgular.append(KontrolBulgu("RISK_LIMITI", "HATA", "Kelly tutarı maksimum bahis limitini aşıyor"))
            if hesap is not None:
                if karar.kelly_onerisi > max(0.0, hesap.bankroll - hesap.acik_pozisyon) + 1e-9:
                    bulgular.append(KontrolBulgu("RISK_LIMITI", "HATA", "Kelly tutarı kullanılabilir nakdi aşıyor"))
                if karar.kelly_onerisi > max(0.0, float(cfg.max_open_exposure) - hesap.acik_pozisyon) + 1e-9:
                    bulgular.append(KontrolBulgu("RISK_LIMITI", "HATA", "Kelly tutarı açık pozisyon limitini aşıyor"))
        if karar.nihai_karar == "SINYAL_CATISMASI" and karar.kelly_onerisi > 0:
            bulgular.append(KontrolBulgu("CELISKILI_SINYAL", "HATA", "Sinyal çatışmasında Kelly tutarı sıfır olmalı"))
        if karar.ornek_mi:
            bulgular.append(KontrolBulgu("ORNEK_VERI", "UYARI", "Bu kayıt sentetik örnek veriyle üretildi; gerçek tahmin değildir"))
    return bulgular


def denetim_raporu(
    motor_sonuclari: Sequence[MotorSonucu],
    *,
    karar: NihaiKarar | None = None,
    ayarlar: Ayarlar | None = None,
    hesap: Any | None = None,
) -> dict[str, Any]:
    bulgular = yerel_kontroller(motor_sonuclari, karar=karar, ayarlar=ayarlar, hesap=hesap)
    hatalar = [b for b in bulgular if b.seviye == "HATA"]
    return {
        "claude": claude_durumu(),
        "yerel_denetim": "DETERMINISTIK_KONTROL",
        "gecti": len(hatalar) == 0,
        "hata_sayisi": len(hatalar),
        "bulgular": [
            {"kod": b.kod, "seviye": b.seviye, "mesaj": b.mesaj, "detay": b.detay}
            for b in bulgular
        ],
    }
