"""Üçlü sinyal karar motoru.

Durumlar:
1. Üç motorun dağılımı benzer -> otomatik bahis yok; değer ayrıca kontrol edilir.
2. İki motor aynı yönde, üçüncü farklı -> çoğunluk sinyali kaydedilir; otomatik
   bahis değildir. Yalnızca çoğunluk sonucu değer/risk kontrollerinden geçebilir.
3. Üç motor belirgin ayrışıyor -> SİNYAL ÇATIŞMASI, bahis yok.
4. Yeterli veri yok -> VERİ YETERSİZ.
5. Olasılık avantajı doğrulanmışsa -> DEĞER ADAYI; işlem koşulları kontrol edilir.

Nihai kararlar: DEĞER_DOGRULANDI, DEGER_ADAYI, SECIM_YOK, SINYAL_CATISMASI,
VERI_YETERSIZ, ORAN_DOGRULANAMADI, KALIBRASYON_YETERSIZ.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from typing import Any, Sequence

from .config import VARSAYILAN_AYARLAR, Ayarlar
from .deger import Firsat, en_yuksek_ev, firsatlari_hesapla
from .kalibrasyon import KalibrasyonOzet
from .kelly import HesapDurumu, KellySonucu, kelly_hesapla
from .ortak_model import MOTORLAR, OrtakOlasilik, ortak_olasilik
from .sapma import SapmaAnalizi, sapma_analizi
from .tipler import MotorSonucu

NIHAI_KARARLAR = (
    "DEĞER_DOGRULANDI",
    "DEGER_ADAYI",
    "SECIM_YOK",
    "SINYAL_CATISMASI",
    "VERI_YETERSIZ",
    "ORAN_DOGRULANAMADI",
    "KALIBRASYON_YETERSIZ",
)


@dataclass
class NihaiKarar:
    match_id: str
    market: str
    mac_adi: str
    baslama_zamani: datetime | None
    ornek_mi: bool
    oran888_tahmini: dict[str, float] | None
    ensemble_tahmini: dict[str, float] | None
    bet365_olasiligi: dict[str, float] | None
    polymarket_olasiligi: dict[str, float] | None
    kl_divergence: dict[str, dict[str, Any]]
    js_divergence: dict[str, float]
    en_yuksek_ev: float | None
    tahmini_avantaj: float | None
    kalibrasyon_durumu: str
    orneklem_sayisi: int
    kelly_onerisi: float
    kelly_bilgisi: dict[str, Any]
    risk_seviyesi: str
    nihai_karar: str
    neden: str | None = None
    durum: int | None = None
    majority_signal: dict[str, Any] | None = None
    secilen_firsat: Firsat | None = None
    firsatlar: list[Firsat] = field(default_factory=list)
    sapma: SapmaAnalizi | None = None
    ortak: OrtakOlasilik | None = None
    oran888_algoritmalari: dict[str, dict[str, float]] = field(default_factory=dict)
    tarihsel_sapma: dict[str, Any] | None = None


def _js_haritasi(sapma: SapmaAnalizi) -> dict[frozenset[str], float]:
    sonuc: dict[frozenset[str], float] = {}
    for ikili in sapma.ikili.values():
        sonuc[frozenset((ikili["a"], ikili["b"]))] = float(ikili["js"])
    return sonuc


def durum_belirle(
    ortak: OrtakOlasilik,
    sapma: SapmaAnalizi,
    ayarlar: Ayarlar | None = None,
) -> tuple[int, dict[str, Any] | None, str]:
    """Durum 1/2/3 sınıflandırması ve varsa çoğunluk sinyali."""
    cfg = ayarlar or VARSAYILAN_AYARLAR
    js = _js_haritasi(sapma)
    esik = float(cfg.js_uyum_esigi)

    if max(js.values()) <= esik:
        return 1, None, "UC_MOTOR_UYUMLU"

    outcomes = ortak.outcomes
    tops: dict[str, str] = {}
    for m in MOTORLAR:
        tops[m] = max(outcomes, key=lambda o: (ortak.dagilimlar[m][o], -outcomes.index(o)))

    ayni_yonlu_ciftler: list[tuple[str, str, float]] = []
    for a, b in combinations(MOTORLAR, 2):
        if js[frozenset((a, b))] <= esik and tops[a] == tops[b]:
            diger = next(m for m in MOTORLAR if m not in (a, b))
            # Üçüncü motorun yönü farklı ve iki motorun ikisiyle de belirgin ayrışıyor olmalı.
            if (
                tops[diger] != tops[a]
                and js[frozenset((a, diger))] > esik
                and js[frozenset((b, diger))] > esik
            ):
                ayni_yonlu_ciftler.append((a, b, js[frozenset((a, b))]))

    if len(ayni_yonlu_ciftler) == 1:
        a, b, js_ab = ayni_yonlu_ciftler[0]
        diger = next(m for m in MOTORLAR if m not in (a, b))
        sonuc = tops[a]
        ortalama = (ortak.dagilimlar[a][sonuc] + ortak.dagilimlar[b][sonuc]) / 2.0
        return 2, {
            "outcome": sonuc,
            "motorlar": [a, b],
            "ayrisan_motor": diger,
            "ayrisan_yon": tops[diger],
            "uyusan_ortalama_olasilik": float(ortalama),
            "js_uyusan_cift": float(js_ab),
            "js_ayrisan_min": float(min(js[frozenset((a, diger))], js[frozenset((b, diger))])),
            "esik": esik,
        }, "IKI_MOTOR_AYNI_YONDE"

    return 3, None, "UC_MOTOR_BELIRGIN_AYRISIYOR"


def _risk_seviyesi(tutar: float, bankroll: float) -> str:
    if tutar <= 0 or bankroll <= 0:
        return "ISLEM_YOK"
    oran = tutar / bankroll
    if oran <= 0.005:
        return "DUSUK"
    if oran <= 0.02:
        return "ORTA"
    return "YUKSEK"


def _kickoff_bul(sonuclar: Sequence[MotorSonucu], verilen: datetime | None) -> tuple[datetime | None, bool]:
    """Motorlardaki kickoff değerlerini karşılaştırır. (kickoff, tutarlı_mı)"""
    zamanlar = [s.kickoff for s in sonuclar if s.kickoff is not None]
    if verilen is not None:
        if verilen.tzinfo is None:
            raise ValueError("baslama_zamani saat dilimli olmalı")
        verilen = verilen.astimezone(timezone.utc)
        zamanlar.append(verilen)
    if not zamanlar:
        return None, True
    ilk = zamanlar[0]
    tutarli = all(z == ilk for z in zamanlar)
    return ilk, tutarli


def karar_uret(
    motor_sonuclari: Sequence[MotorSonucu],
    *,
    kalibrasyon: KalibrasyonOzet | None = None,
    hesap: HesapDurumu | None = None,
    simdi: datetime | None = None,
    ayarlar: Ayarlar | None = None,
    mac_adi: str | None = None,
    baslama_zamani: datetime | None = None,
    ornek_mi: bool = False,
    tarihsel_sapma: dict[str, Any] | None = None,
    beklenen_match_id: str | None = None,
) -> NihaiKarar:
    """Tek maç ve tek pazar için nihai kararı üretir."""
    cfg = ayarlar or VARSAYILAN_AYARLAR
    an = simdi or datetime.now(timezone.utc)
    if an.tzinfo is None:
        raise ValueError("simdi saat dilimli olmalı")
    an = an.astimezone(timezone.utc)

    motorlar: dict[str, MotorSonucu] = {s.motor: s for s in motor_sonuclari if s.motor in MOTORLAR}
    ilk = motor_sonuclari[0] if motor_sonuclari else None
    match_id = ilk.match_id if ilk else ""
    market = ilk.market if ilk else ""
    kickoff, kickoff_tutarli = _kickoff_bul(motor_sonuclari, baslama_zamani)
    mac = mac_adi or match_id

    def motor_probs(ad: str) -> dict[str, float] | None:
        s = motorlar.get(ad)
        if s is not None and s.mevcut and s.probabilities:
            return {k: float(v) for k, v in s.probabilities.items()}
        return None

    ortak = ortak_olasilik(
        motor_sonuclari,
        beklenen_match_id=beklenen_match_id,
    )
    sapma = sapma_analizi(ortak)
    kal_durumu = kalibrasyon.durum if kalibrasyon is not None else "VERI_YOK"
    ornek_sayisi = kalibrasyon.orneklem_sayisi if kalibrasyon is not None else 0
    oran888_probs = ortak.dagilimlar.get("oran888") if ortak.mevcut else motor_probs("oran888")
    b365_probs = ortak.dagilimlar.get("bet365") if ortak.mevcut else motor_probs("bet365")
    poly_probs = ortak.dagilimlar.get("polymarket") if ortak.mevcut else motor_probs("polymarket")
    algo = {}
    if "oran888" in motorlar:
        algo = {
            ad: {k: float(v) for k, v in veri["probabilities"].items()}
            for ad, veri in (motorlar["oran888"].detay.get("algoritmalar") or {}).items()
        }

    kl = {
        ad: {
            "a": v["a"],
            "b": v["b"],
            "a_b": v["kl_a_b"],
            "b_a": v["kl_b_a"],
        }
        for ad, v in sapma.ikili.items()
    }
    js = {ad: v["js"] for ad, v in sapma.ikili.items()}

    def cikti(
        nihai: str,
        neden: str | None,
        *,
        durum: int | None = None,
        majority: dict[str, Any] | None = None,
        en_yuksek_ev_degeri: float | None = None,
        avantaj: float | None = None,
        kelly: KellySonucu | None = None,
        risk: str = "ISLEM_YOK",
        secilen: Firsat | None = None,
        firsatlar: list[Firsat] | None = None,
    ) -> NihaiKarar:
        kelly_tutar = float(kelly.onerilen_tutar) if kelly is not None else 0.0
        kelly_bilgi = (
            {
                "tutar": kelly.onerilen_tutar,
                "tam_kelly": kelly.tam_kelly,
                "kesirli_kelly": kelly.kesirli_kelly,
                "kesir": kelly.kesir,
                "neden": kelly.neden,
                "limitler": kelly.limitler,
            }
            if kelly is not None
            else {"tutar": 0.0, "neden": "KELLY_HESAPLANMADI", "kesir": cfg.kelly_fraction}
        )
        return NihaiKarar(
            match_id=match_id,
            market=market,
            mac_adi=mac,
            baslama_zamani=kickoff,
            ornek_mi=bool(ornek_mi),
            oran888_tahmini=oran888_probs,
            ensemble_tahmini=oran888_probs,
            bet365_olasiligi=b365_probs,
            polymarket_olasiligi=poly_probs,
            kl_divergence=kl,
            js_divergence=js,
            en_yuksek_ev=en_yuksek_ev_degeri,
            tahmini_avantaj=avantaj,
            kalibrasyon_durumu=kal_durumu,
            orneklem_sayisi=ornek_sayisi,
            kelly_onerisi=kelly_tutar,
            kelly_bilgisi=kelly_bilgi,
            risk_seviyesi=risk,
            nihai_karar=nihai,
            neden=neden,
            durum=durum,
            majority_signal=majority,
            secilen_firsat=secilen,
            firsatlar=list(firsatlar or []),
            sapma=sapma,
            ortak=ortak,
            oran888_algoritmalari=algo,
            tarihsel_sapma=tarihsel_sapma,
        )

    # 1) Veri bütünlüğü
    if not ortak.mevcut:
        return cikti("VERI_YETERSIZ", ortak.neden)
    if not kickoff_tutarli:
        return cikti("VERI_YETERSIZ", "BASLAMA_ZAMANI_ESLESMEDI")
    if kickoff is None:
        return cikti("VERI_YETERSIZ", "BASLAMA_ZAMANI_YOK")

    # 2) İleriye dönük kural: başlamış maç için pre-match karar yok.
    if an >= kickoff:
        return cikti(
            "SECIM_YOK", "MAC_BASLADI_PREMATCH_DEGIL", en_yuksek_ev_degeri=None
        )

    firsatlar = firsatlari_hesapla(ortak, ayarlar=cfg)
    en_yuksek = en_yuksek_ev(firsatlar)
    en_yuksek_ev_degeri = en_yuksek.ev if en_yuksek is not None else None
    durum, majority, durum_nedeni = durum_belirle(ortak, sapma, cfg)

    # Durum 3: belirgin çatışma; değer olsa bile bahis yok.
    if durum == 3:
        return cikti(
            "SINYAL_CATISMASI",
            durum_nedeni,
            durum=durum,
            en_yuksek_ev_degeri=en_yuksek_ev_degeri,
            avantaj=en_yuksek.avantaj if en_yuksek is not None else None,
            firsatlar=firsatlar,
        )

    izinli = set(ortak.outcomes) if durum == 1 else {majority["outcome"]}  # type: ignore[index]
    izinli_firsatlar = [f for f in firsatlar if f.outcome in izinli]
    izinli_en_iyi = en_yuksek_ev(izinli_firsatlar)

    # Pozitif EV ve asgari değer eşiği
    adaylar = [f for f in izinli_firsatlar if f.ev > 0.0 and f.ev >= float(cfg.min_ev)]
    if not adaylar:
        poz_var = any(f.ev > 0.0 for f in izinli_firsatlar)
        neden = "EV_ESIGI_ALTI" if poz_var else "POZITIF_EV_YOK"
        if durum == 2:
            neden = "COGUNLUK_SINYALI_AMA_" + neden
        return cikti(
            "SECIM_YOK",
            neden,
            durum=durum,
            majority=majority,
            en_yuksek_ev_degeri=en_yuksek_ev_degeri,
            avantaj=izinli_en_iyi.avantaj if izinli_en_iyi is not None else None,
            firsatlar=firsatlar,
        )

    # Oran doğrulama: doğrulanmış ve güncel fiyat yoksa işlem yok.
    gecerli = [f for f in adaylar if f.gecerli]
    if not gecerli:
        en_iyi_aday = en_yuksek_ev(adaylar)
        nedenler = sorted({n for f in adaylar for n in f.nedenler})
        return cikti(
            "ORAN_DOGRULANAMADI",
            "ORAN_DOGRULANAMADI:" + (",".join(nedenler) if nedenler else "GECERSIZ_ORAN"),
            durum=durum,
            majority=majority,
            en_yuksek_ev_degeri=en_yuksek_ev_degeri,
            avantaj=en_iyi_aday.avantaj if en_iyi_aday is not None else None,
            firsatlar=firsatlar,
        )

    secilen = en_yuksek_ev(gecerli)
    assert secilen is not None

    # Kalibrasyon: yoksa veya örneklem/ECE yetersizse Kelly yok.
    if kalibrasyon is None or not kalibrasyon.kalibre:
        kal_neden = kalibrasyon.neden if kalibrasyon is not None else "KALIBRASYON_ORNEKLEMI_YOK"
        return cikti(
            "KALIBRASYON_YETERSIZ",
            f"KALIBRASYON_YETERSIZ:{kal_neden}",
            durum=durum,
            majority=majority,
            en_yuksek_ev_degeri=en_yuksek_ev_degeri,
            avantaj=secilen.avantaj,
            secilen=secilen,
            firsatlar=firsatlar,
        )

    # Likidite: değer var ama işlem koşulu uygun değil.
    if secilen.kaynak == "polymarket" and not secilen.likidite_yeterli:
        return cikti(
            "DEGER_ADAYI",
            "LIKIDITE_YETERSIZ",
            durum=durum,
            majority=majority,
            en_yuksek_ev_degeri=en_yuksek_ev_degeri,
            avantaj=secilen.avantaj,
            secilen=secilen,
            firsatlar=firsatlar,
        )

    # Kelly yalnızca kalibre model + pozitif EV + doğrulanmış oran + likidite sonrası.
    kelly = kelly_hesapla(
        p=secilen.model_olasiligi,
        kazanma_kari_birim=secilen.win_profit_per_unit,
        kayip_maliyeti_birim=secilen.loss_per_unit,
        hesap=hesap or HesapDurumu(bankroll=0.0),
        ayarlar=cfg,
        kalibre=True,
    )
    if kelly.onerilen_tutar <= 0.0:
        return cikti(
            "DEGER_ADAYI",
            f"KELLY_LIMITI:{kelly.neden}",
            durum=durum,
            majority=majority,
            en_yuksek_ev_degeri=en_yuksek_ev_degeri,
            avantaj=secilen.avantaj,
            kelly=kelly,
            secilen=secilen,
            firsatlar=firsatlar,
        )

    bankroll = (hesap.bankroll if hesap is not None else 0.0)
    return cikti(
        "DEĞER_DOGRULANDI",
        None,
        durum=durum,
        majority=majority,
        en_yuksek_ev_degeri=en_yuksek_ev_degeri,
        avantaj=secilen.avantaj,
        kelly=kelly,
        risk=_risk_seviyesi(kelly.onerilen_tutar, bankroll),
        secilen=secilen,
        firsatlar=firsatlar,
    )
