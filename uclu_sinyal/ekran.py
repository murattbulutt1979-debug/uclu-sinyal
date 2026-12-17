"""Oran888 Nihai Karar Ekranı (statik, mobil uyumlu HTML).

Harici betik, yazı tipi veya ağ kaynağı kullanmaz. iPhone Safari için
viewport, metin boyutu ayarı ve tek sütun kart düzeni içerir. Bu dosya
gerçek veri yoksa boş ekran uyarısı gösterir; sentetik örnekler her zaman
belirgin uyarı bandı taşır.
"""

from __future__ import annotations

import html
from typing import Any, Sequence

from .karar import NihaiKarar
from .pazar import PAZAR_ADLARI, SONUC_ADLARI

ALANLAR = [
    "Maç adı",
    "Başlama zamanı",
    "Oran888 tahmini",
    "Bet365 olasılığı",
    "Polymarket olasılığı",
    "Ensemble tahmini",
    "KL Divergence",
    "Jensen-Shannon Divergence",
    "En yüksek beklenen değer",
    "Tahmini avantaj",
    "Kalibrasyon durumu",
    "Örneklem sayısı",
    "Kelly önerisi",
    "Risk seviyesi",
    "Nihai karar",
]


def _e(deger: Any) -> str:
    return html.escape(str(deger), quote=True)


def _yuzde(x: float | None, isaret: bool = False) -> str:
    if x is None:
        return "—"
    if isaret:
        return f"{x * 100:+.2f}%"
    return f"{x * 100:.1f}%"


def _olasilik_metni(probs: dict[str, float] | None) -> str:
    if not probs:
        return "VERİ YOK"
    return " · ".join(f"{_e(SONUC_ADLARI.get(k, k))}: {_yuzde(v)}" for k, v in probs.items())


def _kl_metni(kl: dict[str, dict[str, Any]]) -> str:
    if not kl:
        return "—"
    satirlar = []
    for ad, v in kl.items():
        satirlar.append(
            f"{_e(ad)}: D_KL({_e(v['a'])}‖{_e(v['b'])})={v['a_b']:.4f}, "
            f"D_KL({_e(v['b'])}‖{_e(v['a'])})={v['b_a']:.4f}"
        )
    return "<br>".join(satirlar)


def _js_metni(js: dict[str, float]) -> str:
    if not js:
        return "—"
    en_buyuk = max(js.values())
    return f"en yüksek={en_buyuk:.4f}<br>" + " · ".join(f"{_e(k)}: {v:.4f}" for k, v in js.items())


def _kelly_metni(k: NihaiKarar) -> str:
    bilgi = k.kelly_bilgisi or {}
    kesir = bilgi.get("kesir")
    neden = bilgi.get("neden", "")
    kesir_metni = f"1/{round(1 / kesir)} Kelly" if isinstance(kesir, (int, float)) and kesir > 0 else "Kelly"
    return f"{k.kelly_onerisi:.2f} ({_e(kesir_metni)}; {_e(neden)})"


def _karar_sinifi(karar: str) -> str:
    return {
        "DEĞER_DOGRULANDI": "onay",
        "DEGER_ADAYI": "aday",
        "SECIM_YOK": "yok",
        "SINYAL_CATISMASI": "catisma",
        "VERI_YETERSIZ": "veri",
        "ORAN_DOGRULANAMADI": "oran",
        "KALIBRASYON_YETERSIZ": "kalibrasyon",
    }.get(karar, "yok")


def _basla_html() -> str:
    return """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="light">
<title>Oran888 Üçlü Sinyal Karar Ekranı</title>
<style>
:root{--bg:#f4f6f8;--kart:#ffffff;--metin:#14202b;--soluk:#5a6b7b;--cizgi:#d9e1e8;--baslik:#0f3057;--onay:#0b6b3a;--aday:#8a5a00;--yok:#475569;--catisma:#9b1c1c;--veri:#6b21a8;--oran:#9a3412;--kalibrasyon:#7c2d12;}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--metin);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;line-height:1.45;padding:16px;padding-left:max(16px,env(safe-area-inset-left));padding-right:max(16px,env(safe-area-inset-right));}
h1{font-size:1.35rem;line-height:1.25;margin:0 0 8px;color:var(--baslik);overflow-wrap:anywhere}
p{margin:0 0 10px}
.uyari{background:#fff3cd;border:2px solid #b7791f;color:#5c3d00;padding:12px 14px;border-radius:10px;font-weight:700;margin:12px 0;overflow-wrap:anywhere}
.bilgi{background:#e8f1fb;border:1px solid #9fc3ea;padding:10px 12px;border-radius:10px;color:#173a5e;margin:12px 0;overflow-wrap:anywhere}
.sarmal{overflow-x:auto;-webkit-overflow-scrolling:touch;background:var(--kart);border:1px solid var(--cizgi);border-radius:12px}
table{border-collapse:collapse;width:100%;min-width:1180px;font-size:.86rem}
caption{text-align:left;padding:12px 14px;color:var(--soluk);font-size:.85rem}
th,td{padding:10px 9px;border-bottom:1px solid var(--cizgi);text-align:left;vertical-align:top;overflow-wrap:anywhere}
thead th{background:#eaf0f5;color:var(--baslik);font-size:.78rem;letter-spacing:.01em;position:sticky;top:0}
tbody tr:last-child td{border-bottom:0}
.kucuk{color:var(--soluk);font-size:.78rem;display:block;margin-top:4px}
.rozet{display:inline-block;padding:4px 8px;border-radius:999px;font-weight:800;font-size:.78rem;line-height:1.25}
.onay{background:#dcfce7;color:var(--onay)}.aday{background:#fef3c7;color:var(--aday)}.yok{background:#e2e8f0;color:var(--yok)}.catisma{background:#fee2e2;color:var(--catisma)}.veri{background:#f3e8ff;color:var(--veri)}.oran{background:#ffedd5;color:var(--oran)}.kalibrasyon{background:#ffedd5;color:var(--kalibrasyon)}
.bos{background:var(--kart);border:1px dashed var(--cizgi);border-radius:12px;padding:18px;color:var(--soluk)}
footer{margin-top:14px;color:var(--soluk);font-size:.78rem;overflow-wrap:anywhere}
@media (max-width:760px){
  body{padding-top:12px}
  .sarmal{overflow-x:visible;background:transparent;border:0;border-radius:0}
  table{min-width:0;width:100%;display:block}
  thead{display:none}
  tbody{display:block}
  tbody tr{display:block;background:var(--kart);border:1px solid var(--cizgi);border-radius:12px;margin:0 0 12px;padding:4px 0}
  tbody td{display:flex;gap:10px;justify-content:space-between;align-items:flex-start;border-bottom:1px solid #edf1f5;padding:9px 12px;font-size:.86rem}
  tbody td:last-child{border-bottom:0}
  tbody td::before{content:attr(data-label);flex:0 0 42%;font-weight:700;color:var(--soluk);font-size:.76rem;line-height:1.35}
  tbody td>*{min-width:0}
}
</style>
</head>
<body>
"""


def karar_ekrani_html(
    kararlar: Sequence[NihaiKarar],
    *,
    baslik: str = "Oran888 Üçlü Sinyal — Nihai Karar Ekranı",
    aciklama: str = "Her satır tek bir maç ve tek bir pazar için nihai karardır. Farklı pazarlar birleştirilmez.",
) -> str:
    """Nihai kararları statik HTML tablosu/kart görünümü olarak döndürür."""
    parcalar = [_basla_html()]
    parcalar.append(f"<h1>{_e(baslik)}</h1>")
    parcalar.append(f"<p>{_e(aciklama)}</p>")
    if not kararlar:
        parcalar.append(
            '<div class="bos"><strong>GERÇEK VERİ YOK.</strong> Bu ekran için doğrulanmış maç, oran, '
            "piyasa ve kalibrasyon verisi bulunmuyor. Tahmin veya bahis önerisi gösterilmiyor.</div>"
        )
        parcalar.append("<footer>Oran888 Üçlü Sinyal modülü — gerçek veri olmadan karar üretmez.</footer>")
        parcalar.append("</body></html>")
        return "\n".join(parcalar)

    if any(k.ornek_mi for k in kararlar):
        parcalar.append(
            '<div class="uyari">ÖRNEK / SENTETİK VERİ — GERÇEK TAHMİN DEĞİLDİR. '
            "Bu ekrandaki oranlar, olasılıklar ve kalibrasyon değerleri yalnızca yazılımı göstermek için "
            "üretilmiştir. Gerçek maç öncesi karar değildir ve bahis önerisi değildir.</div>"
        )
    parcalar.append(
        f'<div class="bilgi">Gösterilen kararlar: {len(kararlar)}. '
        "Pozitif EV tek başına yeterli değildir; doğrulanmış oran, yeterli kalibrasyon ve risk limitleri gerekir.</div>"
    )
    parcalar.append('<div class="sarmal"><table>')
    parcalar.append("<caption>15 zorunlu karar alanı — pazar bazında ayrı değerlendirme</caption>")
    parcalar.append("<thead><tr>" + "".join(f"<th scope=\"col\">{_e(a)}</th>" for a in ALANLAR) + "</tr></thead>")
    parcalar.append("<tbody>")

    for k in kararlar:
        pazar_adi = PAZAR_ADLARI.get(k.market, k.market)
        mac_hucre = (
            f"<strong>{_e(k.mac_adi)}</strong>"
            f'<span class="kucuk">Maç kimliği: {_e(k.match_id)}</span>'
            f'<span class="kucuk">Pazar: {_e(pazar_adi)} ({_e(k.market)})</span>'
            + ('<span class="kucuk"><strong>ÖRNEK / SENTETİK</strong></span>' if k.ornek_mi else "")
        )
        baslama = _e(k.baslama_zamani.isoformat()) if k.baslama_zamani is not None else "—"
        algo = ""
        if k.oran888_algoritmalari:
            algo = '<span class="kucuk">Algoritmalar: ' + " | ".join(
                f"{_e(ad)}: " + _olasilik_metni(probs) for ad, probs in k.oran888_algoritmalari.items()
            ) + "</span>"
        oran888_hucre = _olasilik_metni(k.oran888_tahmini) + algo
        bet365_hucre = _olasilik_metni(k.bet365_olasiligi)
        poly_hucre = _olasilik_metni(k.polymarket_olasiligi)
        ensemble_hucre = _olasilik_metni(k.ensemble_tahmini) + '<span class="kucuk">Ağırlıklı ensemble (XGBoost + Random Forest + Lojistik Regresyon)</span>'
        kl_hucre = _kl_metni(k.kl_divergence)
        js_hucre = _js_metni(k.js_divergence)
        ev_hucre = "—" if k.en_yuksek_ev is None else f"{k.en_yuksek_ev:+.4f} birim"
        if k.secilen_firsat is not None:
            sf = k.secilen_firsat
            ev_hucre += (
                f'<span class="kucuk">Seçilen: {_e(SONUC_ADLARI.get(sf.outcome, sf.outcome))} / '
                f"{_e(sf.kaynak)} · EV={sf.ev:+.4f} · model p={sf.model_olasiligi:.4f}</span>"
            )
        avantaj_hucre = _yuzde(k.tahmini_avantaj, isaret=True)
        kal_hucre = _e(k.kalibrasyon_durumu)
        if k.kalibrasyon_durumu == "GUVEN_BELIRSIZ":
            kal_hucre += '<span class="kucuk">Güven belirsiz: örneklem yetersiz</span>'
        ornek_hucre = _e(k.orneklem_sayisi)
        kelly_hucre = _kelly_metni(k)
        risk_hucre = _e(k.risk_seviyesi)
        karar_hucre = f'<span class="rozet {_karar_sinifi(k.nihai_karar)}">{_e(k.nihai_karar)}</span>'
        if k.durum is not None:
            karar_hucre += f'<span class="kucuk">Durum {k.durum}</span>'
        if k.majority_signal is not None:
            ms = k.majority_signal
            karar_hucre += (
                f'<span class="kucuk">Çoğunluk sinyali: {_e(SONUC_ADLARI.get(ms.get("outcome"), ms.get("outcome")))} '
                f'({_e(", ".join(ms.get("motorlar", [])))})</span>'
            )
        if k.neden:
            karar_hucre += f'<span class="kucuk">Neden: {_e(k.neden)}</span>'
        hucreler = [
            mac_hucre, baslama, oran888_hucre, bet365_hucre, poly_hucre, ensemble_hucre,
            kl_hucre, js_hucre, ev_hucre, avantaj_hucre, kal_hucre, ornek_hucre,
            kelly_hucre, risk_hucre, karar_hucre,
        ]
        parcalar.append("<tr>")
        for alan, icerik in zip(ALANLAR, hucreler):
            parcalar.append(f'<td data-label="{_e(alan)}"><div>{icerik}</div></td>')
        parcalar.append("</tr>")

    parcalar.append("</tbody></table></div>")
    parcalar.append(
        "<footer>Oran888 Üçlü Sinyal modülü. Bu ekran yatırım veya bahis tavsiyesi değildir. "
        "Doğrulanmamış veriyle bahis önerisi üretilmez.</footer>"
    )
    parcalar.append("</body></html>")
    return "\n".join(parcalar)
