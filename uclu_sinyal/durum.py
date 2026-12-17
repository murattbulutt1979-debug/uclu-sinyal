"""Gerçek veri kaynaklarının durum raporu.

Bu fonksiyon varsayılan sağlayıcıları gerçekten çağırır ve veri
olmadığını doğrular. Dış ağ isteği yapmaz; gerçek sağlayıcı bağlanana
kadar gerçek tahmin üretilemez.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from . import __version__
from .bet365_motor import Bet365ProviderYok, bet365_saglayicidan
from .kontrol import claude_durumu
from .polymarket_motor import PolymarketProviderYok, polymarket_saglayicidan


def gercek_veri_durumu(simdi: datetime | None = None) -> dict[str, Any]:
    an = simdi or datetime.now(timezone.utc)
    if an.tzinfo is None:
        raise ValueError("simdi saat dilimli olmalı")
    deneme_mac = "GERCEK_VERI_YOK"
    deneme_pazar = "MS_1X2"
    b365 = bet365_saglayicidan(Bet365ProviderYok(), match_id=deneme_mac, market=deneme_pazar, simdi=an)
    poly = polymarket_saglayicidan(PolymarketProviderYok(), match_id=deneme_mac, market=deneme_pazar, simdi=an)
    return {
        "paket": "oran888-uclu-sinyal",
        "surum": __version__,
        "mevcut_oran888_projesi": "YOK — bu çalışma alanında Oran888 dosyası bulunamadı",
        "oran888_egitim_arsivi": "YOK — gerçek maç/özellik verisi yok",
        "bet365": {
            "durum": "VERI_YOK",
            "saglayici": "Bet365ProviderYok",
            "mevcut": b365.mevcut,
            "neden": b365.neden,
            "gercek_veri_mi": False,
        },
        "polymarket": {
            "durum": "VERI_YOK",
            "saglayici": "PolymarketProviderYok",
            "mevcut": poly.mevcut,
            "neden": poly.neden,
            "gercek_veri_mi": False,
        },
        "claude": claude_durumu(),
        "gercek_tahmin_uretilebilir": False,
        "gercek_bahis_onerisi_uretilebilir": False,
        "uyari": "Örnek komutların çıktıları SENTETİK veridir; gerçek tahmin veya bahis önerisi değildir.",
    }
