"""Paket ayarları.

Eşikler varsayılandır ve çağrı bazında değiştirilebilir. Hiçbir eşik
gerçek veriyle kalibre edilmiş değildir; gerçek veri geldiğinde ayrıca
doğrulanmalıdır.
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Ayarlar:
    # Oran tazeliği
    bet365_max_yas_dk: int = 120
    polymarket_max_yas_dk: int = 30
    # Bahisçi kâr payı temizleme: "shin" veya "oransal"
    bet365_vig_yontemi: str = "shin"

    # Üçlü sinyal sınıflandırması (doğal logaritma tabanlı JS)
    js_uyum_esigi: float = 0.02
    js_catisma_esigi: float = 0.10

    # Değer eşiği: birim bahis başına beklenen net kâr
    min_ev: float = 0.02

    # Kalibrasyon
    kalibrasyon_min_ornek: int = 100
    kalibrasyon_max_ece: float = 0.10

    # Kelly ve risk limitleri
    kelly_fraction: float = 0.25
    max_bet_amount: float = 100.0
    max_bet_fraction: float = 0.02
    max_daily_loss: float = 200.0
    max_open_exposure: float = 500.0

    # Polymarket işlem koşulları
    min_liquidity_usd: float = 1000.0
    min_depth_usd: float = 500.0
    # Sabit işlem maliyetini birim bahse bölmek için kullanılan hesap tutarı.
    # Bu bir bahis önerisi değildir; yalnızca EV hesabının referans tutarıdır.
    referans_islem_tutari: float = 100.0

    # Bağımsız model
    min_model_egitim_ornek: int = 30
    model_random_state: int = 42

    def kopya(self, **degisiklikler: object) -> "Ayarlar":
        return replace(self, **degisiklikler)


VARSAYILAN_AYARLAR = Ayarlar()
