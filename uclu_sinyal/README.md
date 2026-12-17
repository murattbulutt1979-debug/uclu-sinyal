# uclu_sinyal (Oran888 üçlü sinyal paketi) — v1.0.0

Bağımsız üçlü sinyal modülleri: Oran888 bağımsız model (XGBoost / Random Forest / Lojistik Regresyon / ensemble), Bet365 piyasa motoru, Polymarket motoru, ortak olasılık, KL/JS sapma, karar motoru, EV/KELLY, kalibrasyon, defter (hash zincirli) ve mobil ekran.

## Gerçek veri durumu

- Gerçek Oran888 verisi, Excel arşivleri ve kullanıcı ayarları bu çalışma alanında **yok**.
- Bet365 ve Polymarket için gerçek sağlayıcı yok (`Bet365ProviderYok`, `PolymarketProviderYok`).
- Claude entegrasyonu yok (`CLAUDE_ENTEGRASYONU_YOK`).
- Paket gerçek maç öncesi tahmin veya doğrulanmamış bahis önerisi üretmez. `ornek` modülü **SENTETİK** test verisi kullanır; çıktı gerçek tahmin değildir.
- Durumu görmek için: `python -m uclu_sinyal durum`

## Kurulum

```bash
pip install -r uclu_sinyal/requirements.txt
pip install -r uclu_sinyal/requirements-dev.txt   # test için
```

Gereksinimler: Python 3.12, numpy, scikit-learn, xgboost; test için pytest.

## Modüller

| Dosya | Görev |
| --- | --- |
| `config.py`, `tipler.py` | Ayar ve ortak sonuç tipi |
| `matematik.py` | Normalize, no-vig, güvenli KL, Jensen-Shannon, EV, güven aralığı |
| `pazar.py` | Pazar tanımları (MS 1X2, KG, AU 2.5, İY 1X2, çift şans) |
| `xg.py` | Şut mesafesi ve açısından xG; gerçek şut listesinden takım xG/xGA ve gol etiketli eğitim |
| `ozellikler.py` | 43 özellikli vektör; `shots` varsa xG alanlarını şuttan hesaplar; eksik veride `VeriYetersiz` |
| `bagimsiz_motor.py` | Gerçek XGBoost, Random Forest, Lojistik Regresyon ve ensemble |
| `bet365_motor.py` | Bet365 oran yorumu, kâr payı temizlenmiş olasılık (varsayılan Shin); sağlayıcı yok |
| `polymarket_motor.py` | Polymarket fiyat/hacim/likidite yorumu; sağlayıcı yok |
| `ortak_model.py` | Aynı maç/pazar için ortak olasılık (toplam 1 kontrolü) |
| `sapma.py` | KL/JS sapma ve tarihsel sapma |
| `deger.py` | EV'ye göre fırsat sıralaması |
| `kalibrasyon.py` | Brier, log loss, ECE, ROI, yield, drawdown, güven aralığı; geç tahmin kayıtlarını dışlar |
| `dogrulama.py` | Kronolojik bölme (kickoff gruplarını bölmez), walk-forward |
| `kayit.py` | Ekleme-only JSONL defter, hash zinciri ve `.head` baş özeti |
| `karar.py` | 7 nihai karar durumu ve karar üretimi |
| `kontrol.py` | Yerel denetim raporu; deterministik Claude durumu |
| `ekran.py` | 15 alanlı mobil HTML karar ekranı (XSS kaçışlı) |
| `durum.py` | Gerçek veri kaynağı durumu |
| `ornek.py` | Sentetik örnek veri ve ekran üretimi |

## Karar kuralları (varsayılan)

- `js_uyum_esigi=0.02`, `js_catisma_esigi=0.10`
- `bet365_vig_yontemi="shin"` (kâr payı temizleme; `"oransal"` da seçilebilir)
- `min_ev=0.02`
- `kalibrasyon_min_ornek=100`, `kalibrasyon_max_ece=0.10`
- `kelly_fraction=0.25`, `max_bet_amount=100`, `max_bet_fraction=0.02`
- `max_daily_loss=200`, `max_open_exposure=500`

Nihai kararlar: `DEGER_DOGRULANDI`, `KALIBRASYON_YETERSIZ`, `KAYNAK_UYUSMAZ`, `COGUNLUK_SINYALI_AMA_EV_ESIGI_ALTI`, `EV_YOK`, `RISK_LIMITI`, `VERI_YOK`.

## Komutlar

```bash
python -m uclu_sinyal durum
python -m uclu_sinyal ornek-ekran --cikti uclu_sinyal/ornek/ornek_karar_ekrani.html
pytest -q uclu_sinyal/tests
```

## Testler

- 85 test, 8 test dosyası: `test_matematik.py`, `test_motorlar.py`, `test_karar.py`, `test_kalibrasyon.py`, `test_dogrulama_kayit.py`, `test_kontrol_ekran.py`, `test_entegrasyon.py`, `test_xg_kl.py`.
- Testler sentetik girdi kullanır. Gerçek sağlayıcı bağlantısı yoktur.
- `test_iphone_safari_uyumluluk_isaretleri` yalnızca statik HTML/CSS işaretlerini kontrol eder. Gerçek iPhone Safari testi yapılmadı.

## Gerçek veri entegrasyonu (hazırlık)

- Şut kaydı şeması: her şut için `takim` (`HOME`/`AWAY`) ve `xg` ya da `(mesafe_m, aci_derece)` ya da `(x_m, y_m)` alanları. `xg.py` şut açısını kale direklerine göre hesaplar; açı ve mesafe logistik xG modeline girer.
- Varsayılan xG katsayıları gerçek şut verisiyle kalibre edilmemiştir. `XGModeli.egit` gol etiketli gerçek şutlarla katsayıları yeniden eğitir.
- `ozellik_vektoru` kayıtta `shots` (veya `sutlar`) varsa eksik xG alanlarını bunlardan üretir. Değerler maç bazındadır; kayan ortalamayı veri hattı hesaplamalıdır.
- KL/JS karşılaştırması üç sonucun tamamı üzerinden yapılır. Bet365 olasılıkları kâr payı temizlendikten sonra kullanılır (varsayılan Shin; `bet365_vig_yontemi` ile `oransal` seçilebilir). EV hesabı yine gerçek (marjlı) fiyatla yapılır.

## Sınırlamalar

- Mevcut Oran888 projesi, Excel arşivleri ve ayarlar bu çalışma alanında olmadığı için eski özelliklerin korunduğu doğrulanamadı. Hiçbir mevcut dosya değiştirilmedi.
- Gerçek Bet365 / Polymarket / Claude bağlantısı yoktur; sahte entegrasyon eklenmedi.
- Gerçek şut verisi ve gerçek maç kayıtları yoktur; xG katsayıları gerçek veriyle doğrulanmadı.
- `uclu_sinyal/ornek/ornek_karar_ekrani.html` sentetik örnektir, gerçek tahmin değildir.
