import unittest
from datetime import timedelta

from uclu_sinyal.karar import NIHAI_KARARLAR, karar_uret
from uclu_sinyal.kelly import HesapDurumu
from uclu_sinyal.ortak_model import ortak_olasilik
from uclu_sinyal.sapma import sapma_analizi, tarihsel_sapma_degeri
from uclu_sinyal.tipler import MotorSonucu
from uclu_sinyal.tests.yardimci import (
    KICKOFF, SIMDI, kal_ok, kal_yetersiz, karar_kur,
)

P_DEGER = {"HOME": 0.58, "DRAW": 0.27, "AWAY": 0.15}
Q_DEGER = {"HOME": 0.55, "DRAW": 0.28, "AWAY": 0.17}
R_DEGER = {"HOME": 0.57, "DRAW": 0.275, "AWAY": 0.155}


def _manuel(motor: str, probs: dict, *, match_id: str = "M1", market: str = "MS_1X2",
            outcomes=None, neden=None, mevcut: bool = True, kaynak: str | None = None) -> MotorSonucu:
    outs = tuple(outcomes) if outcomes is not None else tuple(probs.keys())
    return MotorSonucu(
        motor=motor, mevcut=mevcut, match_id=match_id, market=market, outcomes=outs,
        probabilities=dict(probs) if mevcut else {}, neden=neden, kaynak=kaynak or motor,
        dogrulandi=mevcut, oran_gecerli=mevcut, tazelik="GUNCEL", kickoff=KICKOFF,
    )


class KararMotoruTestleri(unittest.TestCase):
    def test_durum1_uc_motor_uyumlu_ve_deger_yok(self):
        p = {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}
        karar, _ = karar_kur(p, p, p, overround=1.05)
        self.assertEqual(karar.durum, 1)
        self.assertEqual(karar.nihai_karar, "SECIM_YOK")
        self.assertEqual(karar.neden, "POZITIF_EV_YOK")
        self.assertEqual(karar.kelly_onerisi, 0.0)
        self.assertEqual(karar.risk_seviyesi, "ISLEM_YOK")
        self.assertEqual(karar.secilen_firsat, None)
        self.assertLess(karar.en_yuksek_ev, 0.0)
        # JS ve KL hesapları karar çıktısında mevcut.
        self.assertEqual(set(karar.js_divergence), {"model_bet365", "model_polymarket", "bet365_polymarket"})
        self.assertIn("a_b", karar.kl_divergence["model_bet365"])

    def test_durum1_deger_dogrulandi_kelly_limitli(self):
        karar, _ = karar_kur(P_DEGER, Q_DEGER, R_DEGER, overround=1.01, kalibrasyon=kal_ok())
        self.assertEqual(karar.durum, 1)
        self.assertEqual(karar.nihai_karar, "DEĞER_DOGRULANDI")
        self.assertIsNone(karar.neden)
        self.assertIsNotNone(karar.secilen_firsat)
        self.assertEqual(karar.secilen_firsat.kaynak, "bet365")
        self.assertEqual(karar.secilen_firsat.outcome, "HOME")
        self.assertGreaterEqual(karar.secilen_firsat.ev, 0.02)
        self.assertGreater(karar.kelly_onerisi, 0.0)
        # Varsayılan limit: bankroll 1000 * %2 = 20 veya maksimum 100 -> en fazla 20.
        self.assertLessEqual(karar.kelly_onerisi, 20.0 + 1e-9)
        self.assertIn(karar.risk_seviyesi, ("DUSUK", "ORTA"))
        self.assertAlmostEqual(karar.en_yuksek_ev, karar.secilen_firsat.ev)
        self.assertEqual(karar.kalibrasyon_durumu, "OK")
        self.assertEqual(karar.orneklem_sayisi, 150)
        self.assertTrue(all(isinstance(x, dict) for x in karar.kl_divergence.values()))

    def test_durum2_cogunluk_sinyali_otomatik_bahis_degil(self):
        p = {"HOME": 0.60, "DRAW": 0.25, "AWAY": 0.15}
        q = {"HOME": 0.58, "DRAW": 0.27, "AWAY": 0.15}
        r = {"HOME": 0.25, "DRAW": 0.55, "AWAY": 0.20}
        karar, sonuclar = karar_kur(p, q, r, overround=1.01, kalibrasyon=kal_ok())
        self.assertEqual(karar.durum, 2)
        self.assertIsNotNone(karar.majority_signal)
        ms = karar.majority_signal
        self.assertEqual(ms["outcome"], "HOME")
        self.assertEqual(ms["motorlar"], ["oran888", "bet365"])
        self.assertEqual(ms["ayrisan_motor"], "polymarket")
        self.assertEqual(ms["ayrisan_yon"], "DRAW")
        # Yalnızca tüm kontroller geçerse değer doğrulanır; sinyal tek başına bahis değildir.
        self.assertEqual(karar.nihai_karar, "DEĞER_DOGRULANDI")
        self.assertEqual(karar.secilen_firsat.outcome, "HOME")
        # Üçüncü motor HOME'u düşük fiyatlıyorsa en yüksek EV orada çıkabilir;
        # önemli olan yalnızca çoğunluk yönünün değerlendirilmesidir.
        self.assertIn(karar.secilen_firsat.kaynak, ("bet365", "polymarket"))
        self.assertNotEqual(karar.secilen_firsat.outcome, "DRAW")

    def test_durum2_cogunluk_var_ama_ev_yok(self):
        # Ayrışan motor HOME'u yalnızca biraz düşük fiyatlıyor: EV pozitif ama
        # %2'lik değer eşiğinin altında.
        p = {"HOME": 0.40, "DRAW": 0.35, "AWAY": 0.25}
        q = {"HOME": 0.40, "DRAW": 0.35, "AWAY": 0.25}
        r = {"HOME": 0.385, "DRAW": 0.52, "AWAY": 0.095}
        karar, _ = karar_kur(p, q, r, overround=1.05, kalibrasyon=kal_ok())
        self.assertEqual(karar.durum, 2)
        self.assertEqual(karar.nihai_karar, "SECIM_YOK")
        self.assertEqual(karar.neden, "COGUNLUK_SINYALI_AMA_EV_ESIGI_ALTI")
        self.assertIsNotNone(karar.majority_signal)
        self.assertEqual(karar.majority_signal["outcome"], "HOME")
        self.assertEqual(karar.kelly_onerisi, 0.0)

    def test_durum3_sinyal_catismasi_bahis_yok(self):
        p = {"HOME": 0.60, "DRAW": 0.25, "AWAY": 0.15}
        q = {"HOME": 0.20, "DRAW": 0.30, "AWAY": 0.50}
        r = {"HOME": 0.40, "DRAW": 0.50, "AWAY": 0.10}
        karar, _ = karar_kur(p, q, r, overround=1.01, kalibrasyon=kal_ok())
        self.assertEqual(karar.durum, 3)
        self.assertEqual(karar.nihai_karar, "SINYAL_CATISMASI")
        self.assertEqual(karar.kelly_onerisi, 0.0)
        self.assertIsNone(karar.secilen_firsat)
        self.assertIsNone(karar.majority_signal)

    def test_durum4_veri_yetersiz(self):
        karar, _ = karar_kur(P_DEGER, Q_DEGER, R_DEGER, b365_missing=True)
        self.assertEqual(karar.nihai_karar, "VERI_YETERSIZ")
        self.assertIn("VERI_YETERSIZ", karar.neden)
        self.assertEqual(karar.kelly_onerisi, 0.0)
        karar2, _ = karar_kur(P_DEGER, Q_DEGER, R_DEGER, poly_missing=True)
        self.assertEqual(karar2.nihai_karar, "VERI_YETERSIZ")
        karar3, _ = karar_kur(P_DEGER, Q_DEGER, R_DEGER, b365_mevcut_override=False)
        self.assertEqual(karar3.nihai_karar, "VERI_YETERSIZ")
        self.assertEqual(karar3.kelly_onerisi, 0.0)

    def test_yanlis_mac_eslestirme_testi(self):
        bag = _manuel("oran888", P_DEGER, match_id="M1")
        b365 = _manuel("bet365", Q_DEGER, match_id="M2")
        poly = _manuel("polymarket", R_DEGER, match_id="M1")
        karar = karar_uret([bag, b365, poly], kalibrasyon=kal_ok(), hesap=HesapDurumu(1000.0), simdi=SIMDI)
        self.assertEqual(karar.nihai_karar, "VERI_YETERSIZ")
        self.assertIn("MAC_ESLESMEDI", karar.neden)
        self.assertEqual(karar.kelly_onerisi, 0.0)

    def test_farkli_pazar_karsilastirilmaz(self):
        bag = _manuel("oran888", {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}, market="MS_1X2")
        b365 = _manuel("bet365", {"YES": 0.5, "NO": 0.5}, market="KG")
        poly = _manuel("polymarket", {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}, market="MS_1X2")
        ortak = ortak_olasilik([bag, b365, poly])
        self.assertFalse(ortak.mevcut)
        self.assertIn("PAZAR_ESLESMEDI", ortak.neden)
        karar = karar_uret([bag, b365, poly], kalibrasyon=kal_ok(), hesap=HesapDurumu(1000.0), simdi=SIMDI)
        self.assertEqual(karar.nihai_karar, "VERI_YETERSIZ")
        self.assertIn("PAZAR_ESLESMEDI", karar.neden)

    def test_yanlis_sonuc_kumesi_reddedilir(self):
        p = {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}
        bag = _manuel("oran888", p)
        b365 = _manuel("bet365", p, outcomes=("HOME", "DRAW", "AWAY"))
        poly = _manuel("polymarket", {"HOME": 0.5, "DRAW": 0.5}, market="KG", outcomes=("YES", "NO"))
        # Pazar aynı ama sonuç anahtarları farklı -> ortak model reddeder.
        poly.market = "MS_1X2"
        karar = karar_uret([bag, b365, poly], kalibrasyon=kal_ok(), hesap=HesapDurumu(1000.0), simdi=SIMDI)
        self.assertEqual(karar.nihai_karar, "VERI_YETERSIZ")
        self.assertIn("SONUC_ESLESMEDI", karar.neden)

    def test_olasilik_toplami_1_degilse_veri_yetersiz(self):
        p = {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}
        bozuk = {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.1}
        bag = _manuel("oran888", p)
        b365 = _manuel("bet365", bozuk)
        poly = _manuel("polymarket", p)
        karar = karar_uret([bag, b365, poly], kalibrasyon=kal_ok(), hesap=HesapDurumu(1000.0), simdi=SIMDI)
        self.assertEqual(karar.nihai_karar, "VERI_YETERSIZ")
        self.assertIn("OLASILIK_TOPLAMI_1_DEGIL", karar.neden)

    def test_oran_dogrulanamadi_dogrulanmamis_ve_bayat(self):
        k1, _ = karar_kur(P_DEGER, Q_DEGER, R_DEGER, overround=1.01, verified_b365=False)
        self.assertEqual(k1.nihai_karar, "ORAN_DOGRULANAMADI")
        self.assertIn("KAYNAK_DOGRULANMADI", k1.neden)
        self.assertEqual(k1.kelly_onerisi, 0.0)
        k2, _ = karar_kur(
            P_DEGER, Q_DEGER, R_DEGER, overround=1.01,
            b365_updated=SIMDI - timedelta(hours=5),
        )
        self.assertEqual(k2.nihai_karar, "ORAN_DOGRULANAMADI")
        self.assertIn("TAZELIK:BAYAT", k2.neden)
        self.assertEqual(k2.kelly_onerisi, 0.0)

    def test_kalibrasyon_yetersizse_kelly_yok(self):
        karar, _ = karar_kur(P_DEGER, Q_DEGER, R_DEGER, overround=1.01, kalibrasyon=kal_yetersiz())
        self.assertEqual(karar.nihai_karar, "KALIBRASYON_YETERSIZ")
        self.assertEqual(karar.kalibrasyon_durumu, "GUVEN_BELIRSIZ")
        self.assertEqual(karar.orneklem_sayisi, 40)
        self.assertEqual(karar.kelly_onerisi, 0.0)
        self.assertEqual(karar.risk_seviyesi, "ISLEM_YOK")
        karar2, _ = karar_kur(P_DEGER, Q_DEGER, R_DEGER, overround=1.01, kalibrasyon=None)
        self.assertEqual(karar2.nihai_karar, "KALIBRASYON_YETERSIZ")
        self.assertEqual(karar2.kalibrasyon_durumu, "VERI_YOK")
        self.assertEqual(karar2.kelly_onerisi, 0.0)

    def test_kalibrasyon_ok_ama_ece_yuksek_kalibre_degil(self):
        kal = kal_ok(ece=0.25, neden="ECE_ESIGI_ASILDI:0.25>0.10")
        self.assertEqual(kal.durum, "OK")
        self.assertFalse(kal.kalibre)
        karar, _ = karar_kur(P_DEGER, Q_DEGER, R_DEGER, overround=1.01, kalibrasyon=kal)
        self.assertEqual(karar.nihai_karar, "KALIBRASYON_YETERSIZ")
        self.assertEqual(karar.kelly_onerisi, 0.0)

    def test_min_ev_altinda_secim_yok(self):
        p = {"HOME": 0.505, "DRAW": 0.295, "AWAY": 0.20}
        q = {"HOME": 0.50, "DRAW": 0.30, "AWAY": 0.20}
        karar, _ = karar_kur(p, q, p, overround=1.0, kalibrasyon=kal_ok())
        # Bet365 EV = 0.01, min_ev 0.02 altında.
        self.assertEqual(karar.durum, 1)
        self.assertEqual(karar.nihai_karar, "SECIM_YOK")
        self.assertEqual(karar.neden, "EV_ESIGI_ALTI")
        self.assertEqual(karar.kelly_onerisi, 0.0)

    def test_polymarket_likidite_yetersizse_deger_adayi(self):
        p = {"HOME": 0.60, "DRAW": 0.25, "AWAY": 0.15}
        q = {"HOME": 0.60, "DRAW": 0.25, "AWAY": 0.15}  # Bet365 marjı nedeniyle negatif EV
        r = {"HOME": 0.57, "DRAW": 0.27, "AWAY": 0.16}
        karar, _ = karar_kur(
            p, q, r, overround=1.05, poly_spread=0.01, poly_liquidity=50.0, poly_depth=20.0,
            kalibrasyon=kal_ok(),
        )
        self.assertEqual(karar.durum, 1)
        self.assertEqual(karar.nihai_karar, "DEGER_ADAYI")
        self.assertEqual(karar.neden, "LIKIDITE_YETERSIZ")
        self.assertIsNotNone(karar.secilen_firsat)
        self.assertEqual(karar.secilen_firsat.kaynak, "polymarket")
        self.assertEqual(karar.kelly_onerisi, 0.0)
        self.assertEqual(karar.risk_seviyesi, "ISLEM_YOK")

    def test_kelly_günlük_kayıp_limitinde_deger_adayi(self):
        karar, _ = karar_kur(
            P_DEGER, Q_DEGER, R_DEGER, overround=1.01, kalibrasyon=kal_ok(),
            hesap=HesapDurumu(bankroll=1000.0, gunluk_zarar=200.0),
        )
        self.assertEqual(karar.nihai_karar, "DEGER_ADAYI")
        self.assertIn("KELLY_LIMITI", karar.neden)
        self.assertEqual(karar.kelly_onerisi, 0.0)
        self.assertIsNotNone(karar.secilen_firsat)

    def test_mac_basladiysa_prematch_karar_yok(self):
        karar, _ = karar_kur(
            P_DEGER, Q_DEGER, R_DEGER, overround=1.01, kalibrasyon=kal_ok(),
            simdi=KICKOFF + timedelta(minutes=1),
        )
        self.assertEqual(karar.nihai_karar, "SECIM_YOK")
        self.assertEqual(karar.neden, "MAC_BASLADI_PREMATCH_DEGIL")
        self.assertEqual(karar.kelly_onerisi, 0.0)

    def test_nihai_karar_kumesi(self):
        self.assertEqual(
            set(NIHAI_KARARLAR),
            {
                "DEĞER_DOGRULANDI", "DEGER_ADAYI", "SECIM_YOK", "SINYAL_CATISMASI",
                "VERI_YETERSIZ", "ORAN_DOGRULANAMADI", "KALIBRASYON_YETERSIZ",
            },
        )

    def test_sapma_ayrilan_motor_yon_ve_tarihsel_karlilik(self):
        p = {"HOME": 0.60, "DRAW": 0.30, "AWAY": 0.10}
        q = {"HOME": 0.55, "DRAW": 0.30, "AWAY": 0.15}
        r = {"HOME": 0.25, "DRAW": 0.35, "AWAY": 0.40}
        bag = _manuel("oran888", p)
        b365 = _manuel("bet365", q)
        poly = _manuel("polymarket", r)
        ortak = ortak_olasilik([bag, b365, poly])
        self.assertTrue(ortak.mevcut)
        sapma = sapma_analizi(ortak)
        self.assertTrue(sapma.mevcut)
        self.assertEqual(sapma.ayrilan_motor, "polymarket")
        self.assertGreater(sapma.js_max, 0.02)
        self.assertEqual(sapma.sonuc_bazli["HOME"]["en_yuksek"], "oran888")
        self.assertEqual(sapma.sonuc_bazli["HOME"]["en_dusuk"], "polymarket")
        self.assertIn("oran888", sapma.sonuc_bazli["HOME"]["yon"])
        self.assertIn("polymarket", sapma.sonuc_bazli["HOME"]["yon"])
        ikili = sapma.ikili["model_polymarket"]
        self.assertGreater(ikili["kl_a_b"], 0)
        self.assertGreater(ikili["kl_b_a"], 0)
        self.assertNotEqual(ikili["kl_a_b"], ikili["kl_b_a"])

        # Tarihsel kârlılık: yetersiz örnekte hüküm yok.
        az = [{"js": 0.08, "roi": 0.05, "motor": "polymarket"} for _ in range(5)]
        yetersiz = tarihsel_sapma_degeri(az, motor="polymarket", min_ornek=30, js_esigi=0.05)
        self.assertEqual(yetersiz["durum"], "TARİHSEL VERİ YETERSİZ")
        self.assertIsNone(yetersiz["karli_mi"])
        self.assertEqual(yetersiz["ornek_sayisi"], 5)
        # Yeterli örnekte ortalama ROI ve kârlılık raporlanır; düşük JS'ler sayılmaz.
        cok = [{"js": 0.08, "roi": 0.06, "motor": "polymarket"} for _ in range(30)]
        cok += [{"js": 0.01, "roi": -1.0, "motor": "polymarket"} for _ in range(10)]
        yeterli = tarihsel_sapma_degeri(cok, motor="polymarket", min_ornek=30, js_esigi=0.05)
        self.assertEqual(yeterli["durum"], "YETERLİ")
        self.assertEqual(yeterli["ornek_sayisi"], 30)
        self.assertAlmostEqual(yeterli["ortalama_roi"], 0.06)
        self.assertTrue(yeterli["karli_mi"])


if __name__ == "__main__":
    unittest.main()
