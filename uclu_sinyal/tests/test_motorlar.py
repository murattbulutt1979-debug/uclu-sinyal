import copy
import math
import unittest
from datetime import timedelta

from uclu_sinyal.bagimsiz_motor import AGIRLIKLAR, ALGORITMALAR, BagimsizMotor
from uclu_sinyal.bet365_motor import Bet365ProviderYok, bet365_analiz, bet365_saglayicidan
from uclu_sinyal.config import VARSAYILAN_AYARLAR
from uclu_sinyal.ortak_model import ortak_olasilik
from uclu_sinyal.ozellikler import FEATURE_NAMES, VeriYetersiz, ozellik_vektoru
from uclu_sinyal.pazar import olasilik_dogrula, pazar_outcome_listesi
from uclu_sinyal.polymarket_motor import PolymarketProviderYok, polymarket_analiz, polymarket_saglayicidan
from uclu_sinyal.ornek import sentetik_kayitlar
from uclu_sinyal.tipler import MotorSonucu
from uclu_sinyal.tests.yardimci import KICKOFF, SIMDI, b365_snapshot, poly_snapshot


class OzellikTestleri(unittest.TestCase):
    def test_ozellik_vektoru_ve_eksik_veri(self):
        kayit = sentetik_kayitlar(1, seed=1)[0]
        vektor = ozellik_vektoru(kayit)
        self.assertEqual(len(vektor), len(FEATURE_NAMES))
        self.assertTrue(all(isinstance(x, float) for x in vektor))
        # Opsiyonel alanlar boşsa NaN ve eksik göstergesi 1 olur.
        bos = copy.deepcopy(kayit)
        bos["features"]["home_availability"] = None
        bos["features"]["away_injuries"] = None
        v2 = ozellik_vektoru(bos)
        idx_av = FEATURE_NAMES.index("home_availability")
        idx_av_m = FEATURE_NAMES.index("home_availability_missing")
        idx_inj_m = FEATURE_NAMES.index("away_injuries_missing")
        self.assertTrue(math.isnan(v2[idx_av]))
        self.assertEqual(v2[idx_av_m], 1.0)
        self.assertEqual(v2[idx_inj_m], 1.0)
        # Zorunlu alan eksikse hata.
        eksik = copy.deepcopy(kayit)
        del eksik["features"]["home_elo"]
        with self.assertRaises(VeriYetersiz):
            ozellik_vektoru(eksik)
        with self.assertRaises(VeriYetersiz):
            ozellik_vektoru({"match_id": "x"})
        gecersiz = copy.deepcopy(kayit)
        gecersiz["features"]["home_elo"] = float("nan")
        with self.assertRaises(VeriYetersiz):
            ozellik_vektoru(gecersiz)


class BagimsizMotorTestleri(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kayitlar = sentetik_kayitlar(84, seed=7)
        cls.egitim = cls.kayitlar[:76]
        cls.hedef = cls.kayitlar[76]
        cls.motor = BagimsizMotor()
        cls.egitim_raporu = cls.motor.egit(cls.egitim, "MS_1X2")
        cls.ms = cls.motor.tahmin(cls.hedef, "MS_1X2")

    def test_uc_algoritma_ayri_ayri_ve_ensemble(self):
        self.assertTrue(self.ms.mevcut, self.ms.neden)
        self.assertEqual(self.ms.motor, "oran888")
        self.assertEqual(set(self.ms.probabilities), {"HOME", "DRAW", "AWAY"})
        olasilik_dogrula("MS_1X2", self.ms.probabilities)
        self.assertAlmostEqual(sum(self.ms.probabilities.values()), 1.0, places=9)
        algo = self.ms.detay["algoritmalar"]
        self.assertEqual(set(algo.keys()), set(ALGORITMALAR))
        for ad in ALGORITMALAR:
            probs = algo[ad]["probabilities"]
            olasilik_dogrula("MS_1X2", probs)
            self.assertEqual(algo[ad]["outcomes"], ["HOME", "DRAW", "AWAY"])
        # Ensemble ağırlıklı ortalamadır.
        for o in ("HOME", "DRAW", "AWAY"):
            beklenen = sum(AGIRLIKLAR[ad] * algo[ad]["probabilities"][o] for ad in ALGORITMALAR)
            self.assertAlmostEqual(self.ms.probabilities[o], beklenen, places=10)
        self.assertEqual(self.ms.detay["model_surumu"], self.motor.model_surumu)
        self.assertEqual(self.ms.detay["egitim_ornek"], len(self.egitim))
        self.assertEqual(self.egitim_raporu["egitim_ornek"], len(self.egitim))
        # Fiyat bağımsız modelden gelmez.
        self.assertFalse(self.ms.oran_gecerli)

    def test_ikili_pazar_egitimi_ve_tahmini(self):
        motor = BagimsizMotor()
        motor.egit(self.egitim, "KG")
        sonuc = motor.tahmin(self.hedef, "KG")
        self.assertTrue(sonuc.mevcut, sonuc.neden)
        self.assertEqual(set(sonuc.probabilities), {"YES", "NO"})
        olasilik_dogrula("KG", sonuc.probabilities)

    def test_cifte_sans_ms_den_turetilir(self):
        dc = self.motor.tahmin(self.hedef, "DC_1X")
        self.assertTrue(dc.mevcut, dc.neden)
        ms = self.ms.probabilities
        self.assertAlmostEqual(dc.probabilities["HOME_OR_DRAW"], ms["HOME"] + ms["DRAW"], places=12)
        self.assertAlmostEqual(dc.probabilities["AWAY"], ms["AWAY"], places=12)
        olasilik_dogrula("DC_1X", dc.probabilities)

    def test_model_egitilmeden_tahmin_veri_yok(self):
        bos_motor = BagimsizMotor()
        sonuc = bos_motor.tahmin(self.hedef, "MS_1X2")
        self.assertFalse(sonuc.mevcut)
        self.assertEqual(sonuc.neden, "MODEL_EGITILMEDI")
        self.assertFalse(sonuc.dogrulandi)

    def test_eksik_ozellikle_tahmin_uretme(self):
        eksik = copy.deepcopy(self.hedef)
        del eksik["features"]["away_xg_avg"]
        sonuc = self.motor.tahmin(eksik, "MS_1X2")
        self.assertFalse(sonuc.mevcut)
        self.assertIn("VERI_YETERSIZ", sonuc.neden)

    def test_yetersiz_egitim_verisi(self):
        motor = BagimsizMotor()
        with self.assertRaises(VeriYetersiz):
            motor.egit(self.kayitlar[:5], "MS_1X2")


class Bet365MotorTestleri(unittest.TestCase):
    def test_marj_ve_marjdan_arindirilmis_olasilik(self):
        # [2.0, 4.0, 4.0] -> marj 0, olasiliklar 0.5/0.25/0.25.
        snap = {
            "match_id": "M1", "market": "MS_1X2", "source": "bet365", "source_verified": True,
            "updated_at": (SIMDI - timedelta(minutes=5)).isoformat(), "kickoff": KICKOFF.isoformat(),
            "opening_odds": {"HOME": 2.0, "DRAW": 4.0, "AWAY": 4.0},
            "current_odds": {"HOME": 1.8, "DRAW": 3.6, "AWAY": 4.0},
            "live_odds": None,
        }
        sonuc = bet365_analiz(snap, simdi=SIMDI)
        self.assertTrue(sonuc.mevcut, sonuc.neden)
        self.assertTrue(sonuc.oran_gecerli)
        self.assertEqual(sonuc.tazelik, "GUNCEL")
        self.assertAlmostEqual(sonuc.detay["guncel"]["marj"], 1 / 1.8 + 1 / 3.6 + 1 / 4.0 - 1.0)
        self.assertAlmostEqual(sonuc.detay["acilis"]["marj"], 0.0)
        self.assertGreater(sonuc.probabilities["HOME"], 0.5)
        self.assertAlmostEqual(sum(sonuc.probabilities.values()), 1.0)
        olasilik_dogrula("MS_1X2", sonuc.probabilities)
        # Açılış 2.0 -> güncel 1.8: oran aşağı, olasılık yukarı.
        self.assertEqual(sonuc.detay["hareket"]["HOME"]["yon"], "ORAN_ASAGI_OLASILIK_YUKARI")
        self.assertAlmostEqual(sonuc.detay["hareket"]["HOME"]["oran_degisimi"], -0.2)
        self.assertGreater(sonuc.detay["hareket"]["HOME"]["olasilik_degisimi"], 0.0)

    def test_acilis_guncel_canli_karistirilmaz(self):
        snap = b365_snapshot(
            "M1", {"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25}, overround=1.0,
            opening_no_vig={"HOME": 0.4, "DRAW": 0.3, "AWAY": 0.3},
            live_no_vig={"HOME": 0.7, "DRAW": 0.2, "AWAY": 0.1},
        )
        sonuc = bet365_analiz(snap, simdi=SIMDI)
        self.assertTrue(sonuc.mevcut, sonuc.neden)
        self.assertAlmostEqual(sonuc.probabilities["HOME"], 0.5)  # güncel
        self.assertTrue(sonuc.detay["canli_prematch_icin_kullanilmadi"])
        self.assertNotAlmostEqual(sonuc.detay["canli"]["no_vig"]["HOME"], sonuc.probabilities["HOME"])
        self.assertNotAlmostEqual(sonuc.detay["acilis"]["no_vig"]["HOME"], sonuc.probabilities["HOME"])
        # Yalnızca canlı oran varsa güncel pre-match yoktur; canlı kullanılmaz.
        snap2 = copy.deepcopy(snap)
        snap2["current_odds"] = None
        sonuc2 = bet365_analiz(snap2, simdi=SIMDI)
        self.assertFalse(sonuc2.mevcut)
        self.assertEqual(sonuc2.neden, "GUNCEL_ORAN_YOK")

    def test_baska_kaynak_bet365_olarak_gosterilmez(self):
        snap = b365_snapshot("M1", {"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25}, source="bilyoner")
        sonuc = bet365_analiz(snap, simdi=SIMDI)
        self.assertFalse(sonuc.mevcut)
        self.assertEqual(sonuc.neden, "BET365_KAYNAGI_DEGIL")
        self.assertFalse(sonuc.oran_gecerli)

    def test_oran_guncelligi_ve_dogrulama(self):
        guncel = b365_snapshot("M1", {"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25})
        self.assertTrue(bet365_analiz(guncel, simdi=SIMDI).oran_gecerli)
        # Bayat
        bayat = b365_snapshot(
            "M1", {"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25},
            updated_at=SIMDI - timedelta(minutes=VARSAYILAN_AYARLAR.bet365_max_yas_dk + 1),
        )
        sb = bet365_analiz(bayat, simdi=SIMDI)
        self.assertTrue(sb.mevcut)
        self.assertFalse(sb.oran_gecerli)
        self.assertEqual(sb.tazelik, "BAYAT")
        self.assertIn("ORAN_BAYAT", sb.neden)
        # Zaman damgası yok
        zamansiz = b365_snapshot("M1", {"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25}, include_updated_at=False)
        sz = bet365_analiz(zamansiz, simdi=SIMDI)
        self.assertTrue(sz.mevcut)
        self.assertFalse(sz.oran_gecerli)
        self.assertEqual(sz.tazelik, "ZAMAN_YOK")
        # Kaynak doğrulanmamış
        dogrulanmamis = b365_snapshot("M1", {"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25}, verified=False)
        sd = bet365_analiz(dogrulanmamis, simdi=SIMDI)
        self.assertTrue(sd.mevcut)
        self.assertFalse(sd.dogrulandi)
        self.assertFalse(sd.oran_gecerli)
        # Gelecekteki zaman damgası
        gelecek = b365_snapshot(
            "M1", {"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25}, updated_at=SIMDI + timedelta(minutes=10)
        )
        sg = bet365_analiz(gelecek, simdi=SIMDI)
        self.assertFalse(sg.oran_gecerli)
        self.assertEqual(sg.tazelik, "GELECEKTE")
        # Maç başlamışsa güncel pre-match oran geçerli değildir.
        baslamis = b365_snapshot("M1", {"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25})
        sm = bet365_analiz(baslamis, simdi=KICKOFF + timedelta(minutes=1))
        self.assertFalse(sm.oran_gecerli)
        self.assertEqual(sm.tazelik, "MAC_BASLADI")

    def test_varsayilan_saglayici_veri_yok(self):
        sonuc = bet365_saglayicidan(Bet365ProviderYok(), match_id="X", market="MS_1X2", simdi=SIMDI)
        self.assertFalse(sonuc.mevcut)
        self.assertEqual(sonuc.neden, "BET365_KAYNAGI_DEGIL")
        self.assertFalse(bet365_analiz(None, market="MS_1X2", simdi=SIMDI).mevcut)

    def test_yanlis_sonuc_anahtari_reddedilir(self):
        snap = b365_snapshot("M1", {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2})
        snap["current_odds"] = {"HOME": 2.0, "DRAW": 3.0, "BERABER": 4.0}
        sonuc = bet365_analiz(snap, simdi=SIMDI)
        self.assertFalse(sonuc.mevcut)
        self.assertEqual(sonuc.neden, "GUNCEL_ORAN_YOK")


class PolymarketMotorTestleri(unittest.TestCase):
    def test_anlik_fiyat_akis_derinlik_gecmis(self):
        mid = {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}
        snap = poly_snapshot("M1", mid, spread=0.02)
        sonuc = polymarket_analiz(snap, simdi=SIMDI)
        self.assertTrue(sonuc.mevcut, sonuc.neden)
        self.assertTrue(sonuc.dogrulandi)
        self.assertTrue(sonuc.oran_gecerli)
        self.assertTrue(sonuc.likidite_yeterli)
        for o in mid:
            self.assertAlmostEqual(sonuc.probabilities[o], mid[o], places=9)
        q = sonuc.detay["quotes"]["HOME"]
        self.assertAlmostEqual(q["spread"], 0.02, places=9)
        self.assertAlmostEqual(q["mid"], 0.5, places=9)
        self.assertEqual(q["price_history"]["durum"], "VAR")
        self.assertEqual(q["price_history"]["nokta_sayisi"], 2)
        self.assertAlmostEqual(q["price_history"]["degisim"], 0.01, places=9)
        self.assertEqual(sonuc.detay["fee_rate"], 0.0)
        self.assertEqual(sonuc.detay["fixed_cost_per_trade"], 0.10)
        self.assertEqual(sonuc.detay["slippage_bps"], 5.0)
        self.assertGreater(sonuc.detay["toplam_hacim_usd"], 0.0)
        self.assertGreater(sonuc.detay["toplam_likidite_usd"], 0.0)
        self.assertAlmostEqual(sum(sonuc.probabilities.values()), 1.0, places=9)
        olasilik_dogrula("MS_1X2", sonuc.probabilities)

    def test_pazar_bulunamazsa_veri_yok(self):
        snap = poly_snapshot("M1", {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2})
        del snap["quotes"]["AWAY"]
        sonuc = polymarket_analiz(snap, simdi=SIMDI)
        self.assertFalse(sonuc.mevcut)
        self.assertEqual(sonuc.neden, "SONUC_ESLESMEDI")
        snap2 = poly_snapshot("M1", {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2})
        snap2["quotes"] = None
        sonuc2 = polymarket_analiz(snap2, simdi=SIMDI)
        self.assertFalse(sonuc2.mevcut)
        self.assertEqual(sonuc2.neden, "PAZAR_BULUNAMADI")
        sonuc3 = polymarket_saglayicidan(PolymarketProviderYok(), match_id="X", market="MS_1X2", simdi=SIMDI)
        self.assertFalse(sonuc3.mevcut)

    def test_baska_kaynak_reddedilir_ve_maliyet_zorunlu(self):
        snap = poly_snapshot("M1", {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}, source="kalshi")
        sonuc = polymarket_analiz(snap, simdi=SIMDI)
        self.assertFalse(sonuc.mevcut)
        self.assertEqual(sonuc.neden, "POLYMARKET_KAYNAGI_DEGIL")
        snap2 = poly_snapshot("M1", {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}, include_costs=False)
        sonuc2 = polymarket_analiz(snap2, simdi=SIMDI)
        self.assertFalse(sonuc2.mevcut)
        self.assertEqual(sonuc2.neden, "ISLEM_MALIYETI_YOK")

    def test_likidite_ve_tazelik(self):
        snap = poly_snapshot("M1", {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}, liquidity=50.0, depth=20.0)
        sonuc = polymarket_analiz(snap, simdi=SIMDI)
        self.assertTrue(sonuc.mevcut)
        self.assertFalse(sonuc.likidite_yeterli)
        self.assertIn("LIKIDITE_YETERSIZ", sonuc.neden)
        snap2 = poly_snapshot(
            "M1", {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2},
            updated_at=SIMDI - timedelta(minutes=VARSAYILAN_AYARLAR.polymarket_max_yas_dk + 5),
        )
        sonuc2 = polymarket_analiz(snap2, simdi=SIMDI)
        self.assertTrue(sonuc2.mevcut)
        self.assertFalse(sonuc2.oran_gecerli)
        self.assertEqual(sonuc2.tazelik, "BAYAT")
        snap3 = poly_snapshot("M1", {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}, include_updated_at=False)
        sonuc3 = polymarket_analiz(snap3, simdi=SIMDI)
        self.assertTrue(sonuc3.mevcut)
        self.assertFalse(sonuc3.oran_gecerli)
        self.assertEqual(sonuc3.tazelik, "ZAMAN_YOK")


if __name__ == "__main__":
    unittest.main()
