import unittest
from datetime import datetime, timedelta, timezone

from uclu_sinyal.bet365_motor import Bet365ProviderYok, bet365_analiz
from uclu_sinyal.durum import gercek_veri_durumu
from uclu_sinyal.karar import karar_uret
from uclu_sinyal.kelly import HesapDurumu
from uclu_sinyal.ornek import ornek_karar_uret, sentetik_kayitlar, sentetik_snapshotlar
from uclu_sinyal.polymarket_motor import PolymarketProviderYok, polymarket_analiz
from uclu_sinyal.tipler import MotorSonucu

UTC = timezone.utc


class UctanUcaEntegrasyonTestleri(unittest.TestCase):
    def test_uc_motor_gercek_kutuphane_ve_ornek_karar(self):
        # Sentetik veri; gerçek tahmin değil. XGBoost, Random Forest ve lojistik
        # regresyon gerçek kütüphanelerle eğitilir.
        karar, kalibrasyon = ornek_karar_uret()
        self.assertTrue(karar.ornek_mi)
        self.assertEqual(karar.nihai_karar, "DEĞER_DOGRULANDI")
        self.assertIn(karar.durum, (1, 2))
        self.assertTrue(kalibrasyon.kalibre)
        self.assertGreaterEqual(kalibrasyon.orneklem_sayisi, 100)
        self.assertEqual(set(karar.oran888_algoritmalari), {"xgboost", "random_forest", "lojistik_regresyon"})
        # Her motor olasılığı mevcut ve toplamı 1.
        for probs in (karar.oran888_tahmini, karar.bet365_olasiligi, karar.polymarket_olasiligi):
            self.assertIsNotNone(probs)
            self.assertAlmostEqual(sum(probs.values()), 1.0, places=9)
        self.assertIn("model_bet365", karar.kl_divergence)
        self.assertIn("model_polymarket", karar.js_divergence)
        self.assertIsNotNone(karar.en_yuksek_ev)
        self.assertGreaterEqual(karar.en_yuksek_ev, 0.02)
        self.assertIsNotNone(karar.secilen_firsat)
        self.assertGreater(karar.kelly_onerisi, 0.0)
        self.assertLessEqual(karar.kelly_onerisi, 20.0 + 1e-9)
        self.assertEqual(karar.kelly_bilgisi["kesir"], 0.25)

    def test_gercek_veri_yoksa_karar_veri_yetersiz(self):
        zaman = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
        b365 = bet365_analiz(Bet365ProviderYok().snapshot("X", "MS_1X2", zaman), simdi=zaman)
        poly = polymarket_analiz(PolymarketProviderYok().snapshot("X", "MS_1X2", zaman), simdi=zaman)
        bag = MotorSonucu(
            motor="oran888", mevcut=False, match_id="X", market="MS_1X2",
            outcomes=("HOME", "DRAW", "AWAY"), neden="MODEL_EGITILMEDI",
            kaynak="oran888_bagimsiz_model", oran_gecerli=False, tazelik="YOK",
            kickoff=zaman + timedelta(hours=2),
        )
        self.assertFalse(b365.mevcut)
        self.assertFalse(poly.mevcut)
        karar = karar_uret(
            [bag, b365, poly], kalibrasyon=None, hesap=HesapDurumu(1000.0),
            simdi=zaman, baslama_zamani=zaman + timedelta(hours=2),
        )
        self.assertEqual(karar.nihai_karar, "VERI_YETERSIZ")
        self.assertEqual(karar.kelly_onerisi, 0.0)
        self.assertEqual(karar.risk_seviyesi, "ISLEM_YOK")
        self.assertIsNone(karar.oran888_tahmini)

    def test_gercek_durum_raporu_dogrulanmamis_veriyi_gercek_gostermez(self):
        rapor = gercek_veri_durumu()
        self.assertFalse(rapor["gercek_tahmin_uretilebilir"])
        self.assertFalse(rapor["gercek_bahis_onerisi_uretilebilir"])
        self.assertEqual(rapor["bet365"]["durum"], "VERI_YOK")
        self.assertFalse(rapor["bet365"]["mevcut"])
        self.assertFalse(rapor["bet365"]["gercek_veri_mi"])
        self.assertEqual(rapor["polymarket"]["durum"], "VERI_YOK")
        self.assertFalse(rapor["polymarket"]["mevcut"])
        self.assertEqual(rapor["claude"]["durum"], "CLAUDE_ENTEGRASYONU_YOK")
        self.assertIn("YOK", rapor["mevcut_oran888_projesi"])

    def test_sentetik_snapshot_gercek_veri_olarak_isaretlenmez(self):
        kayit = sentetik_kayitlar(2, seed=1)[0]
        zaman = datetime.fromisoformat(kayit["kickoff"].replace("Z", "+00:00")) - timedelta(hours=1)
        probs = {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}
        snaps = sentetik_snapshotlar(kayit, "MS_1X2", probs, simdi=zaman)
        self.assertEqual(snaps["bet365"]["veri_turu"], "SENTETIK")
        self.assertEqual(snaps["polymarket"]["veri_turu"], "SENTETIK")
        self.assertIn("SENTETIK", snaps["bet365"]["source_ref"])
        self.assertIn("SENTETIK", snaps["polymarket"]["source_ref"])
        self.assertIsNone(snaps["bet365"]["live_odds"])


if __name__ == "__main__":
    unittest.main()
