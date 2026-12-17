import math
import unittest

from uclu_sinyal.config import VARSAYILAN_AYARLAR
from datetime import datetime, timedelta, timezone

from uclu_sinyal.kalibrasyon import kalibrasyon_hesapla

UTC = timezone.utc


def _kayit(probs, actual, odds=2.0):
    return {"probabilities": dict(probs), "actual": actual, "odds": odds}


def _zamanli(probs, actual, *, tahmin, kickoff, odds=2.0):
    return {
        "probabilities": dict(probs), "actual": actual, "odds": odds,
        "tahmin_zamani": tahmin.isoformat(), "baslama_zamani": kickoff.isoformat(),
    }


class KalibrasyonTestleri(unittest.TestCase):
    def test_brier_logloss_ece_roi_drawdown_guven_araligi(self):
        probs = {"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25}
        # İlk 5 HOME (kazanç), sonra 3 DRAW + 2 AWAY (kayıp). Top tahmin her zaman HOME.
        kayitlar = [_kayit(probs, "HOME") for _ in range(5)]
        kayitlar += [_kayit(probs, "DRAW") for _ in range(3)]
        kayitlar += [_kayit(probs, "AWAY") for _ in range(2)]
        ozet = kalibrasyon_hesapla(kayitlar, "MS_1X2")
        self.assertEqual(ozet.orneklem_sayisi, 10)
        self.assertEqual(ozet.durum, "GUVEN_BELIRSIZ")  # örneklem 100'ün altında
        self.assertFalse(ozet.kalibre)
        self.assertIn("ORNEKLEM_YETERSIZ", ozet.neden)
        # Brier: HOME için 0.375, diğerleri için 0.875; ortalama 0.625.
        self.assertAlmostEqual(ozet.brier, 0.625, places=12)
        beklenen_log = -(5 * math.log(0.5) + 5 * math.log(0.25)) / 10
        self.assertAlmostEqual(ozet.log_loss, beklenen_log, places=12)
        # Tek kutu: güven 0.5, doğruluk 0.5 -> ECE 0.
        self.assertAlmostEqual(ozet.ece, 0.0, places=12)
        self.assertEqual(len(ozet.egri), 1)
        self.assertEqual(ozet.egri[0]["adet"], 10)
        self.assertAlmostEqual(ozet.egri[0]["ort_guven"], 0.5)
        self.assertAlmostEqual(ozet.egri[0]["ort_dogruluk"], 0.5)
        self.assertAlmostEqual(ozet.kazanma_orani, 0.5)
        self.assertIsNotNone(ozet.kazanma_orani_ga)
        alt, ust = ozet.kazanma_orani_ga
        self.assertLess(alt, 0.5)
        self.assertGreater(ust, 0.5)
        self.assertEqual(ozet.bahis_sayisi, 10)
        self.assertAlmostEqual(ozet.roi, 0.0, places=12)
        self.assertAlmostEqual(ozet.yield_orani, 0.0, places=12)
        self.assertAlmostEqual(ozet.max_drawdown, 5.0, places=12)
        self.assertIsNotNone(ozet.roi_ga)
        self.assertLess(ozet.roi_ga[0], 0.0)
        self.assertGreater(ozet.roi_ga[1], 0.0)

    def test_yeterli_orneklem_kalibre_ok(self):
        probs = {"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25}
        kayitlar = [_kayit(probs, "HOME", odds=2.1) for _ in range(60)]
        kayitlar += [_kayit(probs, "DRAW", odds=2.1) for _ in range(30)]
        kayitlar += [_kayit(probs, "AWAY", odds=2.1) for _ in range(30)]
        ozet = kalibrasyon_hesapla(kayitlar, "MS_1X2")
        self.assertEqual(ozet.orneklem_sayisi, 120)
        self.assertEqual(ozet.durum, "OK")
        self.assertTrue(ozet.kalibre)
        self.assertIsNone(ozet.neden)
        self.assertAlmostEqual(ozet.roi, (60 * 1.1 - 60 * 1.0) / 120, places=12)
        self.assertAlmostEqual(ozet.yield_orani, ozet.roi)
        self.assertAlmostEqual(ozet.kazanma_orani, 0.5)
        self.assertAlmostEqual(ozet.max_drawdown, 60.0, places=12)
        # Eşik 200 yapılırsa aynı veri güven belirsiz olur.
        ozet2 = kalibrasyon_hesapla(
            kayitlar, "MS_1X2", ayarlar=VARSAYILAN_AYARLAR.kopya(kalibrasyon_min_ornek=200)
        )
        self.assertEqual(ozet2.durum, "GUVEN_BELIRSIZ")
        self.assertFalse(ozet2.kalibre)

    def test_ece_yuksekse_kalibre_degil(self):
        probs = {"HOME": 0.90, "DRAW": 0.05, "AWAY": 0.05}
        kayitlar = [_kayit(probs, "AWAY", odds=None) for _ in range(120)]
        ozet = kalibrasyon_hesapla(kayitlar, "MS_1X2")
        self.assertEqual(ozet.orneklem_sayisi, 120)
        self.assertEqual(ozet.durum, "OK")
        self.assertFalse(ozet.kalibre)  # ECE 0.90 > 0.10
        self.assertGreater(ozet.ece, 0.89)
        self.assertIn("ECE_ESIGI_ASILDI", ozet.neden)
        self.assertIsNone(ozet.roi)  # oran yoksa ROI yok
        self.assertIsNone(ozet.max_drawdown)
        self.assertEqual(ozet.kazanma_orani, 0.0)
        self.assertAlmostEqual(ozet.log_loss, -math.log(0.05), places=12)

    def test_bos_ve_gecersiz_kayitlar(self):
        bos = kalibrasyon_hesapla([], "MS_1X2")
        self.assertEqual(bos.durum, "VERI_YOK")
        self.assertFalse(bos.kalibre)
        self.assertEqual(bos.orneklem_sayisi, 0)
        with self.assertRaises(ValueError):
            kalibrasyon_hesapla([_kayit({"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.1}, "HOME")], "MS_1X2")
        with self.assertRaises(ValueError):
            kalibrasyon_hesapla([_kayit({"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25}, "BERABER")], "MS_1X2")
        with self.assertRaises(ValueError):
            kalibrasyon_hesapla([_kayit({"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25}, "HOME", odds=1.0)], "MS_1X2")
        with self.assertRaises(ValueError):
            kalibrasyon_hesapla([], "BILINMEYEN_PAZAR")

    def test_mac_basladiktan_sonraki_tahminler_dislanir(self):
        probs = {"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25}
        kickoff = datetime(2025, 6, 1, 15, 0, tzinfo=UTC)
        gecerli = [
            _zamanli(probs, "HOME", tahmin=kickoff - timedelta(hours=1), kickoff=kickoff),
            _zamanli(probs, "DRAW", tahmin=kickoff - timedelta(minutes=1), kickoff=kickoff),
        ]
        # Tam başlama anı ve sonrası; ayrıca yarım zaman damgası dışlanır.
        gecersiz = [
            _zamanli(probs, "HOME", tahmin=kickoff, kickoff=kickoff),
            _zamanli(probs, "HOME", tahmin=kickoff + timedelta(minutes=1), kickoff=kickoff),
            _zamanli(probs, "HOME", tahmin=kickoff + timedelta(hours=2), kickoff=kickoff),
        ]
        yarim = {"probabilities": probs, "actual": "HOME", "odds": 2.0, "tahmin_zamani": (kickoff - timedelta(hours=1)).isoformat()}
        ozet = kalibrasyon_hesapla(gecerli + gecersiz + [yarim], "MS_1X2")
        self.assertEqual(ozet.orneklem_sayisi, 2)
        self.assertEqual(ozet.dislanan_sayisi, 4)
        self.assertEqual(ozet.durum, "GUVEN_BELIRSIZ")
        self.assertFalse(ozet.kalibre)
        # Tüm kayıtlar dışlanırsa örneklem yoktur.
        bos = kalibrasyon_hesapla(gecersiz, "MS_1X2")
        self.assertEqual(bos.orneklem_sayisi, 0)
        self.assertEqual(bos.durum, "VERI_YOK")
        self.assertEqual(bos.dislanan_sayisi, 3)
        self.assertIn("TUM_KAYITLAR_DISLANDI", bos.neden)


if __name__ == "__main__":
    unittest.main()
