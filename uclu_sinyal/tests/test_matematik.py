import math
import unittest

from uclu_sinyal.config import VARSAYILAN_AYARLAR
from uclu_sinyal.kelly import HesapDurumu, kelly_hesapla
from uclu_sinyal.matematik import (
    bahis_marji,
    bahis_sirketi_ev,
    beklenen_deger_bahis,
    guvenli_kl,
    jensen_shannon,
    marjdan_arindirilmis,
    normalize_olasilik,
    olasilik_toplami_dogru,
    ortalamaya_guven_araligi,
    polymarket_islem,
    wilson_guven_araligi,
)
from uclu_sinyal.pazar import cift_sans_uret, olasilik_dogrula


class MatematikTestleri(unittest.TestCase):
    def test_olasilik_toplami_ve_normalizasyon(self):
        p = normalize_olasilik([2, 1, 1])
        self.assertEqual(p, [0.5, 0.25, 0.25])
        self.assertTrue(olasilik_toplami_dogru({"A": 0.5, "B": 0.3, "C": 0.2}))
        self.assertFalse(olasilik_toplami_dogru({"A": 0.5, "B": 0.3, "C": 0.3}))
        with self.assertRaises(ValueError):
            normalize_olasilik([-0.1, 1.1])
        with self.assertRaises(ValueError):
            normalize_olasilik([0, 0])
        with self.assertRaises(ValueError):
            olasilik_dogrula("MS_1X2", {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.3})
        with self.assertRaises(ValueError):
            olasilik_dogrula("MS_1X2", {"HOME": 0.6, "DRAW": 0.4})

    def test_marj_ve_marjdan_arindirma(self):
        self.assertAlmostEqual(bahis_marji([2.0, 4.0, 4.0]), 0.0)
        oranlar = [1.9, 3.8, 3.8]
        marj = bahis_marji(oranlar)
        self.assertAlmostEqual(marj, 1 / 1.9 + 2 / 3.8 - 1.0)
        self.assertGreater(marj, 0)
        no_vig = marjdan_arindirilmis(oranlar)
        self.assertAlmostEqual(sum(no_vig), 1.0)
        self.assertAlmostEqual(no_vig[0], 0.5)
        self.assertAlmostEqual(no_vig[1], 0.25)
        with self.assertRaises(ValueError):
            bahis_marji([1.0, 2.0])
        with self.assertRaises(ValueError):
            marjdan_arindirilmis([0.9, 2.0])

    def test_bahis_sirketi_ev(self):
        self.assertAlmostEqual(bahis_sirketi_ev(0.5, 2.1), 0.05)
        self.assertAlmostEqual(bahis_sirketi_ev(0.5, 2.0), 0.0)
        self.assertAlmostEqual(bahis_sirketi_ev(0.4, 2.0), -0.2)
        self.assertAlmostEqual(bahis_sirketi_ev(0.6, 1.5), -0.1)
        self.assertAlmostEqual(beklenen_deger_bahis(0.6, 0.5, 1.0), -0.1)
        with self.assertRaises(ValueError):
            bahis_sirketi_ev(0.5, 1.0)
        with self.assertRaises(ValueError):
            bahis_sirketi_ev(1.2, 2.0)

    def test_polymarket_maliyetli_ev(self):
        sonuc = polymarket_islem(
            0.60, 0.50, stake=100.0, fee_rate=0.02, fixed_cost=1.0, slippage_bps=100.0
        )
        self.assertAlmostEqual(sonuc["efektif_fiyat"], 0.505)
        pay = 100.0 / 0.505
        beklenen_ev = 0.60 * (pay - 100.0 - 2.0 - 1.0) + 0.40 * (-100.0 - 2.0 - 1.0)
        self.assertAlmostEqual(sonuc["ev_toplam"], beklenen_ev, places=9)
        self.assertAlmostEqual(sonuc["ev_birim"], beklenen_ev / 100.0, places=9)
        # Maliyetler EV'yi düşürür.
        maliyetsiz = polymarket_islem(0.60, 0.50, stake=100.0)
        self.assertGreater(maliyetsiz["ev_birim"], sonuc["ev_birim"])
        self.assertAlmostEqual(maliyetsiz["ev_birim"], 0.20)
        with self.assertRaises(ValueError):
            polymarket_islem(0.5, 1.0, stake=10.0)
        with self.assertRaises(ValueError):
            polymarket_islem(0.5, 0.5, stake=0.0)
        with self.assertRaises(ValueError):
            polymarket_islem(0.5, 0.5, stake=10.0, fee_rate=-0.1)

    def test_kl_js_ozellikleri(self):
        p = [0.5, 0.5]
        q = [0.75, 0.25]
        self.assertAlmostEqual(guvenli_kl(p, p), 0.0)
        self.assertAlmostEqual(jensen_shannon(p, p), 0.0)
        beklenen_kl = 0.5 * math.log(2 / 3) + 0.5 * math.log(2.0)
        self.assertAlmostEqual(guvenli_kl(p, q), beklenen_kl, places=10)
        self.assertAlmostEqual(guvenli_kl(q, p), 0.75 * math.log(1.5) + 0.25 * math.log(0.5), places=10)
        js1 = jensen_shannon(p, q)
        js2 = jensen_shannon(q, p)
        self.assertAlmostEqual(js1, js2, places=12)
        self.assertGreater(js1, 0.0)
        self.assertLessEqual(js1, math.log(2.0))
        self.assertGreater(guvenli_kl(p, q), js1)

    def test_kl_js_sifir_olasilik_guvenli(self):
        p = [1.0, 0.0]
        q = [0.0, 1.0]
        kl_pq = guvenli_kl(p, q)
        kl_qp = guvenli_kl(q, p)
        js = jensen_shannon(p, q)
        self.assertTrue(math.isfinite(kl_pq) and math.isfinite(kl_qp) and math.isfinite(js))
        self.assertGreater(kl_pq, 20.0)
        self.assertAlmostEqual(kl_pq, kl_qp, places=6)
        self.assertAlmostEqual(js, math.log(2.0), places=6)
        self.assertGreaterEqual(js, 0.0)
        # Her iki dağılımda da aynı sıfır: sonlu ve simetrik.
        js2 = jensen_shannon([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        self.assertTrue(math.isfinite(js2) and js2 > 0)
        with self.assertRaises(ValueError):
            guvenli_kl([0.5, 0.5], [0.5, 0.5, 0.0])
        with self.assertRaises(ValueError):
            guvenli_kl([-0.5, 1.5], [0.5, 0.5])

    def test_cifte_sans_turetme(self):
        ms = {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}
        dc = cift_sans_uret(ms)
        self.assertAlmostEqual(dc["DC_1X"]["HOME_OR_DRAW"], 0.8)
        self.assertAlmostEqual(dc["DC_12"]["HOME_OR_AWAY"], 0.7)
        self.assertAlmostEqual(dc["DC_X2"]["DRAW_OR_AWAY"], 0.5)
        for market, probs in dc.items():
            olasilik_dogrula(market, probs)

    def test_guven_araliklari(self):
        alt, ust = wilson_guven_araligi(50, 100)
        self.assertLess(alt, 0.5)
        self.assertGreater(ust, 0.5)
        self.assertEqual(wilson_guven_araligi(0, 0), None)
        self.assertIsNone(ortalamaya_guven_araligi([0.1]))
        alt2, ust2 = ortalamaya_guven_araligi([0.1, 0.2, 0.3])
        self.assertLess(alt2, 0.2)
        self.assertGreater(ust2, 0.2)


class KellyTestleri(unittest.TestCase):
    def test_ceyrek_kelly_ve_limitler(self):
        # p=0.55, O=2.0 -> tam Kelly 0.10, 1/4 Kelly 0.025, 1000 bankroll -> 25.
        cfg = VARSAYILAN_AYARLAR.kopya(max_bet_amount=1000.0, max_bet_fraction=0.10)
        sonuc = kelly_hesapla(
            p=0.55, kazanma_kari_birim=1.0, kayip_maliyeti_birim=1.0,
            hesap=HesapDurumu(bankroll=1000.0), ayarlar=cfg, kalibre=True,
        )
        self.assertAlmostEqual(sonuc.tam_kelly, 0.10)
        self.assertAlmostEqual(sonuc.kesirli_kelly, 0.025)
        self.assertAlmostEqual(sonuc.onerilen_tutar, 25.0)
        self.assertEqual(sonuc.neden, "UYGULANDI")
        self.assertEqual(sonuc.kesir, 0.25)

        # Varsayılan limitler: maksimum bahis = min(100, %2 bankroll) = 20.
        sonuc_limit = kelly_hesapla(
            p=0.55, kazanma_kari_birim=1.0, kayip_maliyeti_birim=1.0,
            hesap=HesapDurumu(bankroll=1000.0), ayarlar=VARSAYILAN_AYARLAR, kalibre=True,
        )
        self.assertAlmostEqual(sonuc_limit.onerilen_tutar, 20.0)
        self.assertEqual(sonuc_limit.neden, "LIMIT_UYGULANDI")

    def test_kelly_negatif_ev_ve_kalibrasyon_yok(self):
        cfg = VARSAYILAN_AYARLAR
        negatif = kelly_hesapla(
            p=0.4, kazanma_kari_birim=1.0, kayip_maliyeti_birim=1.0,
            hesap=HesapDurumu(bankroll=1000.0), ayarlar=cfg, kalibre=True,
        )
        self.assertEqual(negatif.onerilen_tutar, 0.0)
        self.assertEqual(negatif.neden, "NEGATIF_EV")
        kalibre_yok = kelly_hesapla(
            p=0.6, kazanma_kari_birim=1.0, kayip_maliyeti_birim=1.0,
            hesap=HesapDurumu(bankroll=1000.0), ayarlar=cfg, kalibre=False,
        )
        self.assertEqual(kalibre_yok.onerilen_tutar, 0.0)
        self.assertEqual(kalibre_yok.neden, "KALIBRASYON_YOK")
        sifir_ev = kelly_hesapla(
            p=0.5, kazanma_kari_birim=1.0, kayip_maliyeti_birim=1.0,
            hesap=HesapDurumu(bankroll=1000.0), ayarlar=cfg, kalibre=True,
        )
        self.assertEqual(sifir_ev.onerilen_tutar, 0.0)
        self.assertEqual(sifir_ev.neden, "NEGATIF_EV")

    def test_kelly_gunluk_kayip_ve_acik_pozisyon_limitleri(self):
        cfg = VARSAYILAN_AYARLAR
        gunluk = kelly_hesapla(
            p=0.6, kazanma_kari_birim=1.0, kayip_maliyeti_birim=1.0,
            hesap=HesapDurumu(bankroll=1000.0, gunluk_zarar=250.0), ayarlar=cfg, kalibre=True,
        )
        self.assertEqual(gunluk.onerilen_tutar, 0.0)
        self.assertEqual(gunluk.neden, "GUNLUK_KAYIP_LIMITI")
        acik = kelly_hesapla(
            p=0.6, kazanma_kari_birim=1.0, kayip_maliyeti_birim=1.0,
            hesap=HesapDurumu(bankroll=1000.0, acik_pozisyon=600.0), ayarlar=cfg, kalibre=True,
        )
        self.assertEqual(acik.onerilen_tutar, 0.0)
        self.assertEqual(acik.neden, "ACIK_POZISYON_LIMITI")
        # Günlük kayıp limitine kalan az miktar kadar bahis.
        kalan = kelly_hesapla(
            p=0.6, kazanma_kari_birim=1.0, kayip_maliyeti_birim=1.0,
            hesap=HesapDurumu(bankroll=1000.0, gunluk_zarar=190.0), ayarlar=cfg, kalibre=True,
        )
        self.assertAlmostEqual(kalan.onerilen_tutar, 10.0)
        self.assertEqual(kalan.neden, "LIMIT_UYGULANDI")
        sermaye_yok = kelly_hesapla(
            p=0.6, kazanma_kari_birim=1.0, kayip_maliyeti_birim=1.0,
            hesap=HesapDurumu(bankroll=0.0), ayarlar=cfg, kalibre=True,
        )
        self.assertEqual(sermaye_yok.onerilen_tutar, 0.0)


if __name__ == "__main__":
    unittest.main()
