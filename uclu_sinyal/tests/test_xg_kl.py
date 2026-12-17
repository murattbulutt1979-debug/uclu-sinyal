import copy
import math
import unittest

from uclu_sinyal.config import VARSAYILAN_AYARLAR
from uclu_sinyal.matematik import (
    guvenli_kl,
    kar_payi_temizle,
    marjdan_arindirilmis,
    shin_marjdan_arindirilmis,
)
from uclu_sinyal.ortak_model import ortak_olasilik
from uclu_sinyal.ozellikler import FEATURE_NAMES, VeriYetersiz, ozellik_vektoru
from uclu_sinyal.ornek import sentetik_kayitlar
from uclu_sinyal.sapma import sapma_analizi
from uclu_sinyal.tests.yardimci import KICKOFF, SIMDI, karar_kur
from uclu_sinyal.tipler import MotorSonucu
from uclu_sinyal.xg import (
    XGModeli,
    XGVeriHatasi,
    mac_xg_ozeti,
    sut_acisi,
    sut_xg,
    xg_ozellikleri,
)

OUT3 = ("HOME", "DRAW", "AWAY")


def _manuel(motor: str, probs: dict[str, float], match_id: str = "M1") -> MotorSonucu:
    return MotorSonucu(
        motor=motor, mevcut=True, match_id=match_id, market="MS_1X2",
        outcomes=OUT3, probabilities=dict(probs), kaynak=motor,
        dogrulandi=True, oran_gecerli=True, tazelik="GUNCEL", kickoff=KICKOFF,
    )


class XGTestleri(unittest.TestCase):
    def test_sut_acisi_geometrisi(self):
        beklenen = math.degrees(math.atan2(7.32 * 11.0, 11.0 * 11.0 - 3.66 * 3.66))
        self.assertAlmostEqual(sut_acisi(11.0, 0.0), beklenen, places=10)
        self.assertAlmostEqual(sut_acisi(11.0, 0.0), 36.8074, places=3)
        # Aynı mesafede yana açıldıkça açı küçülür.
        self.assertLess(sut_acisi(11.0, 8.0), sut_acisi(11.0, 0.0))
        with self.assertRaises(XGVeriHatasi):
            sut_acisi(0.0, 0.0)
        with self.assertRaises(XGVeriHatasi):
            sut_acisi(-5.0, 1.0)

    def test_sut_xg_mesafe_ve_aci_etkisi(self):
        yakin = sut_xg(5.5, sut_acisi(5.5, 0.0))
        orta = sut_xg(11.0, sut_acisi(11.0, 0.0))
        uzak = sut_xg(30.0, sut_acisi(30.0, 0.0))
        genis = sut_xg(11.0, sut_acisi(11.0, 10.0))
        self.assertTrue(0.0 < uzak < orta < yakin < 1.0)
        self.assertLess(genis, orta)
        self.assertGreater(yakin, 0.5)
        self.assertLess(uzak, 0.05)
        self.assertGreater(orta, 0.2)
        self.assertLess(orta, 0.4)
        with self.assertRaises(XGVeriHatasi):
            sut_xg(0.0, 30.0)
        with self.assertRaises(XGVeriHatasi):
            sut_xg(10.0, 0.0)
        with self.assertRaises(XGVeriHatasi):
            sut_xg(10.0, 180.0)

    def test_mac_xg_ozeti_ve_ozellikler(self):
        shots = [
            {"takim": "HOME", "x_m": 5.5, "y_m": 0.0},
            {"takim": "HOME", "mesafe_m": 11.0, "aci_derece": 36.84},
            {"takim": "AWAY", "xg": 0.4},
        ]
        ozet = mac_xg_ozeti(shots)
        ev_beklenen = sut_xg(5.5, sut_acisi(5.5, 0.0)) + sut_xg(11.0, 36.84)
        self.assertAlmostEqual(ozet["HOME"]["xg"], ev_beklenen, places=12)
        self.assertAlmostEqual(ozet["AWAY"]["xg"], 0.4, places=12)
        self.assertAlmostEqual(ozet["HOME"]["xga"], 0.4, places=12)
        self.assertAlmostEqual(ozet["AWAY"]["xga"], ev_beklenen, places=12)
        self.assertEqual(ozet["HOME"]["sut_sayisi"], 2)
        self.assertEqual(ozet["AWAY"]["sut_sayisi"], 1)
        self.assertAlmostEqual(ozet["toplam_xg"], ev_beklenen + 0.4, places=12)
        self.assertFalse(ozet["model_kalibre"])
        ozellik = xg_ozellikleri(shots)
        self.assertEqual(
            set(ozellik),
            {"home_xg_avg", "home_xga_avg", "away_xg_avg", "away_xga_avg"},
        )
        self.assertAlmostEqual(ozellik["home_xg_avg"], ev_beklenen, places=12)
        self.assertAlmostEqual(ozellik["away_xga_avg"], ev_beklenen, places=12)

    def test_gecersiz_sut_kayitlari_reddedilir(self):
        with self.assertRaises(XGVeriHatasi):
            mac_xg_ozeti([])
        with self.assertRaises(XGVeriHatasi):
            mac_xg_ozeti([{"takim": "HOME", "xg": 1.2}])
        with self.assertRaises(XGVeriHatasi):
            mac_xg_ozeti([{"takim": "ORTA", "xg": 0.3}])
        with self.assertRaises(XGVeriHatasi):
            mac_xg_ozeti([{"mesafe_m": 10.0, "aci_derece": 30.0}])
        with self.assertRaises(XGVeriHatasi):
            mac_xg_ozeti([{"takim": "HOME", "mesafe_m": -1.0, "aci_derece": 30.0}])
        with self.assertRaises(XGVeriHatasi):
            mac_xg_ozeti([{"takim": "HOME", "x_m": 0.0, "y_m": 0.0}])
        with self.assertRaises(XGVeriHatasi):
            mac_xg_ozeti([{"takim": "HOME"}])

    def test_xg_modeli_egitimi(self):
        shots = []
        for mesafe in (4.0, 6.0, 8.0, 10.0, 14.0, 20.0, 28.0, 36.0):
            for aci in (10.0, 20.0, 35.0, 50.0, 70.0):
                gol = 1 if (mesafe <= 10.0 and aci >= 35.0) or (mesafe <= 6.0 and aci >= 20.0) else 0
                shots.append({"mesafe_m": mesafe, "aci_derece": aci, "gol": gol})
        model = XGModeli.egit(shots, min_ornek=30)
        self.assertTrue(model.kalibre)
        self.assertEqual(model.egitim_ornek, len(shots))
        self.assertGreater(model.sut_xg(6.0, 60.0), model.sut_xg(35.0, 10.0))
        self.assertTrue(0.0 < model.sut_xg(11.0, 36.84) < 1.0)
        with self.assertRaises(XGVeriHatasi):
            XGModeli.egit(shots[:10], min_ornek=30)
        with self.assertRaises(XGVeriHatasi):
            XGModeli.egit([{"mesafe_m": 10.0, "aci_derece": 30.0, "gol": 1} for _ in range(40)])
        with self.assertRaises(XGVeriHatasi):
            XGModeli.egit([{"mesafe_m": 10.0, "aci_derece": 30.0} for _ in range(40)])


class OzellikXGEntegrasyonTestleri(unittest.TestCase):
    def test_shot_listesinden_xg_alanlari_tamamlanir(self):
        kayit = copy.deepcopy(sentetik_kayitlar(1, seed=3)[0])
        for ad in ("home_xg_avg", "home_xga_avg", "away_xg_avg", "away_xga_avg"):
            del kayit["features"][ad]
        shots = [
            {"takim": "HOME", "x_m": 8.0, "y_m": 2.0},
            {"takim": "HOME", "x_m": 18.0, "y_m": -4.0},
            {"takim": "AWAY", "x_m": 12.0, "y_m": 1.0},
        ]
        kayit["shots"] = shots
        vektor = ozellik_vektoru(kayit)
        ozellik = xg_ozellikleri(shots)
        for ad, deger in ozellik.items():
            self.assertAlmostEqual(vektor[FEATURE_NAMES.index(ad)], deger, places=12)
        # Girdi kaydı değiştirilmez.
        self.assertNotIn("home_xg_avg", kayit["features"])

    def test_shot_yoksa_ve_xg_alani_eksikse_veri_yetersiz(self):
        kayit = copy.deepcopy(sentetik_kayitlar(1, seed=3)[0])
        del kayit["features"]["home_xg_avg"]
        with self.assertRaises(VeriYetersiz):
            ozellik_vektoru(kayit)
        kayit["shots"] = [{"takim": "HOME", "x_m": -2.0, "y_m": 0.0}]
        with self.assertRaises(VeriYetersiz):
            ozellik_vektoru(kayit)


class KarPayiVeUcSonucTestleri(unittest.TestCase):
    def test_oransal_ve_shin_kar_payi_temizleme(self):
        oranlar = {"HOME": 1.55, "DRAW": 4.20, "AWAY": 6.50}
        ham = [1.0 / oranlar[o] for o in OUT3]
        self.assertGreater(sum(ham), 1.0)
        oransal = kar_payi_temizle(oranlar, "oransal")
        shin = kar_payi_temizle(oranlar, "shin")
        for liste in (oransal, shin):
            self.assertAlmostEqual(sum(liste), 1.0, places=12)
            self.assertTrue(all(0.0 < p < 1.0 for p in liste))
        # Shin, favori dışı sonuçlardan oransal yöntemden daha çok kâr payı düşürür.
        self.assertGreater(shin[0], oransal[0])
        self.assertLess(shin[2], oransal[2])
        self.assertEqual(shin_marjdan_arindirilmis(oranlar), shin)
        # Kâr payı yoksa iki yöntem aynı sonucu verir.
        adil = {"HOME": 0.5, "DRAW": 0.25, "AWAY": 0.25}
        adil_oran = {o: 1.0 / adil[o] for o in OUT3}
        self.assertEqual(marjdan_arindirilmis(adil_oran), kar_payi_temizle(adil_oran, "shin"))
        with self.assertRaises(ValueError):
            kar_payi_temizle(oranlar, "bilinmeyen")
        with self.assertRaises(ValueError):
            shin_marjdan_arindirilmis([1.0, 2.0, 3.0])

    def test_kl_bet365_kar_payi_temizlenmis_uc_sonucla_hesaplanir(self):
        model = {"HOME": 0.66, "DRAW": 0.22, "AWAY": 0.12}
        b365 = {"HOME": 0.62, "DRAW": 0.24, "AWAY": 0.14}
        poly = {"HOME": 0.60, "DRAW": 0.25, "AWAY": 0.15}
        karar, sonuclar = karar_kur(
            model, b365, poly, overround=1.08, kalibrasyon=None,
            ayarlar=VARSAYILAN_AYARLAR,
        )
        sonuc_b365 = next(s for s in sonuclar if s.motor == "bet365")
        odds = sonuc_b365.detay["guncel"]["odds"]
        shin = kar_payi_temizle(odds, "shin")
        oransal = kar_payi_temizle(odds, "oransal")
        self.assertEqual(sonuc_b365.detay["vig_yontemi"], "shin")
        self.assertAlmostEqual(sonuc_b365.detay["guncel"]["marj"], sum(1.0 / odds[o] for o in OUT3) - 1.0)
        # Motor olasılıkları temizlenmiş dağılımdır; ham 1/oran toplamı 1'den büyüktür.
        self.assertGreater(sum(1.0 / odds[o] for o in OUT3), 1.0)
        for i, o in enumerate(OUT3):
            self.assertAlmostEqual(sonuc_b365.probabilities[o], shin[i], places=12)
            self.assertAlmostEqual(sum(sonuc_b365.probabilities.values()), 1.0, places=12)
            self.assertNotAlmostEqual(sonuc_b365.probabilities[o], 1.0 / odds[o], places=4)
        # KL, ham oranla değil temizlenmiş şin dağılımıyla ve üç sonuçla hesaplanır.
        model_vec = [model[o] for o in OUT3]
        shin_vec = [shin[OUT3.index(o)] for o in OUT3]
        oransal_vec = [oransal[OUT3.index(o)] for o in OUT3]
        beklenen = guvenli_kl(model_vec, shin_vec)
        self.assertNotAlmostEqual(beklenen, guvenli_kl(model_vec, oransal_vec), places=6)
        self.assertIn("model_bet365", karar.kl_divergence)
        self.assertAlmostEqual(karar.kl_divergence["model_bet365"]["a_b"], beklenen, places=12)
        self.assertAlmostEqual(karar.kl_divergence["model_bet365"]["a_b"], beklenen, places=12)
        self.assertIn("b_a", karar.kl_divergence["model_bet365"])

    def test_kl_uc_sonucun_tamamina_duyarli(self):
        p1 = {"HOME": 0.50, "DRAW": 0.30, "AWAY": 0.20}
        q = {"HOME": 0.45, "DRAW": 0.30, "AWAY": 0.25}
        r1 = {"HOME": 0.48, "DRAW": 0.32, "AWAY": 0.20}
        p2 = {"HOME": 0.50, "DRAW": 0.20, "AWAY": 0.30}
        r2 = {"HOME": 0.48, "DRAW": 0.22, "AWAY": 0.30}
        s1 = sapma_analizi(ortak_olasilik([_manuel("oran888", p1), _manuel("bet365", q), _manuel("polymarket", r1)]))
        s2 = sapma_analizi(ortak_olasilik([_manuel("oran888", p2), _manuel("bet365", q), _manuel("polymarket", r2)]))
        self.assertTrue(s1.mevcut and s2.mevcut)
        # HOME olasılıkları aynı; DRAW/AWAY değişince KL değişir.
        self.assertEqual(p1["HOME"], p2["HOME"])
        self.assertNotAlmostEqual(s1.ikili["model_bet365"]["kl_a_b"], s2.ikili["model_bet365"]["kl_a_b"], places=6)
        self.assertNotAlmostEqual(s1.ikili["model_polymarket"]["kl_a_b"], s2.ikili["model_polymarket"]["kl_a_b"], places=6)
        # Üç sonucun tamamı özette ve aralıklarda bulunur.
        ozet = s1.uc_sonuc_ozeti
        self.assertEqual(ozet["outcomes"], list(OUT3))
        self.assertEqual(set(ozet["araliklar"]), set(OUT3))
        self.assertIn(ozet["en_cok_ayrisma"], OUT3)
        for m in ("oran888", "bet365", "polymarket"):
            self.assertAlmostEqual(ozet["toplamlar"][m], 1.0, places=12)
            self.assertEqual(set(ozet["dagilimlar"][m]), set(OUT3))
        # Ayrıca her sonuç için üç motorun olasılığı ayrı ayrı raporlanır.
        self.assertAlmostEqual(s1.sonuc_bazli["DRAW"]["aralik"], 0.32 - 0.30, places=12)
        self.assertAlmostEqual(s1.sonuc_bazli["AWAY"]["aralik"], 0.25 - 0.20, places=12)
        self.assertIsNotNone(s1.kl_ortalama)
        self.assertEqual(set(s1.sonuc_bazli), set(OUT3))


if __name__ == "__main__":
    unittest.main()
