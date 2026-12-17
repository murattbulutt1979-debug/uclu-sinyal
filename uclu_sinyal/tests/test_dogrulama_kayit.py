import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from uclu_sinyal.dogrulama import (
    VeriSizintisiHatasi,
    kickoff_zamani,
    kronolojik_bol,
    walk_forward,
)
from uclu_sinyal.kayit import (
    DefterBozukHatasi,
    DefterHatasi,
    SonucEslestirmeHatasi,
    TahminDefteri,
    TahminKilidiHatasi,
    karardan_kaydet,
)
from uclu_sinyal.tests.yardimci import SIMDI, kal_ok, karar_kur

UTC = timezone.utc
BASLANGIC = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)


def _kayitlar(n=10, gun_araligi=1):
    return [
        {
            "match_id": f"M{i:03d}",
            "kickoff": (BASLANGIC + timedelta(days=i * gun_araligi)).isoformat(),
            "veri_turu": "SENTETIK",
        }
        for i in range(n)
    ]


class DogrulamaTestleri(unittest.TestCase):
    def test_kronolojik_bol_rastgele_degil(self):
        kayitlar = _kayitlar(10)
        egitim, dogrulama, test = kronolojik_bol(kayitlar, (0.6, 0.2, 0.2))
        self.assertEqual((len(egitim), len(dogrulama), len(test)), (6, 2, 2))
        self.assertEqual([r["match_id"] for r in egitim], [f"M{i:03d}" for i in range(6)])
        self.assertEqual([r["match_id"] for r in dogrulama], ["M006", "M007"])
        self.assertEqual([r["match_id"] for r in test], ["M008", "M009"])
        # Girdi karıştırılsa da sonuç aynı kalır; rastgelelik yok.
        eg2, do2, te2 = kronolojik_bol(list(reversed(kayitlar)), (0.6, 0.2, 0.2))
        self.assertEqual(eg2, egitim)
        self.assertEqual(do2, dogrulama)
        self.assertEqual(te2, test)
        # Zaman sırası kesin: eğitim < doğrulama < test.
        self.assertLess(
            max(kickoff_zamani(r) for r in egitim),
            min(kickoff_zamani(r) for r in dogrulama),
        )
        self.assertLess(
            max(kickoff_zamani(r) for r in dogrulama),
            min(kickoff_zamani(r) for r in test),
        )
        # Kümeler ayrık.
        kimlikler = {r["match_id"] for r in egitim + dogrulama + test}
        self.assertEqual(len(kimlikler), 10)

    def test_ayni_kickoff_grubu_bolunmez(self):
        # Her gün 3 maç: aynı anda başlayan maçlar farklı kümeye bölünmemeli.
        kayitlar = []
        for gun in range(4):
            for j in range(3):
                kayitlar.append(
                    {
                        "match_id": f"G{gun}-{j}",
                        "kickoff": (BASLANGIC + timedelta(days=gun)).isoformat(),
                        "veri_turu": "SENTETIK",
                    }
                )
        egitim, dogrulama, test = kronolojik_bol(kayitlar, (0.6, 0.2, 0.2))
        self.assertEqual((len(egitim), len(dogrulama), len(test)), (6, 3, 3))
        def gunler(parca):
            return {kickoff_zamani(r).day for r in parca}
        self.assertEqual(len(gunler(egitim)), 2)
        self.assertEqual(len(gunler(dogrulama)), 1)
        self.assertEqual(len(gunler(test)), 1)
        self.assertTrue(gunler(egitim).isdisjoint(gunler(dogrulama)))
        self.assertTrue(gunler(egitim).isdisjoint(gunler(test)))
        self.assertTrue(gunler(dogrulama).isdisjoint(gunler(test)))
        # Aynı kickoff zamanı iki ayrı kümede olamaz.
        tum = {}
        for ad, parca in (("e", egitim), ("d", dogrulama), ("t", test)):
            for r in parca:
                tum.setdefault(r["kickoff"], set()).add(ad)
        self.assertTrue(all(len(v) == 1 for v in tum.values()))

    def test_yetersiz_ve_tek_gun_bolunemez(self):
        with self.assertRaises(VeriSizintisiHatasi):
            kronolojik_bol(_kayitlar(2), (0.6, 0.2, 0.2))
        ayni_gun = [{"match_id": f"A{i}", "kickoff": BASLANGIC.isoformat()} for i in range(6)]
        with self.assertRaises(VeriSizintisiHatasi):
            kronolojik_bol(ayni_gun, (0.6, 0.2, 0.2))
        iki_gun = _kayitlar(6, gun_araligi=0)
        for i, r in enumerate(iki_gun):
            r["kickoff"] = (BASLANGIC + timedelta(days=i // 3)).isoformat()
        with self.assertRaises(VeriSizintisiHatasi):
            kronolojik_bol(iki_gun, (0.6, 0.2, 0.2))
        with self.assertRaises(VeriSizintisiHatasi):
            kronolojik_bol([{"match_id": "X", "kickoff": "2025-01-01T12:00:00"}], (0.6, 0.2, 0.2))
        with self.assertRaises(ValueError):
            kronolojik_bol(_kayitlar(10), (0.5, 0.3, 0.3))
        with self.assertRaises(VeriSizintisiHatasi):
            kronolojik_bol(_kayitlar(4) + [_kayitlar(1)[0]], (0.6, 0.2, 0.2))

    def test_walk_forward_gelecegi_egitime_sizdirmaz(self):
        kayitlar = _kayitlar(5)
        cagrilar = []

        def callback(egitim, test_kaydi):
            t = kickoff_zamani(test_kaydi)
            assert all(kickoff_zamani(r) < t for r in egitim), "Gelecek eğitime sızdı"
            assert test_kaydi["match_id"] not in {r["match_id"] for r in egitim}
            cagrilar.append((len(egitim), test_kaydi["match_id"]))
            return {"tahmin": "HOME"}

        sonuclar = walk_forward(kayitlar, callback, min_egitim=2)
        self.assertEqual(cagrilar, [(2, "M002"), (3, "M003"), (4, "M004")])
        self.assertEqual(len(sonuclar), 3)
        for s in sonuclar:
            self.assertLess(s["egitim_son_kickoff"], s["kickoff"])
            self.assertEqual(s["tahmin"], {"tahmin": "HOME"})
            self.assertEqual(s["veri_turu"], "SENTETIK")

        # Aynı kickoff zamanlı kayıt eğitime alınmaz.
        ayni = _kayitlar(4)
        ayni[2]["kickoff"] = ayni[1]["kickoff"]  # M001 ve M002 aynı anda
        gorulen = []

        def callback2(egitim, test_kaydi):
            t = kickoff_zamani(test_kaydi)
            assert all(kickoff_zamani(r) < t for r in egitim)
            gorulen.append((test_kaydi["match_id"], [r["match_id"] for r in egitim]))
            return None

        walk_forward(ayni, callback2, min_egitim=1)
        sozluk = dict(gorulen)
        # M002 ile aynı anda oynanan M001, M002'nin eğitiminde olamaz.
        self.assertEqual(sozluk["M002"], ["M000"])
        self.assertEqual(sozluk["M003"], ["M000", "M001", "M002"])


class TahminDefteriTestleri(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.yol = Path(self.tmp.name) / "defter.jsonl"
        self.kickoff = BASLANGIC + timedelta(hours=3)
        self.kilit = BASLANGIC + timedelta(hours=1)

    def tearDown(self):
        self.tmp.cleanup()

    def _tahmin_ekle(self, defter, **kw):
        veri = dict(
            match_id="M1",
            market="MS_1X2",
            ev_sahibi="Ev",
            deplasman="Deplasman",
            kickoff=self.kickoff,
            locked_at=self.kilit,
            kullanilan_oran=2.10,
            oran_kaynagi="bet365",
            model_surumu="test-model-1.0.0",
            model_olasiligi={"HOME": 0.50, "DRAW": 0.25, "AWAY": 0.25},
            piyasa_olasiligi={"HOME": 0.48, "DRAW": 0.27, "AWAY": 0.25},
            tahmin_sonucu="HOME",
            ornek_mi=False,
            ek={"not": "test"},
        )
        veri.update(kw)
        return defter.tahmin_ekle(**veri)

    def test_tahmin_kilidi_ve_zorunlu_alanlar(self):
        defter = TahminDefteri(self.yol)
        kayit = self._tahmin_ekle(defter)
        self.assertEqual(kayit["seq"], 1)
        govde = kayit["govde"]
        for alan in (
            "match_id", "tahmin_tarihi", "tahmin_zamani", "baslama_zamani", "kullanilan_oran",
            "oran_kaynagi", "model_surumu", "model_olasiligi", "piyasa_olasiligi",
            "tahmin_sonucu", "gerceklesen_sonuc",
        ):
            self.assertIn(alan, govde)
        self.assertIsNone(govde["gerceklesen_sonuc"])
        self.assertEqual(govde["tahmin_tarihi"], self.kilit.date().isoformat())
        self.assertEqual(defter.dogrula(), 1)

        # Aynı maç/pazar için ikinci tahmin engellenir.
        with self.assertRaises(DefterHatasi):
            self._tahmin_ekle(defter)
        self.assertEqual(len(self.yol.read_text(encoding="utf-8").splitlines()), 1)

        # Maç başladıktan sonra veya tam başlama anında tahmin kilitlenemez.
        with self.assertRaises(TahminKilidiHatasi):
            self._tahmin_ekle(defter, match_id="M2", locked_at=self.kickoff)
        with self.assertRaises(TahminKilidiHatasi):
            self._tahmin_ekle(defter, match_id="M3", locked_at=self.kickoff + timedelta(minutes=1))
        with self.assertRaises(DefterHatasi):
            self._tahmin_ekle(defter, match_id="M4", locked_at=BASLANGIC.replace(tzinfo=None))
        with self.assertRaises(DefterHatasi):
            self._tahmin_ekle(defter, match_id="M5", locked_at=BASLANGIC, kickoff="gelecek")
        with self.assertRaises(DefterHatasi):
            self._tahmin_ekle(defter, match_id="M6", locked_at=BASLANGIC, kullanilan_oran=1.0)
        with self.assertRaises(DefterHatasi):
            self._tahmin_ekle(defter, match_id="M7", locked_at=BASLANGIC, oran_kaynagi="")
        with self.assertRaises(DefterHatasi):
            self._tahmin_ekle(
                defter, match_id="M8", locked_at=BASLANGIC,
                model_olasiligi={"HOME": 0.5, "DRAW": 0.5}, tahmin_sonucu="HOME",
            )
        # Başarısız denemeler deftere yazılmadı.
        self.assertEqual(len(self.yol.read_text(encoding="utf-8").splitlines()), 1)
        # Tahmin sonucu en yüksek olasılıklı sonuç olmalı.
        with self.assertRaises(DefterHatasi):
            self._tahmin_ekle(defter, match_id="M9", locked_at=BASLANGIC, tahmin_sonucu="DRAW")

    def test_mac_sonucu_eslestirme_ve_degistirilemez_kayit(self):
        defter = TahminDefteri(self.yol)
        pred = self._tahmin_ekle(defter)
        # Yanlış maç kimliği
        with self.assertRaises(SonucEslestirmeHatasi):
            defter.sonuc_ekle(
                match_id="YANLIS", market="MS_1X2", gerceklesen_sonuc="HOME",
                sonuc_zamani=self.kickoff + timedelta(hours=2),
            )
        # Yanlış sonuç adı
        with self.assertRaises(SonucEslestirmeHatasi):
            defter.sonuc_ekle(
                match_id="M1", market="MS_1X2", gerceklesen_sonuc="BERABERLIK",
                sonuc_zamani=self.kickoff + timedelta(hours=2),
            )
        # Maç başlamadan sonuç
        with self.assertRaises(SonucEslestirmeHatasi):
            defter.sonuc_ekle(
                match_id="M1", market="MS_1X2", gerceklesen_sonuc="HOME",
                sonuc_zamani=self.kickoff - timedelta(minutes=1),
            )
        sonuc = defter.sonuc_ekle(
            match_id="M1", market="MS_1X2", gerceklesen_sonuc="HOME",
            sonuc_zamani=self.kickoff + timedelta(hours=2),
        )
        self.assertEqual(sonuc["seq"], 2)
        self.assertEqual(sonuc["govde"]["tahmin_hash"], pred["hash"])
        self.assertEqual(sonuc["govde"]["gerceklesen_sonuc"], "HOME")
        # Tahmin kaydı yerinde duruyor ve değişmedi; sonuç ayrı kayıt.
        self.assertEqual(defter.tahminler()[0]["hash"], pred["hash"])
        self.assertEqual(defter.dogrula(), 2)
        with self.assertRaises(SonucEslestirmeHatasi):
            defter.sonuc_ekle(
                match_id="M1", market="MS_1X2", gerceklesen_sonuc="AWAY",
                sonuc_zamani=self.kickoff + timedelta(hours=3),
            )
        # Kalibrasyon köprüsü
        kal = defter.kalibrasyon_kayitlari("MS_1X2")
        self.assertEqual(len(kal), 1)
        self.assertEqual(kal[0]["actual"], "HOME")
        self.assertEqual(kal[0]["probabilities"], pred["govde"]["model_olasiligi"])
        self.assertEqual(kal[0]["odds"], 2.1)
        self.assertEqual(kal[0]["tahmin_hash"], pred["hash"])
        self.assertEqual(kal[0]["sonuc_hash"], sonuc["hash"])

    def test_hash_zinciri_kurcalamayi_yakalar(self):
        defter = TahminDefteri(self.yol)
        self._tahmin_ekle(defter, ornek_mi=True)
        defter.sonuc_ekle(
            match_id="M1", market="MS_1X2", gerceklesen_sonuc="DRAW",
            sonuc_zamani=self.kickoff + timedelta(hours=2),
        )
        self.assertEqual(defter.dogrula(), 2)
        # Örnek kayıtlar istenirse kalibrasyona girmez.
        self.assertEqual(defter.kalibrasyon_kayitlari("MS_1X2", ornek_dahil=False), [])
        self.assertEqual(len(defter.kalibrasyon_kayitlari("MS_1X2", ornek_dahil=True)), 1)

        metin = self.yol.read_text(encoding="utf-8")
        self.assertIn('"kullanilan_oran":2.1', metin)
        kurcalanmis = metin.replace('"kullanilan_oran":2.1', '"kullanilan_oran":9.9', 1)
        self.yol.write_text(kurcalanmis, encoding="utf-8")
        with self.assertRaises(DefterBozukHatasi):
            TahminDefteri(self.yol)
        with self.assertRaises(DefterBozukHatasi):
            defter.tahminler()

        # Sondaki satırı silmek baş özetiyle uyuşmazlık yaratır.
        self.yol.write_text("\n".join(metin.strip().splitlines()[:-1]) + "\n", encoding="utf-8")
        with self.assertRaises(DefterBozukHatasi):
            TahminDefteri(self.yol)
        # Baş özeti varken günlüğü tamamen silmek de yakalanır.
        self.yol.unlink()
        with self.assertRaises(DefterBozukHatasi):
            TahminDefteri(self.yol)

    def test_bos_defter_ve_satir_bozulmasi(self):
        defter = TahminDefteri(self.yol)
        self.assertEqual(defter.dogrula(), 0)
        self.assertEqual(defter.tahminler(), [])
        self.yol.write_text("{bozuk json\n", encoding="utf-8")
        with self.assertRaises(DefterBozukHatasi):
            TahminDefteri(self.yol)

    def test_karardan_kaydet_uc_algoritma_ve_bahis_yok_kaydi(self):
        p = {"HOME": 0.58, "DRAW": 0.27, "AWAY": 0.15}
        q = {"HOME": 0.55, "DRAW": 0.28, "AWAY": 0.17}
        r = {"HOME": 0.57, "DRAW": 0.275, "AWAY": 0.155}
        karar, _ = karar_kur(p, q, r, overround=1.01, kalibrasyon=kal_ok())
        self.assertEqual(karar.nihai_karar, "DEĞER_DOGRULANDI")
        # Motor sonucu sentetik olduğu için algoritma çıktılarını elle ekle.
        karar.oran888_algoritmalari = {
            "xgboost": {"HOME": 0.60, "DRAW": 0.25, "AWAY": 0.15},
            "random_forest": {"HOME": 0.57, "DRAW": 0.28, "AWAY": 0.15},
            "lojistik_regresyon": {"HOME": 0.57, "DRAW": 0.28, "AWAY": 0.15},
        }
        kayit = karardan_kaydet(defter := TahminDefteri(self.yol), karar, locked_at=SIMDI, ev_sahibi="Ev", deplasman="Dep")
        govde = kayit["govde"]
        self.assertEqual(defter.dogrula(), 1)
        self.assertEqual(govde["kullanilan_oran"], karar.secilen_firsat.islem_orani)
        self.assertEqual(govde["oran_kaynagi"], karar.secilen_firsat.kaynak)
        self.assertEqual(govde["tahmin_sonucu"], "HOME")
        self.assertEqual(govde["model_olasiligi"], p)
        self.assertEqual(govde["piyasa_olasiligi"], karar.bet365_olasiligi)
        ek = govde["ek"]
        self.assertEqual(set(ek["algoritma_tahminleri"]), {"xgboost", "random_forest", "lojistik_regresyon"})
        self.assertEqual(ek["uclu_sinyal_karari"], "DEĞER_DOGRULANDI")
        self.assertEqual(ek["ensemble_tahmini"], p)
        self.assertIn("model_bet365", ek["js_divergence"])
        self.assertEqual(ek["secilen_firsat"]["kaynak"], "bet365")
        self.assertFalse(govde["ornek_mi"])

        # Bahis seçimi olmayan karar da kaydedilir; kullanılan oran yoktur.
        karar_yok, _ = karar_kur(p, p, p, overround=1.05, kalibrasyon=kal_ok(), match_id="M2")
        self.assertEqual(karar_yok.nihai_karar, "SECIM_YOK")
        defter2 = TahminDefteri(Path(self.tmp.name) / "defter2.jsonl")
        kayit2 = karardan_kaydet(defter2, karar_yok, locked_at=SIMDI)
        g2 = kayit2["govde"]
        self.assertIsNone(g2["kullanilan_oran"])
        self.assertEqual(g2["oran_kaynagi"], "YOK")
        self.assertIsNone(g2["ek"]["secilen_firsat"])
        self.assertEqual(g2["ek"]["uclu_sinyal_karari"], "SECIM_YOK")
        self.assertEqual(defter2.dogrula(), 1)
        # Maç başladıktan sonra kilit reddedilir.
        with self.assertRaises(TahminKilidiHatasi):
            karardan_kaydet(
                defter2, karar_yok,
                locked_at=karar_yok.baslama_zamani + timedelta(minutes=1),
            )


if __name__ == "__main__":
    unittest.main()
