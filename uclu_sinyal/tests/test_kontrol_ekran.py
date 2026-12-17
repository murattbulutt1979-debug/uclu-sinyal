import time
import tracemalloc
import unittest

from uclu_sinyal.config import VARSAYILAN_AYARLAR
from uclu_sinyal.ekran import ALANLAR, karar_ekrani_html
from uclu_sinyal.karar import karar_uret
from uclu_sinyal.kelly import HesapDurumu
from uclu_sinyal.kontrol import claude_durumu, denetim_raporu, yerel_kontroller
from uclu_sinyal.matematik import guvenli_kl, jensen_shannon
from uclu_sinyal.tests.yardimci import (
    KICKOFF, SIMDI, bagimsiz_sonucu, kal_ok, karar_kur,
)

P = {"HOME": 0.58, "DRAW": 0.27, "AWAY": 0.15}
Q = {"HOME": 0.55, "DRAW": 0.28, "AWAY": 0.17}
R = {"HOME": 0.57, "DRAW": 0.275, "AWAY": 0.155}


class KontrolKatmaniTestleri(unittest.TestCase):
    def test_claude_entegrasyonu_yok_sahte_yorum_uretmez(self):
        durum = claude_durumu()
        self.assertEqual(durum["durum"], "CLAUDE_ENTEGRASYONU_YOK")
        self.assertFalse(durum["api_istemcisi"])
        self.assertFalse(durum["llm_yorumu_uretilir"])
        self.assertIn("yok", durum["neden"].lower())

    def test_gecerli_kararda_yerel_denetim_temiz(self):
        karar, sonuclar = karar_kur(P, Q, R, overround=1.01, kalibrasyon=kal_ok())
        self.assertEqual(karar.nihai_karar, "DEĞER_DOGRULANDI")
        rapor = denetim_raporu(sonuclar, karar=karar, hesap=HesapDurumu(1000.0))
        self.assertTrue(rapor["gecti"], rapor["bulgular"])
        self.assertEqual(rapor["hata_sayisi"], 0)
        self.assertEqual(rapor["claude"]["durum"], "CLAUDE_ENTEGRASYONU_YOK")
        self.assertEqual(rapor["yerel_denetim"], "DETERMINISTIK_KONTROL")

    def test_mantik_hatasi_ve_celiskili_sinyal_yakalanir(self):
        karar, sonuclar = karar_kur(P, Q, R, overround=1.01, kalibrasyon=kal_ok())
        # DEĞER_DOGRULANDI dışında Kelly sıfırdan büyük olamaz.
        karar.nihai_karar = "SECIM_YOK"
        bulgular = yerel_kontroller(sonuclar, karar=karar, hesap=HesapDurumu(1000.0))
        kodlar = {b.kod for b in bulgular if b.seviye == "HATA"}
        self.assertIn("MANTIK_HATASI", kodlar)

    def test_eksik_motor_yanlis_kaynak_ve_mac_uyusmazligi(self):
        bag = bagimsiz_sonucu(P, match_id="M1")
        # Eksik motor
        kodlar = {b.kod for b in yerel_kontroller([bag])}
        self.assertIn("EKSIK_MOTOR", kodlar)
        # Yanlış kaynak etiketi
        yanlis = bagimsiz_sonucu(Q, match_id="M1")
        yanlis.motor = "bet365"
        yanlis.kaynak = "bilyoner"
        kodlar2 = {b.kod for b in yerel_kontroller([bag, yanlis])}
        self.assertIn("YANLIS_KAYNAK", kodlar2)
        # Farklı maç kimliği
        farkli = bagimsiz_sonucu(Q, match_id="M2")
        farkli.motor = "bet365"
        kodlar3 = {b.kod for b in yerel_kontroller([bag, farkli])}
        self.assertIn("MAC_ESLESMEDI", kodlar3)


class KararEkraniTestleri(unittest.TestCase):
    def test_15_alan_ve_deger_dogrulandi_gorunumu(self):
        karar, _ = karar_kur(P, Q, R, overround=1.01, kalibrasyon=kal_ok())
        html = karar_ekrani_html([karar])
        self.assertEqual(len(ALANLAR), 15)
        for alan in ALANLAR:
            self.assertIn(alan, html)
            self.assertIn(f'data-label="{alan}"', html)
        self.assertIn("DEĞER_DOGRULANDI", html)
        self.assertIn("Test Ev - Test Deplasman", html)
        self.assertIn("MS_1X2", html)
        self.assertIn("D_KL", html)
        self.assertIn("en yüksek=", html)
        self.assertIn("1/4 Kelly", html)
        self.assertNotIn("ÖRNEK / SENTETİK VERİ — GERÇEK TAHMİN DEĞİLDİR", html)
        self.assertEqual(html.count('<td data-label="Maç adı"'), 1)

    def test_ornek_uyarisi_ve_bos_ekran(self):
        karar, _ = karar_kur(P, Q, R, overround=1.01, kalibrasyon=kal_ok())
        karar.ornek_mi = True
        html = karar_ekrani_html([karar])
        self.assertIn("ÖRNEK / SENTETİK VERİ — GERÇEK TAHMİN DEĞİLDİR", html)
        self.assertIn("ÖRNEK / SENTETİK", html)
        bos = karar_ekrani_html([])
        self.assertIn("GERÇEK VERİ YOK.", bos)
        self.assertNotIn("<table>", bos)
        self.assertIn("Tahmin veya bahis önerisi gösterilmiyor", bos)

    def test_html_kacis_xss_ve_harici_kaynak_yok(self):
        karar, _ = karar_kur(P, Q, R, overround=1.01, kalibrasyon=kal_ok())
        karar.mac_adi = '<script>alert("x")</script>'
        karar.neden = '<img src=x onerror=alert(1)>'
        html = karar_ekrani_html([karar])
        self.assertNotIn("<script>", html)
        self.assertNotIn('<img src=x', html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("&lt;img src=x", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("<link", html)

    def test_iphone_safari_uyumluluk_isaretleri(self):
        # Not: Bu test yalnızca HTML/CSS uyumluluk işaretlerini doğrular.
        # Gerçek iPhone/Safari cihaz testi bu ortamda yapılamaz.
        karar, _ = karar_kur(P, Q, R, overround=1.01, kalibrasyon=kal_ok())
        html = karar_ekrani_html([karar])
        self.assertIn('lang="tr"', html)
        self.assertIn('name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"', html)
        self.assertIn("-webkit-text-size-adjust:100%", html)
        self.assertIn("-webkit-overflow-scrolling:touch", html)
        self.assertIn("@media (max-width:760px)", html)
        self.assertIn('data-label="Maç adı"', html)
        self.assertIn("env(safe-area-inset-left)", html)
        self.assertIn("overflow-wrap:anywhere", html)
        self.assertNotIn("<script", html.lower())
        self.assertTrue(html.startswith("<!DOCTYPE html>"))

    def test_her_pazar_ayri_satir_olarak_rendered(self):
        k1, _ = karar_kur(P, Q, R, overround=1.01, kalibrasyon=kal_ok())
        k2, _ = karar_kur(P, Q, R, overround=1.01, kalibrasyon=kal_ok())
        k2.market = "KG"
        k2.mac_adi = "İkinci Pazar Maçı"
        html = karar_ekrani_html([k1, k2])
        self.assertEqual(html.count('<td data-label="Maç adı"'), 2)
        self.assertEqual(html.count('<td data-label="Nihai karar"'), 2)
        self.assertEqual(html.count("<thead><tr>"), 1)
        self.assertIn("MS_1X2", html)
        self.assertIn("KG", html)
        self.assertIn("Pazar: Karşılıklı Gol Var/Yok", html)


class PerformansBellekTestleri(unittest.TestCase):
    def test_matematik_ve_karar_dongusu_hizli_ve_sinirli_bellek(self):
        karar, sonuclar = karar_kur(P, Q, R, overround=1.01, kalibrasyon=kal_ok())
        self.assertEqual(karar.nihai_karar, "DEĞER_DOGRULANDI")
        p = [0.5, 0.3, 0.2]
        q = [0.45, 0.35, 0.2]
        tracemalloc.start()
        basla = time.perf_counter()
        son_karar = None
        for _ in range(2000):
            guvenli_kl(p, q)
            jensen_shannon(p, q)
        for _ in range(300):
            son_karar = karar_uret(
                sonuclar, kalibrasyon=kal_ok(), hesap=HesapDurumu(1000.0),
                simdi=SIMDI, ayarlar=VARSAYILAN_AYARLAR, mac_adi="Performans",
                ornek_mi=False,
            )
        sure = time.perf_counter() - basla
        _, pik = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertIsNotNone(son_karar)
        self.assertEqual(son_karar.nihai_karar, "DEĞER_DOGRULANDI")
        # Geniş eşikler: yavaş paylaşımlı ortamlarda gereksiz kırılganlık olmasın.
        self.assertLess(sure, 5.0, f"Performans testi çok yavaş: {sure:.3f}s")
        self.assertLess(pik, 20 * 1024 * 1024, f"Bellek zirvesi çok yüksek: {pik} bayt")


if __name__ == "__main__":
    unittest.main()
