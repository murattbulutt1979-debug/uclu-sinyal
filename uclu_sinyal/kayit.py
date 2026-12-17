"""Değiştirilemez (ekleme-only, hash zincirli) tahmin ve sonuç defteri.

Tahminler maç başlamadan önce kilitlenir. Maç başladıktan sonra yeni tahmin
eklenemez. Sonuçlar tahmin kaydını değiştirmez; ayrı bir ``sonuc`` kaydı
olarak eklenir. Her kayıt önceki kaydın hash'ini ve kendi gövdesinin
hash'ini taşır. Elle yapılan her değişiklik doğrulamada tespit edilir.

Not: Hash zinciri değiştirmeyi görünür kılar; dosya sistemine tam yazma
koruması sağlamaz. Üretimde dosya izinleri ve harici yedek de kullanılmalıdır.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from . import __version__
from .pazar import olasilik_dogrula, pazar_dogrula, pazar_outcome_listesi

GENESIS = "0" * 64


class DefterHatasi(Exception):
    """Defterle ilgili genel hata."""


class TahminKilidiHatasi(DefterHatasi):
    """Maç başladıktan sonra veya geçersiz zamanda tahmin denemesi."""


class DefterBozukHatasi(DefterHatasi):
    """Hash zinciri veya kayıt bütünlüğü bozuk."""


class SonucEslestirmeHatasi(DefterHatasi):
    """Sonuç, kayıtlı tahminle eşleşmiyor."""


def _kanonik(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash(onceki_hash: str, govde: Mapping[str, Any]) -> str:
    return hashlib.sha256((onceki_hash + "|" + _kanonik(govde)).encode("utf-8")).hexdigest()


def _dt(deger: Any, ad: str) -> datetime:
    if isinstance(deger, datetime):
        dt = deger
    elif isinstance(deger, str) and deger.strip():
        try:
            dt = datetime.fromisoformat(deger.replace("Z", "+00:00"))
        except ValueError as exc:
            raise DefterHatasi(f"{ad} geçersiz ISO zaman: {deger!r}") from exc
    else:
        raise DefterHatasi(f"{ad} zaman damgası zorunlu")
    if dt.tzinfo is None:
        raise DefterHatasi(f"{ad} saat dilimli olmalı")
    return dt.astimezone(timezone.utc)


class TahminDefteri:
    """JSONL tabanlı, ekleme-only tahmin defteri."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        # Baş özeti (head) dosyası, sondaki kayıtların silinmesini de görünür kılar.
        self.head_path = self.path.with_name(self.path.name + ".head")
        if self.path.exists() or self.head_path.exists():
            self.dogrula()

    def _oku(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        kayitlar: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for satir_no, satir in enumerate(fh, start=1):
                satir = satir.strip()
                if not satir:
                    continue
                try:
                    kayit = json.loads(satir)
                except json.JSONDecodeError as exc:
                    raise DefterBozukHatasi(f"Satır {satir_no} geçerli JSON değil") from exc
                if not isinstance(kayit, dict) or not {"seq", "onceki_hash", "govde", "hash"} <= set(kayit):
                    raise DefterBozukHatasi(f"Satır {satir_no} kayıt şeması bozuk")
                kayitlar.append(kayit)
        return kayitlar

    def dogrula(self) -> int:
        """Hash zincirini ve baş özetini doğrular; bozuksa hata yükseltir."""
        if self.head_path.exists() and not self.path.exists():
            raise DefterBozukHatasi("Defter günlüğü silinmiş; baş özeti duruyor")
        onceki = GENESIS
        kayitlar = self._oku()
        for beklenen_seq, kayit in enumerate(kayitlar, start=1):
            if kayit["seq"] != beklenen_seq:
                raise DefterBozukHatasi(
                    f"Sıra numarası kopuk: beklenen {beklenen_seq}, gelen {kayit['seq']}"
                )
            if kayit["onceki_hash"] != onceki:
                raise DefterBozukHatasi(f"Satır {beklenen_seq}: önceki_hash uyuşmuyor")
            govde = kayit["govde"]
            if not isinstance(govde, dict):
                raise DefterBozukHatasi(f"Satır {beklenen_seq}: gövde sözlük değil")
            beklenen_hash = _hash(onceki, govde)
            if kayit["hash"] != beklenen_hash:
                raise DefterBozukHatasi(f"Satır {beklenen_seq}: hash uyuşmuyor (kayıt değiştirilmiş)")
            onceki = beklenen_hash
        if kayitlar:
            if not self.head_path.exists():
                raise DefterBozukHatasi("Baş özeti dosyası eksik; defter bütünlüğü doğrulanamaz")
            try:
                bas = json.loads(self.head_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                raise DefterBozukHatasi("Baş özeti okunamadı") from exc
            if bas.get("seq") != len(kayitlar) or bas.get("hash") != onceki:
                raise DefterBozukHatasi(
                    "Baş özeti güncel değil: sonda kayıt silinmiş veya değiştirilmiş olabilir"
                )
        elif self.head_path.exists():
            raise DefterBozukHatasi("Boş defter için baş özeti var")
        return len(kayitlar)

    def kayitlar(self) -> list[dict[str, Any]]:
        self.dogrula()
        return self._oku()

    def _ekle(self, tur: str, veri: dict[str, Any]) -> dict[str, Any]:
        self.dogrula()
        mevcut = self._oku()
        seq = len(mevcut) + 1
        onceki = mevcut[-1]["hash"] if mevcut else GENESIS
        govde = {"tur": tur, **veri}
        kayit = {
            "seq": seq,
            "onceki_hash": onceki,
            "govde": govde,
            "hash": _hash(onceki, govde),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(_kanonik(kayit) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        # Baş özeti, sondaki kayıt silinmesini tespit etmek içindir.
        with self.head_path.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"seq": seq, "hash": kayit["hash"]}, ensure_ascii=False))
            fh.flush()
            os.fsync(fh.fileno())
        return kayit

    def tahminler(self) -> list[dict[str, Any]]:
        return [k for k in self.kayitlar() if k["govde"].get("tur") == "tahmin"]

    def sonuclar(self) -> list[dict[str, Any]]:
        return [k for k in self.kayitlar() if k["govde"].get("tur") == "sonuc"]

    def tahmin_ekle(
        self,
        *,
        match_id: str,
        market: str,
        ev_sahibi: str,
        deplasman: str,
        kickoff: datetime | str,
        locked_at: datetime | str,
        kullanilan_oran: float | None,
        oran_kaynagi: str,
        model_surumu: str,
        model_olasiligi: Mapping[str, float],
        tahmin_sonucu: str,
        piyasa_olasiligi: Mapping[str, float] | None = None,
        ornek_mi: bool = False,
        ek: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Tahmini maç başlamadan önce kilitler ve deftere ekler."""
        if not str(match_id).strip():
            raise DefterHatasi("match_id zorunlu")
        pazar_dogrula(market, pazar_outcome_listesi(market))
        kickoff_dt = _dt(kickoff, "baslama_zamani")
        kilit_dt = _dt(locked_at, "tahmin_zamani")
        if kilit_dt >= kickoff_dt:
            raise TahminKilidiHatasi(
                f"Tahmin kilidi maç başladıktan sonra yapılamaz: {match_id}/{market}"
            )
        try:
            model_probs = {o: float(model_olasiligi[o]) for o in pazar_outcome_listesi(market)}
            olasilik_dogrula(market, model_probs)
        except (KeyError, TypeError, ValueError) as exc:
            raise DefterHatasi(f"model_olasiligi geçersiz: {exc}") from exc
        if tahmin_sonucu not in pazar_outcome_listesi(market):
            raise DefterHatasi(f"Geçersiz tahmin sonucu: {tahmin_sonucu}")
        en_yuksek = max(
            pazar_outcome_listesi(market),
            key=lambda o: (model_probs[o], -pazar_outcome_listesi(market).index(o)),
        )
        if tahmin_sonucu != en_yuksek:
            raise DefterHatasi(
                f"tahmin_sonucu en yüksek olasılıklı sonuç olmalı: beklenen {en_yuksek}, gelen {tahmin_sonucu}"
            )
        piyasa_probs: dict[str, float] | None = None
        if piyasa_olasiligi is not None:
            try:
                piyasa_probs = {o: float(piyasa_olasiligi[o]) for o in pazar_outcome_listesi(market)}
                olasilik_dogrula(market, piyasa_probs)
            except (KeyError, TypeError, ValueError) as exc:
                raise DefterHatasi(f"piyasa_olasiligi geçersiz: {exc}") from exc
        if kullanilan_oran is None:
            oran: float | None = None
            if str(oran_kaynagi).strip() != "YOK":
                raise DefterHatasi("Oran yoksa oran kaynağı 'YOK' olmalı")
        else:
            oran = float(kullanilan_oran)
            if not (oran > 1.0) or oran != oran:
                raise DefterHatasi("Kullanılan ondalık oran 1'den büyük sonlu sayı olmalı")
            if not str(oran_kaynagi).strip():
                raise DefterHatasi("Oran kaynağı zorunlu")
        if not str(model_surumu).strip():
            raise DefterHatasi("Model sürümü zorunlu")

        mevcut_tahminler = self.tahminler()
        for k in mevcut_tahminler:
            g = k["govde"]
            if g.get("match_id") == str(match_id) and g.get("market") == market:
                raise DefterHatasi(
                    f"Bu maç ve pazar için zaten kilitli tahmin var: {match_id}/{market}"
                )

        veri = {
            "match_id": str(match_id),
            "market": market,
            "ev_sahibi": str(ev_sahibi),
            "deplasman": str(deplasman),
            "tahmin_tarihi": kilit_dt.date().isoformat(),
            "tahmin_zamani": kilit_dt.isoformat(),
            "baslama_zamani": kickoff_dt.isoformat(),
            "kullanilan_oran": oran,
            "oran_kaynagi": str(oran_kaynagi),
            "model_surumu": str(model_surumu),
            "model_olasiligi": model_probs,
            "piyasa_olasiligi": piyasa_probs,
            "tahmin_sonucu": tahmin_sonucu,
            "gerceklesen_sonuc": None,
            "piyasa": market,
            "ornek_mi": bool(ornek_mi),
            "ek": dict(ek or {}),
        }
        return self._ekle("tahmin", veri)

    def sonuc_ekle(
        self,
        *,
        match_id: str,
        market: str,
        gerceklesen_sonuc: str,
        sonuc_zamani: datetime | str,
        ek: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Maç sonucunu ilgili kilitli tahmine bağlayan yeni kayıt ekler."""
        if gerceklesen_sonuc not in pazar_outcome_listesi(market):
            raise SonucEslestirmeHatasi(f"Geçersiz gerçekleşen sonuç: {gerceklesen_sonuc}")
        zaman = _dt(sonuc_zamani, "sonuc_zamani")
        tahmin = None
        mevcut_tahminler = self.tahminler()
        for k in mevcut_tahminler:
            g = k["govde"]
            if g.get("match_id") == str(match_id) and g.get("market") == market:
                tahmin = k
                break
        if tahmin is None:
            raise SonucEslestirmeHatasi(
                f"Bu maç ve pazar için tahmin yok: {match_id}/{market}"
            )
        if zaman < _dt(tahmin["govde"]["baslama_zamani"], "baslama_zamani"):
            raise SonucEslestirmeHatasi("Sonuç zamanı maç başlama zamanından önce olamaz")
        for k in self.sonuclar():
            g = k["govde"]
            if g.get("match_id") == str(match_id) and g.get("market") == market:
                raise SonucEslestirmeHatasi(
                    f"Bu maç ve pazar için sonuç zaten kayıtlı: {match_id}/{market}"
                )
        veri = {
            "match_id": str(match_id),
            "market": market,
            "gerceklesen_sonuc": gerceklesen_sonuc,
            "sonuc_zamani": zaman.isoformat(),
            "tahmin_hash": tahmin["hash"],
            "tahmin_tahmini": tahmin["govde"]["tahmin_sonucu"],
            "tahmin_zamani": tahmin["govde"]["tahmin_zamani"],
            "model_surumu": tahmin["govde"]["model_surumu"],
            "model_olasiligi": tahmin["govde"]["model_olasiligi"],
            "ornek_mi": tahmin["govde"].get("ornek_mi", False),
            "ek": dict(ek or {}),
        }
        return self._ekle("sonuc", veri)

    def kalibrasyon_kayitlari(self, market: str, *, ornek_dahil: bool = True) -> list[dict[str, Any]]:
        """Tahmin ve sonuç kayıtlarını kalibrasyon girdisine dönüştürür."""
        pazar_outcome_listesi(market)
        sonuc_haritasi: dict[str, tuple[dict[str, Any], str]] = {}
        for k in self.sonuclar():
            g = k["govde"]
            if g.get("market") == market:
                sonuc_haritasi[g["match_id"]] = (g, k["hash"])
        cikti: list[dict[str, Any]] = []
        for k in self.tahminler():
            g = k["govde"]
            if g.get("market") != market:
                continue
            eslesme = sonuc_haritasi.get(g["match_id"])
            if eslesme is None:
                continue
            s, sonuc_hash = eslesme
            if not ornek_dahil and (g.get("ornek_mi") or s.get("ornek_mi")):
                continue
            cikti.append(
                {
                    "match_id": g["match_id"],
                    "probabilities": dict(g["model_olasiligi"]),
                    "actual": s["gerceklesen_sonuc"],
                    "odds": g["kullanilan_oran"],
                    "model_surumu": g["model_surumu"],
                    "tahmin_zamani": g["tahmin_zamani"],
                    "baslama_zamani": g["baslama_zamani"],
                    "ornek_mi": bool(g.get("ornek_mi", False)),
                    "tahmin_hash": k["hash"],
                    "sonuc_hash": sonuc_hash,
                }
            )
        return cikti


def karardan_kaydet(
    defter: TahminDefteri,
    karar: Any,
    *,
    locked_at: datetime | str,
    ev_sahibi: str = "",
    deplasman: str = "",
) -> dict[str, Any]:
    """Nihai kararı (bahis olsa da olmasa da) denetim defterine kilitler.

    Karar ``NihaiKarar`` nesnesidir. Bahis seçilmediyse kullanılan oran yoktur
    ve kayıt bunu açıkça ``None`` / ``YOK`` olarak saklar. Üç algoritmanın
    ayrı tahminleri, ensemble, KL/JS ve karar gerekçesi ``ek`` alanına yazılır.
    """
    if karar.baslama_zamani is None:
        raise DefterHatasi("Kararda başlama zamanı yok; tahmin kilitlenemez")
    model_probs = karar.ensemble_tahmini
    if not model_probs:
        raise DefterHatasi("Kararda model olasılığı yok; tahmin kaydedilemez")
    market = karar.market
    outcomes = pazar_outcome_listesi(market)
    if set(model_probs.keys()) != set(outcomes):
        raise DefterHatasi("Model olasılıkları pazar sonuçlarıyla uyuşmuyor")
    tahmin_sonucu = max(outcomes, key=lambda o: (float(model_probs[o]), -outcomes.index(o)))

    f = karar.secilen_firsat
    kullanilan_oran: float | None = None
    oran_kaynagi = "YOK"
    secilen_ozet: dict[str, Any] | None = None
    if f is not None:
        oran_kaynagi = str(f.kaynak)
        if f.islem_orani is not None:
            kullanilan_oran = float(f.islem_orani)
        elif isinstance(f.detay, dict) and f.detay.get("ask"):
            # Polymarket için brüt ondalık karşılık; maliyetler ek bilgide.
            kullanilan_oran = 1.0 / float(f.detay["ask"])
        secilen_ozet = {
            "kaynak": f.kaynak,
            "outcome": f.outcome,
            "model_olasiligi": f.model_olasiligi,
            "piyasa_olasiligi": f.piyasa_olasiligi,
            "avantaj": f.avantaj,
            "ev": f.ev,
            "win_profit_per_unit": f.win_profit_per_unit,
            "loss_per_unit": f.loss_per_unit,
            "detay": f.detay,
        }

    ek = {
        "paket": "oran888-uclu-sinyal",
        "uclu_sinyal_karari": karar.nihai_karar,
        "uclu_sinyal_durumu": karar.durum,
        "neden": karar.neden,
        "majority_signal": karar.majority_signal,
        "algoritma_tahminleri": karar.oran888_algoritmalari,
        "ensemble_tahmini": dict(karar.ensemble_tahmini) if karar.ensemble_tahmini else None,
        "kl_divergence": karar.kl_divergence,
        "js_divergence": karar.js_divergence,
        "en_yuksek_ev": karar.en_yuksek_ev,
        "tahmini_avantaj": karar.tahmini_avantaj,
        "kalibrasyon_durumu": karar.kalibrasyon_durumu,
        "kalibrasyon_orneklem": karar.orneklem_sayisi,
        "kelly_onerisi": karar.kelly_onerisi,
        "kelly_bilgisi": karar.kelly_bilgisi,
        "risk_seviyesi": karar.risk_seviyesi,
        "secilen_firsat": secilen_ozet,
    }
    return defter.tahmin_ekle(
        match_id=karar.match_id,
        market=market,
        ev_sahibi=ev_sahibi or karar.mac_adi,
        deplasman=deplasman,
        kickoff=karar.baslama_zamani,
        locked_at=locked_at,
        kullanilan_oran=kullanilan_oran,
        oran_kaynagi=oran_kaynagi,
        model_surumu=f"oran888-uclu-{__version__}",
        model_olasiligi=model_probs,
        piyasa_olasiligi=karar.bet365_olasiligi or karar.polymarket_olasiligi,
        tahmin_sonucu=tahmin_sonucu,
        ornek_mi=bool(karar.ornek_mi),
        ek=ek,
    )
