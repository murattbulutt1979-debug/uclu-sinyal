"""Oran888 bağımsız tahmin motoru.

Üç algoritma ayrı ayrı eğitilir ve ayrı ayrı kaydedilir:
- XGBoost (``xgboost.XGBClassifier``)
- Random Forest (``sklearn.ensemble.RandomForestClassifier``)
- Lojistik Regresyon (``sklearn.linear_model.LogisticRegression``)

Ensemble, üç modelin olasılıklarının ağırlıklı ortalamasıdır.
Herhangi bir eğitim verisi yoksa model eğitilmez; tahmin çağrısı
``mevcut=False`` ve ``MODEL_EGITILMEDI`` döndürür.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping, Sequence

from . import __version__
from .config import VARSAYILAN_AYARLAR, Ayarlar
from .ozellikler import FEATURE_NAMES, VeriYetersiz, ozellik_vektoru
from .pazar import (
    BAGIMSIZ_MODEL_PAZARLARI,
    CIFTE_SANS_PAZARLARI,
    cift_sans_uret,
    olasilik_dogrula,
    pazar_outcome_listesi,
)
from .tipler import MotorSonucu

ALGORITMALAR = ("xgboost", "random_forest", "lojistik_regresyon")
AGIRLIKLAR = {"xgboost": 0.40, "random_forest": 0.30, "lojistik_regresyon": 0.30}
MODEL_SURUMU = f"oran888-uclu-{__version__}"


class ModelBackendYok(RuntimeError):
    """Gerekli ML kütüphaneleri kurulu değil."""


def _kutuphaneleri_yukle() -> dict[str, Any]:
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer  # noqa: F401
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from xgboost import XGBClassifier
    except ImportError as exc:  # pragma: no cover - ortam bağımlılığı
        raise ModelBackendYok(
            "Bağımsız model için numpy, scikit-learn ve xgboost gerekir. "
            "uclu_sinyal/requirements.txt dosyasını kurun."
        ) from exc
    return {
        "np": np,
        "RandomForestClassifier": RandomForestClassifier,
        "LogisticRegression": LogisticRegression,
        "Pipeline": Pipeline,
        "StandardScaler": StandardScaler,
        "XGBClassifier": XGBClassifier,
    }


class BagimsizMotor:
    """Pazar bazında üç algoritmalı bağımsız tahmin motoru."""

    motor_adi = "oran888"

    def __init__(self, ayarlar: Ayarlar | None = None) -> None:
        self.ayarlar = ayarlar or VARSAYILAN_AYARLAR
        self.model_surumu = MODEL_SURUMU
        self._durum: dict[str, dict[str, Any]] = {}

    @property
    def egitilmis_pazarlar(self) -> tuple[str, ...]:
        return tuple(self._durum.keys())

    def _egitim_matrisi(self, records: Sequence[Mapping[str, Any]], market: str) -> tuple[Any, list[int]]:
        lib = _kutuphaneleri_yukle()
        np = lib["np"]
        outcomes = pazar_outcome_listesi(market)
        satirlar: list[list[float]] = []
        etiketler: list[int] = []
        gorulen: set[str] = set()
        for i, record in enumerate(records):
            match_id = str(record.get("match_id", ""))
            if not match_id:
                raise VeriYetersiz(f"Eğitim kaydı {i} için match_id yok")
            if match_id in gorulen:
                raise VeriYetersiz(f"Eğitim kaydında yinelenen match_id: {match_id}")
            gorulen.add(match_id)
            sonuclar = record.get("results")
            if not isinstance(sonuclar, Mapping) or market not in sonuclar:
                raise VeriYetersiz(f"Eğitim kaydı {match_id} için {market} sonucu yok")
            sonuc = sonuclar[market]
            if sonuc not in outcomes:
                raise VeriYetersiz(f"Eğitim kaydı {match_id} için geçersiz sonuç: {sonuc}")
            satirlar.append(ozellik_vektoru(record))
            etiketler.append(outcomes.index(sonuc))

        if len(satirlar) < int(self.ayarlar.min_model_egitim_ornek):
            raise VeriYetersiz(
                f"{market} için en az {self.ayarlar.min_model_egitim_ornek} eğitim kaydı gerekir; "
                f"gelen {len(satirlar)}"
            )
        for sinif, ad in enumerate(outcomes):
            if etiketler.count(sinif) < 2:
                raise VeriYetersiz(
                    f"{market}/{ad} sınıfı için en az 2 eğitim kaydı gerekir; "
                    f"gelen {etiketler.count(sinif)}"
                )
        X = np.asarray(satirlar, dtype=float)
        medyan = np.nanmedian(X, axis=0)
        medyan = np.nan_to_num(medyan, nan=0.0, posinf=0.0, neginf=0.0)
        return {"X": X, "y": etiketler, "medyan": medyan}, etiketler  # type: ignore[return-value]

    @staticmethod
    def _doldur(np: Any, X: Any, medyan: Any) -> Any:
        return np.where(np.isnan(X), medyan, X)

    @staticmethod
    def _siniflar(model: Any) -> list[int]:
        if hasattr(model, "classes_"):
            return [int(x) for x in model.classes_]
        son = model.steps[-1][1]  # Pipeline
        return [int(x) for x in son.classes_]

    @staticmethod
    def _hizala(model: Any, X: Any, sinif_sayisi: int) -> Any:
        proba = model.predict_proba(X)
        if proba.shape[0] == 0:
            raise RuntimeError("Boş tahmin matrisi")
        siniflar = BagimsizMotor._siniflar(model)
        sonuc = [[0.0] * sinif_sayisi for _ in range(proba.shape[0])]
        for j, sinif in enumerate(siniflar):
            sonuc[0][sinif] = float(proba[0][j])
        toplam = sum(sonuc[0])
        if toplam <= 0:
            raise RuntimeError("Model olasılık toplamı sıfır")
        return [x / toplam for x in sonuc[0]]

    def egit(self, records: Sequence[Mapping[str, Any]], market: str) -> dict[str, Any]:
        """Tek pazar için üç modeli kronolojik eğitim kümesi üzerinde eğitir.

        Bu fonksiyon veriyi bölmez; yalnızca verilen kayıtları kullanır.
        Bölme ve ileriye dönük doğrulama ``dogrulama`` modülündedir.
        """
        if market not in BAGIMSIZ_MODEL_PAZARLARI:
            raise ValueError(
                f"Bağımsız model yalnızca {BAGIMSIZ_MODEL_PAZARLARI} pazarlarını eğitir; "
                f"{market} türetilmiş pazardır"
            )
        lib = _kutuphaneleri_yukle()
        np = lib["np"]
        veri, y = self._egitim_matrisi(records, market)
        X = self._doldur(np, veri["X"], veri["medyan"])
        y_arr = np.asarray(y, dtype=int)
        outcomes = pazar_outcome_listesi(market)
        k = len(outcomes)
        rs = int(self.ayarlar.model_random_state)

        xgb = lib["XGBClassifier"](
            n_estimators=80,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob" if k > 2 else "binary:logistic",
            eval_metric="mlogloss" if k > 2 else "logloss",
            random_state=rs,
            n_jobs=1,
            verbosity=0,
            tree_method="hist",
        )
        rf = lib["RandomForestClassifier"](
            n_estimators=160,
            max_depth=7,
            min_samples_leaf=2,
            random_state=rs,
            n_jobs=1,
        )
        lr = lib["Pipeline"](
            [
                ("olcekle", lib["StandardScaler"]()),
                (
                    "model",
                    lib["LogisticRegression"](
                        max_iter=2000,
                        random_state=rs,
                    ),
                ),
            ]
        )

        xgb.fit(X, y_arr)
        rf.fit(X, y_arr)
        lr.fit(X, y_arr)

        self._durum[market] = {
            "modeller": {"xgboost": xgb, "random_forest": rf, "lojistik_regresyon": lr},
            "medyan": veri["medyan"],
            "outcomes": outcomes,
            "egitim_ornek": len(y),
            "model_surumu": self.model_surumu,
            "egitim_veri_turu": sorted({str(r.get("veri_turu", "BILINMIYOR")) for r in records}),
        }
        return {
            "market": market,
            "egitim_ornek": len(y),
            "sinif_dagilimi": {outcomes[i]: y.count(i) for i in range(k)},
            "algorithm": list(ALGORITMALAR),
            "model_surumu": self.model_surumu,
        }

    def egit_tum(self, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Sonucu bulunan tüm bağımsız pazarları eğitir; hataları raporlar."""
        rapor: dict[str, Any] = {}
        for market in BAGIMSIZ_MODEL_PAZARLARI:
            try:
                rapor[market] = {"basarili": True, **self.egit(records, market)}
            except (VeriYetersiz, ValueError) as exc:
                rapor[market] = {"basarili": False, "hata": str(exc)}
        return rapor

    def _bos_sonuc(self, match_id: str, market: str, neden: str, kickoff: datetime | None = None) -> MotorSonucu:
        outcomes = pazar_outcome_listesi(market)
        return MotorSonucu(
            motor=self.motor_adi,
            mevcut=False,
            match_id=match_id,
            market=market,
            outcomes=outcomes,
            neden=neden,
            kaynak="oran888_bagimsiz_model",
            dogrulandi=False,
            oran_gecerli=False,
            kickoff=kickoff,
            detay={"model_surumu": self.model_surumu},
        )

    def tahmin(self, record: Mapping[str, Any], market: str, simdi: datetime | None = None) -> MotorSonucu:
        """Tek maç ve pazar için bağımsız ensemble olasılığını üretir."""
        match_id = str(record.get("match_id", ""))
        kickoff = record.get("kickoff")
        if isinstance(kickoff, str):
            try:
                kickoff = datetime.fromisoformat(kickoff)
            except ValueError:
                kickoff = None
        if not match_id:
            return self._bos_sonuc(match_id, market, "MAC_KIMLIGI_YOK")

        if market in CIFTE_SANS_PAZARLARI:
            ms = self.tahmin(record, "MS_1X2", simdi=simdi)
            if not ms.mevcut:
                return self._bos_sonuc(match_id, market, f"MS_1X2_YOK:{ms.neden}", kickoff)
            tum = cift_sans_uret(ms.probabilities)
            probs = tum[market]
            olasilik_dogrula(market, probs)
            return MotorSonucu(
                motor=self.motor_adi,
                mevcut=True,
                match_id=match_id,
                market=market,
                outcomes=pazar_outcome_listesi(market),
                probabilities={k: float(v) for k, v in probs.items()},
                kaynak="oran888_bagimsiz_model",
                dogrulandi=True,
                oran_gecerli=False,
                kickoff=kickoff,
                detay={
                    "model_surumu": ms.detay.get("model_surumu", self.model_surumu),
                    "turetildi": "MS_1X2",
                    "algoritmalar": ms.detay.get("algoritmalar", {}),
                    "veri_turu": record.get("veri_turu", "BILINMIYOR"),
                },
            )

        if market not in self._durum:
            return self._bos_sonuc(match_id, market, "MODEL_EGITILMEDI", kickoff)

        durum = self._durum[market]
        try:
            vektor = ozellik_vektoru(record)
        except VeriYetersiz as exc:
            return self._bos_sonuc(match_id, market, f"VERI_YETERSIZ:{exc}", kickoff)

        lib = _kutuphaneleri_yukle()
        np = lib["np"]
        X = np.asarray([vektor], dtype=float)
        X = self._doldur(np, X, durum["medyan"])
        outcomes = durum["outcomes"]
        k = len(outcomes)

        algoritma_sonuclari: dict[str, dict[str, Any]] = {}
        for ad in ALGORITMALAR:
            try:
                probs = self._hizala(durum["modeller"][ad], X, k)
            except Exception as exc:  # model çıktısı bozuksa tahmin üretme
                return self._bos_sonuc(match_id, market, f"MODEL_HATASI:{ad}:{exc}", kickoff)
            olasilik_dogrula(market, dict(zip(outcomes, probs)))
            algoritma_sonuclari[ad] = {
                "outcomes": list(outcomes),
                "probabilities": {o: float(p) for o, p in zip(outcomes, probs)},
            }

        agirlik_toplami = sum(AGIRLIKLAR.values())
        ensemble: dict[str, float] = {}
        for o in outcomes:
            ensemble[o] = sum(
                AGIRLIKLAR[ad] * algoritma_sonuclari[ad]["probabilities"][o] for ad in ALGORITMALAR
            ) / agirlik_toplami
        olasilik_dogrula(market, ensemble)

        return MotorSonucu(
            motor=self.motor_adi,
            mevcut=True,
            match_id=match_id,
            market=market,
            outcomes=tuple(outcomes),
            probabilities=ensemble,
            kaynak="oran888_bagimsiz_model",
            dogrulandi=True,
            oran_gecerli=False,  # Fiyat bu motordan değil, piyasa motorlarından gelir.
            kickoff=kickoff,
            detay={
                "model_surumu": durum["model_surumu"],
                "egitim_ornek": durum["egitim_ornek"],
                "egitim_veri_turu": durum["egitim_veri_turu"],
                "agirliklar": dict(AGIRLIKLAR),
                "algoritmalar": algoritma_sonuclari,
                "ozellik_sayisi": len(FEATURE_NAMES),
                "veri_turu": record.get("veri_turu", "BILINMIYOR"),
            },
        )
