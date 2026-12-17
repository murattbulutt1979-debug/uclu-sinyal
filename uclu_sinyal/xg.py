"""Şut mesafesi ve açısına dayalı beklenen gol (xG) hesabı.

Gerçek şut kaydı şu yollardan biriyle gelir:

- ``xg`` (0-1): sağlayıcıdan gelen gerçek xG varsa aynen kullanılır.
- ``mesafe_m`` (veya ``distance_m``) ve ``aci_derece`` (veya ``angle_deg``).
- ``x_m`` (kale çizgisine dik uzaklık) ve ``y_m`` (kale merkezinden yanal
  sapma): açı ve mesafe bu iki koordinattan hesaplanır.

Varsayılan katsayılar başlangıç değerleridir ve gerçek şut verisiyle
kalibre edilmemiştir. Gerçek veri geldiğinde ``XGModeli.egit`` ile gol/şut
etiketlerinden yeniden eğitilmelidir. Bu modül ağdan veri çekmez.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

KALE_GENISLIGI_M = 7.32
TAKIMLAR = ("HOME", "AWAY")


class XGVeriHatasi(ValueError):
    """Şut kaydı eksik veya geçersiz."""


@dataclass(frozen=True)
class XGModeli:
    """Lojistik xG modeli: logit = kesisim - mesafe_katsayisi*d + aci_log_katsayisi*ln(aci_rad).

    ``kalibre=False`` ise katsayılar gerçek veriyle eğitilmemiş başlangıç
    değerleridir. ``egit`` sınıf metodu bu katsayıları gol etiketli gerçek
    şutlardan yeniden hesaplar.
    """

    kesisim: float = 0.656
    mesafe_katsayisi: float = 0.038
    aci_log_katsayisi: float = 2.44
    kalibre: bool = False
    egitim_ornek: int = 0

    def sut_xg(self, mesafe_m: float, aci_derece: float) -> float:
        mesafe = _sonlu(mesafe_m, "mesafe_m")
        aci = _sonlu(aci_derece, "aci_derece")
        if mesafe <= 0.0:
            raise XGVeriHatasi("Şut mesafesi sıfırdan büyük olmalı")
        if not 0.0 < aci < 180.0:
            raise XGVeriHatasi("Şut açısı 0 ile 180 derece arasında olmalı")
        z = (
            self.kesisim
            - self.mesafe_katsayisi * mesafe
            + self.aci_log_katsayisi * math.log(math.radians(aci))
        )
        return _sigmoid(z)

    def sut_kaydindan_xg(self, shot: Mapping[str, Any]) -> float:
        """Tek şut kaydından xG üretir; ``xg`` alanı varsa onu kullanır."""
        if not isinstance(shot, Mapping):
            raise XGVeriHatasi("Şut kaydı sözlük olmalı")
        if shot.get("xg") is not None:
            xg = _sonlu(shot.get("xg"), "xg")
            if not 0.0 <= xg <= 1.0:
                raise XGVeriHatasi("xg 0 ile 1 arasında olmalı")
            return xg
        mesafe, aci = sut_geometrisi(shot)
        return self.sut_xg(mesafe, aci)

    @classmethod
    def egit(
        cls,
        shots: Sequence[Mapping[str, Any]],
        *,
        min_ornek: int = 30,
        maksimum_adim: int = 60,
        tolerans: float = 1e-9,
        ridge: float = 1e-4,
    ) -> "XGModeli":
        """Gol etiketli gerçek şutlardan katsayıları maksimum olabilirlikle eğitir.

        Her kayıt ``sut_geometrisi`` alanlarını ve ``gol`` (0/1 veya bool)
        alanını taşımalıdır. Yalnızca ``xg`` alanı olan kayıtlar eğitimde
        kullanılamaz. Yeterli örnek yoksa veya iki sınıf da yoksa hata verir.
        """
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - ortam bağımlılığı
            raise XGVeriHatasi("XG eğitimi için numpy gerekir") from exc

        if len(shots) < int(min_ornek):
            raise XGVeriHatasi(
                f"XG eğitimi için en az {min_ornek} gol etiketli şut gerekir; gelen {len(shots)}"
            )
        satirlar: list[list[float]] = []
        etiketler: list[float] = []
        for i, shot in enumerate(shots):
            if not isinstance(shot, Mapping):
                raise XGVeriHatasi(f"Eğitim şutu {i} sözlük değil")
            if "gol" not in shot:
                raise XGVeriHatasi(f"Eğitim şutu {i} için 'gol' etiketi yok")
            ham_gol = shot.get("gol")
            if not isinstance(ham_gol, (bool, int, float)) or float(ham_gol) not in (0.0, 1.0):
                raise XGVeriHatasi(f"Eğitim şutu {i} için 'gol' 0/1 olmalı")
            mesafe, aci = sut_geometrisi(shot)
            satirlar.append([1.0, -mesafe, math.log(math.radians(aci))])
            etiketler.append(float(ham_gol))

        y = np.asarray(etiketler, dtype=float)
        if y.min() == y.max():
            raise XGVeriHatasi("XG eğitimi için hem gol hem gol değil şutu gerekir")
        X = np.asarray(satirlar, dtype=float)
        beta = np.zeros(3, dtype=float)
        ceza = np.eye(3, dtype=float) * float(ridge)
        ceza[0, 0] = 0.0
        for _ in range(int(maksimum_adim)):
            p = 1.0 / (1.0 + np.exp(-(X @ beta)))
            agirlik = np.clip(p * (1.0 - p), 1e-9, None)
            H = X.T @ (X * agirlik[:, None]) + ceza
            g = X.T @ (y - p) - ceza @ beta
            try:
                adim = np.linalg.solve(H, g)
            except np.linalg.LinAlgError as exc:  # pragma: no cover - tekil matris
                raise XGVeriHatasi("XG eğitimi sayısal olarak çözülemedi") from exc
            beta = beta + adim
            if float(np.max(np.abs(adim))) < float(tolerans):
                break
        return cls(
            kesisim=float(beta[0]),
            mesafe_katsayisi=float(beta[1]),
            aci_log_katsayisi=float(beta[2]),
            kalibre=True,
            egitim_ornek=len(shots),
        )


VARSAYILAN_XG_MODELI = XGModeli()


def sut_xg(mesafe_m: float, aci_derece: float, model: XGModeli | None = None) -> float:
    """Varsayılan (veya verilen) xG modeliyle tek şutun xG değerini hesaplar."""
    return (model or VARSAYILAN_XG_MODELI).sut_xg(mesafe_m, aci_derece)


def _sonlu(deger: Any, ad: str) -> float:
    try:
        x = float(deger)
    except (TypeError, ValueError) as exc:
        raise XGVeriHatasi(f"{ad} sayı değil") from exc
    if not math.isfinite(x):
        raise XGVeriHatasi(f"{ad} sonlu değil")
    return x


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def sut_acisi(mesafe_m: float, yan_m: float, kale_genisligi_m: float = KALE_GENISLIGI_M) -> float:
    """Kale çizgisine dik uzaklık ve yanal sapmadan şut açısını (derece) verir.

    Kale direkleri kale merkezine göre ±kale_genisligi/2 noktalarındadır.
    Şut (mesafe_m, yan_m) noktasından iki direğe giden ışınlar arasındaki
    açı hesaplanır; şut kale çizgisine ne kadar yakın ve merkeze ne kadar
    yakınsa açı o kadar büyük olur.
    """
    x = _sonlu(mesafe_m, "mesafe_m")
    y = _sonlu(yan_m, "yan_m")
    g = _sonlu(kale_genisligi_m, "kale_genisligi_m")
    if x <= 0.0:
        raise XGVeriHatasi("Şut mesafesi sıfırdan büyük olmalı")
    if g <= 0.0:
        raise XGVeriHatasi("Kale genişliği sıfırdan büyük olmalı")
    yarim = g / 2.0
    capraz = g * x
    ic_carpim = x * x + y * y - yarim * yarim
    return math.degrees(math.atan2(capraz, ic_carpim))


def sut_geometrisi(shot: Mapping[str, Any]) -> tuple[float, float]:
    """Şut kaydından (mesafe_m, aci_derece) çıkarır."""
    if not isinstance(shot, Mapping):
        raise XGVeriHatasi("Şut kaydı sözlük olmalı")
    mesafe_ham = shot.get("mesafe_m", shot.get("distance_m"))
    aci_ham = shot.get("aci_derece", shot.get("angle_deg"))
    if mesafe_ham is not None and aci_ham is not None:
        mesafe = _sonlu(mesafe_ham, "mesafe_m")
        aci = _sonlu(aci_ham, "aci_derece")
        if mesafe <= 0.0:
            raise XGVeriHatasi("Şut mesafesi sıfırdan büyük olmalı")
        if not 0.0 < aci < 180.0:
            raise XGVeriHatasi("Şut açısı 0 ile 180 derece arasında olmalı")
        return mesafe, aci
    x_ham = shot.get("x_m", shot.get("x"))
    y_ham = shot.get("y_m", shot.get("y"))
    if x_ham is not None and y_ham is not None:
        x = _sonlu(x_ham, "x_m")
        y = _sonlu(y_ham, "y_m")
        aci = sut_acisi(x, y)
        return x, aci
    raise XGVeriHatasi(
        "Şut kaydında xg, (mesafe_m ve aci_derece) veya (x_m ve y_m) alanlarından biri gerekli"
    )


def _takim(shot: Mapping[str, Any]) -> str:
    ham = shot.get("takim", shot.get("team"))
    if ham is None:
        raise XGVeriHatasi("Şut kaydında takim/team yok")
    takim = str(ham).strip().upper()
    eslesme = {"EV": "HOME", "EVSAHIBI": "HOME", "DEPLASMAN": "AWAY", "DEP": "AWAY"}
    takim = eslesme.get(takim, takim)
    if takim not in TAKIMLAR:
        raise XGVeriHatasi(f"Şut takımı HOME veya AWAY olmalı; gelen {ham!r}")
    return takim


def mac_xg_ozeti(
    shots: Sequence[Mapping[str, Any]],
    model: XGModeli | None = None,
) -> dict[str, Any]:
    """Bir maçın şut listesinden takım bazlı xG ve xGA toplamlarını üretir."""
    if not isinstance(shots, Sequence) or isinstance(shots, (str, bytes)) or not shots:
        raise XGVeriHatasi("Şut listesi boş olamaz")
    xg_model = model or VARSAYILAN_XG_MODELI
    toplam = {"HOME": 0.0, "AWAY": 0.0}
    sayi = {"HOME": 0, "AWAY": 0}
    detay: list[dict[str, Any]] = []
    for i, shot in enumerate(shots):
        takim = _takim(shot)
        if shot.get("xg") is not None:
            xg = xg_model.sut_kaydindan_xg(shot)
            mesafe, aci = None, None
        else:
            mesafe, aci = sut_geometrisi(shot)
            xg = xg_model.sut_xg(mesafe, aci)
        if not 0.0 <= xg <= 1.0:
            raise XGVeriHatasi("Hesaplanan xG 0 ile 1 dışında")
        toplam[takim] += xg
        sayi[takim] += 1
        detay.append(
            {
                "sira": i,
                "takim": takim,
                "xg": float(xg),
                "mesafe_m": None if mesafe is None else float(mesafe),
                "aci_derece": None if aci is None else float(aci),
            }
        )
    return {
        "HOME": {"xg": float(toplam["HOME"]), "xga": float(toplam["AWAY"]), "sut_sayisi": sayi["HOME"]},
        "AWAY": {"xg": float(toplam["AWAY"]), "xga": float(toplam["HOME"]), "sut_sayisi": sayi["AWAY"]},
        "toplam_xg": float(toplam["HOME"] + toplam["AWAY"]),
        "model_kalibre": bool(xg_model.kalibre),
        "sutlar": detay,
    }


def xg_ozellikleri(
    shots: Sequence[Mapping[str, Any]],
    model: XGModeli | None = None,
) -> dict[str, float]:
    """Şut listesinden özellik sözlüğündeki dört xG alanını üretir.

    Değerler maç bazındadır. ``home_xg_avg`` gibi alan adları özellik
    vektörüyle uyum içindir; kayan ortalama çağıranın geçmiş maçların
    ``mac_xg_ozeti`` çıktılarıyla hesaplaması gerekir.
    """
    ozet = mac_xg_ozeti(shots, model)
    return {
        "home_xg_avg": ozet["HOME"]["xg"],
        "home_xga_avg": ozet["HOME"]["xga"],
        "away_xg_avg": ozet["AWAY"]["xg"],
        "away_xga_avg": ozet["AWAY"]["xga"],
    }
