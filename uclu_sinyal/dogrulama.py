"""Kronolojik bölme ve ileriye dönük (walk-forward) doğrulama.

Rastgele bölme yoktur. Her tahmin yalnızca maç başlama zamanı kendisinden
kesin olarak önce olan kayıtlarla eğitilmiş modelden üretilir. Aynı başlama
zamanına sahip maçlar birbirinin eğitimine sızmaz.
"""

from __future__ import annotations

import bisect
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence


class VeriSizintisiHatasi(ValueError):
    """Kronolojik olmayan bölme veya gelecekten eğitim tespit edildi."""


def kickoff_zamani(record: Mapping[str, Any]) -> datetime:
    ham = record.get("kickoff", record.get("baslama_zamani"))
    if isinstance(ham, datetime):
        dt = ham
    elif isinstance(ham, str) and ham.strip():
        try:
            dt = datetime.fromisoformat(ham.replace("Z", "+00:00"))
        except ValueError as exc:
            raise VeriSizintisiHatasi(f"Geçersiz kickoff: {ham!r}") from exc
    else:
        raise VeriSizintisiHatasi("Kayıtta saat dilimli kickoff yok")
    if dt.tzinfo is None:
        raise VeriSizintisiHatasi("kickoff saat dilimli olmalı")
    return dt.astimezone(timezone.utc)


def kronolojik_sirala(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Kayıtları kickoff zamanına göre sıralar; yinelenen match_id'yi reddeder."""
    gorulen: set[str] = set()
    for r in records:
        mid = r.get("match_id")
        if not mid:
            raise VeriSizintisiHatasi("match_id olmayan kayıt var")
        if mid in gorulen:
            raise VeriSizintisiHatasi(f"Yinelenen match_id: {mid}")
        gorulen.add(mid)
    return sorted(records, key=lambda r: (kickoff_zamani(r), str(r.get("match_id", ""))))


def kronolojik_bol(
    records: Sequence[Mapping[str, Any]],
    oranlar: tuple[float, float, float] = (0.6, 0.2, 0.2),
    *,
    min_egitim: int = 1,
    min_dogrulama: int = 1,
    min_test: int = 1,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Eğitim / doğrulama / test kümelerine zaman sırasıyla böler.

    Aynı kickoff zamanına sahip kayıtlar farklı kümeye bölünmez.
    """
    if len(oranlar) != 3 or any(x <= 0 for x in oranlar):
        raise ValueError("Oranlar üç pozitif sayı olmalı")
    if abs(sum(oranlar) - 1.0) > 1e-9:
        raise ValueError("Oranların toplamı 1 olmalı")
    sirali = kronolojik_sirala(records)
    n = len(sirali)
    if n < min_egitim + min_dogrulama + min_test:
        raise VeriSizintisiHatasi("Kronolojik bölme için yeterli kayıt yok")

    # Aynı kickoff zamanına sahip kayıtları tek grup kabul et; böylece aynı
    # anda oynanan maçlar farklı kümelerde birbirine sızmaz.
    gruplar: list[list[Mapping[str, Any]]] = []
    for kayit in sirali:
        t = kickoff_zamani(kayit)
        if gruplar and kickoff_zamani(gruplar[-1][0]) == t:
            gruplar[-1].append(kayit)
        else:
            gruplar.append([kayit])
    g_sayisi = len(gruplar)
    if g_sayisi < 3:
        raise VeriSizintisiHatasi(
            "En az 3 farklı kickoff zamanı grubu gerekir; aynı zamanlı maçlar bölünemez"
        )

    # Grup sınırlarından hedef oranlara en yakın olanı seç.
    onek = [0]
    for g in gruplar:
        onek.append(onek[-1] + len(g))
    hedef1 = n * oranlar[0]
    hedef2 = n * (oranlar[0] + oranlar[1])
    en_iyi: tuple[float, int, int] | None = None
    for g1 in range(1, g_sayisi - 1):
        if onek[g1] < min_egitim:
            continue
        # onek[g2] hedef2'ye en yakın olacak şekilde iki aday sınır dene.
        yer = bisect.bisect_left(onek, hedef2, lo=g1 + 1, hi=g_sayisi + 1)
        for g2 in {max(g1 + 1, min(g_sayisi - 1, yer)), max(g1 + 1, min(g_sayisi - 1, yer - 1))}:
            n1 = onek[g1]
            n2 = onek[g2] - onek[g1]
            n3 = n - onek[g2]
            if n1 < min_egitim or n2 < min_dogrulama or n3 < min_test:
                continue
            puan = abs(n1 - hedef1) + abs(onek[g2] - hedef2)
            if en_iyi is None or puan < en_iyi[0]:
                en_iyi = (puan, g1, g2)
    if en_iyi is None:
        raise VeriSizintisiHatasi("Kronolojik bölme limitleri karşılanamıyor")
    _, g1, g2 = en_iyi
    c1, c2 = onek[g1], onek[g2]
    egitim = sirali[:c1]
    dogrulama = sirali[c1:c2]
    test = sirali[c2:]
    # Son güvenlik kontrolleri: kümeler arasında zaman sızıntısı olmamalı.
    if max(kickoff_zamani(r) for r in egitim) >= min(kickoff_zamani(r) for r in dogrulama):
        raise VeriSizintisiHatasi("Eğitim ve doğrulama zaman aralıkları kesişiyor")
    if max(kickoff_zamani(r) for r in dogrulama) >= min(kickoff_zamani(r) for r in test):
        raise VeriSizintisiHatasi("Doğrulama ve test zaman aralıkları kesişiyor")
    return egitim, dogrulama, test


def walk_forward(
    records: Sequence[Mapping[str, Any]],
    egit_ve_tahmin_et: Callable[[list[Mapping[str, Any]], Mapping[str, Any]], Any],
    *,
    min_egitim: int = 30,
) -> list[dict[str, Any]]:
    """Genişleyen pencereli ileriye dönük test.

    Her test kaydı için eğitim kümesi yalnızca kickoff zamanı test maçından
    kesin olarak küçük olan kayıtlardır. Callback şu imzayı alır:
    ``(egitim_kayitlari, test_kaydi) -> tahmin``.

    Dönen listedeki her öğe test kaydı, eğitim sayısı, eğitimdeki en son
    kickoff ve tahmini içerir. Callback'in tahmini maç başlamadan üretip
    kilitlemesi çağıranın sorumluluğundadır; bu fonksiyon yalnızca veri
    sızıntısını engeller.
    """
    sirali = kronolojik_sirala(records)
    sonuclar: list[dict[str, Any]] = []
    for i, test_kaydi in enumerate(sirali):
        t_kickoff = kickoff_zamani(test_kaydi)
        egitim = [r for r in sirali if kickoff_zamani(r) < t_kickoff]
        if len(egitim) < min_egitim:
            continue
        if any(kickoff_zamani(r) >= t_kickoff for r in egitim):  # savunma amaçlı
            raise VeriSizintisiHatasi("Eğitim kümesine gelecekteki kayıt sızdı")
        tahmin = egit_ve_tahmin_et(egitim, test_kaydi)
        sonuclar.append(
            {
                "match_id": test_kaydi.get("match_id"),
                "kickoff": t_kickoff.isoformat(),
                "egitim_ornek": len(egitim),
                "egitim_son_kickoff": max(kickoff_zamani(r) for r in egitim).isoformat(),
                "tahmin": tahmin,
                "veri_turu": test_kaydi.get("veri_turu", "BILINMIYOR"),
            }
        )
    return sonuclar
