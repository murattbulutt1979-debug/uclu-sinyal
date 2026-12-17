"""Komut satırı arayüzü.

Komutlar:
    python3 -m uclu_sinyal durum
    python3 -m uclu_sinyal ornek-ekran [--cikti YOL]

``ornek-ekran`` çıktısı SENTETİK örnektir; gerçek tahmin değildir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .durum import gercek_veri_durumu
from .ekran import karar_ekrani_html


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m uclu_sinyal", description="Oran888 Üçlü Sinyal modülleri")
    alt = parser.add_subparsers(dest="komut", required=True)

    alt.add_parser("durum", help="Gerçek veri kaynaklarının durumunu JSON olarak yazdırır")

    ornek = alt.add_parser("ornek-ekran", help="SENTETİK örnek karar ekranı HTML üretir (gerçek tahmin değil)")
    ornek.add_argument(
        "--cikti",
        default=str(Path(__file__).resolve().parent / "ornek" / "ornek_karar_ekrani.html"),
        help="HTML çıktı yolu",
    )

    args = parser.parse_args(argv)
    if args.komut == "durum":
        print(json.dumps(gercek_veri_durumu(), ensure_ascii=False, indent=2))
        return 0

    if args.komut == "ornek-ekran":
        try:
            from .ornek import ornek_karar_uret
        except Exception as exc:  # pragma: no cover
            print(f"Hata: örnek üretilemedi: {exc}", file=sys.stderr)
            return 2
        karar, kalibrasyon = ornek_karar_uret()
        cikti = Path(args.cikti)
        cikti.parent.mkdir(parents=True, exist_ok=True)

        def yazdir(aciklama: str) -> None:
            cikti.write_text(
                karar_ekrani_html(
                    [karar],
                    baslik="Oran888 Üçlü Sinyal — Nihai Karar Ekranı",
                    aciklama=aciklama,
                ),
                encoding="utf-8",
            )

        # Normal çıktı yalnızca açıkça örnek olduğu belirtilen ekrandır.
        if not karar.ornek_mi:
            raise RuntimeError("Örnek üretici ornek_mi=True döndürmedi; güvenlik için yazdırılmadı")
        yazdir(
            "ÖRNEK / SENTETİK VERİ — GERÇEK TAHMİN DEĞİLDİR. "
            "Her satır tek maç ve tek pazar içindir. Bu ekran bahis önerisi değildir."
        )
        print("UYARI: Bu çıktı SENTETİK örnektir; gerçek maç tahmini veya bahis önerisi değildir.")
        print(f"Örnek ekran: {cikti}")
        print(f"Örnek nihai karar: {karar.nihai_karar} | durum={karar.durum} | neden={karar.neden}")
        print(f"Örnek kalibrasyon: durum={kalibrasyon.durum}, n={kalibrasyon.orneklem_sayisi}, ece={kalibrasyon.ece}")
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
