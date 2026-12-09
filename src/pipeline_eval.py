"""Uçtan uca hat analizi: klasik paragraf → sadeleştir (EN) → çevir (TR) → Ateşman.

Cevaplanan soru: "İngilizcede düşürülen seviye, Türkçeye çeviride korunuyor mu?"
Her paragraf için orijinal ve her istenen seviyedeki sadeleştirme çevrilir,
EN FKGL ve TR Ateşman skorları tabloya yazılır.

Ayrıca insan değerlendirmesi için boş puan sütunlu bir CSV üretir
(sadelik / anlam korunumu / akıcılık, 1-5).

Kullanım:
    python -m src.pipeline_eval --model_dir runs/bart_control/final --grades 2 4 6 8
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from src.common import fkgl, read_jsonl
from src.simplify import Simplifier
from src.translate import Translator, atesman


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--samples", default="data/samples/classics.jsonl")
    ap.add_argument("--grades", type=int, nargs="+", default=[2, 4, 6, 8])
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()

    samples = read_jsonl(args.samples)[: args.max_samples]
    simp, trans = Simplifier(args.model_dir), Translator()
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for s in samples:
        variants = [("original", s["text"])] + [
            (f"grade_{g}", simp.simplify_paragraph(s["text"], grade=g)) for g in args.grades
        ]
        for level, en in variants:
            tr = trans.translate_paragraph(en)
            rows.append({
                "book": s["book"], "paragraph_id": s["paragraph_id"], "level": level,
                "en": en, "tr": tr, "en_fkgl": round(fkgl(en), 2), "tr_atesman": round(atesman(tr) or 0, 2),
                "sadelik_1_5": "", "anlam_1_5": "", "akicilik_1_5": "",
            })
        print(f"✓ {s['book']} #{s['paragraph_id']}")

    with open(out / "pipeline_outputs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    levels = ["original"] + [f"grade_{g}" for g in args.grades]
    summary = []
    for lv in levels:
        sub = [r for r in rows if r["level"] == lv]
        summary.append({
            "level": lv,
            "en_fkgl": statistics.mean(r["en_fkgl"] for r in sub),
            "tr_atesman": statistics.mean(r["tr_atesman"] for r in sub),
        })
        print(summary[-1])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(7, 4))
    x = range(len(levels))
    ax1.plot(x, [r["en_fkgl"] for r in summary], "o-", color="tab:blue", label="EN FKGL (düşük = kolay)")
    ax1.set_ylabel("EN FKGL", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(x, [r["tr_atesman"] for r in summary], "s--", color="tab:red", label="TR Ateşman (yüksek = kolay)")
    ax2.set_ylabel("TR Ateşman", color="tab:red")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(levels)
    ax1.set_title("Seviye çeviride korunuyor mu? (Gutenberg klasikleri)")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.9))
    fig.tight_layout()
    fig.savefig(out / "pipeline_translation_levels.png", dpi=150)
    print(f"Tablo: {out / 'pipeline_outputs.csv'} | grafik: {out / 'pipeline_translation_levels.png'}")


if __name__ == "__main__":
    main()
