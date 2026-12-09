"""Seviye kontrolü gerçekten çalışıyor mu? — "istenen seviye vs. ulaşılan seviye" grafiği.

Aynı kaynak cümleler <grade_2>, <grade_4>, ... <grade_12> token'larıyla ayrı ayrı
sadeleştirilir; her çıktının FKGL'si ölçülür. Noktalar köşegene ne kadar yakınsa
kontrol o kadar başarılıdır. Ayrıca her seviye için SARI raporlanır
(çok düşük seviye → daha fazla sadeleştirme, ama anlam kaybı riski).

Kullanım:
    python -m src.control_curve --model_dir runs/bart_control/final
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from src.common import GRADE_BUCKETS, fkgl, read_jsonl
from src.sari import corpus_sari
from src.simplify import Simplifier


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--data_file", default="data/processed/test_asset.jsonl")
    ap.add_argument("--n", type=int, default=359)
    ap.add_argument("--grades", type=int, nargs="+", default=GRADE_BUCKETS)
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()

    data = read_jsonl(args.data_file)[: args.n]
    sources = [d["source"] for d in data]
    refs = [d["references"] for d in data]
    simp = Simplifier(args.model_dir)

    rows = []
    for g in args.grades:
        preds = simp.simplify_sentences(sources, grade=g)
        levels = [fkgl(p) for p in preds if p.strip()]
        row = {
            "requested_grade": g,
            "fkgl_mean": statistics.mean(levels),
            "fkgl_std": statistics.pstdev(levels),
            "abs_error": statistics.mean(abs(x - g) for x in levels),
            "SARI": corpus_sari(sources, preds, refs),
        }
        rows.append(row)
        print({k: round(v, 2) for k, v in row.items()})

    src_fkgl = statistics.mean(fkgl(s) for s in sources)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "control_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = [r["requested_grade"] for r in rows]
    ax1.errorbar(xs, [r["fkgl_mean"] for r in rows], yerr=[r["fkgl_std"] for r in rows], fmt="o-", capsize=4,
                 label="model çıktısı")
    ax1.plot([min(xs), max(xs)], [min(xs), max(xs)], "k--", alpha=0.5, label="ideal (y = x)")
    ax1.axhline(src_fkgl, color="gray", ls=":", label=f"kaynak metin ({src_fkgl:.1f})")
    ax1.set_xlabel("İstenen sınıf seviyesi (kontrol token'ı)")
    ax1.set_ylabel("Çıktının FKGL değeri")
    ax1.set_title("Seviye kontrolü")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(xs, [r["SARI"] for r in rows], "s-", color="tab:green")
    ax2.set_xlabel("İstenen sınıf seviyesi")
    ax2.set_ylabel("SARI")
    ax2.set_title("Seviyeye göre SARI (ASSET)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "control_curve.png", dpi=150)
    print(f"Grafik: {out / 'control_curve.png'}")


if __name__ == "__main__":
    main()
