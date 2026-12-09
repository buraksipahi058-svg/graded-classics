"""Test setlerinde sadeleştirme kalitesini ölçer ve sistemleri karşılaştırır.

Kullanım:
    python -m src.evaluate_model \
        --system bart_control=runs/bart_control/final \
        --system bart_nocontrol=runs/bart_nocontrol/final

Her zaman bir "copy" baz çizgisi (girdiyi aynen döndür) eklenir.

Metrikler:
  * SARI (Xu vd., 2016)      — sadeleştirmenin ana metriği: ekle/koru/sil işlemlerinin
                               referanslara göre F1'i. Yüksek = iyi. EASSE ile aynı tanım
                               (src/sari.py); alt puanlar SARI_add/keep/del olarak yazılır.
  * BERTScore F1 (Zhang vd., 2020) — referanslarla anlamsal benzerlik (anlam korunumu).
  * FKGL                     — çıktıların ortalama Flesch-Kincaid sınıf seviyesi. Düşük = sade.
  * Sıkıştırma oranı         — çıktı/girdi kelime oranı.
  * Kopya oranı              — modelin hiç değiştirmediği cümle yüzdesi.

Seviye kontrollü model için hedef seviye:
  --grade oracle  (varsayılan) her örnek için referansların medyan FKGL kovası
  --grade 4       tüm örnekler için sabit seviye
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from src.common import fkgl, read_jsonl, word_count, write_jsonl
from src.sari import corpus_sari_parts

SPLITS = ["test_asset", "test_turk", "test_onestop"]


def corpus_fkgl(texts: list[str]) -> float:
    return statistics.mean(fkgl(t) for t in texts if t.strip())


def compute_metrics(sources, preds, refs, bertscore_model: str | None) -> dict:
    sari = corpus_sari_parts(sources, preds, refs)
    m = {
        "SARI": sari["SARI"],
        "SARI_add": sari["add"],
        "SARI_keep": sari["keep"],
        "SARI_del": sari["del"],
        "FKGL": corpus_fkgl(preds),
        "compression": statistics.mean(word_count(p) / max(1, word_count(s)) for s, p in zip(sources, preds)),
        "copy_rate": 100 * statistics.mean(float(p.strip() == s.strip()) for s, p in zip(sources, preds)),
    }
    if bertscore_model:
        from bert_score import score

        _, _, f1 = score(preds, refs, model_type=bertscore_model, lang="en", verbose=False)
        m["BERTScore_F1"] = float(f1.mean())
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", action="append", default=[], help="ad=model_klasörü (birden çok verilebilir)")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--grade", default="oracle", help="'oracle' ya da sabit sınıf (2,4,...,12)")
    ap.add_argument("--bertscore_model", default="roberta-large",
                    help="BERTScore modeli; hız için 'distilroberta-base', kapatmak için 'none'")
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--num_beams", type=int, default=4)
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    bs_model = None if args.bertscore_model.lower() == "none" else args.bertscore_model

    systems = [("copy", None)] + [tuple(s.split("=", 1)) for s in args.system]
    simplifiers: dict = {}  # her model bir kez yüklenir
    rows = []
    for split in args.splits:
        data = read_jsonl(Path(args.data_dir) / f"{split}.jsonl")[: args.max_samples]
        sources = [d["source"] for d in data]
        refs = [d["references"] for d in data]
        for name, model_dir in systems:
            if model_dir is None:
                preds = list(sources)
            else:
                from src.simplify import Simplifier

                if name not in simplifiers:
                    simplifiers[name] = Simplifier(model_dir)
                simp = simplifiers[name]
                if args.grade == "oracle":
                    # Örnekleri hedef seviyeye göre grupla, her grubu kendi token'ıyla üret.
                    preds = [""] * len(data)
                    for g in sorted({d["grade"] for d in data}):
                        idx = [i for i, d in enumerate(data) if d["grade"] == g]
                        outs = simp.simplify_sentences([sources[i] for i in idx], grade=g, num_beams=args.num_beams)
                        for i, o in zip(idx, outs):
                            preds[i] = o
                else:
                    preds = simp.simplify_sentences(sources, grade=int(args.grade), num_beams=args.num_beams)

            m = compute_metrics(sources, preds, refs, bs_model)
            row = {"split": split, "system": name, "grade": args.grade if model_dir else "-", "n": len(data), **m}
            rows.append(row)
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})
            write_jsonl(
                results_dir / f"preds_{name}_{split}.jsonl",
                ({"source": s, "prediction": p, "references": r} for s, p, r in zip(sources, preds, refs)),
            )

    out_csv = results_dir / "metrics.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Metrikler: {out_csv}")
    plot_comparison(rows, results_dir / "model_comparison.png")


def plot_comparison(rows: list[dict], path: Path) -> None:
    """SARI ve FKGL için sistem karşılaştırma grafiği."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = list(dict.fromkeys(r["split"] for r in rows))
    systems = list(dict.fromkeys(r["system"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.8 / len(systems)
    for ax, metric in zip(axes, ["SARI", "FKGL"]):
        for i, sys_name in enumerate(systems):
            vals = [next((r[metric] for r in rows if r["split"] == s and r["system"] == sys_name), 0) for s in splits]
            ax.bar([x + i * width for x in range(len(splits))], vals, width, label=sys_name)
        ax.set_xticks([x + width * (len(systems) - 1) / 2 for x in range(len(splits))])
        ax.set_xticklabels(splits)
        ax.set_title(metric + (" (yüksek = iyi)" if metric == "SARI" else " (düşük = daha sade)"))
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Karşılaştırma grafiği: {path}")


if __name__ == "__main__":
    main()
