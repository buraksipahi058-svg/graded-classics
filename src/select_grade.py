"""Sabit seviye token'ını doğrulama setinde seçer, test setinde bir kez ölçer.

Uygulamada kullanıcı tek bir seviye seçer ve tüm metne o uygulanır; bu yüzden
"sabit token" gerçek kullanımı taklit eden ölçümdür. Token test setinde
seçilirse sonuç iyimser olur (test sızıntısı). Doğru yöntem (ACCESS ile aynı):

  1. ASSET doğrulama setinde (2000 cümle, 10 referans) her <grade_N> için SARI hesapla
  2. En yüksek SARI'yi veren N'yi seç
  3. ASSET test setinde (359 cümle) yalnızca bu N ile bir kez ölç

Kullanım:
    python -m src.select_grade --model_dir runs/bart_control/final
Çıktılar:
    results/fixed_grade_selection.csv   doğrulamada her N'nin SARI/FKGL değeri
    results/fixed_grade_test.csv        seçilen N'nin test sonucu (+ kopya baz çizgisi)
    results/preds_bart_control_fixed_test_asset.jsonl
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

from src.common import GRADE_BUCKETS, write_jsonl
from src.evaluate_model import compute_metrics
from src.simplify import Simplifier

ASSET_URL = "https://huggingface.co/api/datasets/facebook/asset/parquet/simplification/{split}/0.parquet"


def load_asset(split: str, raw_dir: Path) -> tuple[list[str], list[list[str]]]:
    path = raw_dir / f"asset_{split}.parquet"
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"İndiriliyor: ASSET {split}")
        urllib.request.urlretrieve(ASSET_URL.format(split=split), path)
    df = pd.read_parquet(path)
    sources = df["original"].tolist()
    refs = [[r for r in list(rs) if r and r.strip()] for rs in df["simplifications"]]
    return sources, refs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default="runs/bart_control/final")
    ap.add_argument("--raw_dir", default="data/raw")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--grades", nargs="+", type=int, default=GRADE_BUCKETS)
    ap.add_argument("--num_beams", type=int, default=4)
    ap.add_argument("--bertscore_model", default="roberta-large", help="'none' ile kapatılır")
    args = ap.parse_args()
    bs = None if args.bertscore_model.lower() == "none" else args.bertscore_model
    res = Path(args.results_dir)

    simp = Simplifier(args.model_dir)
    val_src, val_refs = load_asset("validation", Path(args.raw_dir))
    test_src, test_refs = load_asset("test", Path(args.raw_dir))
    print(f"ASSET doğrulama: {len(val_src)} cümle | test: {len(test_src)} cümle")

    # 1-2) Doğrulamada her seviyeyi dene (BERTScore burada gerekmez; seçim SARI ile)
    rows = []
    for g in args.grades:
        preds = simp.simplify_sentences(val_src, grade=g, num_beams=args.num_beams)
        m = compute_metrics(val_src, preds, val_refs, bertscore_model=None)
        rows.append({"grade": g, **{k: round(v, 2) for k, v in m.items()}})
        print(f"  doğrulama <grade_{g}>: SARI {m['SARI']:.2f} | FKGL {m['FKGL']:.2f} | kopya %{m['copy_rate']:.0f}")
    sel = pd.DataFrame(rows)
    sel.to_csv(res / "fixed_grade_selection.csv", index=False)
    best = int(sel.loc[sel["SARI"].idxmax(), "grade"])
    print(f"Seçilen sabit token (doğrulamada en iyi SARI): <grade_{best}>")

    # 3) Testte yalnızca seçilen token ile bir kez ölç
    preds = simp.simplify_sentences(test_src, grade=best, num_beams=args.num_beams)
    write_jsonl(
        res / "preds_bart_control_fixed_test_asset.jsonl",
        [{"source": s, "prediction": p} for s, p in zip(test_src, preds)],
    )
    test_rows = [
        {"system": "copy", "grade": "-", **compute_metrics(test_src, test_src, test_refs, bs)},
        {"system": "bart_control", "grade": f"sabit {best} (doğrulamada seçildi)",
         **compute_metrics(test_src, preds, test_refs, bs)},
    ]
    out = pd.DataFrame(test_rows).round(3)
    out.insert(0, "split", "test_asset")
    out.to_csv(res / "fixed_grade_test.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
