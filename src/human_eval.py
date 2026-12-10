"""İnsan değerlendirmesi: kör puanlama formu üretir ve doldurulan formları özetler.

Otomatik metrikler (SARI, FKGL, BERTScore) şu soruları tam cevaplayamaz:
"Anlam korundu mu?", "Çocuk gerçekten anlar mı?", "Türkçesi düzgün mü?".
Bunun için küçük bir insan değerlendirmesi yapılır.

1) Form üret (pipeline_eval çıktısından):
    python -m src.human_eval sample --n 20 --levels grade_2 grade_6
   → results/human_eval_form.csv  (puanlayıcıya verilir; seviye gizli, sıra karışık)
   → results/human_eval_key.csv   (hangi satır hangi seviye; puanlayıcıya VERİLMEZ)

2) Her puanlayıcı formun bir kopyasını doldurur (1-5 arası):
   - sadelik : Türkçe metin bir ilkokul öğrencisi için ne kadar kolay?
   - anlam   : Sade metin orijinalin olayını/anlamını koruyor mu? (5 = tamamen)
   - akicilik: Türkçe metin dilbilgisi açısından düzgün ve doğal mı?

3) Özetle:
    python -m src.human_eval summarize results/human_eval_form_ali.csv results/human_eval_form_ayse.csv
   → seviye başına ortalama ± std, "anlam >= 4" oranı, puanlayıcılar arası uyum
   → results/human_eval_summary.csv
"""

from __future__ import annotations

import argparse
import itertools
import random
import statistics as st
import sys
from pathlib import Path

import pandas as pd

CRITERIA = ["sadelik", "anlam", "akicilik"]


def cmd_sample(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.pipeline_csv, encoding="utf-8-sig")
    orig = df[df["level"] == "original"].set_index(["book", "paragraph_id"])
    keys = list(orig.index)
    rng = random.Random(args.seed)
    rng.shuffle(keys)
    keys = keys[: args.n]

    rows = []
    for book, pid in keys:
        for level in args.levels:
            m = df[(df["book"] == book) & (df["paragraph_id"] == pid) & (df["level"] == level)]
            if m.empty:
                sys.exit(f"{args.pipeline_csv} içinde '{level}' seviyesi yok; pipeline_eval --grades ile üretin.")
            r = m.iloc[0]
            rows.append(
                {
                    "book": book,
                    "paragraph_id": pid,
                    "level": level,
                    "orijinal_en": orig.loc[(book, pid), "en"],
                    "orijinal_tr": orig.loc[(book, pid), "tr"],
                    "sade_tr": r["tr"],
                }
            )
    rng.shuffle(rows)  # kör değerlendirme: seviyeler karışık sırada
    for i, r in enumerate(rows):
        r["item_id"] = i

    out = Path(args.out_dir)
    form = pd.DataFrame(rows)[["item_id", "orijinal_en", "orijinal_tr", "sade_tr"]]
    for c in CRITERIA:
        form[c] = ""
    form.to_csv(out / "human_eval_form.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows)[["item_id", "book", "paragraph_id", "level"]].to_csv(
        out / "human_eval_key.csv", index=False, encoding="utf-8-sig"
    )
    print(f"{len(rows)} madde → {out / 'human_eval_form.csv'} (anahtar: human_eval_key.csv)")


def _within_one(a: list[float], b: list[float]) -> float:
    return sum(abs(x - y) <= 1 for x, y in zip(a, b)) / len(a)


def cmd_summarize(args: argparse.Namespace) -> None:
    key = pd.read_csv(Path(args.out_dir) / "human_eval_key.csv", encoding="utf-8-sig")
    sheets = []
    for i, path in enumerate(args.forms):
        f = pd.read_csv(path, encoding="utf-8-sig")
        missing = f[CRITERIA].isna().any(axis=1).sum()
        if missing:
            print(f"Uyarı: {path} içinde {missing} madde eksik puanlı; atlandı.")
        f = f.dropna(subset=CRITERIA)
        f["rater"] = Path(path).stem
        sheets.append(f[["item_id", "rater", *CRITERIA]])
    allr = pd.concat(sheets).merge(key, on="item_id")

    summary = []
    for level, g in allr.groupby("level"):
        row = {"level": level, "n_puan": len(g)}
        for c in CRITERIA:
            row[f"{c}_ort"] = round(g[c].mean(), 2)
            row[f"{c}_std"] = round(g[c].std(ddof=0), 2)
        row["anlam_4+_oran"] = round((g["anlam"] >= 4).mean(), 2)
        summary.append(row)
    summary = pd.DataFrame(summary)
    print(summary.to_string(index=False))

    raters = allr["rater"].unique()
    if len(raters) >= 2:
        print("\nPuanlayıcılar arası uyum (±1 puan içinde aynı fikirde olma oranı):")
        wide = allr.pivot_table(index="item_id", columns="rater", values=CRITERIA)
        for c in CRITERIA:
            vals = []
            for a, b in itertools.combinations(raters, 2):
                pair = wide[c][[a, b]].dropna()
                if len(pair):
                    vals.append(_within_one(pair[a].tolist(), pair[b].tolist()))
            if vals:
                print(f"  {c}: {st.mean(vals):.2f}")

    out = Path(args.out_dir) / "human_eval_summary.csv"
    summary.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\nÖzet: {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="kör puanlama formu üret")
    s.add_argument("--pipeline_csv", default="results/pipeline_outputs.csv")
    s.add_argument("--n", type=int, default=20, help="paragraf sayısı")
    s.add_argument("--levels", nargs="+", default=["grade_2", "grade_6"])
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out_dir", default="results")
    m = sub.add_parser("summarize", help="doldurulmuş formları özetle")
    m.add_argument("forms", nargs="+")
    m.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    cmd_sample(args) if args.cmd == "sample" else cmd_summarize(args)


if __name__ == "__main__":
    main()
