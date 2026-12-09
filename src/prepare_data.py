"""Veri setlerini indirir, temizler, seviye etiketler ve train/val/test'e böler.

Kullanım:
    python -m src.prepare_data                       # varsayılanlar
    python -m src.prepare_data --max_train 50000     # daha küçük deneme

Çıktılar (data/processed/):
    train.jsonl, val.jsonl         {source, target, grade, origin}
    test_asset.jsonl, test_turk.jsonl, test_onestop.jsonl
                                   {source, references, grade}
    stats.json                     sınıf kovası dağılımları
ve results/data_grade_distribution.png

Kaynaklar:
  * WikiAuto (Jiang vd., 2020)      — GEM/wiki_auto_asset_turk, train/validation
  * ASSET (Alva-Manchego vd., 2020) — aynı GEM setinin test_asset bölümü, 10 referans
  * TurkCorpus (Xu vd., 2016)       — test_turk bölümü, 8 referans
  * OneStopEnglish (Vajjala & Lučić, 2018) — ADV/INT/ELE seviyeli hizalı cümleler
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

from src.common import GRADE_BUCKETS, bucket_grade, detokenize, fkgl, word_count, write_jsonl

GEM_URL = (
    "https://huggingface.co/api/datasets/GEM/wiki_auto_asset_turk/parquet/"
    "wiki_auto_asset_turk/{split}/0.parquet"
)
ONESTOP_URL = (
    "https://raw.githubusercontent.com/nishkalavallabhi/OneStopEnglishCorpus/master/"
    "Sentence-Aligned/{name}.txt"
)
# Dosya adı "KAYNAK-HEDEF": ilk satır karmaşık, ikinci satır sade cümle.
ONESTOP_FILES = ["ADV-ELE", "ADV-INT", "ELE-INT"]


def download(url: str, dest: Path) -> Path:
    """Dosyayı bir kez indirir; varsa önbellekten kullanır."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  indiriliyor: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "graded-classics-course-project"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def load_gem_split(split: str, raw_dir: Path) -> pd.DataFrame:
    path = download(GEM_URL.format(split=split), raw_dir / f"gem_{split}.parquet")
    return pd.read_parquet(path)


def load_onestop(name: str, raw_dir: Path) -> list[tuple[str, str]]:
    """'*******' satırlarıyla ayrılmış (karmaşık, sade) cümle çiftlerini okur."""
    path = download(ONESTOP_URL.format(name=name), raw_dir / f"onestop_{name}.txt")
    text = path.read_bytes().decode("utf-8", errors="replace").replace("﻿", "")
    pairs = []
    for block in text.split("*******"):
        lines = [" ".join(ln.split()) for ln in block.strip().splitlines() if ln.strip()]
        if len(lines) == 2:
            pairs.append((lines[0], lines[1]))
    return pairs


def keep_pair(src: str, tgt: str, min_words: int, max_words: int) -> bool:
    """Gürültülü çiftleri eler."""
    if src.strip() == tgt.strip():  # değişiklik yok → sadeleştirme örneği değil
        return False
    ns, nt = word_count(src), word_count(tgt)
    if not (min_words <= ns <= max_words) or nt < 3:
        return False
    if nt > 1.5 * ns:  # hedef kaynaktan çok uzunsa muhtemelen hizalama hatası
        return False
    return True


def make_record(src: str, tgt: str, origin: str) -> dict:
    return {"source": src, "target": tgt, "grade": bucket_grade(fkgl(tgt)), "origin": origin}


def balance_by_grade(rows: list[dict], max_per_bucket: int, rng: random.Random) -> list[dict]:
    """WikiAuto'da hedefler çoğunlukla 10-12. sınıf düzeyinde; düşük seviyeleri
    öğrenebilmesi için her kovadan en fazla max_per_bucket örnek alınır."""
    by_grade: dict[int, list[dict]] = {g: [] for g in GRADE_BUCKETS}
    for r in rows:
        by_grade[r["grade"]].append(r)
    out = []
    for g in GRADE_BUCKETS:
        bucket = by_grade[g]
        rng.shuffle(bucket)
        out.extend(bucket[:max_per_bucket])
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_dir", default="data/raw")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--wiki_pool", type=int, default=300_000,
                    help="WikiAuto train'den etiketlenecek en fazla çift (FKGL hesabı için hız sınırı)")
    ap.add_argument("--max_per_bucket", type=int, default=30_000, help="Sınıf kovası başına en fazla eğitim örneği")
    ap.add_argument("--max_train", type=int, default=150_000)
    ap.add_argument("--max_val", type=int, default=3_000)
    ap.add_argument("--min_words", type=int, default=5)
    ap.add_argument("--max_words", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    raw, out = Path(args.raw_dir), Path(args.out_dir)

    # ---------------- WikiAuto (eğitim + doğrulama) ----------------
    print("[1/4] WikiAuto")
    wiki_train = load_gem_split("train", raw)
    wiki_val = load_gem_split("validation", raw)
    wiki_train = wiki_train.sample(frac=1.0, random_state=args.seed).head(args.wiki_pool)

    def wiki_rows(df: pd.DataFrame, origin: str) -> list[dict]:
        rows = []
        for src, tgt in zip(df["source"], df["target"]):
            src, tgt = detokenize(src), detokenize(tgt)
            if keep_pair(src, tgt, args.min_words, args.max_words):
                rows.append(make_record(src, tgt, origin))
        return rows

    train_rows = wiki_rows(wiki_train, "wikiauto")
    val_rows = wiki_rows(wiki_val.sample(frac=1.0, random_state=args.seed).head(args.max_val * 3), "wikiauto")
    print(f"  WikiAuto: {len(train_rows)} train, {len(val_rows)} val (filtre sonrası)")

    # ---------------- OneStopEnglish ----------------
    # Dosyalardaki çiftler makale sırasıyla geliyor; makale sızıntısını azaltmak için
    # rastgele değil, sıraya göre %80 / %10 / %10 bölünür.
    print("[2/4] OneStopEnglish")
    onestop_test = []
    for name in ONESTOP_FILES:
        pairs = [(s, t) for s, t in load_onestop(name, raw) if keep_pair(s, t, args.min_words, args.max_words)]
        n = len(pairs)
        a, b = int(0.8 * n), int(0.9 * n)
        train_rows += [make_record(s, t, f"onestop_{name}") for s, t in pairs[:a]]
        val_rows += [make_record(s, t, f"onestop_{name}") for s, t in pairs[a:b]]
        for s, t in pairs[b:]:
            onestop_test.append({"source": s, "references": [t], "grade": bucket_grade(fkgl(t)), "origin": name})
        print(f"  {name}: {n} çift")

    # ---------------- Dengeleme + yazma ----------------
    print("[3/4] Seviye dengeleme")
    train_rows = balance_by_grade(train_rows, args.max_per_bucket, rng)[: args.max_train]
    rng.shuffle(val_rows)
    val_rows = val_rows[: args.max_val]

    write_jsonl(out / "train.jsonl", train_rows)
    write_jsonl(out / "val.jsonl", val_rows)
    write_jsonl(out / "test_onestop.jsonl", onestop_test)

    # ---------------- ASSET / TURK test setleri ----------------
    print("[4/4] ASSET ve TurkCorpus test setleri")
    stats: dict = {}
    for split in ["test_asset", "test_turk"]:
        df = load_gem_split(split, raw)
        rows = []
        for src, refs in zip(df["source"], df["references"]):
            refs = [r for r in list(refs) if r and r.strip()]
            ref_fkgl = sorted(fkgl(r) for r in refs)
            rows.append({"source": src, "references": refs, "grade": bucket_grade(ref_fkgl[len(ref_fkgl) // 2])})
        write_jsonl(out / f"{split}.jsonl", rows)
        stats[split] = {"n": len(rows), "grades": dict(sorted(Counter(r["grade"] for r in rows).items()))}

    for name, rows in [("train", train_rows), ("val", val_rows), ("test_onestop", onestop_test)]:
        stats[name] = {
            "n": len(rows),
            "grades": dict(sorted(Counter(r["grade"] for r in rows).items())),
            "origins": dict(Counter(r.get("origin", "?") for r in rows)),
        }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {"n": v["n"], "grades": v["grades"]} for k, v in stats.items()}, indent=2))

    plot_distribution(stats, Path(args.results_dir) / "data_grade_distribution.png")


def plot_distribution(stats: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    splits = ["train", "val", "test_asset", "test_onestop"]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.2
    for i, split in enumerate(splits):
        n = stats[split]["n"] or 1
        vals = [stats[split]["grades"].get(g, 0) / n for g in GRADE_BUCKETS]
        ax.bar([x + i * width for x in range(len(GRADE_BUCKETS))], vals, width, label=split)
    ax.set_xticks([x + 1.5 * width for x in range(len(GRADE_BUCKETS))])
    ax.set_xticklabels([f"<grade_{g}>" for g in GRADE_BUCKETS])
    ax.set_ylabel("Oran")
    ax.set_title("Hedef cümle seviye (FKGL kovası) dağılımı")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"  grafik: {path}")


if __name__ == "__main__":
    main()
