"""Project Gutenberg'den telifsiz İngilizce klasiklerden örnek paragraflar çıkarır.

Bunlar eğitimde KULLANILMAZ; alan-dışı test (roman dili), insan değerlendirmesi
ve canlı demo için kullanılır.

Kullanım:
    python -m src.fetch_classics --per_book 8
Çıktı: data/samples/classics.jsonl  {book, gutenberg_id, paragraph_id, text}
"""

from __future__ import annotations

import argparse
import re
import urllib.request
from pathlib import Path

from src.common import word_count, write_jsonl

BOOKS = {
    11: "Alice's Adventures in Wonderland (Lewis Carroll)",
    16: "Peter Pan (J. M. Barrie)",
    55: "The Wonderful Wizard of Oz (L. Frank Baum)",
    120: "Treasure Island (Robert Louis Stevenson)",
    236: "The Jungle Book (Rudyard Kipling)",
    730: "Oliver Twist (Charles Dickens)",
}
URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"


def fetch(book_id: int, raw_dir: Path) -> str:
    path = raw_dir / f"gutenberg_{book_id}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(URL.format(id=book_id), headers={"User-Agent": "graded-classics-course-project"})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
    return path.read_text(encoding="utf-8-sig", errors="replace")


def body(text: str) -> str:
    """Gutenberg başlık/lisans bölümlerini atar."""
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.I)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", text, re.I)
    return text[start.end() if start else 0 : end.start() if end else len(text)]


def paragraphs(text: str, min_words: int, max_words: int) -> list[str]:
    out = []
    for block in re.split(r"\r?\n\s*\r?\n", text):
        p = " ".join(block.split())
        p = re.sub(r"_(.+?)_", r"\1", p)  # Gutenberg italik işaretleri
        if not (min_words <= word_count(p) <= max_words):
            continue
        if p.isupper() or p.startswith(("CHAPTER", "Chapter", "[Illustration")):
            continue
        if re.search(r"Gutenberg|Edition|produced by|Contents", p, re.I):
            continue
        words = p.split()
        if sum(w[:1].isupper() for w in words) / len(words) > 0.35:  # içindekiler / başlık listeleri
            continue
        if not p.rstrip("”’\"'").endswith((".", "!", "?")):  # şiir dizeleri vb.
            continue
        out.append(p)
    # Önsöz / ithaf / içindekiler genelde ilk %3'te; atla.
    return out[max(1, len(out) // 33) :]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="data/raw")
    ap.add_argument("--out", default="data/samples/classics.jsonl")
    ap.add_argument("--per_book", type=int, default=8)
    ap.add_argument("--min_words", type=int, default=40)
    ap.add_argument("--max_words", type=int, default=120)
    args = ap.parse_args()

    rows = []
    for book_id, title in BOOKS.items():
        paras = paragraphs(body(fetch(book_id, Path(args.raw_dir))), args.min_words, args.max_words)
        # Kitabın başından sonuna eşit aralıklı paragraflar (deterministik).
        step = max(1, len(paras) // args.per_book)
        chosen = paras[::step][: args.per_book]
        for i, p in enumerate(chosen):
            rows.append({"book": title, "gutenberg_id": book_id, "paragraph_id": i, "text": p})
        print(f"{title}: {len(paras)} uygun paragraf, {len(chosen)} seçildi")
    n = write_jsonl(args.out, rows)
    print(f"{n} paragraf → {args.out}")


if __name__ == "__main__":
    main()
