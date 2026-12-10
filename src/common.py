"""Projenin her yerinde kullanılan ortak yardımcılar.

Seviye kontrolü fikri (ACCESS / MUSS tarzı): girdinin başına hedef okuma
seviyesini söyleyen özel bir token eklenir, örn. "<grade_4> The old man ...".
Eğitimde bu token, HEDEF cümlenin Flesch-Kincaid sınıf seviyesinden (FKGL)
otomatik hesaplanır; böylece seviye etiketi olmayan paralel veri de
seviyeli veriye dönüşür. Çıkarımda kullanıcı istediği seviyeyi seçer.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Iterable

import textstat

# Windows konsolu (cp1254) Türkçe/özel karakterleri basarken çökmesin.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure") and (_stream.encoding or "").lower() not in ("utf-8", "utf8"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# ABD sınıf seviyeleri, 2'şer sınıflık kovalar. Türkiye'de yaşa göre yaklaşık
# aynı sınıfa denk gelir (varsayım; raporda belirtilmeli).
GRADE_BUCKETS: list[int] = [2, 4, 6, 8, 10, 12]


def grade_token(grade: int) -> str:
    return f"<grade_{grade}>"


GRADE_TOKENS: list[str] = [grade_token(g) for g in GRADE_BUCKETS]


def fkgl(text: str) -> float:
    """Flesch-Kincaid sınıf seviyesi (İngilizce okunabilirlik)."""
    return float(textstat.flesch_kincaid_grade(text))


def bucket_grade(value: float) -> int:
    """Sürekli FKGL değerini en yakın sınıf kovasına yuvarlar (1..12'ye kırpılır)."""
    value = min(max(value, 1.0), 12.0)
    return min(GRADE_BUCKETS, key=lambda b: abs(b - value))


def add_control(text: str, grade: int | None) -> str:
    """Girdiye seviye token'ı ekler. grade=None ise (kontrolsüz model) dokunmaz."""
    if grade is None:
        return text
    return f"{grade_token(grade)} {text}"


# Cümle sonu: . ! ? (+ kapanan tırnak/parantez), ardından boşluk ve büyük harf.
_SENT_END = re.compile(r"[.!?]+[\"'”’)]*(?=\s+[\"'“‘(]?[A-Z])")
_ABBREV = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "capt", "col", "gen", "lt", "rev", "vs", "etc", "no"}


def split_sentences(paragraph: str) -> list[str]:
    """Basit, bağımlılıksız cümle bölücü. Model cümle düzeyinde eğitildiği için
    paragraflar önce cümlelere bölünür, sonra tek tek sadeleştirilir."""
    paragraph = " ".join(paragraph.split())
    if not paragraph:
        return []
    sentences, start = [], 0
    for m in _SENT_END.finditer(paragraph):
        prev_word = paragraph[start : m.start()].split()[-1:] or [""]
        if prev_word[0].lower().strip("\"'“‘(") in _ABBREV:  # "Mr. Smith" gibi kısaltmalarda bölme
            continue
        sentences.append(paragraph[start : m.end()].strip())
        start = m.end()
    sentences.append(paragraph[start:].strip())
    return [s for s in sentences if s]


_detok = None


def clean_output(text: str) -> str:
    """Model çıktısındaki WikiAuto <SEP> ayıracını kaldırır ve boşlukları düzeltir."""
    text = re.sub(r"\s*<SEP>\s*", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return " ".join(text.split())


def detokenize(text: str) -> str:
    """WikiAuto metinleri 'word , word ( x )' biçiminde tokenize gelir; düz metne çevirir."""
    global _detok
    if _detok is None:
        from sacremoses import MosesDetokenizer

        _detok = MosesDetokenizer(lang="en")
    text = text.replace("<SEP>", " ")  # WikiAuto: hedefte bölünen cümlelerin ayıracı
    text = text.replace("``", '"').replace("''", '"').replace("-LRB-", "(").replace("-RRB-", ")")
    return _detok.detokenize(text.split())


def word_count(text: str) -> int:
    return len(text.split())


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def get_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
