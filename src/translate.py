"""EN→TR çeviri (hazır model, eğitilmez) ve Türkçe okunabilirlik (Ateşman) ölçümü.

Çeviri modeli: Helsinki-NLP/opus-mt-tc-big-en-tr (Tiedemann & Thottingal, 2020; CC-BY 4.0).

Ateşman (1997) okunabilirlik formülü, Flesch'in Türkçe uyarlaması:
    skor = 198.825 − 40.175 × (hece / kelime) − 2.610 × (kelime / cümle)
Türkçede her hecede tam bir ünlü bulunduğu için hece sayısı = ünlü sayısı.
"""

from __future__ import annotations

import argparse
import re

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.common import get_device, split_sentences

TR_MODEL = "Helsinki-NLP/opus-mt-tc-big-en-tr"

_TR_VOWELS = set("aeıioöuüâîûAEIİOÖUÜÂÎÛ")
_TR_WORD = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşüÂÎÛâîû]+")
_TR_SENT = re.compile(r"[.!?…]+")


def atesman(text: str) -> float | None:
    words = _TR_WORD.findall(text)
    if not words:
        return None
    sentences = max(1, len([s for s in _TR_SENT.split(text) if s.strip()]))
    syllables = sum(sum(ch in _TR_VOWELS for ch in w) for w in words)
    return 198.825 - 40.175 * (syllables / len(words)) - 2.610 * (len(words) / sentences)


def atesman_level(score: float | None) -> str:
    """Ateşman (1997) yorum tablosu."""
    if score is None:
        return "-"
    if score >= 90:
        return "Çok kolay (≈4. sınıf ve altı)"
    if score >= 70:
        return "Kolay (≈5-6. sınıf)"
    if score >= 50:
        return "Orta (≈7-8. sınıf)"
    if score >= 30:
        return "Zor (≈lise)"
    return "Çok zor (≈üniversite)"


class Translator:
    def __init__(self, model_name: str = TR_MODEL, device: str | None = None):
        self.device = device or get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device).eval()

    @torch.inference_mode()
    def translate_sentences(self, sentences: list[str], batch_size: int = 16, num_beams: int = 4) -> list[str]:
        out: list[str] = []
        for i in range(0, len(sentences), batch_size):
            enc = self.tokenizer(
                sentences[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256
            ).to(self.device)
            gen = self.model.generate(**enc, num_beams=num_beams, max_new_tokens=256)
            out += [t.strip() for t in self.tokenizer.batch_decode(gen, skip_special_tokens=True)]
        return out

    def translate_paragraph(self, text: str, **kw) -> str:
        sents = split_sentences(text)
        return " ".join(self.translate_sentences(sents, **kw)) if sents else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    args = ap.parse_args()
    tr = Translator().translate_paragraph(args.text)
    score = atesman(tr)
    print(tr)
    print(f"Ateşman: {score:.1f} — {atesman_level(score)}" if score is not None else "Ateşman: -")


if __name__ == "__main__":
    main()
