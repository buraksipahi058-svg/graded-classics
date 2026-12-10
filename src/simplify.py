"""Eğitilmiş modelle sadeleştirme (çıkarım).

Kullanım:
    python -m src.simplify --model_dir runs/bart_control/final --grade 4 \
        --text "Alice was beginning to get very tired of sitting by her sister on the bank."
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.common import clean_output, GRADE_BUCKETS, add_control, get_device, split_sentences


class Simplifier:
    def __init__(self, model_dir: str, device: str | None = None):
        self.device = device or get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(self.device).eval()
        cfg_path = Path(model_dir) / "train_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        self.use_control = cfg.get("use_control", True)
        self.max_source_len = cfg.get("max_source_len", 128)

    @torch.inference_mode()
    def simplify_sentences(
        self,
        sentences: list[str],
        grade: int | None = 4,
        num_beams: int = 4,
        max_new_tokens: int = 128,
        batch_size: int = 16,
    ) -> list[str]:
        if grade is not None and grade not in GRADE_BUCKETS:
            grade = min(GRADE_BUCKETS, key=lambda b: abs(b - grade))
        if not self.use_control:
            grade = None
        outputs: list[str] = []
        for i in range(0, len(sentences), batch_size):
            chunk = [add_control(s, grade) for s in sentences[i : i + batch_size]]
            enc = self.tokenizer(
                chunk, return_tensors="pt", padding=True, truncation=True, max_length=self.max_source_len
            ).to(self.device)
            gen = self.model.generate(**enc, num_beams=num_beams, max_new_tokens=max_new_tokens, early_stopping=True)
            outputs += [clean_output(t) for t in self.tokenizer.batch_decode(gen, skip_special_tokens=True)]
        return outputs

    def simplify_paragraph(self, text: str, grade: int | None = 4, max_words: int = 40, **kw) -> str:
        """Paragrafı cümlelere böl, her cümleyi sadeleştir, geri birleştir.

        Klasiklerde (ör. Alice'in ilk paragrafı) tek cümle 60+ kelime olabiliyor; eğitim
        verisindeki cümlelerden çok uzun olduğu için bunlar ayrıca ';' ve ':' noktalarından bölünür.
        """
        units: list[str] = []
        for sent in split_sentences(text):
            if len(sent.split()) > max_words:
                units += [p.strip() for p in re.split(r"(?<=[;:])\s+", sent) if p.strip()]
            else:
                units.append(sent)
        if not units:
            return ""
        return " ".join(self.simplify_sentences(units, grade=grade, **kw))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--grade", type=int, default=4, choices=GRADE_BUCKETS)
    ap.add_argument("--text", help="Sadeleştirilecek metin (paragraf olabilir)")
    ap.add_argument("--input_file", help="Düz metin dosyası; boş satırla ayrılmış paragraflar")
    args = ap.parse_args()

    simp = Simplifier(args.model_dir)
    if args.text:
        paragraphs = [args.text]
    elif args.input_file:
        paragraphs = [p for p in Path(args.input_file).read_text(encoding="utf-8").split("\n\n") if p.strip()]
    else:
        ap.error("--text ya da --input_file verin")
    for p in paragraphs:
        print(simp.simplify_paragraph(p, grade=args.grade))
        print()


if __name__ == "__main__":
    main()
