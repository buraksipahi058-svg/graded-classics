"""Canlı demo: klasik paragraf → seçilen sınıf seviyesinde sade İngilizce → Türkçe.

Kullanım:
    python app/gradio_app.py --model_dir runs/bart_control/final           # yerel
    python app/gradio_app.py --model_dir runs/bart_control/final --share   # Colab / herkese açık link
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402

from src.common import GRADE_BUCKETS, fkgl, read_jsonl  # noqa: E402
from src.simplify import Simplifier  # noqa: E402
from src.translate import Translator, atesman, atesman_level  # noqa: E402


def build_app(model_dir: str, translate: bool = True) -> gr.Blocks:
    simp = Simplifier(model_dir)
    trans = Translator() if translate else None

    samples_path = ROOT / "data" / "samples" / "classics.jsonl"
    samples = read_jsonl(samples_path) if samples_path.exists() else []
    sample_labels = [f"{s['book']} — {s['text'][:60]}…" for s in samples]

    def load_sample(label: str) -> str:
        if label in sample_labels:
            return samples[sample_labels.index(label)]["text"]
        return ""

    def run(text: str, grade: int, translate_original: bool):
        text = text.strip()
        if not text:
            return "", "", "", "Metin girin."
        grade = int(grade)
        en = simp.simplify_paragraph(text, grade=grade)
        tr = trans.translate_paragraph(en) if trans else ""
        tr_orig = trans.translate_paragraph(text) if (trans and translate_original) else ""

        lines = [
            "| | İngilizce FKGL (düşük = kolay) | Türkçe Ateşman (yüksek = kolay) |",
            "|---|---|---|",
        ]
        a_orig = atesman(tr_orig) if tr_orig else None
        lines.append(f"| Orijinal | {fkgl(text):.1f} | {f'{a_orig:.0f} — {atesman_level(a_orig)}' if a_orig else '-'} |")
        a_new = atesman(tr) if tr else None
        lines.append(f"| Sadeleştirilmiş (hedef: {grade}. sınıf) | {fkgl(en):.1f} | "
                     f"{f'{a_new:.0f} — {atesman_level(a_new)}' if a_new else '-'} |")
        return en, tr, tr_orig, "\n".join(lines)

    with gr.Blocks(title="Graded Classics") as demo:
        gr.Markdown(
            "# 📚 Graded Classics\n"
            "İngilizce klasik bir paragrafı seçilen **sınıf seviyesine** sadeleştirir "
            "(BART + seviye kontrol token'ı) ve Türkçeye çevirir (OPUS-MT)."
        )
        with gr.Row():
            with gr.Column():
                sample = gr.Dropdown(sample_labels, label="Hazır klasik paragraf", value=None)
                inp = gr.Textbox(label="İngilizce metin", lines=8, placeholder="Bir paragraf yapıştırın…")
                grade = gr.Slider(min(GRADE_BUCKETS), max(GRADE_BUCKETS), value=4, step=2, label="Hedef sınıf seviyesi")
                tr_orig_cb = gr.Checkbox(label="Karşılaştırma için orijinali de çevir", value=True, visible=trans is not None)
                btn = gr.Button("Sadeleştir", variant="primary")
            with gr.Column():
                out_en = gr.Textbox(label="Sade İngilizce", lines=6)
                out_tr = gr.Textbox(label="Türkçe (sadeleştirilmiş metnin çevirisi)", lines=6, visible=trans is not None)
                out_tr_orig = gr.Textbox(label="Türkçe (orijinalin doğrudan çevirisi)", lines=6, visible=trans is not None)
                scores = gr.Markdown()
        sample.change(load_sample, sample, inp)
        btn.click(run, [inp, grade, tr_orig_cb], [out_en, out_tr, out_tr_orig, scores])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=os.environ.get("MODEL_DIR", "runs/bart_control/final"))
    ap.add_argument("--no_translate", action="store_true")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build_app(args.model_dir, translate=not args.no_translate).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
