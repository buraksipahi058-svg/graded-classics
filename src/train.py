"""Seviye kontrollü sadeleştirme modelini eğitir (BART encoder-decoder fine-tune).

Kullanım:
    # Ana model: girdinin başında <grade_N> kontrol token'ı var
    python -m src.train --output_dir runs/bart_control

    # Ablasyon: aynı model, kontrol token'ı YOK
    python -m src.train --no_control --output_dir runs/bart_nocontrol

Mimari: facebook/bart-base (6+6 katmanlı Transformer encoder-decoder, ~140M parametre).
Yeni eklenen 6 seviye token'ının embedding'leri eğitimle öğrenilir.
Loss: label smoothing (0.1) ile token düzeyinde cross-entropy.
Optimizer: AdamW + lineer warmup/decay. Erken durdurma: doğrulama loss'u.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from src.common import GRADE_TOKENS, add_control


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--model_name", default="facebook/bart-base")
    ap.add_argument("--output_dir", default="runs/bart_control")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--no_control", action="store_true", help="Seviye token'ı kullanma (ablasyon)")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--max_source_len", type=int, default=128)
    ap.add_argument("--max_target_len", type=int, default=128)
    ap.add_argument("--eval_steps", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=3, help="Erken durdurma sabrı (eval sayısı)")
    ap.add_argument("--max_train_samples", type=int, default=None, help="Hızlı deneme için kısalt")
    ap.add_argument("--max_eval_samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    use_control = not args.no_control
    out = Path(args.output_dir)

    # ---------------- Veri ----------------
    ds = load_dataset(
        "json",
        data_files={"train": f"{args.data_dir}/train.jsonl", "validation": f"{args.data_dir}/val.jsonl"},
    )
    if args.max_train_samples:
        ds["train"] = ds["train"].select(range(min(args.max_train_samples, len(ds["train"]))))
    if args.max_eval_samples:
        ds["validation"] = ds["validation"].select(range(min(args.max_eval_samples, len(ds["validation"]))))

    # ---------------- Model + tokenizer ----------------
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)
    if use_control:
        # Seviye token'ları tek parça kalsın diye özel token olarak eklenir;
        # embedding matrisi genişletilir.
        tokenizer.add_tokens(GRADE_TOKENS, special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model_name} | parametre: {n_params / 1e6:.1f}M | kontrol: {use_control}")

    def preprocess(batch: dict) -> dict:
        grades = batch["grade"] if use_control else [None] * len(batch["source"])
        inputs = [add_control(s, g) for s, g in zip(batch["source"], grades)]
        enc = tokenizer(inputs, max_length=args.max_source_len, truncation=True)
        labels = tokenizer(text_target=batch["target"], max_length=args.max_target_len, truncation=True)
        enc["labels"] = labels["input_ids"]
        return enc

    cols = ds["train"].column_names
    tokenized = ds.map(preprocess, batched=True, remove_columns=cols, desc="Tokenize")

    # model=model verilince collator decoder_input_ids'i etiketlerden üretir
    # (label smoothing ile birlikte gerekli).
    collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100)

    cuda = torch.cuda.is_available()
    # bf16 yalnızca Ampere+ (A100, L4, RTX 30xx/40xx; compute capability >= 8) donanımında hızlı.
    # torch.cuda.is_bf16_supported() T4'te de True dönebiliyor (emülasyon) ve eğitimi ~5 kat yavaşlatıyor.
    bf16 = cuda and torch.cuda.get_device_capability()[0] >= 8
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name(0)} | hassasiyet: {'bf16' if bf16 else 'fp16'}")
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_ratio,  # transformers v5: [0,1) arası float = toplam adımın oranı
        lr_scheduler_type="linear",
        label_smoothing_factor=args.label_smoothing,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=max(1, min(100, args.eval_steps // 5)),
        bf16=bf16,
        fp16=cuda and not bf16,
        report_to="none",
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )

    trainer.train()
    final_metrics = trainer.evaluate()
    print("Son doğrulama:", final_metrics)

    # ---------------- Kaydet ----------------
    final_dir = out / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    config = {**vars(args), "use_control": use_control, "n_params": n_params, "final_eval": final_metrics}
    (final_dir / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")

    run_name = out.name
    plot_loss(trainer.state.log_history, Path(args.results_dir) / f"{run_name}_loss.png", run_name)
    print(f"Model kaydedildi: {final_dir}")


def plot_loss(history: list[dict], path: Path, title: str) -> None:
    """Eğitim ve doğrulama loss eğrilerini çizer (Sonuçlar slaytı için)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    tr = [(h["step"], h["loss"]) for h in history if "loss" in h and "step" in h]
    ev = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h and "step" in h]
    fig, ax = plt.subplots(figsize=(7, 4))
    if tr:
        ax.plot(*zip(*tr), label="train loss", alpha=0.8)
    if ev:
        ax.plot(*zip(*ev), "o-", label="val loss")
    ax.set_xlabel("adım")
    ax.set_ylabel("cross-entropy (label smoothing 0.1)")
    ax.set_title(f"Eğitim eğrisi — {title}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Loss grafiği: {path}")


if __name__ == "__main__":
    main()
