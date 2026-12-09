# Graded Classics — Sınıf Seviyesine Göre Klasik Metin Sadeleştirme

İngilizce klasik bir paragrafı istenen **okuma seviyesine** (ABD 2-12. sınıf) sadeleştiren
seviye kontrollü bir Transformer encoder-decoder modeli. Sadeleştirilmiş metin hazır bir
çeviri modeliyle Türkçeye aktarılır; böylece çocuklar klasikleri kendi düzeylerinde okuyabilir.

> Derin Öğrenme dersi dönem projesi.

```
İngilizce klasik paragraf (Project Gutenberg)
   │  cümlelere böl
   ▼
"<grade_4> Alice was beginning to get very tired of ..."     ← seviye kontrol token'ı
   │  BART-base (fine-tune, bu projenin modeli)
   ▼
"Alice was getting tired of sitting with her sister."
   │  Helsinki-NLP/opus-mt-tc-big-en-tr (hazır, eğitilmez)
   ▼
"Alice kız kardeşiyle oturmaktan yorulmuştu."  →  Ateşman okunabilirlik skoru
```

## Yöntem

| | |
|---|---|
| **Mimari** | `facebook/bart-base`: 6 encoder + 6 decoder katmanlı Transformer, ~140M parametre (Lewis vd., 2020) |
| **Seviye kontrolü** | Girdinin başına `<grade_2>` … `<grade_12>` özel token'ı (ACCESS/MUSS yaklaşımı; Martin vd., 2020, 2022). Eğitimde token, hedef cümlenin Flesch-Kincaid sınıf seviyesinden otomatik hesaplanır. Bu sayede seviye etiketi olmayan paralel veri de kullanılabilir. |
| **Loss** | Token düzeyinde cross-entropy, label smoothing 0.1 |
| **Optimizer** | AdamW, lr 3e-5, weight decay 0.01, %6 lineer warmup, ardından lineer azalma |
| **Eğitim** | Batch 32, en fazla 3 epoch, doğrulama loss'una göre erken durdurma (sabır 3), GPU'da fp16/bf16 |
| **Çözümleme** | Beam search (4 ışın) |
| **Ablasyon** | Aynı model, kontrol token'ı olmadan (`--no_control`) |
| **Baz çizgisi** | Kopya (girdiyi aynen döndür) |

## Veri

| Veri seti | Kullanım | Boyut | Lisans |
|---|---|---|---|
| WikiAuto (Jiang vd., 2020) — `GEM/wiki_auto_asset_turk` | eğitim, doğrulama | 483k çift; filtreleme ve seviye dengelemesinden sonra en fazla 150k | CC BY-SA 3.0 |
| OneStopEnglish (Vajjala & Lučić, 2018) | eğitim, doğrulama, test | ADV→ELE, ADV→INT, INT→ELE hizalı cümleler | CC BY-SA 4.0 |
| ASSET (Alva-Manchego vd., 2020) | test | 359 cümle × 10 insan referansı | CC BY-SA 4.0 |
| TurkCorpus (Xu vd., 2016) | test | 359 cümle × 8 referans | kaynağın lisansına bakınız |
| Project Gutenberg klasikleri | alan-dışı test, insan değerlendirmesi, demo | 6 kitaptan 36 paragraf (`data/samples/`) | ABD'de kamu malı |

Ön işleme adımları (`src/prepare_data.py`):
- WikiAuto'daki tokenize metin düz metne çevrilir.
- Şu çiftler elenir: değişiklik olmayanlar, 5'ten kısa veya 80'den uzun kelimeli kaynaklar, hedefi kaynağın 1.5 katından uzun olanlar.
- Her çifte hedef cümlenin FKGL kovası (2/4/…/12) atanır.
- WikiAuto hedefleri çoğunlukla 10-12. sınıf düzeyinde olduğundan, her seviye kovasından en fazla 30k örnek alınarak dağılım dengelenir.
- OneStopEnglish makale sırasına göre %80/%10/%10 bölünür; bu, makale düzeyinde sızıntıyı azaltır.

Ham veri ve işlenmiş setler repoya konmaz. Aşağıdaki komut her şeyi yeniden indirir ve üretir.

## Kurulum ve tekrar üretme

**Colab (önerilen):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/buraksipahi058-svg/graded-classics/blob/main/notebooks/colab_train.ipynb) — [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) dosyasını açın, çalışma zamanını GPU (T4) yapın ve hücreleri sırayla çalıştırın.

**Yerel:**
```bash
pip install -r requirements.txt          # GPU için torch'u pytorch.org'daki komutla kurun

python -m src.prepare_data               # veri indir + temizle + seviye etiketle + böl
python -m src.train --output_dir runs/bart_control                 # ana model
python -m src.train --no_control --output_dir runs/bart_nocontrol  # ablasyon

python -m src.evaluate_model \
    --system bart_control=runs/bart_control/final \
    --system bart_nocontrol=runs/bart_nocontrol/final               # SARI, BERTScore, FKGL
python -m src.control_curve --model_dir runs/bart_control/final    # istenen ve ulaşılan seviye
python -m src.fetch_classics                                        # Gutenberg örnekleri
python -m src.pipeline_eval --model_dir runs/bart_control/final    # EN→TR seviye korunumu

python app/gradio_app.py --model_dir runs/bart_control/final       # canlı demo
```

Hızlı deneme için: `python -m src.train --max_train_samples 2000 --epochs 1 --eval_steps 50`

## Değerlendirme

- **SARI** (Xu vd., 2016): Sadeleştirmenin ana metriği. Eklenen, korunan ve silinen n-gram'ların referanslara göre F1'ini ölçer.
  - `src/sari.py`, EASSE'nin `corpus_sari` tanımını yeniden uygular. Doğrulama: kopya baz çizgisi ASSET testinde **20.73** alıyor, EASSE'nin yayımladığı değerle aynı.
  - HuggingFace `evaluate` paketindeki "sari" aynı baz çizgiye ~55 verdiği için kullanılmadı.
- **BERTScore F1** (Zhang vd., 2020): Referanslarla anlamsal benzerlik, yani anlamın korunması.
- **FKGL**: Çıktının sınıf seviyesi.
- **Seviye kontrolü**: Aynı cümleler her `<grade_N>` ile üretilir; istenen ve ulaşılan FKGL karşılaştırılır (`results/control_curve.png`).
- **Çeviri analizi**: İngilizcede düşürülen seviyenin Türkçede korunup korunmadığı. EN FKGL ile TR Ateşman (1997) skoru karşılaştırılır (`results/pipeline_translation_levels.png`).
- **İnsan değerlendirmesi**: `results/pipeline_outputs.csv` içindeki boş sütunlarda sadelik, anlam ve akıcılık 1-5 arası puanlanır.

## Sonuçlar

_Eğitimden sonra doldurulacak (`results/metrics.csv`)._

| Sistem | ASSET SARI ↑ | ASSET BERTScore ↑ | ASSET FKGL ↓ | OneStop SARI ↑ |
|---|---|---|---|---|
| Kopya baz çizgisi | 20.73 | | | |
| BART (kontrolsüz) | | | | |
| BART + seviye token'ı | | | | |
| *Referans: ACCESS (Martin vd., 2020)* | *40.13* | | | |
| *Referans: MUSS (Martin vd., 2022)* | *44.15* | | | |

_Referans satırları MUSS makalesindeki ASSET tablosundan alınmıştır; raporda kullanmadan önce makaleden doğrulayın._

## Repo yapısı

```
src/common.py          seviye token'ları, FKGL, cümle bölme, yardımcılar
src/prepare_data.py    veri indirme, temizleme, etiketleme, bölme
src/train.py           BART fine-tune (Seq2SeqTrainer)
src/simplify.py        çıkarım: cümle ve paragraf sadeleştirme
src/sari.py            EASSE uyumlu corpus SARI
src/evaluate_model.py  test setlerinde metrikler + karşılaştırma grafiği
src/control_curve.py   seviye kontrol grafiği
src/translate.py       EN→TR çeviri + Ateşman okunabilirliği
src/fetch_classics.py  Gutenberg'den örnek paragraflar
src/pipeline_eval.py   uçtan uca hat + insan değerlendirme tablosu
app/gradio_app.py      canlı demo
notebooks/             Colab defteri
results/               grafikler ve metrik tabloları
```

## Sınırlılıklar

- **Sınıf eşlemesi yaklaşık:** ABD sınıf seviyesi ile Türk sınıfı arasındaki eşleme yaşa dayalı bir varsayımdır. FKGL yalnızca cümle ve kelime uzunluğuna bakar, kelime bilgisini ölçmez.
- **Alan farkı:** Model Wikipedia ve haber metniyle eğitildi; roman dili alan dışıdır.
- **Çeviri seviyeyi kontrol etmez:** Çeviri modeli seviye korunmasını hedeflemez ve bağlam hatası yapabilir (ör. *bank* → "banka").
- **Halüsinasyon riski:** Sadeleştirme sırasında anlam kayması görülebilir; insan değerlendirmesiyle raporlanmalıdır.
- **Newsela kullanılmadı:** Gerçek sınıf seviyeli bir veri seti olan Newsela, lisans başvurusu gerektirdiği için kullanılmadı. Gelecek çalışma olarak eklenebilir.

## Kaynaklar

1. M. Lewis vd., "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension," *ACL*, 2020.
2. L. Martin, É. de la Clergerie, B. Sagot, A. Bordes, "Controllable Sentence Simplification," *LREC*, 2020. (ACCESS)
3. L. Martin vd., "MUSS: Multilingual Unsupervised Sentence Simplification by Mining Paraphrases," *LREC*, 2022.
4. W. Xu, C. Napoles, E. Pavlick, Q. Chen, C. Callison-Burch, "Optimizing Statistical Machine Translation for Text Simplification," *TACL*, 2016. (SARI, TurkCorpus)
5. F. Alva-Manchego vd., "ASSET: A Dataset for Tuning and Evaluation of Sentence Simplification Models with Multiple Rewriting Transformations," *ACL*, 2020.
6. C. Jiang vd., "Neural CRF Model for Sentence Alignment in Text Simplification," *ACL*, 2020. (WikiAuto)
7. S. Vajjala, I. Lučić, "OneStopEnglish corpus: A new corpus for automatic readability assessment and text simplification," *BEA Workshop*, 2018.
8. W. Xu, C. Callison-Burch, C. Napoles, "Problems in Current Text Simplification Research: New Data Can Help," *TACL*, 2015. (Newsela)
9. T. Zhang vd., "BERTScore: Evaluating Text Generation with BERT," *ICLR*, 2020.
10. J. Tiedemann, S. Thottingal, "OPUS-MT — Building open translation services for the World," *EAMT*, 2020.
11. E. Ateşman, "Türkçede okunabilirliğin ölçülmesi," *Dil Dergisi*, 58, 1997.
12. J. P. Kincaid vd., "Derivation of New Readability Formulas for Navy Enlisted Personnel," 1975.
