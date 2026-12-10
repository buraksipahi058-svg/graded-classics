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

**Yerel (Windows, Python 3.14, NVIDIA GPU):**
```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\Activate.ps1             # sonraki komutlar bu ortamda çalışır
```
GPU yoksa torch satırını atlayın; `requirements.txt` CPU sürümünü kurar. Eğitilmiş model Drive'dan indirilip `runs/bart_control/final` altına açılır.

```bash

python -m src.prepare_data               # veri indir + temizle + seviye etiketle + böl
python -m src.train --output_dir runs/bart_control                 # ana model
python -m src.train --no_control --output_dir runs/bart_nocontrol  # ablasyon

python -m src.evaluate_model \
    --system bart_control=runs/bart_control/final \
    --system bart_nocontrol=runs/bart_nocontrol/final               # SARI, BERTScore, FKGL
python -m src.control_curve --model_dir runs/bart_control/final    # istenen ve ulaşılan seviye
python -m src.select_grade --model_dir runs/bart_control/final     # sabit token: doğrulamada seç, testte ölç
python -m src.fetch_classics                                        # Gutenberg örnekleri
python -m src.pipeline_eval --model_dir runs/bart_control/final    # EN→TR seviye korunumu

python -m app.gradio_app --model_dir runs/bart_control/final      # canlı demo → http://localhost:7860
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
- **İnsan değerlendirmesi** (`src/human_eval.py`): 20 Gutenberg paragrafı × 2 seviye (`<grade_2>`, `<grade_6>`) = 40 madde, kör ve karışık sırada.
  - Form: `results/human_eval_form.csv`. Puanlayıcıya yalnızca bu dosya verilir; `human_eval_key.csv` seviyeleri içerir, gösterilmez.
  - Ölçütler (1-5): **sadelik** (ilkokul öğrencisi için kolay mı), **anlam** (orijinalin olayı korunmuş mu), **akıcılık** (Türkçe düzgün mü).
  - En az 2 puanlayıcı önerilir. Özet: `python -m src.human_eval summarize form_kisi1.csv form_kisi2.csv` → seviye başına ortalama, "anlam ≥ 4" oranı, puanlayıcılar arası uyum.

## Sonuçlar

Eğitim: Colab, Tesla T4, fp16. İki model de doğrulama loss'u iyileşmeyi bırakınca erken durdu (11.000 / 14.064 adım, model başına ~45 dk). En iyi doğrulama loss'u: kontrollü 2.403, kontrolsüz 2.407.

### Test setleri (`results/metrics.csv`, `results/model_comparison.png`)

İki farklı şekilde ölçüldü:
- **Oracle:** Her test cümlesi için token, referansların medyan seviyesinden seçildi. Gerçek kullanımda referans olmadığı için yalnızca analiz amaçlı.
- **Sabit (asıl sonuç):** Tüm cümlelere aynı token verildi; uygulamadaki kullanımla aynı. Token ASSET **doğrulama** setinde (2000 cümle) seçildi, test setinde yalnızca bir kez ölçüldü (`src/select_grade.py`).

| Sistem | ASSET SARI ↑ | ASSET BERTScore ↑ | ASSET FKGL ↓ | TurkCorpus SARI ↑ | OneStop SARI ↑ | ASSET kopya oranı |
|---|---|---|---|---|---|---|
| Kopya baz çizgisi | 20.73 | 0.986 | 11.64 | 21.96 | 28.09 | %100 |
| BART (kontrolsüz) | 33.49 | 0.981 | 10.04 | **33.59** | 35.74 | %45 |
| BART + seviye token'ı (oracle) | 34.50 | 0.980 | 9.74 | 32.34 | **36.08** | %39 |
| **BART + `<grade_4>` (sabit, doğrulamada seçildi)** | **41.44** | 0.973 | **7.63** | – | – | %13 |
| *Referans: ACCESS (Martin vd., 2020)* | *40.13* | | | | | |
| *Referans: MUSS (Martin vd., 2022)* | *44.15* | | | | | |

_Referans satırları MUSS makalesindeki ASSET tablosundan alınmıştır; raporda kullanmadan önce makaleden doğrulayın._

**Sabit token seçimi** (`results/fixed_grade_selection.csv`, ASSET doğrulama, 2000 cümle):

| Token | 2 | **4** | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|
| SARI | 41.23 | **41.63** | 40.25 | 37.99 | 35.15 | 30.53 |
| FKGL | 6.18 | 7.62 | 8.40 | 9.07 | 9.76 | 10.56 |
| Değiştirilmeden kopyalanan | %5 | %15 | %24 | %34 | %44 | %61 |

En yüksek SARI `<grade_4>` ile alındı; test setinde bu token tek seferde 41.44 verdi (`results/fixed_grade_test.csv`).

### Seviye kontrolü (`results/control_curve.png`)

Aynı 359 ASSET cümlesi her seviye token'ıyla ayrı ayrı üretildi:

| İstenen seviye | 2 | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|
| Çıktı FKGL (ort.) | 6.35 | 7.59 | 8.36 | 9.16 | 10.08 | 10.95 |
| SARI | 41.36 | 41.23 | 39.57 | 36.84 | 33.09 | 27.95 |

### Çeviriden sonra seviye korunuyor mu? (`results/pipeline_translation_levels.png`)

6 Gutenberg klasiğinden 48 paragraf, hazır EN→TR çeviriyle:

| | Orijinal | `<grade_2>` | `<grade_4>` | `<grade_6>` | `<grade_8>` |
|---|---|---|---|---|---|
| EN FKGL (ort.) ↓ | 10.62 | 3.64 | 5.65 | 7.12 | 8.29 |
| TR Ateşman (ort.) ↑ | 50.9 (orta) | 80.8 (kolay) | 72.5 (kolay) | 64.8 (orta) | 59.6 (orta) |

### Bulgular

- **Kontrol token'ı çalışıyor:** Çıktının seviyesi istenen seviyeyle tutarlı olarak artıyor (2→12 için FKGL 6.4→10.9). Ancak model ölçeği sıkıştırıyor. Düşük seviyelerde hedefin üstünde kalıyor, çünkü eğitim verisinde gerçekten çok sade hedef cümle az (`results/data_grade_distribution.png`).
- **Varsayılan davranış muhafazakâr:** Oracle seviyesinde model ASSET cümlelerinin %39'unu hiç değiştirmiyor. Bu, WikiAuto'nun çok az değişiklik içeren çiftlerinden geliyor. Daha düşük bir seviye istemek bu eğilimi kırıyor ve SARI'yi belirgin şekilde artırıyor: doğrulamada seçilen `<grade_4>` ile ASSET testinde **41.44**. Bu, aynı protokolle ayarlanan ACCESS'in 40.13'ünün üstünde, MUSS'un 44.15'inin altında.
  - **Bedeli:** Anlam korunumu biraz düşüyor (BERTScore 0.980 → 0.973) ve metin %25 kısalıyor. `<grade_2>` daha da çok siliyor; insan değerlendirmesi bunu ölçmek için var.
- **Kontrolsüz modele kıyasla:** Kontrol token'ı ASSET ve OneStop'ta küçük bir SARI artışı sağlıyor, TurkCorpus'ta sağlamıyor. TurkCorpus referansları çoğunlukla parafraz içerdiği için seviye düşürmeyi daha az ödüllendiriyor. Asıl kazanç ortalama SARI değil, seviyenin kullanıcı tarafından seçilebilmesi.
- **`<SEP>` artığı:** WikiAuto'da bölünen hedef cümleler `<SEP>` ile ayrılıyordu ve model bunu öğrendi (ASSET tahminlerinin 46/359'unda var). Oracle satırları bu artıkla hesaplandı; temizlenince ASSET SARI'si en fazla 0.14 değişiyor (34.50 → 34.64), yani sonuçları etkilemiyor. Sabit token satırı temiz çıktıyla ölçüldü. `simplify.py` artık çıktıdan temizliyor, `prepare_data.py` de sonraki eğitimler için veriden siliyor.
- **Seviye çeviride korunuyor:** İngilizcede istenen seviye sırası Türkçede de korunuyor. Orijinal metinlerin Ateşman skoru 50.9 ("orta"); `<grade_2>` çevirisinde 80.8 ("kolay").

## Repo yapısı

```
src/common.py          seviye token'ları, FKGL, cümle bölme, yardımcılar
src/prepare_data.py    veri indirme, temizleme, etiketleme, bölme
src/train.py           BART fine-tune (Seq2SeqTrainer)
src/simplify.py        çıkarım: cümle ve paragraf sadeleştirme
src/sari.py            EASSE uyumlu corpus SARI
src/evaluate_model.py  test setlerinde metrikler + karşılaştırma grafiği
src/control_curve.py   seviye kontrol grafiği
src/select_grade.py    sabit token'ı doğrulamada seçip testte ölçer
src/human_eval.py      kör insan değerlendirme formu + özet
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
