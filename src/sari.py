"""Corpus düzeyinde SARI (Xu vd., 2016), EASSE ile aynı tanım.

Neden kendi uygulamamız? HuggingFace `evaluate` paketindeki "sari", hiç silme
yapmayan bir sisteme silme puanı olarak 1 veriyor; bu yüzden "girdiyi aynen
kopyala" baz çizgisi ASSET'te ~55 alıyor. Literatürdeki sonuçlar (ACCESS, MUSS,
ASSET makalesi) EASSE ile raporlanır ve orada kopya baz çizgisi ~20'dir.
Karşılaştırılabilir olmak için EASSE'nin `corpus_sari` varsayılanları burada
yeniden uygulanmıştır:
  * küçük harf + sacrebleu 13a tokenizasyonu
  * 1-4 gram; ekleme ikili (binary), koruma/silme referans sayısıyla ağırlıklı
  * "macro" birleştirme (her n-gram derecesinin F1'i ayrı hesaplanıp ortalanır;
    Xu vd.'nin Java uygulamasıyla aynı)
  * silme için F1
Örnek başına referans sayısı değişebilir (OneStopEnglish'te 1, ASSET'te 10).
"""

from __future__ import annotations

from collections import Counter

from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

NGRAM_ORDER = 4
_tok = Tokenizer13a()


def _normalize(s: str) -> str:
    return _tok(s.lower().strip())


def _ngrams(sentence: str) -> list[Counter]:
    tokens = sentence.split()
    return [Counter(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)) for n in range(1, NGRAM_ORDER + 1)]


def _scale(c: Counter, k: int) -> Counter:
    return Counter({key: v * k for key, v in c.items()})


def _f1(correct: float, sys_total: float, ref_total: float) -> float:
    p = correct / sys_total if sys_total > 0 else 0.0
    r = correct / ref_total if ref_total > 0 else 0.0
    return 2 * p * r / (p + r) if p > 0 and r > 0 else 0.0


def corpus_sari_parts(sources: list[str], predictions: list[str], references: list[list[str]]) -> dict:
    """Ekleme / koruma / silme alt puanlarını ve SARI'yi döndürür (0-100)."""
    assert len(sources) == len(predictions) == len(references)
    # stats[işlem] = [doğru, sistem_toplam, referans_toplam] her n için
    stats = {op: [[0.0, 0.0, 0.0] for _ in range(NGRAM_ORDER)] for op in ("add", "keep", "del")}

    for src, hyp, refs in zip(sources, predictions, references):
        src_ng = _ngrams(_normalize(src))
        hyp_ng = _ngrams(_normalize(hyp))
        refs_n = [_ngrams(_normalize(r)) for r in refs]
        k = len(refs)
        for n in range(NGRAM_ORDER):
            ref_ng = Counter()
            for r in refs_n:
                ref_ng += r[n]
            s, h = src_ng[n], hyp_ng[n]

            # EKLEME (ikili): sistemin kaynağa eklediği n-gram'lar
            hyp_add = set(h) - set(s)
            ref_add = set(ref_ng) - set(s)
            st = stats["add"][n]
            st[0] += len(hyp_add & set(ref_ng))
            st[1] += len(hyp_add)
            st[2] += len(ref_add)

            # KORUMA (ağırlıklı)
            s_k, h_k = _scale(s, k), _scale(h, k)
            hyp_keep = s_k & h_k
            ref_keep = s_k & ref_ng
            st = stats["keep"][n]
            st[0] += sum((hyp_keep & ref_keep).values())
            st[1] += sum(hyp_keep.values())
            st[2] += sum(ref_keep.values())

            # SİLME (ağırlıklı)
            hyp_del = s_k - h_k
            ref_del = s_k - ref_ng
            st = stats["del"][n]
            st[0] += sum((hyp_del & ref_del).values())
            st[1] += sum(hyp_del.values())
            st[2] += sum(ref_del.values())

    parts = {op: 100 * sum(_f1(*stats[op][n]) for n in range(NGRAM_ORDER)) / NGRAM_ORDER for op in stats}
    parts["SARI"] = (parts["add"] + parts["keep"] + parts["del"]) / 3
    return parts


def corpus_sari(sources: list[str], predictions: list[str], references: list[list[str]]) -> float:
    return corpus_sari_parts(sources, predictions, references)["SARI"]
