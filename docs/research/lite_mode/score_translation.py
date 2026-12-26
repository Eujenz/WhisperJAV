"""Lite's Japanese-Chinese translation by way of English, against a model that translates directly.

    python docs/research/lite_mode/score_translation.py WORK [DIRECT]       # from the repository root
    needs: sacrebleu, opencc; for DIRECT also ctranslate2 and sentencepiece

1,500 sentences of the Tatoeba Challenge test set, scored in Simplified Chinese; stock phrases are translated as in a
film. DIRECT is a folder with a CTranslate2 model and its source.spm and target.spm: in the study
guxiangzhuier/opus-mt-ja-zh-jav-ct2-int8.
"""

import random
import sys
import urllib.request
from pathlib import Path

import sacrebleu
from opencc import OpenCC

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from whisperjav.lite.translate import SubtitleTranslator  # noqa: E402

TATOEBA = "https://raw.githubusercontent.com/Helsinki-NLP/Tatoeba-Challenge/master/data/test/jpn-zho/test.txt"


def main() -> None:
    work, direct = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None
    test_set = work / "tatoeba-jpn-zho.txt"
    if not test_set.exists():
        urllib.request.urlretrieve(TATOEBA, test_set)
    simplified = OpenCC("t2s").convert
    pairs = [line.split("\t") for line in test_set.read_text(encoding="utf-8").splitlines()]
    pairs = [(p[2], simplified(p[3])) for p in pairs if p[1].startswith("cmn")]
    random.Random(1).shuffle(pairs)
    japanese, chinese = zip(*pairs[:1500])

    def report(name: str, lines) -> None:
        lines = [simplified(line) for line in lines]
        print(f"{name:24s} chrF {sacrebleu.corpus_chrf(lines, [chinese]).score:.1f}   "
              f"BLEU {sacrebleu.corpus_bleu(lines, [chinese], tokenize='zh').score:.1f}", flush=True)

    made = SubtitleTranslator()(japanese, ["zh-hans", "zh-hant"])
    report("lite, Simplified", made["zh-hans"])
    report("lite, Traditional", made["zh-hant"])
    if direct:
        import ctranslate2
        import sentencepiece

        source, target = (sentencepiece.SentencePieceProcessor(model_file=f"{direct}/{side}.spm")
                          for side in ("source", "target"))
        model = ctranslate2.Translator(direct, compute_type="int8")
        pieces = [source.encode(line, out_type=str) + ["</s>"] for line in japanese]
        report("direct model, beam 4", [target.decode(result.hypotheses[0]) for result in
                                        model.translate_batch(pieces, beam_size=4, max_batch_size=32)])


if __name__ == "__main__":
    main()
