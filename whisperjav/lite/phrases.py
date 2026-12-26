"""What the small translation models do not know: the stock lines of this material.

They were trained on web text and read, for example, イク as a name and 舐める as nonsense. Two lists put that right
without a larger model:

  REWRITES  words written another way before translation, in Japanese the models understand;
  STOCK     whole short sentences with their translations. Only a sentence that is nothing but the stock line is
            replaced, so a wrong entry can never damage a longer one.
"""

import re
from typing import Dict, Optional

# (pattern, replacement), in order. Only katakana イ counts as the verb イク here: いく and いった are also "go" and "said".
REWRITES = [(re.compile(pattern), plain) for pattern, plain in (
    (r"(?<![ァ-ヶー])イ[キき]そう", "絶頂しそう"),
    (r"(?<![ァ-ヶー])イ(?:カ|か)せ", "絶頂させ"),
    (r"(?<![ァ-ヶー])イ(?:ッ|っ)?(?:ちゃ|チャ)", "絶頂しちゃ"),
    (r"(?<![ァ-ヶー])イ(?:ッ|っ)(?=[たてだで])", "絶頂し"),
    (r"(?<![ァ-ヶー])イ[クく](?![ァ-ヶー])", "絶頂する"),
    (r"舐", "な"),
    (r"エッチな(?=体|身体|カラダ)", "セクシーな"),
    (r"エッチな(?=子|人|女)", "いやらしい"),
    (r"中に出し", "中で射精し"),
    (r"お?(?:ちんちん|チンチン|ちんぽ|チンポ)", "ペニス"),
)]

# Japanese (a pattern for the whole sentence, without its punctuation) | English | Traditional | Simplified
_TABLE = """
(もう)?イ[クく](よ)?|もういく|(もう)?([イい][クく]){2,}(よ)?|I'm coming!|要去了！|要去了！
(もう|また)?[イい][ッっ]ちゃ(う|いそう)(よ)?|I'm going to come!|快要去了！|快要去了！
(もう)?[イい][キき]そう(です|だよ)?|I'm about to come.|快要去了。|快要去了。
イ[ッっ]ちゃった(ね)?|I came.|去了。|去了。
イ[ッっ]た(の)?|Did you come?|去了嗎？|去了吗？
イ[ッっ]て(いい)?(よ)?|You can come.|可以去了。|可以去了。
(一緒|いっしょ)にイこう|Let's come together.|一起去吧。|一起去吧。
(すごい|すごく|めっちゃ)?(気持ち|きもち)(いい|良い)(です|よ|ね)*|It feels so good.|好舒服。|好舒服。
(気持ち|きもち)(いい|良い)(の|ですか)|Does it feel good?|舒服嗎？|舒服吗？
(気持ち|きもち)(よかった|良かった)(です|よ|ね)*|That felt good.|很舒服。|很舒服。
(だめ|ダメ|駄目)(だよ|だって|です|よ)?|No, don't.|不行。|不行。
(もう)(だめ|ダメ|駄目)|I can't take any more.|我不行了。|我不行了。
もう無理|I can't anymore.|我不行了。|我不行了。
いや(だ|です)?|No.|不要。|不要。
やめて(よ)?|Stop.|不要這樣。|不要这样。
やめないで|Don't stop.|不要停。|不要停。
もっとして|Keep going.|再來。|再来。
もっと強く|Harder.|再用力一點。|再用力一点。
もっと奥(まで|に)?|Deeper.|再深一點。|再深一点。
(優しく|やさしく)(して)?(ね)?|Be gentle.|溫柔一點。|温柔一点。
ゆっくり(して)?(ね)?|Slowly.|慢一點。|慢一点。
いいよ|It's okay.|可以喔。|可以哦。
(恥ずかしい|はずかしい)(です|よ)?|I'm embarrassed.|好害羞。|好害羞。
(恥ずかしい|はずかしい)から見ないで|Don't look, I'm embarrassed.|好害羞，不要看。|好害羞，不要看。
見ないで|Don't look.|不要看。|不要看。
触って(いい|もいい)(ですか)?|Can I touch you?|可以摸嗎？|可以摸吗？
触って|Touch me.|摸我。|摸我。
[舐な]めて|Lick it.|舔這裡。|舔这里。
入れて(ください)?|Put it in.|放進來。|放进来。
抜いて|Take it out.|拔出來。|拔出来。
出して(いい)?(よ)?|Let it out.|射出來吧。|射出来吧。
(もう)?出そう|I'm about to come.|快射了。|快射了。
(もう)?出ちゃう|I'm going to come.|要射了。|要射了。
(いっぱい|たくさん)出たね|You came a lot.|射了好多。|射了好多。
中に出して(いい)?(よ)?|Come inside me.|射在裡面。|射在里面。
中に出さないで|Don't come inside.|不要射在裡面。|不要射在里面。
(脱いで|服を?脱いで)|Take off your clothes.|把衣服脫掉。|把衣服脱掉。
(足|脚)(を)?(開いて|広げて)|Spread your legs.|把腿張開。|把腿张开。
(力|ちから)(を)?抜いて(ね)?|Relax.|放輕鬆。|放轻松。
こっち(を)?(向いて|見て)|Look at me.|看這邊。|看这边。
そこ(が|は)?(いい|気持ちいい)|Right there.|就是那裡。|就是那里。
そこ(は)?(だめ|ダメ|駄目)|Not there.|那裡不行。|那里不行。
(すごく|すごい|もう)?(濡れて)(い)?る(よ|ね)?|You're so wet.|好濕。|好湿。
(硬く|固く)なって(き)?(い)?[るた](よ|ね)?|You're getting hard.|變硬了。|变硬了。
敏感だね|You're so sensitive.|好敏感。|好敏感。
(大きい|おっきい)(です)?(ね)?|It's so big.|好大。|好大。
エッチだ?(ね|な)?|You're so naughty.|好色喔。|好色哦。
(かわいい|可愛い)(です)?(ね|よ)?|You're so cute.|好可愛。|好可爱。
(綺麗|きれい)(です|だ)?(ね|よ)?|You're beautiful.|好漂亮。|好漂亮。
キスして|Kiss me.|吻我。|吻我。
キスしよう|Let's kiss.|來接吻吧。|来接吻吧。
(大好き)(です|だよ)?|I love you.|最喜歡你了。|最喜欢你了。
(好き)(です|だよ)?|I like you.|喜歡你。|喜欢你。
(ずっと)好き(でした|だった)|I've always loved you.|我一直喜歡你。|我一直喜欢你。
(二人|ふたり)きり(です|だ)?ね|We're all alone.|只有我們兩個人呢。|只有我们两个人呢。
(内緒|ないしょ)(だよ|です|にして)?(ね)?|Keep it a secret.|要保密喔。|要保密哦。
声(を)?(出して)|Let me hear your voice.|叫出聲來。|叫出声来。
声(を)?(出さないで|我慢して)|Keep your voice down.|不要出聲。|不要出声。
どう|How is it?|怎麼樣？|怎么样？
いただきます|Let's eat.|我開動了。|我开动了。
(お疲れ様|お疲れさま|おつかれさま)(です|でした)?|Good work.|辛苦了。|辛苦了。
(よろしく|宜しく)(お願いします|おねがいします)|Nice to be working with you.|請多多指教。|请多多指教。
(お)?(久しぶり|ひさしぶり)(です)?(ね)?|Long time no see.|好久不見。|好久不见。
(嘘|うそ|ウソ)(でしょ|だ)(う)?|You're kidding.|騙人的吧。|骗人的吧。
"""
_COLUMNS = ("en", "zh-hant", "zh-hans")
_NOT_TEXT = re.compile(r"[\s、。，．,.!?！？…‥・ー〜~♡♥]+")


def _stock() -> list:
    rows = []
    for line in _TABLE.strip().splitlines():
        # The pattern may hold "|" itself, so the three translations are taken from the end.
        pattern, *translations = line.rsplit("|", len(_COLUMNS))
        rows.append((re.compile(pattern), dict(zip(_COLUMNS, translations))))
    return rows


_STOCK = _stock()


def stock_line(sentence: str) -> Optional[Dict[str, str]]:
    """The translations of a sentence that is a stock line by itself, or said several times over."""
    core = _NOT_TEXT.sub("", sentence)
    if not core or len(core) > 40:
        return None
    once = re.sub(r"^(.{2,}?)\1+$", r"\1", core)
    asked = sentence.rstrip().endswith(("？", "?"))
    for pattern, translations in _STOCK:
        if pattern.fullmatch(once) or pattern.fullmatch(core):
            # A question only where the entry is one; otherwise the model, which sees the mark, does better.
            return translations if translations["en"].endswith("?") == asked else None
    return None


def plain_wording(sentence: str) -> str:
    for pattern, plain in REWRITES:
        sentence = pattern.sub(plain, sentence)
    return sentence
