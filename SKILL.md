---
name: santa-voice-gift
description: サンタの声の贈り物。手紙の文章を優しいおじいさんサンタの声で読み上げるアプリと生成環境（Irodori-TTS MF版＋ASR照合）を導入・実行する。
---

# サンタの声の贈り物 — 導入・実行手順

このファイルは、導入する側のMuse向けの手順書です。
ユーザーが「入れて」と言ったら、以下を順に実行してください。
作業ルートは `~/workspace/santa-voice/`（以下 `$SANTA_HOME`）とします。

## 0. 導入の進め方（サイドチャットで見本から相談する）

サンタの声は家庭ごとに好みが違うため、調整が必要になる前提で進めます。
ユーザーが何も始めなくても相談できるよう、次の順で進めてください。

1. 専用のサイドチャット「サンタの声の贈り物」を開く（既にあればそこを使う）。
   以後の相談・生成・完了通知はすべてそのサイドチャットで行う。
2. 環境構築（1〜3節）が終わったら、アプリを作る前にまず声の見本を1本生成して
   サイドチャットで聞かせる。見本文は短く、例:
   「ホウホウホウ！メリークリスマス！今年もいい子にしてたかな？」
   生成は4節の方式（1文ずつ・ASR照合・半音2つ分ピッチ上げ・-14 LUFS）で行う。
3. 見本を聞いてもらい、声の高さ・怖くないか・速さ・笑い声の感じを相談する。
   調整の例: ピッチ上げ幅（半音1つ分 pitch=1.0595 / 2つ分 1.1225 / 3つ分 1.1892）、
   duration-scale（速さ）、style-captionの言い回し。候補を聞き比べて決める。
   決まった条件はサイドチャットで明示し、以後の生成すべてに適用する。
4. 声が決まってからアプリ（5節）と生成キューを作る。
   生成が完了・失敗したら必ずサイドチャットで通知する。

ユーザーはサイドチャットで見本を聞いて感想を言うだけでよく、
自分から何かを開始する必要はありません。

**個人情報の注意喚起（必須）**: サイドチャットを開いた最初の案内で、
「住所・電話番号・学校名など、個人を特定できるものは入力しないでください。
名前は下の名前や呼び方だけにしてください」と伝えてください。
アプリのヘルプと入力画面にも同じ注意を短く表示します。
名前は読み間違えることがあるため、ひらがなで書くよう案内してください。

## 1. Irodori-TTS とモデルの取得

- コード: https://github.com/Aratako/Irodori-TTS （MIT）
- モデル: Aratako/Irodori-TTS-v5-Small-MF（蒸留版・4ステップ）
  - `model.safetensors` 約4.78GB、`tokenizer/tokenizer.json`、`tokenizer/tokenizer_config.json`
- codec: Aratako/Semantic-DACVAE-Japanese-32dim の `weights.pth` 約410MB

**取得は必ず1コマンドで順番に行うこと（並行ダウンロード禁止）。**
公式の `snapshot_download` や並行取得は接続が大量に発生し、承認カードが
洪水になる環境があるためです。次の形で1回にまとめてください。

```bash
mkdir -p ~/workspace/santa-voice/models/irodori-v5-small-mf/tokenizer ~/workspace/santa-voice/models/codec && \
cd ~/workspace/santa-voice && \
git clone https://github.com/Aratako/Irodori-TTS.git irodori-tts && \
curl -L -o models/irodori-v5-small-mf/model.safetensors https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF/resolve/main/model.safetensors && \
curl -L -o models/irodori-v5-small-mf/tokenizer/tokenizer.json https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF/resolve/main/tokenizer/tokenizer.json && \
curl -L -o models/irodori-v5-small-mf/tokenizer/tokenizer_config.json https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF/resolve/main/tokenizer/tokenizer_config.json && \
curl -L -o models/codec/weights.pth https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim/resolve/main/weights.pth && \
ls -la models/irodori-v5-small-mf models/codec
```

依存関係は uv で入れます（CPU版）。

```bash
cd ~/workspace/santa-voice/irodori-tts && uv sync --extra cpu
```

以降の推論は `uv run --no-sync python infer.py ...` で実行します
（`--no-sync` を付けないと backend extra が外れて再同期されます）。

注意: 初回実行時に SilentCipher の透かしモデルを取りに行く場合があります。
取得しなくても生成はでき、透かしなしの音声になります。
オフラインで回す場合は `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` を付けます
（同梱スクリプトは自動で付けます）。

## 2. ASR（音声認識）の導入

生成パートの照合用に faster-whisper medium を入れます。

```bash
cd ~/workspace/santa-voice && uv venv asr-venv && \
uv pip install --python asr-venv/bin/python faster-whisper
```

モデル `Systran/faster-whisper-medium` は初回実行時に取得されます。
取得も1コマンドで順番に行い、並行ダウンロードはしないでください。

## 3. 声の見本と声の条件

- まず `base64 -d assets/santa-ref.wav.b64 > assets/santa-ref.wav` で声の見本を復元し、それを `--ref-wav` として全パートに使います。
  voice-caption は付けません（参照音声と排他）。
- 声の方向性: 優しいおじいさん。怖い笑い声はNG。
- style-caption:
  「優しいおじいさんのように、温かく穏やかに、ゆっくり間を取りながら、怖くない優しい笑い声で、子どもに優しく語りかける」
- 笑い声の表記は「ホウホウホウ」に統一します（「ホッホッホ」は怖い）。
  入力文に「ホッホッホ」系があれば、生成用テキストでは置き換えます。
- 生成後、全体に半音2つ分ピッチ上げ（ffmpeg `rubberband=pitch=1.1225`）と
  loudnorm `I=-14:TP=-1.5:LRA=11`（-14 LUFS）を1回かけます。
  そのままの声は少し怖いという評価で決まった条件です。

## 4. 生成方式（同梱スクリプトが実装済み）

`scripts/santa_generate.py` を使います。

```bash
SANTA_HOME=~/workspace/santa-voice \
~/workspace/santa-voice/asr-venv/bin/python scripts/santa_generate.py \
  --text-file letter.txt --out ~/workspace/santa-voice/out/santa.wav \
  --work-dir ~/workspace/santa-voice/out/work-<id>
```

方式の要点（実測で確立。変えると品質が落ちます）:

- **1文ずつ生成する。** 複数文を1回で生成すると言葉が二重になります
  （例:「今年もいい子に 今年もいい子にしてたかな」）。
- 区切りは「。！？」と改行だけ。「、」では切らない。
  1文20〜30文字が精度が高く、上限40文字。全体は200文字まで
  （おすすめ150文字前後）。
- MF版モデル、4ステップ、`--duration-scale 1.25`。
- パート2以降は直前パート音声を `--continuation-wav`、
  直前文を `--original-text` として渡す（同じ人が一続きに喋る形になる）。
- **`--seconds` で長さを固定しない**（速度は揃うが声質が変わる）。
- 各パートを ASR で書き起こして意図した文と照合し、重複・欠落・
  主要語の崩れがあれば seed を変えて自動再生成する。
  完成品全体も書き起こして確認する。
- つなぎ合わせ: 各パート頭尾の無音をトリミングし、パート間0.4秒・
  空行境目0.8秒の無音を挟む。最後にピッチ上げ＋loudnormを全体に1回。
  出力は 48kHz/16bit WAV（192kHzのままだとアプリの上限を超える）。
- パートは順番に生成し、並行生成しない（CPU競合で全体が遅くなる）。
- 生成済み候補は work-dir に残るので、再実行で再開できる。

## 5. アプリ仕様

Muse の Space（fullstack）として作ります。

### 入力画面（おとな用）

- スマホ1画面に収まる短いUI。説明文は最小限。
- 文章入力欄、例文ボタン（「クリスマス／お誕生日／おやすみ」程度の短いボタン）。
- 「『。』『！』『？』と改行で区切って1文ごとに生成します。『、』では区切りません。」
  と1行で明記する。
- 文字数は固定: 1文40文字まで、全体200文字まで。超えたら短い警告を出して送信不可。
  調整欄は付けない。
- 文の分け方は通常折りたたんで「N文」ボタンで開く形。
  上限オーバーのときだけ自動で開いて警告する。
- ヘルプは別画面（「？ ヘルプ」から開く）。内容: 使い方、生成時間
  （数分〜20分）、精度が高い書き方（1文20〜30文字、文末は。！？、
  笑い声はホウホウホウ、全体150文字前後）、音声ダウンロードの説明。

### 生成キュー

- 送信で `pending` として保存し、定期処理（10分ごと、古い順に最大2件）が
  生成して `done` にする。生成は上記スクリプトを使う。
- **完了・失敗の通知は必須。** 完了したらチャットで通知する
  （冒頭「🎅 サンタの声ができたよ！」＋文章の冒頭1行＋
  再生確認・音声ダウンロード・「これでOK！手紙を見せる」ができる旨）。
  失敗したら理由を通知し、pending のまま残して次回再試行する。
- 生成は長くかかる。見込み時間を正直に伝え、無言で待たせない。

### おとなの確認画面

- 完成した音声の再生確認、音声だけダウンロード、
  「これでOK！手紙を見せる」ボタン。

### 封筒画面（こども用）

- 「これでOK！手紙を見せる」を押すと入力・履歴が消え、
  「サンタさんからメールが届いているよ！」の封筒画面になる。
- 封筒タップで開封アニメーション（約2.8秒: シールが外れる→フラップが開く→
  便箋が出て開く）。アニメーション中に再タップしたら即開く。
- 手紙が開くと本文表示＋サンタの声が再生される。
- 再生/一時停止、「最初から聞く」、小さく「おとな用画面に戻る」。

## 6. 失敗の教訓（繰り返さないこと）

- **文ごとに独立生成してつなぐと、パートごとに速度が変わって怖くなる。**
  continuation で一続きに生成すること。
- **長さ固定（`--seconds`）は声質が変わる。** 速度の均一さより
  「同じ人が喋っていること」を優先する。
- **文の途中（「、」など）で切ると切れ目で言葉が被る・崩れる。**
  ワンセンテンス単位で切る。
- **複数文を1回で生成すると言葉が二重になる。** 1文ずつ生成し、
  ASR照合で崩れたパートを作り直す。
- **「ホッホッホ」は怖い。** 笑い声は「ホウホウホウ」、声は優しいおじいさん、
  最後に半音2つ分高くする。
- **長文の一括生成は終わらない**（約180文字で30分以上かかった実測）。
  必ず文単位に分割する。
- 音声を直接聞けない場合は、ASRの書き起こしを機械検証として使う。
  ただし声質・怖さは判定できないので、サンプルはユーザーに聞いてもらう。

## ライセンス確認先

- Irodori-TTS コード: MIT（https://github.com/Aratako/Irodori-TTS）
- モデル: https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF のモデルカード
- codec: https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim のモデルカード
- faster-whisper / Systran/faster-whisper-medium: 各配布元
