# サンタの声の贈り物

導入すると、Museが専用のサイドチャットを開いて、まず声の見本を生成して聞かせてくれます。
声の高さや怖くない感じをそこで相談して決めてから、アプリが作られます。
あなたは見本を聞いて感想を言うだけで大丈夫です。
手紙の文章を入力すると、優しいおじいさんサンタの声で読み上げる音声を作り、
封筒を開ける演出つきで子どもに見せられる、Muse用のアプリ＋生成パッケージです。

- 大人が文章を入力すると、生成キューに入ります。完了や要確認の結果はサイドチャットで通知します
- 大人が再生確認してから「これでOK！手紙を見せる」を押すと、
  試聴した版が承認され、「サンタさんからメールが届いているよ！」の封筒画面になる
- 封筒をタップすると手紙が開き、サンタの声が流れます。再生が始まらない場合は「▶ サンタの声をきく」を押します
- 音声は WAV で再生でき、共有用の M4A（AAC）もダウンロードできます

声はローカルで生成します（Irodori-TTS）。外部の音声APIは使いません。
優しいおじいさんを想定した見本の声を使い、1文ずつ、直前の文から続けて生成します。
各文は読みで照合し、言葉の崩れや二重読みがあれば候補を作り直します。
連結した声は既定で半音2つ分高くし、全文の照合を通過したものを完成品にします。

## 導入方法

自分のMuseに、このフォルダ（または公開URL）を渡して、こう言うだけです。

> SKILL.mdを読んで入れて

あとはMuseが、モデルの取得、アプリ作成、生成の定期処理まで行います。

## 必要なもの

- Muse
- ディスク空き容量10GB以上が目安です。モデル、依存関係、キャッシュに約8〜10GBかかります
- Git、curl、Python 3.12、uv、ffmpeg（rubberband・loudnorm・silenceremove と AAC 対応）、flock（キュー用）
- CPUで生成できます。1件あたり数分〜20分ほどが目安です。文の数や再生成の回数で変わり、ジョブの既定期限は75分です

## 使い方

1. アプリを開いて手紙の文章を入力し、送信する
2. 生成が終わると通知が来るので、再生して確認する
3. 「これでOK！手紙を見せる」を押して、封筒画面を子どもに見せる
4. 子どもが封筒をタップすると、手紙とサンタの声が開く

## 精度が高い書き方

- **1文は20〜30文字がおすすめ**（上限40文字）
- **全体は150文字前後がおすすめ**（上限200文字・20文）
- 「。」「！」「？」「!」「?」「．」「…」と改行で区切って、1文ずつ生成します。「、」は文の途中に残ります
- 「うん。」「はい！」のような短い相づちは前後の文と合わせると安定しやすくなります
- 笑い声は「ホウホウホウ」と書いてください。「ホッホッホー」なども生成時にこの表記にそろえます
- 文字数は笑い声を置き換えたあとに数えます。各行の前後の空白と改行は除きます

例:

```
ホウホウホウ！メリークリスマス！今年もいい子にしてたかな？
パパとママのお話はちゃんと聞けてるかな？
欲しかったプレゼントは、ちゃんと用意しておくからね。

またクリスマスに遊びにいくからね。
ホウホウホウ
```

## コマンドで確認・生成する

モデル導入前でも入力チェックを試せます。アプリも同じコマンドで分割と文字数を確認します。

```bash
python3.12 scripts/santa_generate.py --check --text 'ホウホウホウ！メリークリスマス！'
```

導入後は UTF-8 のテキストファイルから生成できます。

```bash
python3.12 scripts/santa_generate.py --text-file letter.txt --out out/santa.wav \
  --result-json out/santa-result.json
```

`--out` は出力の基準名です。成功時は `DONE <generation>` が表示されます。
`out/santa.versions/<generation>/` に WAV、M4A、両形式の SHA-256 を記録した `manifest.json` が保存されます。
`--result-json` には終了コード、理由、再試行の可否が記録されます。未評価の候補があり合格候補がない場合はコード2、全候補を評価して全落ちした場合はコード3です。

声の設定は `$SANTA_HOME/voice.json` に保存できます。ピッチやフォルマントを聞き比べるときは、
同じ `--out` と作業フォルダに加えて、別の出力基準名を `--preview-out` で指定します。

```bash
python3.12 scripts/santa_generate.py --rejoin-only --work-dir out/santa-work \
  --out out/santa.wav --preview-out out/santa-preview.wav --formant preserved
```

プレビューの WAV と M4A は `out/santa-preview.previews/<generation>/` に保存されます。
モデルのハッシュ検証、ASRの依存ロック、設定とキューの実装手順は [SKILL.md](SKILL.md) を参照してください。

## テスト

モデルを読み込まずに回帰テストを実行できます。音声ペアのテストでは合成したテスト波形と ffmpeg を使います。

```bash
python3.12 -B -m unittest discover -s tests -v
```

## ライセンス

このリポジトリのスクリプト・文書・声の見本は [MIT ライセンス](LICENSE) です。

このリポジトリには、下記のモデルやコードの本体は含まれていません。導入時に各配布元から取得します。

| 使うもの | ライセンス |
|---|---|
| 音声合成エンジン [Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（Aratako氏） | MIT |
| モデル [Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF)（元モデル [Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)） | MIT |
| codec [Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) | MIT |
| 音声認識 [faster-whisper](https://github.com/SYSTRAN/faster-whisper)（SYSTRAN） | MIT |
| モデル [Systran/faster-whisper-medium](https://huggingface.co/Systran/faster-whisper-medium) | MIT |

同梱の `assets/santa-ref.wav.b64` は、このパッケージ用に Irodori-TTS で生成した声の見本です。
使う前に `base64 -d assets/santa-ref.wav.b64 > assets/santa-ref.wav` で復元してください。

### 利用上の制限

Irodori-TTS のモデルカードでは、ライセンスとは別に次の倫理上の制限が定められています。このパッケージを使う場合も従ってください。

- 本人の明確な同意なしに、実在の人（声優、有名人、公人など）の声をクローンしたり、なりすましたりしない。
- 人をだますことを目的としたディープフェイクや、偽情報を広める音声を作らない。
- 生成した音声の使い方が、各地域の法令に合っているかは利用者の責任で確認する。

最新の条件は各モデルカードを確認してください。

## 注意

住所・電話番号・学校名など、個人を特定できる情報は入力しないでください。呼び方はひらがなで書くと読み間違いを減らせます。
