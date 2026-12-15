---
name: santa-voice-gift
description: サンタの声の贈り物。手紙の文章を優しいおじいさんサンタの声で読み上げるアプリと生成環境（Irodori-TTS MF版＋ASR照合）を導入・実行する。
---

# サンタの声の贈り物 — 導入・実行手順

Muse への導入手順です。以下は Linux の Bash を想定しています。作業ルートは
`~/workspace/santa-voice`、パッケージの絶対パスは `$SANTA_PACKAGE` とします。

## 0. 導入の進め方

1. 専用のサイドチャット「サンタの声の贈り物」を開き、相談と完了・失敗の通知に使う。
   最初に「住所・電話番号・学校名など、個人を特定できる情報は入力しないでください。
   呼び方だけをひらがなで書いてください」と案内する。
2. 1〜3節の導入確認後、既定の声で短い見本を1本生成する。
   見本文は「ホウホウホウ！メリークリスマス！今年もいい子にしてたかな？」など。
3. 声の高さ、速さ、笑い声の感じを聞いてもらう。高さを比較する場合は `--rejoin-only` で
   半音1つ分 `1.0595`、2つ分 `1.1225`、3つ分 `1.1892` を試せる。
   `--formant preserved` も聞き比べ、おじいさんらしさを保てるか確認する。
   速さや話し方の比較は別の作業フォルダで生成し直す。
4. 合意した設定を `$SANTA_HOME/voice.json` に保存し、サイドチャットで共有する。
   キューは保存済みの設定を使う。声が決まったら5節のアプリとキューを作る。

## 1. 前提ツールと Irodori-TTS

パッケージのルートで始めます。

```bash
export SANTA_PACKAGE="$PWD"
export SANTA_HOME="$HOME/workspace/santa-voice"
mkdir -p "$SANTA_HOME"
df -h "$SANTA_HOME"
```

モデル、CPU版 PyTorch、Whisper medium、uv のキャッシュに約8〜10GBを使います。
作業音声の分も含め、10GB以上の空きを確保してください。Git、curl、Python 3.12、
uv、ffmpeg、flock（キュー用）が必要です。Debian / Ubuntu 系では次のコマンドで
システムツールを導入できます。uv は [公式の導入手順](https://docs.astral.sh/uv/getting-started/installation/) に従って PATH に追加します。

```bash
sudo apt-get install git curl ffmpeg util-linux
```

```bash
python3.12 --version
uv --version
filters="$(ffmpeg -hide_banner -filters)"
for filter in rubberband loudnorm silenceremove; do
  grep -qw "$filter" <<< "$filters" || { echo "ffmpeg: $filter がありません" >&2; exit 1; }
done
ffmpeg -hide_banner -encoders | grep -w aac
```

rubberband がなければ、librubberband を有効にした ffmpeg を導入します。
torchcodec 用に ffmpeg の共有ライブラリも使える環境を用意します。

コードは [レビューで確認したコミット](https://github.com/Aratako/Irodori-TTS/commit/671c62b078acc6477662488d12da8e5814029e45) に固定します。
モデルは [MF版](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF/commit/add78d8687cf8b99808ca79adf2212e1c3ee2aa6)、
[codec](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim/commit/47376ee24834d7a05a48ebabfe3cde29b3c5e214)、
[Whisper medium](https://huggingface.co/Systran/faster-whisper-medium/commit/08e178d48790749d25932bbc082711ddcfdfbc4f) を固定します。

下のブロックをまとめて実行します。モデルは1ファイルずつ順番に取得します。
中断したら同じブロックを再実行します。大容量ファイルは `.part` から再開します。
既存ファイルと取得したファイルは、トークナイザーや設定も含めた全8ファイルを
[SHA-256 マニフェスト](scripts/model-sha256.txt) と照合します。ハッシュが一致した取得ファイルだけを正式名に移します。
ハッシュは固定版のローカル実ファイルから採取しています。大容量3ファイルは公開値とも一致しています。

```bash
(
  set -euo pipefail
  cd "$SANTA_HOME"
  if [[ ! -d irodori-tts/.git ]]; then
    git clone https://github.com/Aratako/Irodori-TTS.git irodori-tts
  fi
  git -C irodori-tts checkout --detach 671c62b078acc6477662488d12da8e5814029e45

  verify_model_file() {
    local file="$1" sha="$2"
    [[ -f "$file" ]] && printf '%s  %s\n' "$sha" "$file" | sha256sum --check --status
  }

  download() {
    local url="$1" dest="$2" mode="${3:-fresh}"
    local partial="$dest.part" sha
    sha="$(awk -v dest="$dest" '$2 == dest {print $1}' "$SANTA_PACKAGE/scripts/model-sha256.txt")"
    if [[ ! "$sha" =~ ^[a-f0-9]{64}$ ]]; then
      echo "マニフェストの SHA-256 が無効です: $dest" >&2
      exit 1
    fi
    mkdir -p "$(dirname "$dest")"
    if verify_model_file "$dest" "$sha"; then
      return
    fi
    if ! verify_model_file "$partial" "$sha"; then
      if [[ "$mode" == resume ]]; then
        curl -fL --retry 5 --retry-delay 5 -C - -o "$partial" "$url"
      else
        curl -fL --retry 5 --retry-delay 5 -o "$partial" "$url"
      fi
    fi
    if ! verify_model_file "$partial" "$sha"; then
      echo "SHA-256 の検証に失敗しました: $partial" >&2
      exit 1
    fi
    mv -f "$partial" "$dest"
  }

  mf=https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF/resolve/add78d8687cf8b99808ca79adf2212e1c3ee2aa6
  codec=https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim/resolve/47376ee24834d7a05a48ebabfe3cde29b3c5e214
  asr=https://huggingface.co/Systran/faster-whisper-medium/resolve/08e178d48790749d25932bbc082711ddcfdfbc4f
  mf_dir=models/irodori-v5-small-mf
  asr_dir=models/faster-whisper-medium
  download "$mf/model.safetensors" "$mf_dir/model.safetensors" resume
  download "$mf/tokenizer/tokenizer.json" "$mf_dir/tokenizer/tokenizer.json"
  download "$mf/tokenizer/tokenizer_config.json" "$mf_dir/tokenizer/tokenizer_config.json"
  download "$codec/weights.pth" models/codec/weights.pth resume
  download "$asr/config.json" "$asr_dir/config.json"
  download "$asr/model.bin" "$asr_dir/model.bin" resume
  download "$asr/tokenizer.json" "$asr_dir/tokenizer.json"
  download "$asr/vocabulary.txt" "$asr_dir/vocabulary.txt"
)
```

検証失敗または再開不能のエラーが続く場合は、該当する `.part` を別名に移して再取得します。
配置済みの全ファイルは `(cd "$SANTA_HOME" && sha256sum --check "$SANTA_PACKAGE/scripts/model-sha256.txt")` で再検証できます。

```bash
(cd "$SANTA_HOME/irodori-tts" && uv sync --locked --python 3.12 --extra cpu)
```

生成ワーカーは `uv run --no-sync` で起動します。モデルはローカルパスを使い、
Hub と Transformers のオフライン設定を有効にします。オフラインで SilentCipher の
透かしモデルが利用できない場合、上流の動作に従い透かしなしで生成されます。

## 2. ASR の導入と起動確認

Whisper medium の `config.json`、`model.bin`、`tokenizer.json`、`vocabulary.txt`
は1節で `$SANTA_HOME/models/faster-whisper-medium` に取得済みです。
`ASR_MODEL` で変更する場合もローカルのモデルフォルダを指定します。

最初の導入時に、対象ホストのOS・アーキテクチャと Python 3.12 用の依存ロックを作り、保管します。
`uv pip compile` は直接依存と推移依存の版および配布物のハッシュを記録します。

```bash
uv pip compile --python-version 3.12 --generate-hashes \
  --output-file "$SANTA_HOME/asr-requirements.lock" "$SANTA_PACKAGE/scripts/asr-requirements.in"
```

再導入や同じ構成の別ホストへの導入でも同じロックを使います。Python や対象プラットフォーム、依存を変更するときはロックを作り直し、起動確認を行います。

```bash
uv venv --python 3.12 "$SANTA_HOME/asr-venv"
uv pip sync --require-hashes --python "$SANTA_HOME/asr-venv/bin/python" "$SANTA_HOME/asr-requirements.lock"
cd "$SANTA_PACKAGE"
base64 -d assets/santa-ref.wav.b64 > assets/santa-ref.wav
"$SANTA_HOME/asr-venv/bin/python" scripts/asr_transcribe.py assets/santa-ref.wav
```

日本語の書き起こしと区間を含む JSON が出れば ASR の導入確認は完了です。
その後、4節のコマンドで0節の短い見本を生成し、各文と全体の照合が通ることを確認します。

## 3. 声の見本と設定

全パートに `assets/santa-ref.wav` を参照音声として渡します。声の説明には以下の
style-caption を使います。参照音声と排他の voice-caption は省きます。
既定では完成した音声全体を半音2つ分高くし、`loudnorm=I=-14:TP=-1.5:LRA=11` を1回かけます。
設定ファイルがなければ次の値を使い、ファイルの各項目は CLI 引数で上書きできます。

```json
{
  "pitch": 1.1225,
  "formant": "shifted",
  "duration_scale": 1.25,
  "style_caption": "優しいおじいさんのように、温かく穏やかに、ゆっくり間を取りながら、怖くない優しい笑い声で、子どもに優しく語りかける",
  "seed_base": 42
}
```

設定の引数は `--pitch`、`--formant`、`--duration-scale`、`--style-caption`、`--seed-base` です。
高さとフォルマントだけを試す場合は、採用済みの `part*.wav` を使って別名で出力します。

```bash
python3.12 scripts/santa_generate.py --rejoin-only --work-dir "$SANTA_HOME/out/work-demo" \
  --pitch 1.1225 --formant preserved --out "$SANTA_HOME/out/demo.wav" \
  --preview-out "$SANTA_HOME/out/demo-preview.wav"
```

このモードは生成と ASR を省いた聞き比べ用です。`--out` に通常生成の基準名を渡し、
`--preview-out` には異なる基準名を指定します。出力は `demo-preview.previews/<generation>/` に保存されます。
採用済みパート、`meta.json` の版・文・間隔、`adopted.json` のハッシュを照合します。
キューの完成品には通常の生成を使います。

## 4. 入力チェックと生成

```bash
python3.12 scripts/santa_generate.py --check --text-file letter.txt
python3.12 scripts/santa_generate.py --text-file letter.txt \
  --out "$SANTA_HOME/out/demo.wav" --work-dir "$SANTA_HOME/out/work-demo" \
  --result-json "$SANTA_HOME/out/demo-result.json"
```

- 入力元は `--text-file`（UTF-8）または `--text`。チェックはモデルや ffmpeg を起動せず
  `{"sentences":[...],"total":数値,"errors":[...]}` を返す。エラーがある場合の終了コードは2。
- 「ホッホッホー」などは「ホウホウホウ」に置き換える。各行の前後の空白を除き、
  置き換え後の文字を数える。全体は改行を除いて200文字・20文まで、分割した1文は40文字まで。
  「。！？」と半角の「!?」、全角ピリオド「．」、三点リーダー「…」、改行で区切る。
  連続した文末記号と閉じ括弧は文に含める。「、」は文の途中に残す。
  引用直後の結合は「と言った」「って聞いた」など、スクリプトに列挙した伝達表現に限る。
- MF版4ステップで1文ずつ生成する。2文目からは直前の採用音声と直前の文をそれぞれ
  continuation と original text に渡す。発話時間は Duration Predictor で決める。
- 各文を VAD 付きの ASR で書き起こし、カタカナの読みで照合する。類似度0.75以上、
  長さの比0.70〜1.15を基準に、意図した文より増えた3文字以上の反復も検出する。
  読みが3文字以下の場合は完全一致で判定する。短い相づちは前後の文と合わせると安定しやすい。
- 1件の処理中は ASR と TTS のワーカーをそれぞれ再利用する。依頼は順番に処理する。
  1候補につき推論15分、照合5分を上限とし、タイムアウト時は該当ワーカーを停止する。
  各ワーカーの起動にもそれぞれ同じ上限がある。候補は `seed_base` から最大6つ。
  入力、環境確認、ワーカーの起動、各候補、結合、完成音声の検証まで、ジョブ全体の既定期限は75分。
  `--timeout-seconds` で変更できる。制限に達したら終了2（`deadline_exceeded`）にし、停止処理と結果の記録を行う。
- 頭尾の無音を整え、文の間に0.4秒、空行の境目に0.8秒を入れて連結する。
  48kHz・16bit・モノラル WAV と、共有・ダウンロード用の AAC 128kbps `.m4a` を作る。
- 連結後の WAV は全文の読みと照合する。類似度0.85以上、長さの比0.85〜1.15、
  意図より増えた反復がないことを合格基準とする。読みが3文字以下の場合は完全一致。
  不合格の WAV は作業フォルダの `review.wav` に保存する。
- `--out demo.wav` の通常生成では `demo.versions/<generation>/` に `demo.wav`、`demo.m4a`、
  `manifest.json` を保存する。両形式の全音声を ffmpeg でデコードし、元ファイルの SHA-256 を
  `files.wav.sha256`、`files.m4a.sha256` に記録してから、同じ出力ロック下で世代を一度に確定する。
  プレビューでも同じ検証を行う。成功時の標準出力は `DONE <generation>` または `PREVIEW <generation>`。
  アプリは返された世代を使い、再試行・再生成で以前の世代を上書きしない。
- `meta.json` に分割済みの文と設定を記録する。同じ入力と設定なら同じ作業フォルダで再開できる。
  入力や設定を変更する場合は別のフォルダを指定する。省略時は出力名に `-work` を付けた
  フォルダを使う。終了後、再開や聞き比べが不要になった時点で、処理が停止していることを確認して
  作業フォルダと投入用テキストを削除する。

既定のファイル配置を変更するには `SANTA_HOME`、`IRODORI_DIR`、`MODEL_PATH`、
`CODEC_PATH`、`REF_WAV`、`ASR_MODEL`、`ASR_PYTHON`、`UV_BIN` を使います。
`UV_BIN` の既定は PATH 上の `uv` です。

| 終了コード | 結果 |
| --- | --- |
| 0 | WAV と M4A の完成。チェックモードでは入力が有効 |
| 2 | 入力・環境・実行エラー。合格候補がなく未評価候補がある場合は `candidate_incomplete` |
| 3 | その文の全候補の評価が完了し、すべて不合格（`sentence_quality_failed`） |
| 4 | 全体の照合に不合格。確認用 WAV を作業フォルダに保存 |

`--result-json` に入出力や作業フォルダから独立した試行ごとのファイルを指定すると、
引数の解析後に `schema_version`、`mode`、`exit_code`、`reason`、`retryable` を記録します。
該当する場合は `part`（1始まりの文番号）と `generation`（世代ID）も含みます。
本文やパスは含めません。`candidate_incomplete` の `retryable` は、未評価の原因に
通信断やタイムアウトなどの一時的エラーが1件でもあれば `true` です。
`log.json` には候補の seed、照合スコア、処理時間などが残ります。
`meta.json` と WAV を含む作業フォルダは非公開の作業領域に置きます。

## 5. アプリ仕様

Muse の fullstack Space として作ります。


### デザイン「北極ゆうびんきょく」

大人は郵便局でサンタを手伝う係、便箋に書いてポストに入れると子どもに封蝋つき封筒が届く世界観で作ります。
紫グラデーション・すりガラス・絵文字アイコン・汎用書体の見出しは避け、アイコンはSVGで描きます。

- 色: 大人画面は深緑 `#1f3d30`→`#152b22`、主ボタンと封蝋は赤 `#b3302b`、紙は `#fbf5e8`、
  便箋 `#fffaf0`、荷札 `#cfae7e`、金 `#c99a3b`、子ども画面は夜空 `#14223a`→`#22385a`、付箋 `#f3e3a6`。
- 書体: 手紙本文と入力は Klee One、見出しは Kaisei Decol、UIは Zen Maru Gothic、
  英字の飾りは Fraunces（Google Fontsの分割配信を使う）。
- 大人画面ヘッダー: 金の消印ロゴ「N.P. POST」＋「北極ゆうびんきょく」＋ `Santa's voice letters`、
  右にヘルプ。タブ「てがみを書く」「おとどけ状況」（未確認数の赤丸バッジ）。
- 書く画面: お手本は荷札型ボタン、便箋はエアメール柄枠＋罫線＋切手、**あて名（よびかた）欄**
  （封筒と手紙の表示に使い保存する。空なら「よい子へ」）、本文入力、
  「N文に分けて読むよ」チップと文字数、個人情報注意は付箋で常時表示、赤い「ポストに入れる」ボタン。
- 状況画面: 消印で待ち／録音中／できた／失敗を表示し、文数と経過時間（進捗が取れれば「N / M文」）、
  再生確認・音声ダウンロード・「これでOK！手紙を見せる」。
- 子ども画面: 雪の夜空に封蝋つき封筒（あて名表示）、タップで開封＋音声再生、長押しで大人画面に戻る。
- スマホで縦に長くしない（入力から送信まで画面上半分が目安）。

### 入力画面（おとな用）

- 文章入力欄、例文ボタン（クリスマス／お誕生日／おやすみ）、送信ボタンを1画面に置く。
  入力欄の直下に「住所・電話番号・学校名などは入力しないでください。呼び方はひらがなで」と
  常に1行で表示する。同じ注意をヘルプにも載せる。
- 「文末記号と改行で1文ずつ区切ります。読点『、』は文の途中に残ります」と案内する。
  上限は1文40文字、全体200文字・20文。笑い声の置き換え後に数え、改行を除く。
- 入力のたびにデバウンスして、サーバー側から `--check --text-file` を呼ぶ。結果の
  `sentences` で「N文」と展開時の一覧を表示する。最新の入力に対応する結果だけを使う。
  `errors` があれば警告と文一覧を開き、送信を止める。送信時もサーバー側で再確認する。
- ヘルプに1文20〜30文字、全体150文字前後の目安を載せる。「うん。」「はい！」のような
  2〜3文字の相づちは前後の文と合わせるよう案内する。生成時間の目安とダウンロード方法も載せる。

### 生成キュー

- 送信時は `status=pending`、`attempts=0` で保存する。状態は
  `pending → processing → done / failed` とし、`started_at`、`last_error` も保存する。
  `processing` はおとな用画面で「生成中」と表示する。
- 定期処理は10分ごとに起動し、同じ実行ホストの `$SANTA_HOME/queue.lock` に
  `flock -n` で排他ロックを取る。取れなかった回は終了する。ロックは生成プロセスの
  終了と結果保存まで保持する。複数ホストで動かす構成では共有ストアの排他リースを使う。
- ロック取得後、`processing` が90分以上続いている取り残しを回収する。試行が3回に
  達していれば `failed`、残っていれば `pending` へ戻す。1回につき古い順に1件を選び、
  トランザクションで `pending` から `processing` に移すと同時に試行回数と開始時刻を記録する。
  各ジョブに専用の入力ファイル、作業フォルダ、出力名を割り当てる。
- 試行ごとに別の `--result-json` を指定する。プロセスのコード0と結果の `mode=generate`、
  `generation` を確認し、その世代のマニフェストと両形式のハッシュが一致したら、
  世代IDを `generated_version` として保存して `done` にする。コード3・4はその回で
  `failed` にし、コード4は「要確認」と表示する。文番号や確認用音声はおとな用画面に出す。
  コード2は `retryable=true` なら上限3回まで再試行し、`false` なら `failed` にする。
  結果が読めない試行は完了扱いを避け、取り残し回収と同じ試行上限で扱う。`reason` を `last_error` に保存する。
- 最終結果はサイドチャットに通知する。通知本文には手紙の文章を入れず、ジョブの状態と
  再生確認・ダウンロード・文章の手直しへの導線を載せる。生成中は見込み時間を表示する。
- おとなが「別の声で作り直す」を選んだ場合は新規ジョブにし、前のジョブの `seed_base`
  から6以上ずらした値を `--seed-base` で指定する。再試行では同じ seed を使う。

### おとなの確認画面

- WAV の再生、M4A のダウンロード、「これでOK！手紙を見せる」を用意する。
  おとな向けの取得・承認APIは、認証済みの利用者がジョブの所有者であることをサーバーで検証する。
- 試聴時は `generated_version` を画面に固定する。承認リクエストにその世代IDを送り、
  サーバーで所有者、ジョブの `done` 状態、対象世代の生成モードとマニフェストを検証する。
  試聴時の世代IDが現在の `generated_version` と一致したときだけ、`approved_version` にそのIDを設定し、
  そのジョブの本文スナップショットと一緒にトランザクションで保存する。保存後にこども用の閲覧権限を発行する。
  生成し直した世代を公開するときは改めて試聴して承認する。

### 封筒画面（こども用）

- こども用APIは、承認時に発行したジョブと世代に限定された閲覧権限を検証する。本文と WAV・M4A は
  承認した本文スナップショットと `approved_version` のマニフェストに固定し、以後の生成で切り替えない。
  世代フォルダは非公開のままにし、対応する承認とハッシュをサーバーで確認してから対象ファイルを配信する。
- 「サンタさんからメールが届いているよ！」の封筒だけを表示する。入力欄と履歴はこども用の
  画面やレスポンスに含めない。「おとな用画面に戻る」は2秒の長押しで確認画面を開き、
  確認してから戻す。
- 封筒タップで約2.8秒の開封アニメーションを始める。再タップで即開封する。
  音声は事前に読み込み、タップのハンドラ内で同期的に `AudioContext.resume()` を呼ぶ。
  有効になった同じ AudioContext で、開封時に先頭から再生する。
- `resume()` や再生が拒否された場合、または音声の準備が間に合わなかった場合は、
  本文に大きな「▶ サンタの声をきく」ボタンを表示する。ボタンのタップ内で
  `audio.play()` を直接呼び、失敗時は再度タップできる表示にする。再生／一時停止と
  「最初から聞く」も用意する。iPhone Safari と Android Chrome の実機で初回開封、
  再タップ、音声の読み込みが遅い場合、再生拒否時のボタンを確認する。

## 6. 生成品質の確認

- パートごとに声の速さが変わらないよう、直前の文と音声を continuation に使う。
- 文の途中や読点で分割すると言葉が被りやすい。「1文ずつ生成し、その文を照合する」
  流れを維持する。
- 笑い声は「ホウホウホウ」、声は優しいおじいさん、既定のピッチは半音2つ分上げる。
  声質や怖さは書き起こしから判断できないため、見本を聞いてもらう。

ライセンスは [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) と
[MF版](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF)、
[codec](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)、
[faster-whisper](https://github.com/SYSTRAN/faster-whisper)、
[Whisper medium](https://huggingface.co/Systran/faster-whisper-medium) の各配布元で確認してください。
