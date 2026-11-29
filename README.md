# Comfyui-talkinghead

顔写真 1 枚と音声から、口パク（リップシンク）付きのトーキングヘッド動画を作る ComfyUI カスタムノードです。
推論は PyTorch のみで、TensorRT・ONNX Runtime・Core ML は使いません。デバイスは自動判別です（CUDA があれば CUDA、なければ CPU）。

## 概要

- **入力:** 顔写真（必須）、セリフ音源（任意）
- **音源がない場合:** 英語のテキストを TTS（女性 / 男性ボイス）で読み上げます
- **出力:** 音声付きの動画（ほかに `frames`・`audio` も出力します）
- **重み:** 初回実行時に自動ダウンロードし、このフォルダ内の `weights/` に保存します

## 元リポジトリ

このノードは次のプロジェクトのラッパーです。モデルと推論コードは元リポジトリのものです。

- 本体: [Ampixa/talkinghead](https://github.com/Ampixa/talkinghead)（Apache-2.0）
- 重み: [ampixa/talkinghead（Hugging Face）](https://huggingface.co/ampixa/talkinghead)
- TTS: [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)（Apache-2.0）を [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) 経由で使用

## ノード: `Talkinghead (photo + audio → video)`

カテゴリは `talkinghead` です。

| 入力 | 説明 |
|---|---|
| `image`（必須） | 顔写真。複数枚入れた場合は 1 枚目だけを使います |
| `audio`（任意） | 自分で用意したセリフ音源。つなぐと `text` と `voice` は無視されます |
| `text` / `voice` / `tts_speed` | 音源がないときの英語 TTS。`voice` は female / male |
| `renderer` | `full`（高品質）または `realtime`（軽量・高速） |
| `emotion` | 表情（default, neutral, happy, sad, angry, disgust, fear, surprise, contempt） |
| `head_motion` | 頭の動きの強さ。0 で静止、1.5 でやや大きめ |
| `gestures` | `auto` で発話のリズムに合わせた頷きや傾きを付けます |
| `seed` | 同じ入力と seed なら同じ動画になります |
| `keep_loaded` | 次回実行用に、モデルを VRAM に残すかどうか |

出力は `video`（VIDEO、音声付き）、`frames`（IMAGE、25fps）、`audio`（AUDIO）です。古い ComfyUI で VIDEO 型がない場合は `frames` と `audio` のみです。

## ワークフロー例

Load Image → Talkinghead → Save Video の最小構成です。`audio` をつながなければ、`text` を TTS で読み上げます。

![workflow](docs/workflow.jpg)

## インストール

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/knishika62/Comfyui-talkinghead Comfyui-talkinghead
cd Comfyui-talkinghead
pip install --no-deps git+https://github.com/Ampixa/talkinghead   # 本体。依存を固定なしで入れる（ComfyUI の torch / numpy を壊さないため）
pip install -r requirements.txt
```

`pip` は、ComfyUI 本体と同じ Python 環境で実行してください。インストール後に ComfyUI を再起動します。

既存の完全な重みフォルダを使う場合は、環境変数 `AMPIXA_TH_WEIGHTS` にそのパスを指定してください。

## TTS について

- **採用モデル:** [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)。声は女性 `af_heart`、男性 `am_michael`（米国英語）です。
- **実行方法:** [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) 経由で、onnxruntime の **CPU** で動かします。
- **公式 `kokoro` パッケージを使わない理由:** 最初は公式の `kokoro` を使っていましたが、Python 3.13 以上ではインストールできないため（依存の `misaki` が 3.12 までの対応）、`kokoro-onnx` に切り替えました。モデルと声は同じです。`kokoro-onnx` は torch・spacy・transformers を必要としないため、ComfyUI 環境への影響も小さくなります。
- **CPU 固定の理由:** `onnxruntime-gpu` が入っている環境では、`kokoro-onnx` が TensorRT を含む全プロバイダを試し、TensorRT の DLL がないと ComfyUI ごと落ちるためです。TTS は軽いので CPU で十分です。動画生成は PyTorch（CUDA）で動き、TTS の設定とは無関係です。
- **モデルファイル:** 初回に `kokoro-v1.0.onnx`（約325MB）と `voices-v1.0.bin`（約28MB）を `weights/kokoro/` へ自動でダウンロードします。
- **日本語など英語以外:** TTS は英語のみです。自分で用意した音源を `audio` につないでください。

## 注意事項

- **TTS は英語のみ**です（Kokoro-82M、onnxruntime で動作）。音源を `audio` につなげば TTS は使われません。
- 日本語など英語以外は、自分で用意した音源を `audio` につないでください。ただし英語・ネパール語以外でのリップシンク精度は保証されません。
- Mac の MPS は出力が崩れる（縞模様になる）ため使わず、CPU で動きます（遅いです）。CUDA 環境（Windows、RTX 4080 SUPER）では、短い音声の生成がほぼ一瞬で終わることを確認しています。
- 生成物は AI 生成であり、実在の人物の写真を使う場合は本人の許可を得てください。

## ライセンス

このフォルダのコード（ノード部分）は [MIT ライセンス](LICENSE) です。
元リポジトリ（Apache-2.0）、Kokoro-82M（Apache-2.0）、各モデルの重みは、それぞれのライセンスに従います。
