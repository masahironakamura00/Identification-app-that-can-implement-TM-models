# TeachableMachine リアルタイム画像識別アプリ

## アプリ概要

TeachableMachineで作成した自作の画像識別モデルをアップロードして、カメラ映像をリアルタイムで識別するWebアプリです。

```
ユーザーがTensorflow.jsモデルをアップロード
        ↓
ブラウザ上でモデルを読み込む
        ↓
カメラ映像をリアルタイム識別
        ↓
結果を画面に表示
```

---

## 画面構成（2画面）

### 画面1：モデル読み込み画面

- `model.json` のアップロード
- `weights.bin` のアップロード
- 読み込み完了後、カメラ判定画面へ遷移するボタンを表示

### 画面2：リアルタイム判定画面

- iPadのリアカメラ映像をリアルタイム表示
- 識別結果をクラスごとの確率バーで表示
- 「この判定を記録する」ボタン（スクリーンショット的な記録）

---

## ファイル構成

```
my-classifier/
├── index.html        # メインHTML（1ファイルで完結）
├── style.css         # スタイル
├── app.js            # アプリロジック
└── README.md         # 使い方説明（このファイル）
```

---

## 技術スタック

| 役割 | 使用技術 | 理由 |
|---|---|---|
| UI | Vanilla HTML/CSS/JS | ビルド不要・軽量 |
| モデル推論 | TensorFlow.js | TeachableMachineと同じ基盤 |
| カメラ | WebRTC（getUserMedia） | iPad Safari対応 |
| ホスティング | GitHub Pages | 無料・URLが安定 |

---

## TeachableMachineモデルのファイル構成

TeachableMachineで「TensorFlow.js」形式でエクスポートすると以下の2ファイルが得られます：

```
├── model.json        # モデル構造・クラスラベル
└── weights.bin       # 学習済みパラメータ
```

この2ファイルをアプリにアップロードして使用します。

---

## app.js の処理フロー

```
① モデル読み込み
   FileReaderでmodel.json・weights.binを読み込む
   → tf.loadLayersModel() でメモリに展開

② カメラ起動
   getUserMedia({ facingMode: 'environment' })
   → iPadのリアカメラを優先使用

③ 推論ループ
   requestAnimationFrameで毎フレーム
   → canvas にフレームを描画
   → model.predict() で推論
   → 結果をUIに反映
```

---

## iPad対応の注意点

| 課題 | 対策 |
|---|---|
| カメラ許可 | HTTPSでの公開が必須（GitHub PagesはHTTPS対応済み） |
| リアカメラ優先 | `facingMode: 'environment'` を指定 |
| メモリ管理 | `tf.tidy()` で推論後のテンソルを都度解放 |
| 画面サイズ | viewport meta タグでiPad最適化 |

---

## GitHub Pages 公開手順

```
1. このリポジトリをFork または Clone
2. ファイルをそのままGitHubにプッシュ
3. Settings → Pages → Branch: main に設定
4. 発行されたURLをiPadで開く
5. TeachableMachineで作ったmodel.json と
   weights.bin をアップロードして使用開始
```

---

## 開発ステップ

```
Step 1: index.html・style.css・app.js の雛形作成
Step 2: モデルアップロード＋読み込み機能の実装
Step 3: カメラ起動・映像表示の実装
Step 4: 推論ループ・結果表示の実装
Step 5: iPad実機で動作確認
Step 6: GitHubリポジトリ作成・Pages公開
```
