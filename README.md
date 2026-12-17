# FlashNotes Studio

撮影したノート画像・問題用紙から**背景・影・罫線**を自動除去し、あとから**太さ・色・位置を自在に編集できるベクター SVG** に変換するクラウドノートアプリです。

- **GitHub Pages 公開サイト**: https://stko-fun.github.io/FlashNotes/
- **PC・タブレット（iPad / Apple Pencil）・スマートフォン対応レスポンシブ UI**
- **Google Drive 直接連携・フォルダ整理**（ノートをクラウドに保存し、PC ⇔ iPad / スマホで同じ続きを編集）
- **複数ページノート対応**（画像複数選択での一括スキャン、あとからの任意位置へのページ／画像挿入、並べ替え・PDF印刷）

---

## 主な機能

1. **高精度スキャン＆ベクトル化（ブラウザ完結 + ローカルサーバー両対応）**
   - 4隅自動検出＆台形補正・自動傾き補正・マルチスケール照明正規化
   - 試験用紙の下線や表枠を保護しつつ、ノートの罫線や綴じ目だけを自動除去
   - 薄いシャーペン筆跡や低解像度の細かい漢字・数式もくっきり高コントラスト抽出
   - `高精細ベクター`（漢字・数式向け）と `単線ストローク`（図解・線幅自在調整）の 2 モード

2. **複数ページノート & 任意位置への画像・ページ挿入**
   - 複数枚のノート写真をまとめて選択して一括スキャン・自動複数ページ化
   - 編集中のノートの「先頭」「現在ページの前／後」「末尾」「指定ページ番号」へ、あとから画像や白紙ページを追加挿入可能
   - ページ一覧ドロワーからサムネイル確認・順番変更・複製・削除・全ページ印刷 / PDF保存が可能

3. **Google Drive 連携＆フォルダ管理**
   - `FlashNotes` ルートフォルダ配下に**好きなフォルダを作成・名前変更・削除**してノートを整理
   - `.flashnotes.json` として全ページ・編集履歴・用紙設定を Google Drive に直接保存（SVG 単体での Drive 書き出しにも対応）
   - Google Drive 連携設定の共有URL（`?gdrive_client_id=...`）をコピーすれば、iPad / スマホ側でも1タップで設定を引き継げます

---

## GitHub Pages で使うときの Google Drive 設定（初回のみ）

1. [Google Cloud Console](https://console.cloud.google.com/apis/library/drive.googleapis.com) でプロジェクトを作成し **Google Drive API** を有効にします。
2. **認証情報 → OAuth クライアント ID（ウェブ アプリケーション）** を作成し、「承認済みの JavaScript 生成元」に `https://stko-fun.github.io` を登録します（ローカル実行時は `http://127.0.0.1:8000` も追加可）。
3. サイトの右上の **「Drive未設定」** または **「書き出し → Google Drive 連携設定」** にクライアント ID（`...apps.googleusercontent.com`）を貼り付けて「保存して接続」を押します。

---

## ローカルで高精度 Python サーバーを起動する場合（Windows）

Python 版（OpenCV + VTracer バックエンド）をローカルで併用したい場合は、フォルダ内の **`start.bat`** をダブルクリックするか PowerShell で以下を実行します。

```powershell
.\run.ps1
```

テスト実行：

```powershell
$env:PYTHONPATH = "."; uv run pytest -v
```
