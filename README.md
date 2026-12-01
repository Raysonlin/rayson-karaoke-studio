# 伴奏工作室 · Rayson Music

手機也能用的免費網頁 app：匯入音樂檔 → 消除人聲 → 轉調 → 即時試聽 → 匯出高音質檔案。

- **消人聲**：UVR MDX-Net Inst HQ 3 模型，直接在瀏覽器裡執行（onnxruntime-web，支援 WebGPU / 多執行緒 WASM）。音樂檔不會上傳到任何伺服器。
- **人聲 / 伴奏比例**：分離後可分別調整兩軌音量（純伴奏、留導唱、只有人聲…）。
- **轉調**：±12 個半音，即時預覽（Signalsmith Stretch）。
- **匯出**：WAV 24-bit、FLAC 24-bit、MP3 320 kbps。
- **PWA**：可「加入主畫面」當 app 使用，離線也能開。

## 部署

純靜態網站，放到 GitHub Pages 即可。`sw.js` 會替頁面加上跨來源隔離標頭，啟用多執行緒加速。

## 第三方元件

- onnxruntime-web（MIT）
- Signalsmith Stretch（MIT）
- lamejs（LGPL）
- UVR MDX-Net 模型（Ultimate Vocal Remover 專案，MIT）
