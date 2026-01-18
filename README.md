# PDF 數學題目轉 LaTeX（Gemini 1.5 Pro）

使用 Streamlit 將掃描 PDF 透過 Gemini 1.5 Pro File API 抽取題目與解答，輸出可編輯 LaTeX 與即時預覽。

## 功能

- 側邊欄輸入 `GOOGLE_API_KEY` 與上傳 PDF
- JSON Mode 解析，卡片式題目展示
- 題目與解答分離，可編輯、可複製、即時 LaTeX 渲染
- `st.session_state` 保存結果避免刷新消失

## 本機開發

1. 安裝套件

```
pip install -r requirements.txt
```

2. 設定環境變數

```
export GOOGLE_API_KEY="你的金鑰"
```

3. 啟動

```
streamlit run app.py
```

## Streamlit Community Cloud 部署

1. 將此專案推到 GitHub
2. 登入 Streamlit Community Cloud，建立新 App
3. 選擇 GitHub Repo，主檔案填 `app.py`
4. 在 App 設定的 Secrets 加入：

```
GOOGLE_API_KEY = "你的金鑰"
```

5. 部署完成後即可使用

## 注意事項

- PDF 檔案限制 50MB，過大會被拒絕
- API 速率限制或請求錯誤會顯示提示訊息
