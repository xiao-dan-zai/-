import streamlit as st
import librosa
import numpy as np
from scipy.spatial.distance import cosine
import tempfile
import os

st.set_page_config(page_title="雙音樂即時辨識系統", page_icon="🎵")
st.title("🎵 雙音樂即時辨識系統")
st.write("請先上傳兩首基準音樂，再上傳第三個音檔，系統會自動判斷它屬於哪一首。")

@st.cache_data
def extract_features_from_bytes(file_bytes, file_ext):
    """從上傳的音檔位元組提取 MFCC 特徵平均值"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    try:
        # 讀取前 60 秒音訊（可視需求調整 duration）
        y, sr = librosa.load(tmp_path, sr=22050, duration=60)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        return np.mean(mfcc.T, axis=0)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# 第一步：在網頁上傳兩首基準音樂
st.subheader("第一步：上傳兩首基準音樂")
col1, col2 = st.columns(2)

with col1:
    ref_file_1 = st.file_uploader("上傳音樂 1", type=["mp3", "wav", "m4a", "ogg"], key="ref1")
    if ref_file_1:
        st.audio(ref_file_1)

with col2:
    ref_file_2 = st.file_uploader("上傳音樂 2", type=["mp3", "wav", "m4a", "ogg"], key="ref2")
    if ref_file_2:
        st.audio(ref_file_2)

st.divider()

# 第二步：上傳要辨識的目標音檔
st.subheader("第二步：上傳要辨識的音檔")
target_file = st.file_uploader("上傳測試音檔", type=["mp3", "wav", "m4a", "ogg"], key="target")

if target_file:
    st.audio(target_file)

# 當三個檔案都上傳完成時，執行比對
if ref_file_1 and ref_file_2 and target_file:
    with st.spinner("正在提取音訊特徵並比對中..."):
        try:
            # 提取三首音樂的特徵
            feat_1 = extract_features_from_bytes(ref_file_1.getvalue(), os.path.splitext(ref_file_1.name)[1])
            feat_2 = extract_features_from_bytes(ref_file_2.getvalue(), os.path.splitext(ref_file_2.name)[1])
            feat_target = extract_features_from_bytes(target_file.getvalue(), os.path.splitext(target_file.name)[1])

            # 計算餘弦相似度
            sim_1 = 1 - cosine(feat_target, feat_1)
            sim_2 = 1 - cosine(feat_target, feat_2)

            # 取得使用者上傳的原始檔名作為標籤
            name_1 = f"音樂 1（{ref_file_1.name}）"
            name_2 = f"音樂 2（{ref_file_2.name}）"

            st.divider()
            if sim_1 > sim_2:
                st.success(f"🎉 辨識結果：這段音檔是 **【{name_1}】**")
            else:
                st.success(f"🎉 辨識結果：這段音檔是 **【{name_2}】**")

            # 顯示相似度數據
            st.write("### 相似度詳細分析")
            st.write(f"- **{name_1}**：`{sim_1 * 100:.2f}%`")
            st.write(f"- **{name_2}**：`{sim_2 * 100:.2f}%`")

        except Exception as e:
            st.error(f"音檔解析失敗，請確認檔案是否損壞或格式正確。錯誤訊息：{e}")
elif target_file and (not ref_file_1 or not ref_file_2):
    st.warning("⚠️ 請先在上方完成「音樂 1」與「音樂 2」的上傳，才能進行辨識。")

