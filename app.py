import streamlit as st
import librosa
import numpy as np
import tempfile
import os

st.set_page_config(page_title="音樂片段辨識系統", page_icon="🎵")
st.title("🎵 音樂片段精準辨識系統")
st.write("上傳兩首完整音樂（或影片），再上傳一段幾秒的音檔或手機錄影，系統將自動掃描整首歌並找出最吻合的段落。")

# 支援的音訊與手機影片格式
ALLOWED_TYPES = ["mp3", "wav", "m4a", "ogg", "aac", "mp4", "mov", "webm", "mkv"]

@st.cache_data
def extract_mfcc_sequence(file_bytes, file_ext, max_duration=None):
    """提取音檔/影片的隨時間變化 MFCC 特徵矩陣"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    try:
        # 統一採樣率為 16000Hz，兼顧速度與辨識精準度
        y, sr = librosa.load(tmp_path, sr=16000, duration=max_duration)
        if len(y) == 0:
            raise ValueError("檔案中沒有偵測到聲音軌道")
        
        # 提取 20 維 MFCC 特徵，hop_length=512 (約每 0.032 秒一幀)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=512)
        
        # 針對每一幀做 L2 正規化，方便後續高速計算餘弦相似度
        norms = np.linalg.norm(mfcc, axis=0, keepdims=True)
        norms[norms == 0] = 1e-10
        mfcc_norm = mfcc / norms
        return mfcc_norm, sr
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def find_best_match_score(ref_mfcc, target_mfcc, sr):
    """使用滑動視窗在完整歌曲中尋找與片段最相似的位置"""
    ref_frames = ref_mfcc.shape[1]
    target_frames = target_mfcc.shape[1]

    # 若測試片段比基準音樂還長，則取前段比對
    if target_frames >= ref_frames:
        min_len = min(ref_frames, target_frames)
        sim = np.mean(np.sum(ref_mfcc[:, :min_len] * target_mfcc[:, :min_len], axis=0))
        return float(sim), 0.0

    best_sim = -1.0
    best_frame_idx = 0
    
    # 每次移動約 0.25 秒 (8 幀) 進行快速掃描
    step = 8
    for i in range(0, ref_frames - target_frames + 1, step):
        window = ref_mfcc[:, i : i + target_frames]
        # 計算對應時間幀的平均餘弦相似度
        sim = np.mean(np.sum(window * target_mfcc, axis=0))
        if sim > best_sim:
            best_sim = sim
            best_frame_idx = i

    # 將幀數換算成秒數
    matched_seconds = (best_frame_idx * 512) / sr
    return float(best_sim), matched_seconds

def format_time(seconds):
    """將秒數轉換為 分:秒 格式"""
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"

# 第一步：上傳兩首完整基準音樂
st.subheader("第一步：上傳兩首基準音樂")
col1, col2 = st.columns(2)

with col1:
    ref_file_1 = st.file_uploader("上傳音樂 1", type=ALLOWED_TYPES, key="ref1")
    if ref_file_1:
        st.audio(ref_file_1)

with col2:
    ref_file_2 = st.file_uploader("上傳音樂 2", type=ALLOWED_TYPES, key="ref2")
    if ref_file_2:
        st.audio(ref_file_2)

st.divider()

# 第二步：上傳測試片段（支援手機直接拍影片或選相簿影片）
st.subheader("第二步：上傳測試片段（支援音檔或手機影片）")
target_file = st.file_uploader("選擇音檔或手機影片 (MP4 / MOV / MP3 / M4A...)", type=ALLOWED_TYPES, key="target")

if target_file:
    file_ext = os.path.splitext(target_file.name)[1].lower()
    if file_ext in [".mp4", ".mov", ".webm", ".mkv"]:
        st.video(target_file)
    else:
        st.audio(target_file)

# 執行比對
if ref_file_1 and ref_file_2 and target_file:
    with st.spinner("正在抽取音軌並逐秒掃描比對中，請稍候..."):
        try:
            # 基準音樂最多讀取前 5 分鐘 (300秒)，避免超長音檔導致記憶體不足
            mfcc_1, sr1 = extract_mfcc_sequence(ref_file_1.getvalue(), os.path.splitext(ref_file_1.name)[1], max_duration=300)
            mfcc_2, sr2 = extract_mfcc_sequence(ref_file_2.getvalue(), os.path.splitext(ref_file_2.name)[1], max_duration=300)
            # 測試片段最多讀取前 30 秒
            mfcc_target, _ = extract_mfcc_sequence(target_file.getvalue(), os.path.splitext(target_file.name)[1], max_duration=30)

            # 進行滑動視窗比對
            score_1, time_1 = find_best_match_score(mfcc_1, mfcc_target, sr1)
            score_2, time_2 = find_best_match_score(mfcc_2, mfcc_target, sr2)

            name_1 = f"音樂 1（{ref_file_1.name}）"
            name_2 = f"音樂 2（{ref_file_2.name}）"

            st.divider()
            if score_1 > score_2:
                st.success(f"🎉 辨識結果：這段聲音來自 **【{name_1}】**（約在 `{format_time(time_1)}` 處）")
            else:
                st.success(f"🎉 辨識結果：這段聲音來自 **【{name_2}】**（約在 `{format_time(time_2)}` 處）")

            st.write("### 片段掃描最高相似度")
            st.write(f"- **{name_1}**：`{score_1 * 100:.2f}%`（最吻合時間點：`{format_time(time_1)}`）")
            st.write(f"- **{name_2}**：`{score_2 * 100:.2f}%`（最吻合時間點：`{format_time(time_2)}`）")

        except Exception as e:
            st.error(f"解析失敗，請確認檔案包含聲音軌道且未損壞。錯誤訊息：{e}")
elif target_file and (not ref_file_1 or not ref_file_2):
    st.warning("⚠️ 請先在上方完成「音樂 1」與「音樂 2」的上傳，才能進行辨識。")
