"""Demo: streamlit run app.py"""
from pathlib import Path

import joblib
import streamlit as st

from data import LABELS
from preprocess import clean, segment

st.title("Phân loại cảm xúc phản hồi của sinh viên")
saved = joblib.load(Path(__file__).parent / "models" / "best.joblib")
text = st.text_area("Nhập phản hồi", "giảng viên dạy dễ hiểu nhưng phòng học hơi nóng")
if st.button("Phân loại") and text.strip():
    x = segment(text) if saved["segment"] else clean(text)
    st.success(LABELS[saved["model"].predict([x])[0]])
