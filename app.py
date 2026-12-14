"""رابط Streamlit برای پیشنهاد محصول"""
import streamlit as st
import joblib
import pandas as pd

model = joblib.load("best_model.joblib")

st.title("پیشنهاد محصول مناسب")
N = st.number_input("نیتروژن (N)", min_value=0.0)
P = st.number_input("فسفر (P)", min_value=0.0)
K = st.number_input("پتاسیم (K)", min_value=0.0)
temperature = st.number_input("دما (سانتی‌گراد)", min_value=0.0)
humidity = st.number_input("رطوبت (%)", min_value=0.0, max_value=100.0)
ph = st.number_input("اسیدیته خاک (pH)", min_value=0.0, max_value=14.0)
rainfall = st.number_input("بارندگی (میلی‌متر)", min_value=0.0)

if st.button("پیشنهاد بده"):
    data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                        columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])
    st.success(f"محصول پیشنهادی: {model.predict(data)[0]}")
