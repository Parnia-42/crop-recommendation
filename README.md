# Crop Recommendation — Python Code

بازتولید روش مقاله: "A Machine Learning-Enabled System for Crop Recommendation" (2024)

## دیتاست
- فایل: `crop.csv` — 2200 نمونه، 22 محصول، 7 ویژگی ورودی (N, P, K, temperature, humidity, ph, rainfall) + label
- منبع اصلی در Kaggle: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
- مقاله فقط نام Kaggle را ذکر کرده و لینک مستقیم نداده است؛ این فایل، نسخه هم‌مشخصاتِ دیتاست Kaggle است.

## اجرا
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## فایل‌ها
- `crop.csv`        دیتاست
- `train_model.py`  آموزش GNB, SVM, RF, DT, LR + نرمال‌سازی + ذخیره بهترین مدل با Joblib
- `app.py`          رابط Streamlit برای پیشنهاد محصول
- `results.csv`     خروجی Accuracy/Precision/Recall/F1 (بعد از آموزش ساخته می‌شود)
- `best_model.joblib` مدل ذخیره‌شده (بعد از آموزش ساخته می‌شود)
