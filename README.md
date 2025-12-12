📈 Stock Chart Image Prediction App
Upload chart → Extract OHLC → Predict market direction

This project is an AI-powered stock prediction tool that analyzes candlestick chart images uploaded by the user. It uses OCR, technical indicators, and an XGBoost machine learning model to predict whether the next candle will be UP 📗 or DOWN 🔴.

Built using:
Python
OpenCV
Tesseract OCR
TA-Lib
XGBoost
Streamlit

🚀 Features
✅ 1. Upload Chart Image
User uploads any chart screenshot (.png/.jpg).
The app detects the candlestick area and extracts values.

✅ 2. OCR-based OHLC Extraction
Using OpenCV + Tesseract, the system extracts:
Open
High
Low
Close
Volume (optional)
Even noisy charts are handled using preprocessing.

✅ 3. Advanced Indicators (TA-Lib)

The app computes:
MACD
Bollinger Bands
RSI
SuperTrend
EMA / SMA
Candle pattern detection

✅ 4. AI Model (XGBoost)
The cleaned OHLC data is fed to an XGBoost classifier, which predicts:
Next Candle → UP / DOWN
Confidence → 0–100%

✅ 5. Clean Streamlit UI
The web app includes:
Drag & drop image upload
Real-time predictions
Indicator visualization
Prediction explanation
