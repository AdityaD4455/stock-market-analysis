"""
app_xgb_candle_ocr.py
Streamlit app: OCR + Candle detection -> Indicators -> XGBoost training -> Prediction

How it works:
- Upload historical OHLC CSV (or use demo sample)
- Train XGBoost on engineered indicator features to predict next candle direction (UP/DOWN)
- Upload chart image (screenshot) -> app extracts pseudo/real OHLC -> computes indicators -> model predicts UP/DOWN + confidence
"""

import streamlit as st
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import math
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

# Optional libs
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except Exception:
    TESSERACT_AVAILABLE = False

try:
    import pandas_ta as pta
    PANDAS_TA_AVAILABLE = True
except Exception:
    PANDAS_TA_AVAILABLE = False

# ----------------- Utility Indicators (pure pandas implementations) -----------------

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def macd(df, fast=12, slow=26, signal=9):
    ema_fast = df['Close'].ewm(span=fast, adjust=False).mean()
    ema_slow = df['Close'].ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def compute_rsi(series, period=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.ewm(com=period - 1, adjust=False).mean()
    ma_down = down.ewm(com=period - 1, adjust=False).mean()
    rs = ma_up / (ma_down + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_obv(df):
    obv = [0]
    for i in range(1, len(df)):
        if df['Close'].iat[i] > df['Close'].iat[i-1]:
            obv.append(obv[-1] + df['Volume'].iat[i] if 'Volume' in df.columns else obv[-1])
        elif df['Close'].iat[i] < df['Close'].iat[i-1]:
            obv.append(obv[-1] - (df['Volume'].iat[i] if 'Volume' in df.columns else 0))
        else:
            obv.append(obv[-1])
    return pd.Series(obv, index=df.index)

def compute_true_range(df):
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr

def compute_adx(df, n=14):
    # Directional Movement
    up_move = df['High'].diff()
    down_move = -df['Low'].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = compute_true_range(df)
    atr = tr.rolling(n).mean()
    plus_di = 100 * (pd.Series(plus_dm).rolling(n).sum() / (atr * n + 1e-9))
    minus_di = 100 * (pd.Series(minus_dm).rolling(n).sum() / (atr * n + 1e-9))
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9)) * 100
    adx = dx.rolling(n).mean()
    return adx.fillna(0)

def compute_supertrend(df, period=10, multiplier=3.0):
    df = df.copy()
    tr = compute_true_range(df)
    atr = tr.rolling(period).mean()
    hl2 = (df['High'] + df['Low']) / 2
    upperband = hl2 + multiplier * atr
    lowerband = hl2 - multiplier * atr
    supertrend = [np.nan] * len(df)
    direction = [1] * len(df)
    for i in range(len(df)):
        if i == 0:
            supertrend[i] = np.nan
            direction[i] = 1
            continue
        if direction[i-1] == 1:
            if df['Close'].iat[i] < lowerband.iat[i]:
                direction[i] = -1
            else:
                direction[i] = 1
        else:
            if df['Close'].iat[i] > upperband.iat[i]:
                direction[i] = 1
            else:
                direction[i] = -1
        supertrend[i] = lowerband.iat[i] if direction[i] == 1 else upperband.iat[i]
    df['Supertrend'] = supertrend
    df['ST_dir'] = direction
    return df

# ----------------- Image OCR / Candle detection helpers -----------------

def extract_vertical_candidates(gray):
    h, w = gray.shape
    edges = cv2.Canny(gray, 50, 150)
    vert_proj = np.sum(edges, axis=0)
    kernel = np.ones(5)
    smooth = np.convolve(vert_proj, kernel, mode='same')
    smooth_n = smooth / (smooth.max() + 1e-9)
    cols = np.where(smooth_n > 0.08)[0]
    rects = []
    if len(cols) == 0:
        return rects
    groups = np.split(cols, np.where(np.diff(cols) != 1)[0] + 1)
    for g in groups:
        x1 = int(max(0, g[0] - 3))
        x2 = int(min(w - 1, g[-1] + 3))
        slice_img = gray[:, x1:x2]
        ys = np.where(np.mean(slice_img < 245, axis=1) > 0.02)[0]
        if len(ys) == 0:
            continue
        y1 = int(max(0, ys[0] - 3))
        y2 = int(min(h - 1, ys[-1] + 3))
        rects.append((x1, y1, x2 - x1, y2 - y1))
    filtered = []
    for (x, y, ww, hh) in rects:
        if ww < 3 or hh < 10: continue
        if hh / ww < 1.2: continue
        filtered.append((x, y, ww, hh))
    return filtered

def dominant_color_kmeans(crop):
    try:
        from sklearn.cluster import KMeans
    except Exception:
        return np.mean(crop.reshape(-1,3), axis=0)
    pixels = crop.reshape(-1,3).astype(float)
    if len(pixels) < 2:
        return np.mean(pixels, axis=0)
    km = KMeans(n_clusters=2, random_state=42, n_init='auto')
    labels = km.fit_predict(pixels)
    counts = np.bincount(labels)
    center = km.cluster_centers_[np.argmax(counts)]
    return center

def detect_candle_structure(gray, crop):
    h, w = gray.shape
    center_col = gray[:, w//2]
    candle_pix = np.where(center_col < 240)[0]
    if len(candle_pix) == 0:
        return None
    y_top, y_bot = int(candle_pix[0]), int(candle_pix[-1])
    total_len = max(1, y_bot - y_top)
    row_widths = [np.count_nonzero(gray[r,:] < 240) for r in range(h)]
    max_w = max(row_widths) if row_widths else 1
    body_rows = np.where(np.array(row_widths) > max_w * 0.6)[0]
    if len(body_rows) > 0:
        body_top = int(body_rows[0])
        body_bot = int(body_rows[-1])
        body_len = max(1, body_bot - body_top)
    else:
        body_top = y_top + total_len // 3
        body_bot = body_top + max(1, total_len // 6)
        body_len = max(1, body_bot - body_top)
    upper_wick = max(0, body_top - y_top)
    lower_wick = max(0, y_bot - body_bot)
    return body_len, upper_wick, lower_wick, total_len, body_top, body_bot

# OCR helpers (very similar to previous code)
def ocr_extract_y_axis_prices(img_rgb):
    if not TESSERACT_AVAILABLE:
        return []
    h, w, _ = img_rgb.shape
    crop_w = max(40, int(w * 0.18))
    left_crop = img_rgb[:, 0:crop_w]
    gray = cv2.cvtColor(left_crop, cv2.COLOR_RGB2GRAY)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 7)
    try:
        data = pytesseract.image_to_data(th, output_type=pytesseract.Output.DICT, config='--oem 3 --psm 6')
    except Exception:
        return []
    found = []
    for i, txt in enumerate(data['text']):
        if not txt or str(txt).strip() == '':
            continue
        cleaned = re.sub(r'[^0-9\.\-]', '', txt)
        if re.match(r'^-?\d+(\.\d+)?$', cleaned):
            try:
                val = float(cleaned)
                y = int(data['top'][i] + data['height'][i]/2)
                found.append((y, val))
            except:
                continue
    if len(found) < 2:
        return []
    return sorted(found, key=lambda x: x[0])

def pixel_to_price_mapping(y_pixels_prices):
    if len(y_pixels_prices) < 2:
        return None
    ys = np.array([y for y,p in y_pixels_prices], dtype=float)
    ps = np.array([p for y,p in y_pixels_prices], dtype=float)
    A = np.vstack([ys, np.ones_like(ys)]).T
    b, a = np.linalg.lstsq(A, ps, rcond=None)[0]
    def map_y(y):
        return b*y + a
    return map_y

# ----------------- Feature engineering and model helpers -----------------

def add_features(df):
    df = df.copy().reset_index(drop=True)
    # indicators
    df['EMA20'] = ema(df['Close'], 20)
    df['EMA50'] = ema(df['Close'], 50)
    macd_line, macd_signal, macd_hist = macd(df)
    df['MACD'] = macd_line
    df['MACD_Signal'] = macd_signal
    df['MACD_Hist'] = macd_hist
    df['RSI'] = compute_rsi(df['Close'], 14)
    df['OBV'] = compute_obv(df)
    df['ADX'] = compute_adx(df, 14)
    st_df = compute_supertrend(df, period=10, multiplier=3.0)
    df['Supertrend'] = st_df['Supertrend']
    df['ST_dir'] = st_df['ST_dir']
    # price returns + rolling vol
    df['Ret1'] = df['Close'].pct_change().fillna(0)
    df['Vol5'] = df['Ret1'].rolling(5).std().fillna(0)
    # lag features
    for lag in [1,2,3]:
        df[f'Close_lag{lag}'] = df['Close'].shift(lag)
    # drop NA rows
    df = df.fillna(method='bfill').fillna(0)
    return df

def create_labels(df, horizon=1):
    # label = 1 if close at next bar > current close (UP), else 0
    df = df.copy().reset_index(drop=True)
    df['Close_next'] = df['Close'].shift(-horizon)
    df['Label'] = (df['Close_next'] > df['Close']).astype(int)
    df = df.dropna().reset_index(drop=True)
    return df

def train_xgb(df, feature_cols, label_col='Label', test_size=0.2, random_state=42):
    X = df[feature_cols].values
    y = df[label_col].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, shuffle=False)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train_s, y_train)
    preds = model.predict(X_test_s)
    probs = model.predict_proba(X_test_s)[:,1]
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)
    return {
        'model': model,
        'scaler': scaler,
        'accuracy': acc,
        'report': report,
        'X_test': X_test_s,
        'y_test': y_test,
        'y_pred': preds,
        'y_prob': probs
    }

# ----------------- Streamlit UI -----------------

st.set_page_config(layout="wide", page_title="XGBoost Candle Predictor (OCR -> OHLC -> XGBoost)")

st.title("🔮 XGBoost Candle Predictor — OCR → OHLC → Indicators → XGBoost")

# Sidebar: upload historical data for training
st.sidebar.header("Training Data (Required for good accuracy)")
st.sidebar.write("Upload historical OHLC CSV for the asset & timeframe you want (e.g., Nifty BankNifty 5m / 15m). CSV should have columns: DateTime, Open, High, Low, Close, Volume (Volume optional).")
uploaded_csv = st.sidebar.file_uploader("Upload OHLC CSV (optional, demo used if none)", type=['csv'])

# Sidebar options
horizon = st.sidebar.selectbox("Prediction Horizon (bars ahead)", [1,2], index=0)
use_demo = False
if uploaded_csv is None:
    st.sidebar.info("No CSV uploaded — demo synthetic dataset will be used (not representative). For production, upload real OHLC CSV.")
    use_demo = True

# Model training section
st.header("1) Prepare & Train Model")
if use_demo:
    # create a synthetic demo dataset (not for live trading)
    N = 2000
    rng = pd.date_range('2022-01-01', periods=N, freq='5T')  # 5 minute demo
    price = np.cumsum(np.random.randn(N) * 0.2) + 1000
    demo_df = pd.DataFrame({'DateTime': rng, 'Open': price + np.random.randn(N)*0.1, 'High': price + np.random.rand(N)*0.3,
                            'Low': price - np.random.rand(N)*0.3, 'Close': price + np.random.randn(N)*0.1,
                            'Volume': np.random.randint(100, 1000, N)})
    df_hist = demo_df.copy()
else:
    try:
        df_hist = pd.read_csv(uploaded_csv)
        # Attempt to standardize column names
        cols = [c.lower() for c in df_hist.columns]
        mapping = {}
        for c in ['date','datetime','time']:
            for col in df_hist.columns:
                if c in col.lower():
                    mapping[col] = 'DateTime'
        for col in df_hist.columns:
            if 'open' in col.lower():
                mapping[col] = 'Open'
            if 'high' in col.lower():
                mapping[col] = 'High'
            if 'low' in col.lower():
                mapping[col] = 'Low'
            if 'close' in col.lower():
                mapping[col] = 'Close'
            if 'volume' in col.lower():
                mapping[col] = 'Volume'
        df_hist = df_hist.rename(columns=mapping)
        # keep necessary cols
        required = ['DateTime','Open','High','Low','Close']
        if not all(c in df_hist.columns for c in required):
            st.error(f"Uploaded CSV missing required columns. Found columns: {list(df_hist.columns)}")
            st.stop()
        df_hist = df_hist[required + ([c for c in ['Volume'] if c in df_hist.columns])]
        df_hist = df_hist.sort_values('DateTime').reset_index(drop=True)
    except Exception as e:
        st.error("Failed to read uploaded CSV. Error: " + str(e))
        st.stop()

st.write("Historical data rows:", len(df_hist))
if st.button("Compute Features & Train XGBoost Model"):
    with st.spinner("Engineering features..."):
        df_features = df_hist.copy()
        df_features = df_features.reset_index(drop=True)
        df_features = add_features(df_features)
        df_labeled = create_labels(df_features, horizon=horizon)
        # choose feature columns
        feature_cols = ['Open','High','Low','Close','EMA20','EMA50','MACD','MACD_Signal','MACD_Hist','RSI','OBV','ADX','Supertrend','ST_dir','Vol5','Close_lag1','Close_lag2','Close_lag3']
        present = [c for c in feature_cols if c in df_labeled.columns]
        X = df_labeled[present]
        y = df_labeled['Label']
        st.write("Using features:", present)
        st.write("Number of training samples:", len(X))
    with st.spinner("Training XGBoost..."):
        result = train_xgb(df_labeled, present, label_col='Label', test_size=0.2)
    st.success(f"Training complete — Test accuracy: {result['accuracy']*100:.2f}%")
    st.write("Classification report (test):")
    st.write(pd.DataFrame(result['report']).transpose())
    # Save model + scaler
    model_file = "xgb_candle_model.joblib"
    joblib.dump({'model': result['model'], 'scaler': result['scaler'], 'features': present}, model_file)
    st.download_button("Download trained model (joblib)", data=open(model_file,'rb'), file_name=model_file, mime='application/octet-stream')
    st.session_state['trained'] = True
    st.session_state['model_info'] = result
    st.session_state['model_file'] = model_file
    st.session_state['features'] = present

# If previously trained in session, show info
if st.session_state.get('trained', False):
    st.info("Model is trained and stored in session.")

# ----------------- Image prediction -----------------
st.header("2) Upload Chart Image → Extract OHLC → Predict with XGBoost")
uploaded_img = st.file_uploader("Upload Chart Image (screenshot)", type=['png','jpg','jpeg'], key="pred_img")

if uploaded_img is not None:
    file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    st.image(img_rgb, caption="Uploaded Chart", use_column_width=True)

    # Try OCR for y-axis prices
    y_labels = ocr_extract_y_axis_prices(img_rgb)
    if y_labels:
        st.success(f"Found {len(y_labels)} numeric labels on y-axis. Attempting to map pixels→prices.")
        map_fn = pixel_to_price_mapping(y_labels)
        if map_fn is None:
            st.warning("Pixel->price mapping failed; will use normalized prices.")
    else:
        map_fn = None
        st.info("No y-axis labels found via OCR; using normalized pseudo-prices.")

    # crop heuristics
    bright_cols = np.mean(gray, axis=0)
    left = 0
    right = w - 1
    for i in range(w//4):
        if bright_cols[i] < 245:
            left = max(0, i-5); break
    for i in range(w-1, 3*w//4, -1):
        if bright_cols[i] < 245:
            right = min(w-1, i+5); break
    cropped = img_rgb[:, left:right]
    cropped_gray = gray[:, left:right]

    rects = extract_vertical_candidates(cropped_gray)
    candles = []
    for (rx, ry, rw, rh) in rects:
        pad_x = max(1, int(rw*0.2)); pad_y = max(1, int(rh*0.1))
        x = max(0, rx - pad_x); y = max(0, ry - pad_y)
        wbox = min(cropped.shape[1]-x, rw + 2*pad_x); hbox = min(cropped.shape[0]-y, rh + 2*pad_y)
        roi_gray = cv2.cvtColor(cropped[y:y+hbox, x:x+wbox], cv2.COLOR_RGB2GRAY)
        roi_color = cropped[y:y+hbox, x:x+wbox]
        metrics = detect_candle_structure(roi_gray, roi_color)
        if metrics is None:
            continue
        body_len, upper_wick, lower_wick, total_len, body_top, body_bot = metrics
        dom = dominant_color_kmeans(roi_color)
        is_green = dom[1] > dom[0] + 8
        # compute pixel coords relative to full image
        global_x = left + x
        global_y = y
        top_px = global_y
        bottom_px = global_y + hbox
        body_top_px = global_y + body_top
        body_bot_px = global_y + body_bot
        candles.append({'top_px': top_px, 'bottom_px': bottom_px, 'body_top_px': body_top_px, 'body_bot_px': body_bot_px, 'is_green': is_green})

    # Sort by x not available here; we kept left->right grouping earlier
    st.write(f"Detected {len(candles)} candle-like shapes from the image.")

    # Build df_ohlc
    records = []
    for c in candles:
        top = c['top_px']; bottom = c['bottom_px']; btop = c['body_top_px']; bbot = c['body_bot_px']
        if map_fn is not None:
            try:
                high = float(map_fn(top)); low = float(map_fn(bottom))
                if c['is_green']:
                    close = float(map_fn(btop)); openv = float(map_fn(bbot))
                else:
                    openv = float(map_fn(btop)); close = float(map_fn(bbot))
            except Exception:
                high = 1.0 - (top/float(h)); low = 1.0 - (bottom/float(h))
                if c['is_green']:
                    close = 1.0 - (btop/float(h)); openv = 1.0 - (bbot/float(h))
                else:
                    openv = 1.0 - (btop/float(h)); close = 1.0 - (bbot/float(h))
        else:
            high = 1.0 - (top/float(h)); low = 1.0 - (bottom/float(h))
            if c['is_green']:
                close = 1.0 - (btop/float(h)); openv = 1.0 - (bbot/float(h))
            else:
                openv = 1.0 - (btop/float(h)); close = 1.0 - (bbot/float(h))
        records.append({'Open': openv, 'High': high, 'Low': low, 'Close': close, 'Volume': 0})

    df_extracted = pd.DataFrame(records)
    if df_extracted.empty:
        st.warning("No candles extracted. Try a clearer crop of chart or include axis labels.")
    else:
        st.subheader("Extracted OHLC (from image)")
        st.dataframe(df_extracted.tail(10))
        st.download_button("Download extracted OHLC CSV", data=df_extracted.to_csv(index=False).encode('utf-8'), file_name='extracted_ohlc.csv')

        # Prepare features on extracted series (we'll combine with historical to compute indicators correctly)
        # If historical df exists, append extracted to tail of history to compute indicators properly
        combined = None
        if 'df_hist' in locals():
            # append
            hist_for_features = df_hist.copy().reset_index(drop=True)
            # ensure columns exist
            for col in ['Open','High','Low','Close','Volume']:
                if col not in hist_for_features.columns:
                    hist_for_features[col] = np.nan
            combined = pd.concat([hist_for_features, df_extracted], ignore_index=True).reset_index(drop=True)
        else:
            combined = df_extracted.copy().reset_index(drop=True)

        combined = combined.fillna(method='ffill').fillna(method='bfill').fillna(0)
        combined_feat = add_features(combined)
        # we only need features of the last rows (length of extracted)
        last_feats = combined_feat.tail(len(df_extracted)).reset_index(drop=True)
        # select feature columns from trained model
        if not st.session_state.get('trained', False):
            st.warning("Model not trained in this session — train a model first for meaningful predictions.")
        else:
            model_bundle = joblib.load(st.session_state['model_file'])
            model = model_bundle['model'] if isinstance(model_bundle, dict) and 'model' in model_bundle else model_bundle['model'] if hasattr(model_bundle,'predict') else model_bundle['model']
            scaler = model_bundle['scaler'] if isinstance(model_bundle, dict) and 'scaler' in model_bundle else model_bundle['scaler']
            features = model_bundle['features'] if isinstance(model_bundle, dict) and 'features' in model_bundle else st.session_state.get('features', [])
            # ensure features exist in last_feats
            missing = [f for f in features if f not in last_feats.columns]
            if missing:
                st.error(f"Model expects features {features} but extracted data lacks {missing}. Try uploading better historical CSV or re-train the model with matching features.")
            else:
                X_pred_raw = last_feats[features].values
                X_pred = scaler.transform(X_pred_raw)
                probs = model.predict_proba(X_pred)[:,1]
                preds = model.predict(X_pred)
                # show last prediction
                last_pred = preds[-1]
                last_prob = probs[-1]
                direction = "UP ⬆️" if last_pred==1 else "DOWN ⬇️"
                st.subheader("Model Prediction for latest candle from image")
                st.write(f"Direction: **{direction}**")
                st.write(f"Confidence (probability of UP): {last_prob*100:.2f}%")
                st.write("Recent predictions (last few extracted candles):")
                df_out = pd.DataFrame({'Pred': preds, 'Prob_UP': probs})
                df_out['Pred_Label'] = df_out['Pred'].map({1:'UP',0:'DOWN'})
                st.dataframe(df_out.tail(10))

                # Optionally, save predictions
                out_csv = last_feats[features].copy()
                out_csv['Pred'] = preds
                out_csv['Prob_UP'] = probs
                st.download_button("Download predictions CSV", data=out_csv.to_csv(index=False).encode('utf-8'), file_name='image_predictions.csv')


st.write("---")
st.write("⚠️ Disclaimer: This tool is educational / experimental. Do not use in live trading without thorough backtesting and risk controls.")
