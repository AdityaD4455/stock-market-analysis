"""
Advanced Candlestick Pattern AI - Streamlit App
Updated features:
- Improved candle detection (edge detection + vertical projection + KMeans color clustering)
- Fallback to TA-Lib if available for pattern recognition, otherwise uses rule-based patterns
- Trend/context confirmation (EMA20) and RSI calculation
- Weighted confidence score combining pattern, trend, and momentum
- Improved visualization and clear UI

How to run:
1) Create a virtualenv and activate it.
2) Install requirements:
   pip install streamlit opencv-python-headless numpy matplotlib scikit-learn pandas pandas_ta
   # Optional (better results if available):
   pip install TA-Lib
   # If you have issues installing TA-Lib, keep using pandas_ta fallback
3) Run:
   streamlit run candlestick_ai_streamlit.py

Notes:
- This app accepts screenshots of candlestick charts and tries to detect vertical candle-like structures.
- Accuracy depends heavily on the image clarity, resolution, and standard chart styles.

"""

import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import pandas as pd
import math

# Try optional imports
try:
    import talib

    TALIB_AVAILABLE = True
except Exception:
    TALIB_AVAILABLE = False

try:
    import pandas_ta as pta

    PANDAS_TA_AVAILABLE = True
except Exception:
    PANDAS_TA_AVAILABLE = False

# ---------------- CONFIGURATION -----------------
IMPACT_TABLE = {
    # UP Patterns
    "Hammer": (2.0, "Strong Up"),
    "Inverted Hammer": (1.7, "Medium Up"),
    "Bullish Marubozu": (3.0, "Very Strong Up"),
    "Bullish Engulfing": (3.0, "Very Strong Up"),
    "Morning Star": (3.0, "Very Strong Up"),
    "3 White Soldiers": (3.0, "Very Strong Up"),
    "Piercing Pattern": (2.0, "Strong Up"),
    "Bullish Kick": (2.5, "Strong Up"),
    "Dragonfly Doji": (2.0, "Strong Reversal Up"),

    # DOWN Patterns
    "Hanging Man": (-2.0, "Strong Down"),
    "Shooting Star": (-2.0, "Strong Down"),
    "Bearish Marubozu": (-3.0, "Very Strong Down"),
    "Bearish Engulfing": (-3.0, "Very Strong Down"),
    "Evening Star": (-3.0, "Very Strong Down"),
    "3 Black Crows": (-3.0, "Very Strong Down"),
    "Dark Cloud Cover": (-2.0, "Strong Down"),
    "Gravestone Doji": (-2.0, "Strong Reversal Down"),

    # NEUTRAL / WEAK
    "Doji": (0.0, "Neutral"),
    "Spinning Top": (0.5, "Weak Indecision"),
    "High Wave": (0.5, "Weak Indecision")
}

st.set_page_config(layout="wide", page_title="Candle Pattern AI — Advanced")
st.title("📈 Candlestick Pattern AI — Advanced")
st.markdown(
    "Upload a clear screenshot of a candlestick chart. The AI will detect candles, identify patterns (TA-Lib when available), and predict the next move using trend/momentum confirmation.")

uploaded_file = st.file_uploader("Upload Chart Image", type=['png', 'jpg', 'jpeg'])


# Utility functions

def compute_rsi(series, period=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.ewm(com=period - 1, adjust=False).mean()
    ma_down = down.ewm(com=period - 1, adjust=False).mean()
    rs = ma_up / (ma_down + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def extract_vertical_candidates(gray, img_rgb):
    """Return list of bounding rects that likely correspond to candles.
    Steps:
      - Edge detection (Canny)
      - Vertical projection and morphological filtering
      - Group contiguous high-density columns into bbox
    """
    h, w = gray.shape
    edges = cv2.Canny(gray, 50, 150)

    # Vertical projection (sum of edge pixels per column)
    vert_proj = np.sum(edges, axis=0)
    # Smooth projection
    kernel = np.ones(5)
    smooth = np.convolve(vert_proj, kernel, mode='same')

    # Normalize
    if smooth.max() > 0:
        smooth_n = smooth / smooth.max()
    else:
        smooth_n = smooth

    # Find columns where projection is significant
    cols = np.where(smooth_n > 0.08)[0]  # threshold heuristic

    # Group contiguous columns into regions
    rects = []
    if len(cols) == 0:
        return rects

    groups = np.split(cols, np.where(np.diff(cols) != 1)[0] + 1)
    for g in groups:
        x1 = int(max(0, g[0] - 3))
        x2 = int(min(w - 1, g[-1] + 3))
        # now find vertical bounds by inspecting non-white pixels in that slice
        slice_img = gray[:, x1:x2]
        ys = np.where(np.mean(slice_img < 245, axis=1) > 0.02)[0]
        if len(ys) == 0:
            continue
        y1 = int(max(0, ys[0] - 3))
        y2 = int(min(h - 1, ys[-1] + 3))
        rects.append((x1, y1, x2 - x1, y2 - y1))

    # Filter by size and aspect ratio
    filtered = []
    for (x, y, ww, hh) in rects:
        if ww < 3 or hh < 10: continue
        if hh / ww < 1.2: continue
        filtered.append((x, y, ww, hh))

    return filtered


def dominant_color_kmeans(crop, k=2):
    pixels = crop.reshape(-1, 3).astype(float)
    # If uniform, avoid KMeans failure
    if len(pixels) < k:
        mean = np.mean(pixels, axis=0)
        return mean
    km = KMeans(n_clusters=k, random_state=42)
    labels = km.fit_predict(pixels)
    counts = np.bincount(labels)
    center = km.cluster_centers_[np.argmax(counts)]
    return center


def detect_candle_structure(gray, crop):
    """Given grayscale ROI and color crop, attempt to measure body and wick ratios.
    Returns: name_guess, body_len, upper_wick, lower_wick, is_green
    """
    h, w = gray.shape
    # center column - profile
    center_col = gray[:, w // 2]
    candle_pix = np.where(center_col < 240)[0]
    if len(candle_pix) == 0:
        return None
    y_top, y_bot = int(candle_pix[0]), int(candle_pix[-1])
    total_len = max(1, y_bot - y_top)

    # row widths
    row_widths = [np.count_nonzero(gray[r, :] < 240) for r in range(h)]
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

    # Determine color using KMeans on color crop (BGR -> RGB)
    # crop passed separately by caller
    return body_len, upper_wick, lower_wick, total_len, body_top, body_bot


def name_from_metrics(body_len, upper_wick, lower_wick, total_len, is_green):
    body_pct = body_len / total_len
    upper_pct = upper_wick / total_len
    lower_pct = lower_wick / total_len
    if body_pct < 0.10:
        if lower_pct > 0.6:
            return "Dragonfly Doji"
        elif upper_pct > 0.6:
            return "Gravestone Doji"
        else:
            return "Doji"
    elif body_pct > 0.80:
        return "Bullish Marubozu" if is_green else "Bearish Marubozu"
    elif body_pct < 0.35:
        if lower_wick > body_len * 2 and upper_wick < body_len:
            return "Hammer" if is_green else "Hanging Man"
        elif upper_wick > body_len * 2 and lower_wick < body_len:
            return "Inverted Hammer" if is_green else "Shooting Star"
        else:
            return "Spinning Top"
    else:
        return "Spinning Top"


def compute_confidence(total_pattern_score, trend_score, momentum_score):
    # pattern_score roughly -10..+10, trend_score -1..+1, momentum_score -1..+1
    # Normalize pattern_score to -1..+1 using a sensible divisor
    norm_pattern = max(-1, min(1, total_pattern_score / 6.0))
    # Weighted
    conf = 0.5 * norm_pattern + 0.3 * trend_score + 0.2 * momentum_score
    # Convert to 0..100
    percentage = int((conf + 1) / 2 * 100)
    return max(0, min(100, percentage))


# Main processing
if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_cv = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_cv is None:
        st.error("Could not read image. Upload a different file.")
        st.stop()

    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # Preprocessing: try to crop chart area heuristically by removing large white margins
    h, w = gray.shape
    bright_cols = np.mean(gray, axis=0)
    left = 0
    right = w - 1
    # find left margin
    for i in range(w // 4):
        if bright_cols[i] < 245:
            left = max(0, i - 5)
            break
    for i in range(w - 1, 3 * w // 4, -1):
        if bright_cols[i] < 245:
            right = min(w - 1, i + 5)
            break

    cropped = img_rgb[:, left:right]
    cropped_gray = gray[:, left:right]

    rects = extract_vertical_candidates(cropped_gray, cropped)

    candles_detected = []
    # For each rect, analyze structure
    for (rx, ry, rw, rh) in rects:
        # Expand a little
        pad_x = max(1, int(rw * 0.2))
        pad_y = max(1, int(rh * 0.1))
        x = max(0, rx - pad_x)
        y = max(0, ry - pad_y)
        wbox = min(cropped.shape[1] - x, rw + 2 * pad_x)
        hbox = min(cropped.shape[0] - y, rh + 2 * pad_y)
        roi_gray = cv2.cvtColor(cropped[y:y + hbox, x:x + wbox], cv2.COLOR_RGB2GRAY)
        roi_color = cropped[y:y + hbox, x:x + wbox]

        metrics = detect_candle_structure(roi_gray, roi_color)
        if metrics is None:
            continue
        body_len, upper_wick, lower_wick, total_len, body_top, body_bot = metrics

        dom = dominant_color_kmeans(roi_color, k=2)  # RGB center
        # green detection heuristic: G component > R component by margin
        is_green = dom[1] > dom[0] + 8

        name_guess = name_from_metrics(body_len, upper_wick, lower_wick, total_len, is_green)

        # Convert coords back to full image coordinates
        global_x = left + x
        global_y = y
        candles_detected.append({
            'rect': (global_x, global_y, wbox, hbox),
            'name': name_guess,
            'is_green': bool(is_green),
            'x': global_x,
            'body_len': body_len,
            'upper_wick': upper_wick,
            'lower_wick': lower_wick,
            'total_len': total_len
        })

    # Sort left->right
    candles_detected.sort(key=lambda c: c['x'])

    # Build a pseudo-OHLC series from detection (approximate)
    # We'll assume: open/top/bottom/close from color and body extents
    records = []
    for c in candles_detected:
        x, y, wbox, hbox = c['rect']
        # approximate coordinates
        top = y
        bottom = y + hbox
        # Body coordinates from detection (use center-based approach)
        # If is_green: close near top of body; else close near bottom of body
        if c['is_green']:
            close_y = y + c['body_len'] // 2  # heuristic
            open_y = y + hbox - c['body_len'] // 2
        else:
            open_y = y + c['body_len'] // 2
            close_y = y + hbox - c['body_len'] // 2

        # Convert to prices by inverting pixel scale (higher y -> lower price)
        # We'll create a normalized price with top=high=1.0 and bottom=low=0.0
        high = 1.0 - (top / float(h))
        low = 1.0 - (bottom / float(h))
        open_p = 1.0 - (open_y / float(h))
        close_p = 1.0 - (close_y / float(h))
        records.append({'Open': open_p, 'High': high, 'Low': low, 'Close': close_p})

    df = pd.DataFrame(records)

    # If fewer candles detected, warn the user
    if len(df) < 3:
        st.warning(
            "Detected too few candle-like shapes (found {}). Try a clearer, higher-resolution chart or crop to remove extra UI elements.".format(
                len(df)))

    # Compute indicators on pseudo data
    if not df.empty:
        df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
        df['RSI'] = compute_rsi(df['Close'] * 100, period=14)  # multiplied for RSI dynamics

    # Pattern detection using TA-Lib if available, else basic rule matching
    pattern_scores = []
    reasons = []
    total_pattern_score = 0

    if TALIB_AVAILABLE and len(df) >= 3:
        # talib expects arrays
        o = df['Open'].values
        h_arr = df['High'].values
        l = df['Low'].values
        c = df['Close'].values
        # check some patterns on last 5 candles or available
        ncheck = min(5, len(df))
        for fn_name in ['CDLHAMMER', 'CDLINVERTEDHAMMER', 'CDLDRAGONFLYDOJI', 'CDLGRAVESTONEDOJI', 'CDLENGULFING',
                        'CDLMORNINGSTAR', 'CDLEVENINGSTAR', 'CDL3WHITESOLDIERS', 'CDL3BLACKCROWS']:
            try:
                fn = getattr(talib, fn_name)
                out = fn(o, h_arr, l, c)
                val = int(out[-1])
                if val != 0:
                    # Map talib code to readable name
                    name_map = {
                        'CDLHAMMER': 'Hammer', 'CDLINVERTEDHAMMER': 'Inverted Hammer',
                        'CDLDRAGONFLYDOJI': 'Dragonfly Doji',
                        'CDLGRAVESTONEDOJI': 'Gravestone Doji', 'CDLENGULFING': 'Engulfing',
                        'CDLMORNINGSTAR': 'Morning Star',
                        'CDLEVENINGSTAR': 'Evening Star', 'CDL3WHITESOLDIERS': '3 White Soldiers',
                        'CDL3BLACKCROWS': '3 Black Crows'
                    }
                    readable = name_map.get(fn_name, fn_name)
                    score = 3.0 if val > 0 else -3.0
                    pattern_scores.append((readable, score))
                    total_pattern_score += score
                    reasons.append(f"{'🟢' if val > 0 else '🔴'} {readable} (TA-Lib) Score: {score}")
            except Exception:
                continue
    else:
        # Rule-based scoring from the last up-to 5 detected candles
        for c in candles_detected[-5:]:
            base_score, _ = IMPACT_TABLE.get(c['name'], (0, 'Neutral'))
            if base_score == 0 and c['name'] != 'Doji':
                score = 0.6 if c['is_green'] else -0.6
            else:
                score = base_score
            total_pattern_score += score
            reasons.append(("🟢" if c['is_green'] else "🔴") + f" {c['name']} (Score: {score:.2f})")

    # Trend score: compare EMA20 slope
    trend_score = 0.0
    if 'EMA20' in df.columns and len(df) >= 5:
        ema_now = df['EMA20'].iloc[-1]
        ema_prev = df['EMA20'].iloc[-3]
        slope = (ema_now - ema_prev) / (abs(ema_prev) + 1e-9)
        # bound slope roughly to -1..1 by applying tanh-like
        trend_score = math.tanh(slope * 10)

    # Momentum score using RSI
    momentum_score = 0.0
    if 'RSI' in df.columns and not df['RSI'].isnull().all():
        rsi = df['RSI'].iloc[-1]
        # RSI 50 is neutral, >70 overbought (bearish), <30 oversold (bullish)
        momentum_score = ((50 - (rsi if not math.isnan(rsi) else 50)) / 50.0)
        momentum_score = max(-1, min(1, momentum_score))

    confidence_pct = compute_confidence(total_pattern_score, trend_score, momentum_score)

    # Determine direction by combining signs
    net = total_pattern_score
    if net > 0.8 and trend_score > 0:
        direction = "UP ⬆️"
    elif net < -0.8 and trend_score < 0:
        direction = "DOWN ⬇️"
    else:
        # fallback on pattern sign alone
        if net > 1.2:
            direction = "UP ⬆️"
        elif net < -1.2:
            direction = "DOWN ⬇️"
        else:
            direction = "SIDEWAYS ➡️"

    # UI: two columns
    col1, col2 = st.columns([1, 3])

    with col1:
        st.subheader("Analysis Results")
        st.metric(label="Predicted Direction", value=direction)
        st.metric(label="Confidence Level", value=f"{confidence_pct}%")
        st.divider()
        st.write("**Signals & Reasoning:**")
        if reasons:
            for r in reasons:
                st.write(r)
        else:
            st.write("No strong patterns detected. Falling back to structure-based guesses:")
            for c in candles_detected[-5:]:
                st.write(("🟢" if c['is_green'] else "🔴") + f" {c['name']}")

        st.write("**Technical Context:**")
        st.write(f"EMA20 slope (approx): {trend_score:.3f}")
        st.write(f"RSI (approx): {df['RSI'].iloc[-1] if 'RSI' in df.columns and len(df) > 0 else 'N/A'}")
        st.write(f"Pattern Net Score: {total_pattern_score:.2f}")

    with col2:
        st.subheader("Chart Visualization")
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(img_rgb)

        # Draw rectangles
        for i, c in enumerate(candles_detected):
            x, y, wbox, hbox = c['rect']
            # highlight recent ones
            if i >= len(candles_detected) - 5:
                edge_color = 'blue'
                lw = 2
            else:
                base_score = IMPACT_TABLE.get(c['name'], (0, 0))[0]
                if base_score > 0:
                    edge_color = '#00FF00'
                elif base_score < 0:
                    edge_color = '#FF0000'
                else:
                    edge_color = '#FFFF00'
                lw = 1
            rect = plt.Rectangle((x, y), wbox, hbox, linewidth=lw, edgecolor=edge_color, facecolor='none')
            ax.add_patch(rect)
            clean_name = c['name'].replace('Bullish ', '').replace('Bearish ', '')
            ax.text(x + wbox / 2, y + hbox + 12, clean_name, rotation=90, fontsize=8, color='red', ha='center',
                    va='top', fontweight='bold')

        ax.axis('off')
        st.pyplot(fig)

    # Offer to download pseudo-OHLC CSV for debugging/training
    if not df.empty:
        csv = df.to_csv(index=False)
        st.download_button('Download pseudo-OHLC (for debugging / training)', data=csv, file_name='pseudo_ohlc.csv',
                           mime='text/csv')

    st.info(
        'Note: This upgraded detector combines structural heuristics and optional TA-Lib checks. For best results use clear, high-contrast candlestick charts with minimal annotations or UI elements.')
else:
    st.info("Upload a candlestick chart screenshot to begin.")
