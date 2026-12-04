import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta, timezone, time as datetime_time
from zoneinfo import ZoneInfo
import html
import json
import hashlib
import time

# ============================================================
# AFG GOLD | RULE-BASED TREND FOLLOWING
# One-file Streamlit app. Data: Twelve Data (XAU/USD).
# Signals are decision support, not financial advice.
# ============================================================

st.set_page_config(
    page_title="AFG GOLD | XAUUSD + BTCUSD",
    page_icon="🟡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: #090611; color: #d8c9f5; }
[data-testid="stSidebar"] { background: #17141e; border-right: 1px solid #30283b; }
.block-container { padding-top: 1.2rem; max-width: 1100px; }
h1,h2,h3,p,label { font-family: Georgia, 'Times New Roman', serif; }
div[data-testid="stMetric"] { background:#100b1b; border:1px solid #30233d; padding:12px; border-radius:12px; }
.stButton > button { width:100%; border-radius:10px; min-height:46px; font-weight:800; }
div.stButton > button[kind="primary"] { background:#087a43; border:1px solid #29db83; color:white; }
div.stButton > button[kind="secondary"] { background:#491b28; border:1px solid #d74b65; color:white; }
.small-muted { color:#8d7da8; letter-spacing:2px; font-size:11px; }
</style>
""", unsafe_allow_html=True)

# ----------------------- indicators -------------------------

def ema(series, n):
    return series.ewm(span=n, adjust=False).mean()

def rsi(series, n=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    # A one-sided run is valid momentum, not missing data.
    result = result.mask((loss == 0) & (gain > 0), 100.0)
    result = result.mask((gain == 0) & (loss > 0), 0.0)
    return result

def atr(df, n=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def adx(df, n=14):
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    a = atr(df, n).replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1/n, adjust=False).mean() / a
    minus_di = 100 * minus_dm.ewm(alpha=1/n, adjust=False).mean() / a
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1/n, adjust=False).mean()

def add_indicators(df):
    df = df.copy()
    for n in (9, 20, 50, 200):
        df[f"ema{n}"] = ema(df["close"], n)
    df["rsi"] = rsi(df["close"])
    df["atr"] = atr(df)
    df["adx"] = adx(df)
    # MACD is included as an additional momentum confirmation.
    macd_fast = ema(df["close"], 12)
    macd_slow = ema(df["close"], 26)
    df["macd"] = macd_fast - macd_slow
    df["macd_signal"] = ema(df["macd"], 9)
    required = ["open", "high", "low", "close", "ema9", "ema20", "ema50", "ema200",
                "rsi", "atr", "adx", "macd", "macd_signal"]
    # Provider volume is optional; missing volume must not erase valid OHLC candles.
    return df.dropna(subset=required).copy()


def analyze_smart_structure(df, lookback=80):
    """Analyze confirmed swing structure, BOS/CHoCH, sweeps, FVG and OB.

    Input must contain completed OHLC candles only. A two-candle right-side
    confirmation is used for swing points to avoid treating unfinished pivots
    as confirmed structure.
    """
    empty = {
        "bias": "NEUTRAL", "bos": None, "choch": None,
        "sweep": None, "fvg": None, "order_block": None,
        "last_swing_high": np.nan, "last_swing_low": np.nan,
        "limit_reference_buy": np.nan, "limit_reference_sell": np.nan,
    }
    if df is None or len(df) < 12:
        return empty
    data = df.tail(lookback).copy().reset_index(drop=True)
    highs = pd.to_numeric(data["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(data["low"], errors="coerce").to_numpy(dtype=float)
    opens = pd.to_numeric(data["open"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(data["close"], errors="coerce").to_numpy(dtype=float)
    n = len(data)
    swing_highs, swing_lows = [], []
    for i in range(2, n - 2):
        if np.isfinite(highs[i]) and highs[i] >= np.nanmax(highs[i-2:i+3]):
            swing_highs.append((i, float(highs[i])))
        if np.isfinite(lows[i]) and lows[i] <= np.nanmin(lows[i-2:i+3]):
            swing_lows.append((i, float(lows[i])))
    if not swing_highs or not swing_lows:
        return empty
    last_sh_i, last_sh = swing_highs[-1]
    last_sl_i, last_sl = swing_lows[-1]
    last_close, last_high, last_low = float(closes[-1]), float(highs[-1]), float(lows[-1])

    # Structural bias requires both sides of the swing sequence to agree.
    bias = "NEUTRAL"
    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        hh = swing_highs[-1][1] > swing_highs[-2][1]
        hl = swing_lows[-1][1] > swing_lows[-2][1]
        lh = swing_highs[-1][1] < swing_highs[-2][1]
        ll = swing_lows[-1][1] < swing_lows[-2][1]
        if hh and hl:
            bias = "BULLISH"
        elif lh and ll:
            bias = "BEARISH"

    bos = "BULLISH" if last_close > last_sh else "BEARISH" if last_close < last_sl else None
    choch = bos if ((bias == "BEARISH" and bos == "BULLISH") or
                    (bias == "BULLISH" and bos == "BEARISH")) else None
    sweep = ("BULLISH" if last_low < last_sl and last_close > last_sl else
             "BEARISH" if last_high > last_sh and last_close < last_sh else None)

    # Three-candle fair-value gap, retaining the most recent directional zone.
    fvg = None
    for i in range(n - 1, max(1, n - 13), -1):
        if i < 2:
            continue
        if lows[i] > highs[i-2]:
            fvg = {"direction": "BULLISH", "low": float(highs[i-2]), "high": float(lows[i])}
            break
        if highs[i] < lows[i-2]:
            fvg = {"direction": "BEARISH", "low": float(highs[i]), "high": float(lows[i-2])}
            break

    # Last opposing candle before a confirmed break/sweep is the candidate OB.
    order_block = None
    event_direction = bos or sweep
    if event_direction == "BULLISH":
        candidates = [i for i in range(max(0, n-10), n-1) if closes[i] < opens[i]]
        if candidates:
            j = candidates[-1]
            order_block = {"direction": "BULLISH", "low": float(lows[j]), "high": float(highs[j])}
    elif event_direction == "BEARISH":
        candidates = [i for i in range(max(0, n-10), n-1) if closes[i] > opens[i]]
        if candidates:
            j = candidates[-1]
            order_block = {"direction": "BEARISH", "low": float(lows[j]), "high": float(highs[j])}

    buy_refs, sell_refs = [], []
    for zone in (order_block, fvg):
        if not zone:
            continue
        mid = (zone["low"] + zone["high"]) / 2.0
        if zone["direction"] == "BULLISH" and mid < last_close:
            buy_refs.append((mid, zone["low"], zone["high"], "ORDER BLOCK" if zone is order_block else "FVG"))
        if zone["direction"] == "BEARISH" and mid > last_close:
            sell_refs.append((mid, zone["low"], zone["high"], "ORDER BLOCK" if zone is order_block else "FVG"))

    result = dict(empty)
    preferred_buy = next((z for z in buy_refs if z[3] == "ORDER BLOCK"), buy_refs[-1] if buy_refs else None)
    preferred_sell = next((z for z in sell_refs if z[3] == "ORDER BLOCK"), sell_refs[-1] if sell_refs else None)
    result.update({
        "bias": bias, "bos": bos, "choch": choch, "sweep": sweep,
        "fvg": fvg, "order_block": order_block,
        "last_swing_high": last_sh, "last_swing_low": last_sl,
        "limit_reference_buy": preferred_buy[0] if preferred_buy else np.nan,
        "limit_reference_sell": preferred_sell[0] if preferred_sell else np.nan,
        "buy_zone_type": preferred_buy[3] if preferred_buy else None,
        "sell_zone_type": preferred_sell[3] if preferred_sell else None,
    })
    return result


def smart_structure_score(structure, side):
    """Directional structure-confluence score (0..100), not a win probability.

    BOS and CHoCH can describe the same break, so they share one score bucket
    instead of being double-counted as two independent confirmations.
    """
    if side not in ("BUY", "SELL"):
        return 0
    direction = "BULLISH" if side == "BUY" else "BEARISH"
    points = 20 if structure.get("bias") == direction else 0
    points += 25 if (structure.get("bos") == direction or
                     structure.get("choch") == direction) else 0
    points += 20 if structure.get("sweep") == direction else 0
    fvg = structure.get("fvg")
    ob = structure.get("order_block")
    points += 15 if fvg and fvg.get("direction") == direction else 0
    points += 20 if ob and ob.get("direction") == direction else 0
    return int(points)

# ----------------------- market data ------------------------

@st.cache_data(ttl=300, show_spinner=False)
def get_candles(api_key, interval, outputsize=500, symbol="XAU/USD"):
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": api_key,
        "format": "JSON",
        "timezone": "UTC",
    }
    # Retry temporary Twelve Data throttling instead of immediately failing.
    # Cached results are kept for 5 minutes to balance freshness and API usage
    # when Streamlit reruns after widget changes or scheduled market checks.
    response = None
    for attempt in range(3):
        response = requests.get(url, params=params, timeout=25)
        if response.status_code != 429:
            break
        retry_after = response.headers.get("Retry-After")
        try:
            wait_seconds = float(retry_after) if retry_after else (20 * (attempt + 1))
        except (TypeError, ValueError):
            wait_seconds = 20 * (attempt + 1)
        if attempt < 2:
            time.sleep(min(max(wait_seconds, 5), 60))
    if response is None:
        raise RuntimeError("Twelve Data did not return a response")
    if response.status_code == 429:
        raise RuntimeError("Twelve Data rate limit (429). Cached data will be reused; please wait before retrying.")
    response.raise_for_status()
    payload = response.json()
    if "values" not in payload:
        raise ValueError(payload.get("message", payload.get("code", "No candle data returned")))
    df = pd.DataFrame(payload["values"])
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    df = df.dropna(subset=["datetime", "open", "high", "low", "close"])
    return df.sort_values("datetime").set_index("datetime")


@st.cache_data(ttl=45, show_spinner=False)
def get_m1_candles(api_key, interval, outputsize=500, symbol="XAU/USD"):
    """Fresh one-minute execution candles (45s cache), isolated by symbol."""
    url = "https://api.twelvedata.com/time_series"
    params = {"symbol": symbol, "interval": interval, "outputsize": outputsize,
              "apikey": api_key, "format": "JSON", "timezone": "UTC"}
    response = None
    for attempt in range(3):
        response = requests.get(url, params=params, timeout=25)
        if response.status_code != 429:
            break
        retry_after = response.headers.get("Retry-After")
        try:
            wait_seconds = float(retry_after) if retry_after else 20 * (attempt + 1)
        except (TypeError, ValueError):
            wait_seconds = 20 * (attempt + 1)
        if attempt < 2:
            time.sleep(min(max(wait_seconds, 5), 60))
    if response is None:
        raise RuntimeError("Twelve Data did not return a response")
    if response.status_code == 429:
        raise RuntimeError("Twelve Data rate limit (429). Wait before retrying M1 data.")
    response.raise_for_status()
    payload = response.json()
    if "values" not in payload:
        raise ValueError(payload.get("message", payload.get("code", "No M1 candle data returned")))
    df = pd.DataFrame(payload["values"])
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    df = df.dropna(subset=["datetime", "open", "high", "low", "close"])
    return df.sort_values("datetime").set_index("datetime")

@st.cache_data(ttl=15, show_spinner=False)
def get_live_quote(api_key, symbol="XAU/USD"):
    """Fetch the latest Twelve Data spot quote; never substitute a candle close."""
    response = requests.get(
        "https://api.twelvedata.com/price",
        params={"symbol": symbol, "apikey": api_key},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    if "price" not in payload:
        raise ValueError(payload.get("message", payload.get("code", "Live quote unavailable")))
    value = float(payload["price"])
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Twelve Data returned an invalid live quote.")
    return value, datetime.now(timezone.utc)

def calculate_target_rrs(entry, stop, targets):
    """Return the actual 1:R for each target from the same entry and stop."""
    try:
        entry = float(entry)
        stop = float(stop)
        risk = abs(entry - stop)
        if not np.isfinite(risk) or risk <= 0:
            return [np.nan, np.nan, np.nan]
        values = []
        for target in targets:
            distance = abs(float(target) - entry)
            values.append(distance / risk if np.isfinite(distance) else np.nan)
        return values
    except (TypeError, ValueError):
        return [np.nan, np.nan, np.nan]


def format_rr(value):
    return f"1:{float(value):.2f}" if np.isfinite(value) else "—"


def adaptive_targets(entry, stop, direction, atr_value, structural_levels=()):
    """Build three progressive targets using risk, ATR and nearby confirmed structure."""
    risk = abs(float(entry) - float(stop))
    atr_value = max(float(atr_value), 1e-9)
    if not np.isfinite(risk) or risk <= 0:
        raise ValueError("Cannot calculate targets without a valid stop distance.")
    # Minimum progressions; structure may provide a nearer realistic level,
    # but never below these risk/volatility floors.
    floors = [max(1.0 * risk, 0.8 * atr_value),
              max(1.8 * risk, 1.6 * atr_value),
              max(2.7 * risk, 2.5 * atr_value)]
    caps = [max(1.8 * risk, 1.5 * atr_value),
            max(2.8 * risk, 2.5 * atr_value),
            max(4.0 * risk, 3.8 * atr_value)]
    levels = []
    for value in structural_levels or ():
        try:
            value = float(value)
            distance = (value - float(entry)) * int(direction)
            if np.isfinite(value) and distance > 0:
                levels.append(distance)
        except (TypeError, ValueError):
            continue
    levels.sort()
    distances = []
    for i, floor in enumerate(floors):
        floor = max(floor, (distances[-1] + 0.15 * atr_value) if distances else 0.0)
        cap = max(caps[i], floor)
        structural = next((d for d in levels if floor <= d <= cap), None)
        distance = structural if structural is not None else floor
        distances.append(distance)
    return [float(entry) + int(direction) * d for d in distances]


def apply_live_quote_to_signal(signal, quote, quote_time, entry_candles):
    """Rebase MARKET risk levels and the LIMIT reachability check on the live quote."""
    price = float(quote)
    volatility = float(signal["atr"])
    closed = entry_candles.iloc[:-1]
    if len(closed) < 8 or not np.isfinite(volatility) or volatility <= 0:
        raise ValueError("Not enough completed candles to calculate risk from the live quote.")
    direction = 1 if signal["side"] == "BUY" else -1
    if direction > 0:
        swing = float(closed["low"].tail(8).min())
        risk = max(price - min(swing, price - 1.35 * volatility), 0.65 * volatility)
    else:
        swing = float(closed["high"].tail(8).max())
        risk = max(max(swing, price + 1.35 * volatility) - price, 0.65 * volatility)
    signal["price"] = price
    signal["sl"] = price - direction * risk
    signal["tps"] = adaptive_targets(price, signal["sl"], direction, volatility,
                                      signal.get("target_levels", ()))
    target_rrs = calculate_target_rrs(price, signal["sl"], signal["tps"])
    signal["target_rrs"] = target_rrs
    signal["rr"] = format_rr(target_rrs[1])
    signal["entry_low"] = price - 0.12 * volatility
    signal["entry_high"] = price + 0.12 * volatility
    signal["live_quote_time"] = quote_time
    signal["live_quote_source"] = "Twelve Data /price"
    return signal

# ----------------------- strategy ----------------------------


def market_session_statuses(now_utc):
    london = now_utc.astimezone(ZoneInfo("Europe/London"))
    new_york = now_utc.astimezone(ZoneInfo("America/New_York"))
    tokyo = now_utc.astimezone(ZoneInfo("Asia/Tokyo"))

    asia_open = 9 <= tokyo.hour < 18
    london_open = 8 <= london.hour < 17
    ny_open = 8 <= new_york.hour < 17

    overlap = london_open and ny_open

    return {
        "Asia": asia_open,
        "London": london_open and not overlap,
        "New York": ny_open and not overlap,
        "London–New York Overlap": overlap,}
    
def market_session(now_utc):
    statuses = market_session_statuses(now_utc)

    if statuses["London–New York Overlap"]:
        return "London–New York Overlap", True
    if statuses["London"]:
        return "London", True
    if statuses["New York"]:
        return "New York", True
    if statuses["Asia"]:
        return "Asia", True

    return "Asia", False
def gold_market_is_open(now_utc):
    """Conservative spot-gold schedule in New York time; not a holiday feed."""
    ny = now_utc.astimezone(ZoneInfo("America/New_York"))
    # Typical OTC gold weekly close: Friday 17:00 NY through Sunday 18:00 NY.
    if ny.weekday() == 5:
        return False, "WEEKEND MARKET CLOSURE"
    if ny.weekday() == 4 and ny.hour >= 17:
        return False, "WEEKEND MARKET CLOSURE"
    if ny.weekday() == 6 and ny.hour < 18:
        return False, "WEEKEND MARKET CLOSURE"
    # Common daily maintenance break, subject to broker/provider schedule.
    if ny.weekday() < 5 and ny.hour == 17:
        return False, "DAILY MAINTENANCE WINDOW"
    return True, "MARKET OPEN"


def make_signal_key(profile, side, candle_time, asset="XAU/USD", publication_time=None):
    """Build a unique key while parsing candle_time as one valid timestamp."""
    candle_stamp = pd.Timestamp(candle_time).isoformat()
    publication_stamp = (
        pd.Timestamp(publication_time).isoformat()
        if publication_time is not None else ""
    )
    raw = f"{asset}|{profile}|{side}|{candle_stamp}|{publication_stamp}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def build_signal(entry_df, trend_df, confirm_df, min_adx, min_score, use_session,
                 entry_label="15M", trend_label="1H", confirm_label="4H", profile="Intraday", asset="XAU/USD",
                 structure_override=None, use_live_confirm=False, require_bos_choch=False):
    """Profile-independent rule engine; preserves the original 7-rule Intraday logic."""
    a = add_indicators(entry_df)
    b = add_indicators(trend_df)
    c = add_indicators(confirm_df)
    if min(len(a), len(b), len(c)) < 5:
        raise ValueError("Not enough historical candles for indicator calculations.")

    # Use only completed candles for signal scoring and price levels.
    # The newest row from Twelve Data may still be forming.
    x, p = a.iloc[-2], a.iloc[-3]
    one = b.iloc[-2]
    # The 4H bias may use the developing candle; all 15M structure and 1M
    # execution triggers remain based on completed candles.
    four = c.iloc[-1] if use_live_confirm else c.iloc[-2]
    now = datetime.now(timezone.utc)
    session, in_session = market_session(now)
    market_open, market_state = gold_market_is_open(now) if asset == "XAU/USD" else (True, "24/7 MARKET")
    closed_structure_candles = a.iloc[:-1].copy()
    smart_structure = (structure_override if structure_override is not None
                       else analyze_smart_structure(closed_structure_candles))

    # Intraday retains the original seven checks. Scalping and Swing use a
    # separate ten-factor model with profile-specific weights. Every score is
    # normalized to 0..100 and a signal is allowed at or above the selected threshold (>=).
    if profile == "Intraday":
        long_checks = {
            f"{trend_label} bullish trend": one.ema20 > one.ema50 and one.close > one.ema200,
            f"{confirm_label} bullish trend": four.ema20 > four.ema50,
            f"{entry_label} EMA alignment": x.ema20 > x.ema50,
            "ADX trend strength": x.adx >= min_adx,
            "RSI bullish momentum": 50 <= x.rsi <= 72,
            "Bullish candle confirmation": x.close > x.open and x.close > p.high,
            f"Price above {entry_label} EMA20": x.close > x.ema20,
        }
        short_checks = {
            f"{trend_label} bearish trend": one.ema20 < one.ema50 and one.close < one.ema200,
            f"{confirm_label} bearish trend": four.ema20 < four.ema50,
            f"{entry_label} EMA alignment": x.ema20 < x.ema50,
            "ADX trend strength": x.adx >= min_adx,
            "RSI bearish momentum": 28 <= x.rsi <= 50,
            "Bearish candle confirmation": x.close < x.open and x.close < p.low,
            f"Price below {entry_label} EMA20": x.close < x.ema20,
        }
        # Intraday score weights reflect the relative value of each independent
        # confirmation; the displayed score is setup quality, not win probability.
        weights = {
            list(long_checks)[0]: 2.0,  # higher-timeframe trend
            list(long_checks)[1]: 2.0,  # confirmation timeframe
            list(long_checks)[2]: 1.0,  # entry timeframe alignment
            list(long_checks)[3]: 1.5,  # ADX strength
            list(long_checks)[4]: 1.0,  # RSI momentum
            list(long_checks)[5]: 1.5,  # closed-candle confirmation
            list(long_checks)[6]: 1.0,  # price vs EMA20
        }
    else:
        # Different weighting by holding horizon: fast momentum matters more
        # for Scalping; higher-timeframe structure matters more for Swing.
        base_rules_long = {
            f"{trend_label} EMA20 > EMA50": one.ema20 > one.ema50,
            f"{trend_label} price > EMA200": one.close > one.ema200,
            f"{confirm_label} EMA20 > EMA50": four.ema20 > four.ema50,
            f"{entry_label} EMA20 > EMA50": x.ema20 > x.ema50,
            "ADX trend strength": x.adx >= min_adx,
            "RSI bullish momentum": 50 <= x.rsi <= 72,
            "Bullish candle confirmation": x.close > x.open and x.close > p.high,
            "Price above EMA20": x.close > x.ema20,
            "MACD bullish confirmation": x.macd > x.macd_signal,
            "Volatility acceptable": 0.05 <= (x.atr / x.close * 100) <= 3.5,
        }
        base_rules_short = {
            f"{trend_label} EMA20 < EMA50": one.ema20 < one.ema50,
            f"{trend_label} price < EMA200": one.close < one.ema200,
            f"{confirm_label} EMA20 < EMA50": four.ema20 < four.ema50,
            f"{entry_label} EMA20 < EMA50": x.ema20 < x.ema50,
            "ADX trend strength": x.adx >= min_adx,
            "RSI bearish momentum": 28 <= x.rsi <= 50,
            "Bearish candle confirmation": x.close < x.open and x.close < p.low,
            "Price below EMA20": x.close < x.ema20,
            "MACD bearish confirmation": x.macd < x.macd_signal,
            "Volatility acceptable": 0.05 <= (x.atr / x.close * 100) <= 3.5,
        }
        if profile == "Scalping":
            weights = {k: w for k, w in zip(base_rules_long, (1.0, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.0))}
        else:  # Swing
            weights = {k: w for k, w in zip(base_rules_long, (1.5, 2.0, 2.0, 0.75, 0.75, 0.75, 0.5, 0.75, 0.75, 0.75))}
        long_checks, short_checks = base_rules_long, base_rules_short

    def weighted_score(rules):
        # Rule names differ by direction; pair weights and booleans by their
        # stable insertion order rather than dictionary key text.
        weight_values = list(weights.values())
        passed_values = list(rules.values())
        total = sum(weight_values)
        return (sum(w for w, passed in zip(weight_values, passed_values) if passed) / total * 100) if total else 0

    long_score, short_score = weighted_score(long_checks), weighted_score(short_checks)
    side = "BUY" if long_score > short_score else "SELL" if short_score > long_score else "WAIT"
    checks = long_checks if side == "BUY" else short_checks if side == "SELL" else {}

    # A reversal setup is allowed alongside trend-following setups, but it
    # must pass a separate strict confirmation on CLOSED candles. This lets
    # the system catch an early structural turn without accepting a lone wick.
    reversal_confirmed_for = None
    reversal_score = 0
    reversal_checks = {}
    if min(len(a), len(b), len(c)) >= 12:
        closed_entry = a.iloc[:-1]
        closed_trend = b.iloc[:-1]
        closed_confirm = c.iloc[:-1]
        if min(len(closed_entry), len(closed_trend), len(closed_confirm)) >= 10:
            e1, e2 = closed_entry.iloc[-1], closed_entry.iloc[-2]
            t1, c1 = closed_trend.iloc[-1], closed_confirm.iloc[-1]
            reversal_window = closed_entry.iloc[-10:-2]
            bullish_htf_support = (
                (t1.ema20 > t1.ema50 or t1.close > t1.ema200)
                or (c1.ema20 > c1.ema50)
            )
            bearish_htf_support = (
                (t1.ema20 < t1.ema50 or t1.close < t1.ema200)
                or (c1.ema20 < c1.ema50)
            )
            bullish_not_fully_opposed = not (
                t1.ema20 < t1.ema50 and t1.close < t1.ema200
                and c1.ema20 < c1.ema50
            )
            bearish_not_fully_opposed = not (
                t1.ema20 > t1.ema50 and t1.close > t1.ema200
                and c1.ema20 > c1.ema50
            )
            bullish_rules = {
                "Two closed candles above EMA50": e1.close > e1.ema50 and e2.close > e2.ema50,
                "Bullish structure break": e1.close > float(reversal_window["high"].max()),
                "Bullish momentum confirmation": e1.macd > e1.macd_signal and e1.rsi >= 50,
                "Higher-timeframe support": bullish_htf_support and bullish_not_fully_opposed,
            }
            bearish_rules = {
                "Two closed candles below EMA50": e1.close < e1.ema50 and e2.close < e2.ema50,
                "Bearish structure break": e1.close < float(reversal_window["low"].min()),
                "Bearish momentum confirmation": e1.macd < e1.macd_signal and e1.rsi <= 50,
                "Higher-timeframe support": bearish_htf_support and bearish_not_fully_opposed,
            }
            bull_rev_score = int(round(100 * sum(bullish_rules.values()) / len(bullish_rules)))
            bear_rev_score = int(round(100 * sum(bearish_rules.values()) / len(bearish_rules)))
            if bull_rev_score >= 75 and bull_rev_score > bear_rev_score:
                reversal_confirmed_for, reversal_score, reversal_checks = "BUY", bull_rev_score, bullish_rules
            elif bear_rev_score >= 75 and bear_rev_score > bull_rev_score:
                reversal_confirmed_for, reversal_score, reversal_checks = "SELL", bear_rev_score, bearish_rules

    score = int(round(min(100, max(long_score, short_score)))) if side != "WAIT" else 0
    setup_type = "TREND"
    # A confirmed reversal may override the ordinary trend vote. The reversal
    # score is based on four explicit confirmations, not a win-probability claim.
    if reversal_confirmed_for and reversal_score >= min_score:
        side = reversal_confirmed_for
        score = reversal_score
        checks = reversal_checks
        setup_type = "REVERSAL"

    # SMART HYBRID: combine the existing multi-timeframe technical score with
    # closed-candle market structure. Structure contributes 30%; indicators
    # and multi-timeframe trend retain 70% of the score.
    technical_score = int(score)
    structure_score = smart_structure_score(smart_structure, side)
    if side in ("BUY", "SELL"):
        candidate_side = side
        candidate_direction = "BULLISH" if candidate_side == "BUY" else "BEARISH"
        score = int(round(0.70 * technical_score + 0.30 * structure_score))
        structure_direction = "BUY" if (
            smart_structure.get("bos") == "BULLISH" or
            smart_structure.get("choch") == "BULLISH" or
            (not require_bos_choch and smart_structure.get("sweep") == "BULLISH")
        ) else "SELL" if (
            smart_structure.get("bos") == "BEARISH" or
            smart_structure.get("choch") == "BEARISH" or
            (not require_bos_choch and smart_structure.get("sweep") == "BEARISH")
        ) else None
        # A confirmed opposite break/sweep blocks chasing the old direction.
        if structure_direction and structure_direction != candidate_side and structure_score >= 40:
            side = "WAIT"
        checks = dict(checks)
        checks["SMART structure bias aligned"] = smart_structure.get("bias") == candidate_direction
        checks["BOS / CHoCH confirmation"] = smart_structure.get("bos") == candidate_direction or smart_structure.get("choch") == candidate_direction
        checks["Liquidity sweep confirmation"] = smart_structure.get("sweep") == candidate_direction
        if require_bos_choch:
            checks["15M closed-candle BOS / CHoCH"] = (
                smart_structure.get("bos") == candidate_direction or
                smart_structure.get("choch") == candidate_direction
            )
        checks["FVG / Order Block confluence"] = any(
            z and z.get("direction") == candidate_direction
            for z in (smart_structure.get("fvg"), smart_structure.get("order_block"))
        )
        # Require an actual directional event (BOS/CHoCH or liquidity sweep)
        # plus independent structural context (swing bias, FVG or Order Block).
        # This prevents an indicator-only score such as 45/100 from publishing
        # when market structure has not confirmed the direction.
        has_directional_event = (
            smart_structure.get("bos") == candidate_direction or
            smart_structure.get("choch") == candidate_direction or
            (not require_bos_choch and smart_structure.get("sweep") == candidate_direction)
        )
        has_structural_context = (
            smart_structure.get("bias") == candidate_direction or
            any(z and z.get("direction") == candidate_direction
                for z in (smart_structure.get("fvg"), smart_structure.get("order_block")))
        )
        if structure_score < 40 or not has_directional_event or not has_structural_context:
            side = "WAIT"

    if use_session and not in_session:
        side = "WAIT"
    if not market_open:
        side = "WAIT"
    if score < min_score or not checks:
        side = "WAIT"
    if side == "WAIT":
        score = 0

    price = float(x.close)
    volatility = float(x.atr)
    if not np.isfinite(volatility) or volatility <= 0:
        raise ValueError("ATR could not be calculated from the returned candles.")
    # Market-entry risk uses recent candle structure plus an ATR safety buffer.
    # Limit zones are calculated separately from completed-candle support/resistance.
    closed_a = a.iloc[:-1]
    risk_candles = closed_a.iloc[-20:]
    if len(risk_candles) < 5:
        raise ValueError("Not enough completed candles to identify market structure.")
    # Select the nearest confirmed swing support/resistance, not the farthest
    # 20-candle extreme. This creates more genuinely reachable pullback zones.
    lows = pd.to_numeric(closed_a["low"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(closed_a["high"], errors="coerce").to_numpy(dtype=float)
    pivot_lows = [lows[i] for i in range(2, len(lows)-2)
                  if np.isfinite(lows[i]) and lows[i] <= np.nanmin(lows[i-2:i+3])]
    pivot_highs = [highs[i] for i in range(2, len(highs)-2)
                   if np.isfinite(highs[i]) and highs[i] >= np.nanmax(highs[i-2:i+3])]
    below = [v for v in pivot_lows[-30:] if v < price]
    above = [v for v in pivot_highs[-30:] if v > price]
    support_level = max(below) if below else float(risk_candles["low"].tail(12).min())
    resistance_level = min(above) if above else float(risk_candles["high"].tail(12).max())
    if side == "BUY":
        swing = float(closed_a["low"].tail(8).min())
        risk = max(price - min(swing, price - 1.35 * volatility), 0.65 * volatility)
        sl = price - risk
        entry_low, entry_high = price - 0.12 * volatility, price + 0.12 * volatility
        direction = 1
    elif side == "SELL":
        swing = float(closed_a["high"].tail(8).max())
        risk = max(max(swing, price + 1.35 * volatility) - price, 0.65 * volatility)
        sl = price + risk
        entry_low, entry_high = price - 0.12 * volatility, price + 0.12 * volatility
        direction = -1
    else:
        sl = risk = entry_low = entry_high = np.nan
        direction = 0
    if side != "WAIT":
        tps = adaptive_targets(price, sl, direction, volatility,
                               [v for v in (pivot_lows[-30:] + pivot_highs[-30:]) if np.isfinite(v)])
        rr_values = calculate_target_rrs(price, sl, tps)
        rr_text = format_rr(rr_values[1])
        invalidation = sl
        grade = "A" if score >= 90 else "B" if score >= 80 else "C"
        risk_label = "LOW RISK" if score >= 90 else "MODERATE RISK" if score >= 80 else "HIGHER RISK"
        if setup_type == "REVERSAL":
            reason = "REVERSAL CONFIRMED — CLOSED-CANDLE STRUCTURE + MOMENTUM"
        else:
            reason = "Trend conditions aligned" if score >= 85 else "Trend setup confirmed"
    else:
        tps = [np.nan, np.nan, np.nan]
        rr_text, invalidation, grade, risk_label = "—", np.nan, "—", "NO TRADE"
        reason = market_state if not market_open else "WAIT FOR A VALID TREND SETUP"
    return {
        "side": side, "score": score, "grade": grade, "risk_label": risk_label,
        "session": session, "market_open": market_open, "market_state": market_state,
        "price": price, "entry_low": entry_low, "entry_high": entry_high,
        "sl": sl, "tps": tps, "rr": rr_text, "invalidation": invalidation,
        "reason": reason, "checks": checks, "rsi": float(x.rsi), "adx": float(x.adx),
        "atr": volatility, "support_level": support_level,
        "resistance_level": resistance_level,
        "target_levels": sorted(set(float(v) for v in (pivot_lows[-30:] + pivot_highs[-30:])
                                    if np.isfinite(v))),
        "structure": smart_structure,
        "structure_score": structure_score,
        "structure_bias": smart_structure.get("bias", "NEUTRAL"),
        "limit_reference_buy": smart_structure.get("limit_reference_buy", np.nan),
        "limit_reference_sell": smart_structure.get("limit_reference_sell", np.nan),
        "limit_zone_type_buy": smart_structure.get("buy_zone_type"),
        "limit_zone_type_sell": smart_structure.get("sell_zone_type"),
        "trend_1h": "BULLISH" if one.ema20 > one.ema50 else "BEARISH",
        "trend_4h": "BULLISH" if four.ema20 > four.ema50 else "BEARISH",
        "ema20_15m": float(x.ema20), "ema20_entry": float(x.ema20), "entry_label": entry_label,
        "profile": profile,
        "trend_label": trend_label, "confirm_label": confirm_label,
        "reversal_confirmed_for": reversal_confirmed_for,
        "setup_type": setup_type if side != "WAIT" else "WAIT",
        "candle_time": a.index[-2],
        "signal_number": None,
    }


def build_m1_signal(entry_df, trend_df, confirm_df, min_adx=18, min_score=65):
    """Independent XAU M1 engine: 1m trigger, 5m/15m directional agreement.

    Only closed candles are evaluated. Conflicting higher timeframes, weak
    structure, excessive stop distance, and poor RR all result in WAIT.
    """
    a, b, c = add_indicators(entry_df), add_indicators(trend_df), add_indicators(confirm_df)
    if min(len(a), len(b), len(c)) < 30:
        raise ValueError("M1 requires at least 30 indicator-ready candles on 1m, 5m and 15m.")
    x, prev = a.iloc[-2], a.iloc[-3]
    t, h = b.iloc[-2], c.iloc[-2]
    now = datetime.now(timezone.utc)
    session, _ = market_session(now)
    market_open, market_state = gold_market_is_open(now)
    closed = a.iloc[:-1]
    structure = analyze_smart_structure(closed, lookback=100)

    bull5 = bool(t.ema20 > t.ema50 and t.close > t.ema200)
    bull15 = bool(h.ema20 > h.ema50 and h.close > h.ema200)
    bear5 = bool(t.ema20 < t.ema50 and t.close < t.ema200)
    bear15 = bool(h.ema20 < h.ema50 and h.close < h.ema200)
    ema_bull = bool(x.ema20 > x.ema50 and x.close > x.ema20)
    ema_bear = bool(x.ema20 < x.ema50 and x.close < x.ema20)
    pullback_buy = bool(x.low <= x.ema20 + 0.15*x.atr and x.close > x.ema9 if "ema9" in x.index else x.low <= x.ema20 + 0.15*x.atr and x.close > x.ema20)
    pullback_sell = bool(x.high >= x.ema20 - 0.15*x.atr and x.close < x.ema20)
    momentum_buy = bool(52 <= x.rsi <= 70 and x.macd > x.macd_signal)
    momentum_sell = bool(30 <= x.rsi <= 48 and x.macd < x.macd_signal)
    adx_ok = bool(x.adx >= max(float(min_adx), 18.0))
    recent = closed.tail(8)
    break_buy = bool(x.close > float(recent["high"].iloc[:-1].max()))
    break_sell = bool(x.close < float(recent["low"].iloc[:-1].min()))
    candle_buy = bool(x.close > x.open and x.close > prev.high)
    candle_sell = bool(x.close < x.open and x.close < prev.low)

    buy_checks = {
        "5M bullish trend": bull5, "15M bullish trend": bull15,
        "1M EMA 20/50 alignment": ema_bull, "1M pullback/reclaim": pullback_buy,
        "Bullish momentum (RSI + MACD)": momentum_buy, "ADX strength": adx_ok,
        "Closed-candle bullish trigger": candle_buy or break_buy,
        "Structure supports BUY": structure.get("bias") == "BULLISH" or structure.get("sweep") == "BULLISH" or structure.get("bos") == "BULLISH",
    }
    sell_checks = {
        "5M bearish trend": bear5, "15M bearish trend": bear15,
        "1M EMA 20/50 alignment": ema_bear, "1M pullback/reject": pullback_sell,
        "Bearish momentum (RSI + MACD)": momentum_sell, "ADX strength": adx_ok,
        "Closed-candle bearish trigger": candle_sell or break_sell,
        "Structure supports SELL": structure.get("bias") == "BEARISH" or structure.get("sweep") == "BEARISH" or structure.get("bos") == "BEARISH",
    }
    weights = [2.0, 2.0, 1.0, 1.0, 1.0, 0.75, 1.25, 1.5]
    score_buy = int(round(100*sum(w for w,v in zip(weights,buy_checks.values()) if v)/sum(weights)))
    score_sell = int(round(100*sum(w for w,v in zip(weights,sell_checks.values()) if v)/sum(weights)))
    side = "WAIT"
    checks = {}
    score = 0
    if bull5 and bull15 and score_buy >= int(min_score) and (candle_buy or break_buy) and adx_ok:
        side, checks, score = "BUY", buy_checks, score_buy
    elif bear5 and bear15 and score_sell >= int(min_score) and (candle_sell or break_sell) and adx_ok:
        side, checks, score = "SELL", sell_checks, score_sell
    # A 5m/15m disagreement is an explicit no-trade condition.
    if not market_open:
        side, score, checks = "WAIT", 0, {}

    price, volatility = float(x.close), float(x.atr)
    if not np.isfinite(volatility) or volatility <= 0:
        raise ValueError("M1 ATR is unavailable.")
    swing_low = float(closed["low"].tail(8).min())
    swing_high = float(closed["high"].tail(8).max())
    support = float(closed["low"].tail(30).min())
    resistance = float(closed["high"].tail(30).max())
    if side == "BUY":
        sl = swing_low - 0.20*volatility
        risk = price-sl
        if risk < 0.45*volatility or risk > 2.25*volatility:
            side, score, checks = "WAIT", 0, {}
    elif side == "SELL":
        sl = swing_high + 0.20*volatility
        risk = sl-price
        if risk < 0.45*volatility or risk > 2.25*volatility:
            side, score, checks = "WAIT", 0, {}
    else:
        sl, risk = np.nan, np.nan
    if side == "WAIT":
        sl, risk = np.nan, np.nan
    if side in ("BUY", "SELL"):
        direction = 1 if side == "BUY" else -1
        entry_low, entry_high = sorted((float(x.ema20 - 0.08*volatility), float(x.ema20 + 0.08*volatility)))
        entry_price = (entry_low+entry_high)/2
        # Do not publish a pullback zone already invalidated by the current close.
        if (side == "BUY" and entry_price >= price) or (side == "SELL" and entry_price <= price):
            entry_low, entry_high = price-0.05*volatility, price+0.05*volatility
            entry_price = price
        tps = [entry_price + direction*risk*r for r in (1.0, 1.5, 2.0)]
        rr_values = calculate_target_rrs(entry_price, sl, tps)
        rr_text = format_rr(rr_values[1])
        grade = "A" if score >= 90 else "B" if score >= 85 else "C"
        risk_label = "LOW RISK" if score >= 90 else "MODERATE RISK"
        reason = "M1 CONFIRMED — 5M/15M TREND + CLOSED 1M TRIGGER + STRUCTURE"
        invalidation = sl
    else:
        entry_low = entry_high = entry_price = np.nan
        tps = [np.nan, np.nan, np.nan]
        rr_text, grade, risk_label, reason, invalidation = "—", "—", "NO TRADE", (market_state if not market_open else "WAIT — M1 TREND / ENTRY CONDITIONS NOT ALIGNED"), np.nan
    return {
        "side": side, "score": score, "grade": grade, "risk_label": risk_label,
        "session": session, "market_open": market_open, "market_state": market_state,
        "price": price, "entry_low": entry_low, "entry_high": entry_high,
        "entry_price": entry_price, "sl": sl, "tps": tps, "rr": rr_text,
        "invalidation": invalidation, "reason": reason, "checks": checks,
        "rsi": float(x.rsi), "adx": float(x.adx), "atr": volatility,
        "support_level": support, "resistance_level": resistance,
        "target_levels": [support, resistance], "structure": structure,
        "structure_score": smart_structure_score(structure, side),
        "structure_bias": structure.get("bias", "NEUTRAL"),
        "limit_reference_buy": structure.get("limit_reference_buy", np.nan),
        "limit_reference_sell": structure.get("limit_reference_sell", np.nan),
        "limit_zone_type_buy": structure.get("buy_zone_type"),
        "limit_zone_type_sell": structure.get("sell_zone_type"),
        "trend_1h": "BULLISH" if bull5 else "BEARISH" if bear5 else "MIXED",
        "trend_4h": "BULLISH" if bull15 else "BEARISH" if bear15 else "MIXED",
        "ema20_15m": float(x.ema20), "ema20_entry": float(x.ema20),
        "entry_label": "1M", "profile": "M1 Smart Scalping",
        "trend_label": "5M", "confirm_label": "15M",
        "reversal_confirmed_for": None, "setup_type": "TREND" if side != "WAIT" else "WAIT",
        "candle_time": a.index[-2], "signal_number": None,
    }


def detect_supply_demand_4h(candles, lookback=120):
    """Find evidence-based 4H supply/demand zones from base -> displacement -> structure break.

    Only completed 4H candles are used. A zone is accepted only when a compact
    1-3 candle base is followed by an ATR-sized displacement that closes beyond
    nearby structure. Zones are invalidated by a later candle CLOSE through the
    distal boundary; wick touches are counted separately as retests.
    """
    empty_zone = {"valid": False, "low": np.nan, "high": np.nan, "mid": np.nan,
                  "strength": 0, "touches": 0, "fresh": False,
                  "age_bars": None, "source": "4H BASE + DISPLACEMENT + BOS"}
    result = {"demand": dict(empty_zone), "supply": dict(empty_zone),
              "method": "4H BASE → DISPLACEMENT → STRUCTURE BREAK"}
    if candles is None or len(candles) < 35:
        return result
    # Exclude the still-forming 4H candle to avoid moving zone boundaries.
    d = candles.iloc[:-1].tail(lookback).copy()
    if len(d) < 30:
        return result
    for col in ("open", "high", "low", "close"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["open", "high", "low", "close"])
    if len(d) < 30:
        return result
    d["atr_zone"] = atr(d, 14)
    rows = list(d.itertuples())
    candidates = {"demand": [], "supply": []}
    n = len(rows)
    # Search recent impulses; the base is the 1-3 compact candles immediately before it.
    for impulse_i in range(max(20, n - 75), n):
        imp = rows[impulse_i]
        av = float(getattr(imp, "atr_zone", np.nan))
        if not np.isfinite(av) or av <= 0:
            continue
        imp_range = max(float(imp.high) - float(imp.low), 1e-9)
        body = abs(float(imp.close) - float(imp.open))
        body_ratio = body / imp_range
        close_loc = (float(imp.close) - float(imp.low)) / imp_range
        prior = rows[max(0, impulse_i - 20):impulse_i - 2]
        if len(prior) < 10:
            continue
        prior_high = max(float(x.high) for x in prior)
        prior_low = min(float(x.low) for x in prior)
        bullish_break = (float(imp.close) > prior_high + 0.05 * av
                         and float(imp.close) > float(imp.open)
                         and body / av >= 0.85 and body_ratio >= 0.58 and close_loc >= 0.70)
        bearish_break = (float(imp.close) < prior_low - 0.05 * av
                         and float(imp.close) < float(imp.open)
                         and body / av >= 0.85 and body_ratio >= 0.58 and close_loc <= 0.30)
        if not (bullish_break or bearish_break):
            continue
        for base_len in (1, 2, 3):
            start = impulse_i - base_len
            if start < 2:
                continue
            base = rows[start:impulse_i]
            base_ranges = [(float(x.high) - float(x.low)) / av for x in base]
            if not base_ranges or max(base_ranges) > 1.15:
                continue
            base_hi = max(float(x.high) for x in base)
            base_lo = min(float(x.low) for x in base)
            base_mid_body_hi = max(max(float(x.open), float(x.close)) for x in base)
            base_mid_body_lo = min(min(float(x.open), float(x.close)) for x in base)
            if bullish_break:
                side = "demand"
                zone_low, zone_high = base_lo, base_mid_body_hi
            else:
                side = "supply"
                zone_low, zone_high = base_mid_body_lo, base_hi
            if not np.isfinite(zone_low + zone_high) or zone_high <= zone_low:
                continue
            later = rows[impulse_i + 1:]
            invalidated = any((float(x.close) < zone_low if side == "demand" else float(x.close) > zone_high)
                              for x in later)
            if invalidated:
                continue
            touches = 0
            for x in later:
                if float(x.low) <= zone_high and float(x.high) >= zone_low:
                    touches += 1
            age = n - 1 - impulse_i
            # Stronger displacement and fresher/untested zones rank higher.
            strength = int(max(0, min(100, 55 + min(25, (body / av - 0.85) * 22)
                                   + (10 if body_ratio >= 0.70 else 0)
                                   - min(30, touches * 12) - min(20, age * 0.35))))
            candidates[side].append({"valid": True, "low": float(zone_low),
                "high": float(zone_high), "mid": float((zone_low + zone_high) / 2),
                "strength": strength, "touches": int(touches), "fresh": touches == 0,
                "age_bars": int(age), "source": "4H BASE + DISPLACEMENT + BOS"})
            break
    for side in ("demand", "supply"):
        if candidates[side]:
            result[side] = max(candidates[side], key=lambda z: (z["strength"], -z["age_bars"]))
    return result


def analyze_live_4h_bias(candles):
    """Score the developing 4H candle's direction, body, path, speed and provider volume."""
    neutral = {"bias": "NEUTRAL", "score": 0, "bull_score": 0, "bear_score": 0,
               "is_range": False, "body_atr": 0.0, "body_ratio": 0.0,
               "speed_ratio": 0.0, "volume_ratio": None, "volume_label": "NOT AVAILABLE",
               "reason": "INSUFFICIENT 4H DATA"}
    if candles is None or len(candles) < 35:
        return neutral
    d = add_indicators(candles)
    if len(d) < 30:
        return neutral
    live, prev = d.iloc[-1], d.iloc[-2]
    atr_value = float(live.atr)
    if not np.isfinite(atr_value) or atr_value <= 0:
        return neutral
    op, hi, lo, cl = map(float, (live.open, live.high, live.low, live.close))
    candle_range = max(hi - lo, 1e-9)
    body = cl - op
    body_ratio = abs(body) / candle_range
    close_location = (cl - lo) / candle_range
    body_atr = abs(body) / atr_value

    # Estimate how much of the 4H candle's time window has elapsed. This is
    # used only to interpret movement speed, never to invent future volume.
    try:
        candle_open_time = pd.Timestamp(d.index[-1]).to_pydatetime()
        if candle_open_time.tzinfo is None:
            candle_open_time = candle_open_time.replace(tzinfo=timezone.utc)
        elapsed = (datetime.now(timezone.utc) - candle_open_time).total_seconds()
        elapsed_fraction = min(1.0, max(0.08, elapsed / (4 * 60 * 60)))
    except Exception:
        elapsed_fraction = 1.0
    speed_ratio = body_atr / elapsed_fraction

    completed = d.iloc[:-1].tail(4)
    up_path = int((completed["close"].diff().dropna() > 0).sum())
    down_path = int((completed["close"].diff().dropna() < 0).sum())
    ema_gap = abs(float(live.ema20) - float(live.ema50)) / atr_value

    volume_ratio = None
    volume_label = "NOT AVAILABLE"
    if "volume" in d.columns:
        vol = pd.to_numeric(d["volume"], errors="coerce")
        baseline = float(vol.iloc[:-1].tail(20).mean()) if len(vol.iloc[:-1].dropna()) >= 8 else np.nan
        current_volume = float(vol.iloc[-1]) if pd.notna(vol.iloc[-1]) else np.nan
        if np.isfinite(baseline) and baseline > 0 and np.isfinite(current_volume):
            # Current volume is compared with completed-candle average. The
            # ratio is descriptive because partial-candle volume is incomplete.
            volume_ratio = current_volume / max(baseline * elapsed_fraction, 1e-9)
            volume_label = "PROVIDER VOLUME PACE (TICK VOLUME IF SUPPLIED)"

    bull = 0
    bear = 0
    bull += 20 if live.ema20 > live.ema50 and cl > live.ema20 else 0
    bear += 20 if live.ema20 < live.ema50 and cl < live.ema20 else 0
    bull += 15 if body > 0 else 0
    bear += 15 if body < 0 else 0
    bull += 15 if close_location >= 0.68 else 0
    bear += 15 if close_location <= 0.32 else 0
    bull += 15 if body_atr >= 0.35 and body > 0 else 0
    bear += 15 if body_atr >= 0.35 and body < 0 else 0
    bull += 10 if cl > float(prev.close) else 0
    bear += 10 if cl < float(prev.close) else 0
    bull += 10 if up_path >= 2 else 0
    bear += 10 if down_path >= 2 else 0
    bull += 10 if speed_ratio >= 0.55 and body > 0 else 0
    bear += 10 if speed_ratio >= 0.55 and body < 0 else 0
    if volume_ratio is not None:
        if volume_ratio >= 1.0 and body > 0:
            bull += 5
        elif volume_ratio >= 1.0 and body < 0:
            bear += 5

    # Range is flagged only when both directional strength and EMA separation
    # are weak; a low ADX reading alone does not veto an early trend.
    adx_value = float(live.adx) if np.isfinite(live.adx) else 0.0
    recent_range = float(d.iloc[-7:]["high"].max() - d.iloc[-7:]["low"].min())
    compressed = recent_range / atr_value < 3.2
    is_range = bool(adx_value < 15 and ema_gap < 0.14 and compressed)
    difference = bull - bear
    bias = "BULLISH" if bull >= 55 and difference >= 12 else "BEARISH" if bear >= 55 and difference <= -12 else "NEUTRAL"
    if is_range:
        bias = "NEUTRAL"
    reason = "RANGING / LOW DIRECTIONAL ENERGY" if is_range else (
        "4H DEVELOPING CANDLE BULLISH" if bias == "BULLISH" else
        "4H DEVELOPING CANDLE BEARISH" if bias == "BEARISH" else
        "4H MOVEMENT NOT STRONG ENOUGH"
    )
    return {"bias": bias, "score": max(bull, bear), "bull_score": bull, "bear_score": bear,
            "is_range": is_range, "body_atr": round(body_atr, 3),
            "body_ratio": round(body_ratio, 3), "speed_ratio": round(speed_ratio, 3),
            "volume_ratio": round(volume_ratio, 3) if volume_ratio is not None else None,
            "volume_label": volume_label, "path_up_count": int(up_path),
            "path_down_count": int(down_path), "elapsed_fraction": round(float(elapsed_fraction), 3),
            "adx": round(adx_value, 2), "ema_gap_atr": round(ema_gap, 3), "reason": reason}


def validate_15m_bos_choch(closed_15m):
    """Keep only a completed 15M BOS/CHoCH with displacement and a strong close."""
    structure = analyze_smart_structure(closed_15m, lookback=100)
    structure = dict(structure)
    event = structure.get("choch") or structure.get("bos")
    if not event or closed_15m is None or len(closed_15m) < 20:
        structure["bos"] = structure["choch"] = None
        structure["validation"] = "NO CONFIRMED 15M BREAK"
        return structure
    d = add_indicators(closed_15m)
    if len(d) < 20:
        structure["bos"] = structure["choch"] = None
        structure["validation"] = "INSUFFICIENT 15M INDICATORS"
        return structure
    last = d.iloc[-1]
    candle_range = max(float(last.high - last.low), 1e-9)
    body_ratio = abs(float(last.close - last.open)) / candle_range
    close_location = (float(last.close - last.low) / candle_range)
    atr_value = float(last.atr)
    if event == "BULLISH":
        level = float(structure.get("last_swing_high", np.nan))
        clearance = (float(last.close) - level) / atr_value if np.isfinite(level) and atr_value > 0 else -1
        wick_ratio = (float(last.high) - max(float(last.open), float(last.close))) / candle_range
        valid = clearance >= 0.06 and body_ratio >= 0.42 and close_location >= 0.64 and wick_ratio <= 0.38
    else:
        level = float(structure.get("last_swing_low", np.nan))
        clearance = (level - float(last.close)) / atr_value if np.isfinite(level) and atr_value > 0 else -1
        wick_ratio = (min(float(last.open), float(last.close)) - float(last.low)) / candle_range
        valid = clearance >= 0.06 and body_ratio >= 0.42 and close_location <= 0.36 and wick_ratio <= 0.38
    # Low ADX is acceptable only when the break candle itself has strong displacement.
    adx_ok = float(last.adx) >= 12.0 or abs(float(last.close - last.open)) / max(atr_value, 1e-9) >= 0.65
    if not (valid and adx_ok):
        structure["bos"] = structure["choch"] = None
        structure["validation"] = "REJECTED — WEAK / POSSIBLE FALSE BREAK"
    else:
        structure["validation"] = "CONFIRMED CLOSED-CANDLE BOS/CHoCH"
        structure["break_clearance_atr"] = round(float(clearance), 3)
        structure["break_body_ratio"] = round(float(body_ratio), 3)
    return structure


def evaluate_m1_entry_trigger(candles, side):
    """One-minute execution trigger: pullback/reclaim or micro-break with momentum."""
    result = {"side": "WAIT", "valid": False, "reason": "NO 1M ENTRY TRIGGER"}
    if side not in ("BUY", "SELL") or candles is None or len(candles) < 40:
        return result
    d = add_indicators(candles)
    if len(d) < 30:
        return result
    x, prev = d.iloc[-2], d.iloc[-3]
    recent = d.iloc[-6:-2]
    rng = max(float(x.high - x.low), 1e-9)
    body_ratio = abs(float(x.close - x.open)) / rng
    close_location = (float(x.close - x.low) / rng)
    atr_value = float(x.atr)
    if side == "BUY":
        reclaim = bool(x.low <= x.ema9 + 0.12*atr_value and x.close > x.ema9)
        micro_break = bool(x.close > float(recent.high.max()))
        momentum = bool(x.close > x.open and x.rsi >= 50 and x.macd > x.macd_signal)
        close_strong = close_location >= 0.62
        trigger = (reclaim or micro_break) and momentum and body_ratio >= 0.32 and close_strong
    else:
        reject = bool(x.high >= x.ema9 - 0.12*atr_value and x.close < x.ema9)
        micro_break = bool(x.close < float(recent.low.min()))
        momentum = bool(x.close < x.open and x.rsi <= 50 and x.macd < x.macd_signal)
        close_strong = close_location <= 0.38
        trigger = (reject or micro_break) and momentum and body_ratio >= 0.32 and close_strong
    return {"side": side if trigger else "WAIT", "valid": bool(trigger),
            "reason": "CLOSED 1M PULLBACK / MICRO-BREAK CONFIRMED" if trigger else "WAIT — 1M ENTRY NOT CONFIRMED",
            "body_ratio": round(float(body_ratio), 3), "close_location": round(float(close_location), 3)}


def build_hybrid_4h_15m_1m_signal(m1_df, m15_df, h4_df, min_adx, min_score,
                                 use_session, profile="Intraday", asset="XAU/USD"):
    """Unified AFG flow: developing 4H bias -> closed 15M BOS/CHoCH -> closed 1M entry."""
    if min(len(m1_df), len(m15_df), len(h4_df)) < 40:
        raise ValueError("Hybrid strategy needs sufficient 1M, 15M and 4H candles.")
    # Exclude the still-forming 15M candle from structural break detection.
    m15_closed = m15_df.iloc[:-1].copy()
    structure_15m = validate_15m_bos_choch(m15_closed)
    h4_state = analyze_live_4h_bias(h4_df)
    h4_zones = detect_supply_demand_4h(h4_df)
    base_profile = "Scalping" if profile == "M1 Smart Scalping" else profile
    signal = build_signal(
        m1_df, m15_df, h4_df, min_adx, min_score, use_session,
        "1M", "15M", "4H", base_profile, asset,
        structure_override=structure_15m, use_live_confirm=True, require_bos_choch=True
    )
    candidate = signal.get("side", "WAIT")
    trigger = evaluate_m1_entry_trigger(m1_df, candidate)
    direction = "BULLISH" if candidate == "BUY" else "BEARISH" if candidate == "SELL" else None
    m15_event = structure_15m.get("choch") or structure_15m.get("bos")
    aligned = bool(candidate in ("BUY", "SELL") and direction == h4_state.get("bias")
                   and direction == m15_event and trigger.get("valid"))
    signal["h4_analysis"] = h4_state
    signal["h4_supply_demand"] = h4_zones
    signal["m15_structure"] = structure_15m
    signal["m1_trigger"] = trigger
    signal["trend_1h"] = h4_state.get("bias", "NEUTRAL")
    signal["trend_4h"] = h4_state.get("bias", "NEUTRAL")
    signal["trend_15m"] = structure_15m.get("bias", "NEUTRAL")
    signal["entry_label"] = "1M"
    signal["trend_label"] = "15M"
    signal["confirm_label"] = "4H"
    signal["profile"] = profile
    signal["asset"] = asset
    signal["checks"] = dict(signal.get("checks") or {})
    signal["checks"].update({
        "4H developing-candle direction / strength": bool(direction and direction == h4_state.get("bias") and not h4_state.get("is_range")),
        "15M validated BOS / CHoCH (closed candle)": bool(direction and direction == m15_event and structure_15m.get("validation", "").startswith("CONFIRMED")),
        "1M closed-candle entry trigger": bool(trigger.get("valid")),
        "4H range filter passed": not bool(h4_state.get("is_range")),
        "4H supply/demand zone analysis available": bool(h4_zones.get("demand", {}).get("valid") or h4_zones.get("supply", {}).get("valid")),
    })
    if not aligned:
        signal["side"] = "WAIT"
        signal["score"] = 0
        signal["grade"] = "—"
        signal["risk_label"] = "NO TRADE"
        signal["sl"] = np.nan
        signal["tps"] = [np.nan, np.nan, np.nan]
        signal["rr"] = "—"
        signal["invalidation"] = np.nan
        signal["setup_type"] = "WAIT"
        if h4_state.get("is_range"):
            signal["reason"] = "WAIT — 4H MARKET IS RANGING"
        elif h4_state.get("bias") not in ("BULLISH", "BEARISH"):
            signal["reason"] = "WAIT — 4H DEVELOPING CANDLE HAS NO CLEAR DIRECTION"
        elif not m15_event or structure_15m.get("validation", "").startswith("REJECTED"):
            signal["reason"] = "WAIT — 15M BOS/CHoCH IS MISSING OR FILTERED AS FALSE BREAK"
        elif direction != m15_event:
            signal["reason"] = "WAIT — 15M STRUCTURE CONFLICTS WITH 4H DIRECTION"
        else:
            signal["reason"] = "WAIT — 1M ENTRY TRIGGER NOT CONFIRMED"
    else:
        # Blend technical/structure and 4H movement scores, then apply 4H
        # supply/demand confluence. Zones are evidence-based, not mandatory
        # price-touch triggers, so a valid trend continuation is not discarded.
        signal["score"] = int(round(0.75 * float(signal.get("score", 0)) + 0.25 * float(h4_state.get("score", 0))))
        try:
            h4_price = float(h4_df.iloc[-1]["close"])
            _h4_with_indicators = add_indicators(h4_df)
            h4_atr = float(_h4_with_indicators.iloc[-1]["atr"]) if len(_h4_with_indicators) else np.nan
        except Exception:
            h4_price, h4_atr = np.nan, np.nan
        aligned_zone = h4_zones.get("demand" if candidate == "BUY" else "supply", {})
        opposing_zone = h4_zones.get("supply" if candidate == "BUY" else "demand", {})
        zone_note = "NO NEARBY 4H ZONE CONFLUENCE"
        if aligned_zone.get("valid"):
            zlo, zhi = float(aligned_zone["low"]), float(aligned_zone["high"])
            near_aligned = zlo - (0.35 * h4_atr if np.isfinite(h4_atr) else 0) <= h4_price <= zhi + (0.35 * h4_atr if np.isfinite(h4_atr) else 0)
            if near_aligned:
                signal["score"] = min(100, signal["score"] + (8 if aligned_zone.get("fresh") else 4))
                zone_note = "ALIGNED 4H SUPPLY/DEMAND CONFLUENCE"
        if opposing_zone.get("valid") and np.isfinite(h4_price):
            olo, ohi = float(opposing_zone["low"]), float(opposing_zone["high"])
            buffer = 0.25 * h4_atr if np.isfinite(h4_atr) else 0
            if olo - buffer <= h4_price <= ohi + buffer:
                signal["score"] = max(0, signal["score"] - 10)
                zone_note = "CAUTION — PRICE NEAR OPPOSING 4H ZONE"
        signal["supply_demand_confluence"] = zone_note
        if signal["score"] < int(min_score):
            signal["side"] = "WAIT"
            signal["score"] = 0
            signal["grade"] = "—"
            signal["risk_label"] = "NO TRADE"
            signal["sl"] = np.nan
            signal["tps"] = [np.nan, np.nan, np.nan]
            signal["rr"] = "—"
            signal["invalidation"] = np.nan
            signal["reason"] = "WAIT — HYBRID CONFIRMATION SCORE BELOW MINIMUM"
        else:
            signal["reason"] = "4H DIRECTION + 15M BOS/CHoCH + 1M ENTRY CONFIRMED"
            signal["grade"] = "A" if signal["score"] >= 90 else "B" if signal["score"] >= 80 else "C"
    return signal

def fmt(v):
    return "—" if pd.isna(v) else f"{v:,.2f}"


def directional_zone(signal, side):
    """Return a current BUY support zone or SELL resistance zone, if valid."""
    try:
        price = float(signal["price"])
        atr_value = float(signal["atr"])
        level = float(signal.get("support_level" if side == "BUY" else "resistance_level", np.nan))
        if not all(np.isfinite(v) for v in (price, atr_value, level)) or atr_value <= 0:
            return None
        half_width = max(atr_value * 0.15, abs(price) * 0.00005)
        low, high = level - half_width, level + half_width
        if side == "BUY" and high >= price - 0.05 * atr_value:
            return None
        if side == "SELL" and low <= price + 0.05 * atr_value:
            return None
        return (low, high)
    except (TypeError, ValueError, KeyError):
        return None


def render_directional_zones(signal, asset_label):
    """Show both independently calculated structural zones without inventing prices."""
    st.markdown(f"### {asset_label} — BUY / SELL ZONES")
    buy_zone = directional_zone(signal, "BUY")
    sell_zone = directional_zone(signal, "SELL")
    z1, z2 = st.columns(2)
    with z1:
        if buy_zone:
            st.markdown("**🟢 BUY ZONE**")
            st.metric("Support pullback range", f"{fmt(buy_zone[0])} — {fmt(buy_zone[1])}")
            st.caption("Based on completed-candle swing support · valid only while price remains above the zone")
        else:
            st.markdown("**🟢 BUY ZONE**")
            st.caption("No valid nearby support zone right now — no artificial level is displayed.")
    with z2:
        if sell_zone:
            st.markdown("**🔴 SELL ZONE**")
            st.metric("Resistance pullback range", f"{fmt(sell_zone[0])} — {fmt(sell_zone[1])}")
            st.caption("Based on completed-candle swing resistance · valid only while price remains below the zone")
        else:
            st.markdown("**🔴 SELL ZONE**")
            st.caption("No valid nearby resistance zone right now — no artificial level is displayed.")
    st.caption(f"Setup mode: {signal.get('setup_type', 'TREND')} · Zones are analysis levels, not broker orders.")

# ----------------------- secure settings --------------------

# Prefer Streamlit Cloud Secrets so credentials survive browser refreshes.
def secret_value(name):
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""

api_key_secret = secret_value("TWELVE_DATA_API_KEY")
telegram_token = secret_value("TELEGRAM_BOT_TOKEN")
telegram_chat_id = secret_value("TELEGRAM_CHAT_ID")

# Production Telegram delivery is enabled; duplicate protection is enforced by telegram_outbox.signal_key.
TEST_TELEGRAM_ENABLED = True

supabase_url = secret_value("SUPABASE_URL").rstrip("/")
supabase_key = secret_value("SUPABASE_KEY")
supabase_service_role_key = secret_value("SUPABASE_SERVICE_ROLE_KEY")

def supabase_headers(prefer=None):
    # Supabase sb_publishable_* keys are opaque API keys, not JWTs.
    # Send them in the apikey header only; do not use them as Bearer tokens.
    headers = {
        "apikey": supabase_key,
        "Content-Type": "application/json",
    }
    if prefer:
        headers["Prefer"] = prefer
    return headers


def supabase_service_headers(prefer=None):
    # Support both current sb_secret_* keys and legacy service_role JWT keys.
    # sb_secret_* is sent only as apikey; legacy JWT keys also require Bearer auth.
    headers = {
        "apikey": supabase_service_role_key,
        "Content-Type": "application/json",
    }
    if supabase_service_role_key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {supabase_service_role_key}"
    if prefer:
        headers["Prefer"] = prefer
    return headers

    
def supabase_ready():
    
    
    return bool(supabase_url and supabase_key)

def supabase_get_outcome(signal_key):
    """Return the user-confirmed outcome for one immutable signal, if recorded."""
    if not supabase_ready() or not signal_key:
        return None
    response = requests.get(
        f"{supabase_url}/rest/v1/signal_outcomes",
        params={"signal_key": f"eq.{signal_key}", "select": "signal_key,outcome,recorded_at", "limit": "1"},
        headers=supabase_headers(), timeout=15,
    )
    response.raise_for_status()
    rows = response.json()
    return rows[0] if rows else None


def supabase_record_outcome(signal_key, outcome):
    """Insert once; never overwrite a previously recorded user outcome."""
    if not supabase_ready():
        raise RuntimeError("Supabase is required to save trade outcomes permanently.")
    if outcome not in ("WIN", "LOSS"):
        raise ValueError("Outcome must be WIN or LOSS.")
    now = datetime.now(timezone.utc).isoformat()
    response = requests.post(
        f"{supabase_url}/rest/v1/signal_outcomes",
        json={"signal_key": signal_key, "outcome": outcome, "recorded_at": now},
        headers=supabase_headers("return=representation"), timeout=15,
    )
    if response.status_code == 409:
        existing = supabase_get_outcome(signal_key)
        if existing:
            raise RuntimeError(f"This signal already has a recorded outcome: {existing['outcome']}.")
    response.raise_for_status()
    rows = response.json()
    if not rows:
        raise RuntimeError("Supabase did not confirm the saved outcome.")
    return rows[0]


def supabase_load_outcomes(limit=100):
    if not supabase_ready():
        return []
    response = requests.get(
        f"{supabase_url}/rest/v1/signal_outcomes",
        params={"select": "signal_key,outcome,recorded_at", "order": "recorded_at.desc", "limit": str(limit)},
        headers=supabase_headers(), timeout=15,
    )
    response.raise_for_status()
    return response.json()


def supabase_get_signal(signal_key):
    if not supabase_ready():
        return None
    url = f"{supabase_url}/rest/v1/signals"
    response = requests.get(
        url,
        params={"signal_key": f"eq.{signal_key}", "select": "*", "limit": "1"},
        headers=supabase_headers(),
        timeout=15,
    )
    response.raise_for_status()
    rows = response.json()
    return rows[0] if rows else None

def supabase_load_latest_active_signal(profile, asset="XAU/USD"):
    """Recover ACTIVE signal by BOTH asset and profile; never mix XAU with BTC."""
    if not supabase_ready():
        raise RuntimeError("Supabase is required to recover active signal snapshots.")
    if not supabase_service_role_key:
        raise RuntimeError("Supabase service role key is missing from Secrets.")
    response = requests.get(
        f"{supabase_url}/rest/v1/signals",
        params={
            "select": "*",
            "asset": f"eq.{asset}",
            "profile": f"eq.{profile}",
            "status": "eq.ACTIVE",
            "order": "generated_at.desc",
            "limit": "1",
        },
        headers=supabase_service_headers(),
        timeout=15,
    )
    response.raise_for_status()
    rows = response.json()
    return rows[0] if rows else None



def supabase_get_entry_snapshot(signal_key):
    """Read immutable Limit snapshot through a restricted RPC."""
    if not supabase_ready() or not signal_key:
        return None
    if not supabase_service_role_key:
        raise RuntimeError("Supabase service role key is missing from Secrets.")

    response = requests.post(
        f"{supabase_url}/rest/v1/rpc/get_signal_entry_snapshot",
        json={"p_signal_key": signal_key},
        headers=supabase_service_headers(),
        timeout=15,
    )
    response.raise_for_status()
    rows = response.json()
    return rows[0] if rows else None

def calculate_limit_snapshot(signal, signal_key, created_at=None):
    """Build a two-price LIMIT zone from completed-candle structure; derive SL/TP from its midpoint."""
    market = float(signal["price"])
    atr_value = float(signal["atr"])
    side = signal["side"]
    # A zone is a band around recent support (BUY) or resistance (SELL),
    # with width scaled to current volatility rather than a hard-coded price.
    half_width = max(atr_value * 0.15, abs(market) * 0.00005)
    if side == "BUY":
        level = float(signal.get("limit_reference_buy", np.nan))
        if not np.isfinite(level):
            level = float(signal.get("support_level", np.nan))
        low, high = level - half_width, level + half_width
        available = np.isfinite(level) and high < market - 0.05 * atr_value
        direction = 1
        structural_sl = low - 0.35 * atr_value
    elif side == "SELL":
        level = float(signal.get("limit_reference_sell", np.nan))
        if not np.isfinite(level):
            level = float(signal.get("resistance_level", np.nan))
        low, high = level - half_width, level + half_width
        available = np.isfinite(level) and low > market + 0.05 * atr_value
        direction = -1
        structural_sl = high + 0.35 * atr_value
    else:
        low = high = structural_sl = np.nan
        available = False
        direction = 0
    row = {"signal_key": signal_key, "limit_available": bool(available),
           "created_at": created_at or datetime.now(timezone.utc).isoformat()}
    if available:
        midpoint = (low + high) / 2.0
        risk_distance = abs(midpoint - structural_sl)
        if not np.isfinite(risk_distance) or risk_distance < 0.5 * atr_value:
            available = False
            row["limit_available"] = False
        else:
            limit_tps = adaptive_targets(midpoint, structural_sl, direction, atr_value,
                                         signal.get("target_levels", ()))
            row.update({"entry_low": low, "entry_high": high, "entry_mid": midpoint,
                        "stop_loss": structural_sl, "tp1": limit_tps[0],
                        "tp2": limit_tps[1], "tp3": limit_tps[2]})
    return row

def create_limit_snapshot(signal, signal_key):
    """Persist a fixed pullback zone once; never recalculate an existing row."""
    existing = supabase_get_entry_snapshot(signal_key)
    if existing:
        return existing
    row = calculate_limit_snapshot(signal, signal_key)
    response = requests.post(
        f"{supabase_url}/rest/v1/signal_entry_snapshots", json=row,
        headers=supabase_headers("return=representation"), timeout=15,
    )
    if response.status_code == 409:
        found = supabase_get_entry_snapshot(signal_key)
        if found:
            return found
    response.raise_for_status()
    rows = response.json()
    if not rows:
        raise RuntimeError("Supabase did not confirm the fixed Limit snapshot.")
    return rows[0]

def apply_entry_snapshot(signal, row):
    signal["limit_snapshot"] = row
    signal["limit_available"] = bool(row.get("limit_available"))
    if signal["limit_available"]:
        signal["limit_entry_low"] = float(row["entry_low"])
        signal["limit_entry_high"] = float(row["entry_high"])
        signal["limit_entry_mid"] = float(row["entry_mid"])
        signal["limit_sl"] = float(row["stop_loss"])
        signal["limit_tps"] = [float(row["tp1"]), float(row["tp2"]), float(row["tp3"])]
    return signal

def supabase_update_signal(signal_key, values):
    """Update lifecycle fields through the restricted lifecycle RPC."""
    if not supabase_ready():
        raise RuntimeError("Supabase is required to update signal lifecycle state.")
    if not supabase_service_role_key:
        raise RuntimeError("Supabase service role key is missing from Secrets.")

    allowed = {
        "status", "expires_at", "extension_count",
        "last_review_at", "last_review_reason", "closed_at",
    }
    if not isinstance(values, dict) or not values or not set(values).issubset(allowed):
        raise ValueError("Unsupported signal lifecycle update.")

    payload = {
        "p_signal_key": signal_key,
        "p_status": values.get("status"),
        "p_expires_at": values.get("expires_at"),
        "p_extension_count": values.get("extension_count"),
        "p_last_review_at": values.get("last_review_at"),
        "p_last_review_reason": values.get("last_review_reason"),
        "p_closed_at": values.get("closed_at"),
    }

    response = requests.post(
        f"{supabase_url}/rest/v1/rpc/update_signal_lifecycle",
        json=payload,
        headers=supabase_service_headers(),
        timeout=15,
    )
    response.raise_for_status()
    rows = response.json()
    if not rows:
        raise RuntimeError("Supabase did not update an ACTIVE signal; it may no longer be active.")
    return rows[0]


def stop_loss_was_hit(active_row, candles):
    """Confirm an SL touch only from candles formed after the signal was published."""
    try:
        direction = str(active_row.get("direction", "")).upper()
        stop = float(active_row["stop_loss"])
        generated = pd.Timestamp(active_row["generated_at"])
        idx = pd.to_datetime(candles.index, utc=True, errors="coerce")
        generated = generated.tz_localize("UTC") if generated.tzinfo is None else generated.tz_convert("UTC")
        later = candles.loc[idx > generated].copy()
        # The newest Twelve Data bar can still be forming; use closed bars only.
        if len(later) <= 1:
            return False
        later = later.iloc[:-1]
        if later.empty:
            return False
        if direction == "BUY":
            return bool((pd.to_numeric(later["low"], errors="coerce") <= stop).any())
        if direction == "SELL":
            return bool((pd.to_numeric(later["high"], errors="coerce") >= stop).any())
    except Exception:
        return False
    return False


def supabase_mark_trade_open(signal_key, opened_at):
    """Persist the first LIMIT-zone touch (or MARKET activation) on the signal row."""
    if not supabase_ready() or not supabase_service_role_key:
        raise RuntimeError("Supabase is required to persist trade activation.")
    response = requests.patch(
        f"{supabase_url}/rest/v1/signals",
        params={"signal_key": f"eq.{signal_key}", "status": "eq.ACTIVE"},
        json={"trade_opened_at": pd.Timestamp(opened_at).isoformat(),
              "last_review_at": datetime.now(timezone.utc).isoformat(),
              "last_review_reason": "ENTRY ACTIVATED BY MARKET PRICE TOUCH"},
        headers=supabase_service_headers("return=representation"), timeout=15,
    )
    response.raise_for_status()
    rows = response.json()
    if not rows:
        raise RuntimeError("Supabase did not confirm trade activation.")
    return rows[0]


def closed_candles_after(candles, timestamp):
    """Return completed candles strictly after a timestamp."""
    if candles is None or len(candles) < 2:
        return pd.DataFrame()
    idx = pd.to_datetime(candles.index, utc=True, errors="coerce")
    stamp = pd.Timestamp(timestamp)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    out = candles.loc[(idx > stamp)].copy()
    # Twelve Data's newest bar may still be forming.
    return out.iloc[:-1] if len(out) > 1 else pd.DataFrame()


def find_limit_entry_touch(active_row, candles):
    """Return first completed candle timestamp intersecting the two-price LIMIT zone."""
    try:
        low = float(active_row["zone_low"])
        high = float(active_row["zone_high"])
        generated = active_row["generated_at"]
        later = closed_candles_after(candles, generated)
        if later.empty or not np.isfinite(low) or not np.isfinite(high) or low >= high:
            return None
        candle_low = pd.to_numeric(later["low"], errors="coerce")
        candle_high = pd.to_numeric(later["high"], errors="coerce")
        touched = (candle_low <= high) & (candle_high >= low)
        if not touched.any():
            return None
        return pd.Timestamp(later.index[touched.argmax()]).isoformat()
    except Exception:
        return None


def limit_entry_candle_stop_hit(active_row, candles, touch_time):
    """Treat an SL also touched in the LIMIT-entry candle as a conservative stop-out."""
    try:
        stamp = pd.Timestamp(touch_time)
        idx = pd.to_datetime(candles.index, utc=True, errors="coerce")
        stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
        matches = candles.loc[idx == stamp]
        if matches.empty:
            return False
        candle = matches.iloc[0]
        stop = float(active_row["stop_loss"])
        direction = str(active_row.get("direction", "")).upper()
        return float(candle["low"]) <= stop if direction == "BUY" else float(candle["high"]) >= stop
    except Exception:
        return False


def terminal_trade_event(active_row, candles):
    """Return SL or TP3 for a trade, using post-entry completed candles only.

    If one OHLC candle spans both SL and TP3, SL is treated as first (conservative)
    because candle data cannot establish the intrabar price path.
    """
    try:
        direction = str(active_row.get("direction", "")).upper()
        opened = active_row.get("trade_opened_at") or active_row.get("generated_at")
        later = closed_candles_after(candles, opened)
        if later.empty:
            return None
        sl = float(active_row["stop_loss"])
        tp3 = float(active_row["tp3"])
        for ts, candle in later.iterrows():
            lo, hi = float(candle["low"]), float(candle["high"])
            sl_hit = lo <= sl if direction == "BUY" else hi >= sl
            tp_hit = hi >= tp3 if direction == "BUY" else lo <= tp3
            if sl_hit:
                return {"status": "INVALIDATED", "reason": "STOP LOSS HIT", "time": pd.Timestamp(ts).isoformat()}
            if tp_hit:
                return {"status": "INVALIDATED", "reason": "TP3 HIT — TARGET COMPLETED", "time": pd.Timestamp(ts).isoformat()}
    except Exception:
        return None
    return None


def profile_validity_minutes(profile):
    """Signal lifetime and review interval for the selected trading profile."""
    return {"M1 Smart Scalping": 5, "Scalping": 30, "Intraday": 30, "Swing": 240}.get(str(profile), 30)


def manage_active_signal(active_row, candles, now_utc, live_quote=None, candidate_signal=None):
    """Expire unfilled setups on time, but manage entered trades until SL or TP3.

    Signal validity controls how long an unfilled LIMIT setup may wait for entry.
    Once a MARKET or LIMIT entry is activated, its trade lifecycle is independent
    of that countdown: never publish an opposite setup merely because the timer
    reached zero. The active trade remains locked until a completed candle confirms
    its stop loss or TP3.
    """
    entry_type = str(active_row.get("entry_type", "MARKET")).upper()
    opened_at = active_row.get("trade_opened_at")
    validity = profile_validity_minutes(active_row.get("profile", "Intraday"))
    expiry_value = active_row.get("expires_at")
    expiry = pd.Timestamp(expiry_value).to_pydatetime() if expiry_value else (
        pd.Timestamp(active_row["generated_at"]).to_pydatetime() + timedelta(minutes=validity)
    )
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    valid_candles = candles.loc[candles.index <= pd.Timestamp(expiry)]

    # MARKET entries are active immediately; LIMIT entries activate only on a
    # real price touch that occurred before the setup's expiry.
    if not opened_at and entry_type == "MARKET":
        active_row = supabase_mark_trade_open(active_row["signal_key"], active_row["generated_at"])
        opened_at = active_row.get("trade_opened_at") or active_row["generated_at"]
    if not opened_at and entry_type == "LIMIT":
        touch_time = find_limit_entry_touch(active_row, valid_candles)
        if touch_time:
            if limit_entry_candle_stop_hit(active_row, valid_candles, touch_time):
                supabase_update_signal(active_row["signal_key"], {
                    "status": "INVALIDATED", "closed_at": touch_time,
                    "last_review_at": now_utc.isoformat(),
                    "last_review_reason": "STOP LOSS ALSO TOUCHED IN LIMIT ENTRY CANDLE; CONSERVATIVE CLOSE",
                })
                return None, {"state": "STOPPED_ON_ENTRY_CANDLE"}
            active_row = supabase_mark_trade_open(active_row["signal_key"], touch_time)
            opened_at = active_row.get("trade_opened_at") or touch_time

    # After entry, inspect all available completed candles, including candles
    # after the original signal-validity deadline.
    if opened_at:
        # First priority: act on the latest verified live quote, not a candle close.
        # This is a software alert/lifecycle close; it does not close a broker order.
        live_sl_hit = False
        try:
            q = float(live_quote) if live_quote is not None else np.nan
            sl_level = float(active_row["stop_loss"])
            direction = str(active_row.get("direction", "")).upper()
            if np.isfinite(q) and np.isfinite(sl_level):
                live_sl_hit = (q <= sl_level) if direction == "BUY" else (q >= sl_level)
        except (TypeError, ValueError, KeyError):
            live_sl_hit = False

        if live_sl_hit:
            event = {
                "status": "INVALIDATED", "reason": "LIVE STOP LOSS HIT",
                "time": now_utc.isoformat(), "previous_direction": str(active_row.get("direction", "")).upper(),
                "state": "LIVE_STOP_LOSS_HIT",
            }
            supabase_update_signal(active_row["signal_key"], {
                "status": event["status"], "closed_at": event["time"],
                "last_review_at": now_utc.isoformat(),
                "last_review_reason": "LIVE QUOTE CROSSED STOP LOSS; SIGNAL CLOSED IMMEDIATELY; READY FOR FRESH REVIEW",
            })
            return None, event

        # Early replacement: a fresh opposite candidate must carry a closed-candle
        # BOS/CHoCH in its direction and sufficient structural score. A timer is irrelevant.
        try:
            old_direction = str(active_row.get("direction", "")).upper()
            new_direction = str((candidate_signal or {}).get("side", "")).upper()
            structure = (candidate_signal or {}).get("structure") or {}
            expected = "BULLISH" if new_direction == "BUY" else "BEARISH"
            structural_event = structure.get("bos") == expected or structure.get("choch") == expected
            structure_score = int((candidate_signal or {}).get("structure_score", 0) or 0)
            candidate_score = int((candidate_signal or {}).get("score", 0) or 0)
            if (new_direction in ("BUY", "SELL") and new_direction != old_direction
                    and structural_event and structure_score >= 40
                    and candidate_score >= 40
                    and bool((candidate_signal or {}).get("market_open", True))):
                event = {
                    "status": "INVALIDATED", "reason": f"CONFIRMED OPPOSITE {structure.get('choch') or structure.get('bos')} — {new_direction}",
                    "time": now_utc.isoformat(), "previous_direction": old_direction,
                    "state": "CONFIRMED_TREND_REVERSAL",
                }
                supabase_update_signal(active_row["signal_key"], {
                    "status": event["status"], "closed_at": event["time"],
                    "last_review_at": now_utc.isoformat(),
                    "last_review_reason": event["reason"] + "; PRIOR SIGNAL REPLACED BEFORE EXPIRY",
                })
                return None, event
        except (TypeError, ValueError):
            pass

        # Fallback confirmation from completed OHLC candles if live quote is unavailable.
        event = terminal_trade_event(active_row, candles)
        if event:
            event["previous_direction"] = str(active_row.get("direction", "")).upper()
            supabase_update_signal(active_row["signal_key"], {
                "status": event["status"], "closed_at": event["time"],
                "last_review_at": now_utc.isoformat(),
                "last_review_reason": event["reason"] + "; READY FOR A NEW SETUP",
            })
            return None, event
        if expiry <= now_utc:
            # Keep the existing direction and immutable trade levels active.
            # Do not expire an entered trade or allow an opposite signal here.
            return active_row, {"state": "OPEN_TRADE_VALIDITY_ENDED"}
        return active_row, {"state": "OPEN"}

    # An unfilled LIMIT setup expires normally; it is safe to review a new setup.
    if expiry <= now_utc:
        supabase_update_signal(active_row["signal_key"], {
            "status": "INVALIDATED", "closed_at": now_utc.isoformat(),
            "last_review_at": now_utc.isoformat(),
            "last_review_reason": f"{validity}-MINUTE {active_row.get('profile', 'Intraday')} LIMIT SETUP EXPIRED WITHOUT ENTRY; NO OPEN TRADE",
        })
        return None, {"state": f"EXPIRED_{validity}_MINUTES"}

    return active_row, {"state": "PENDING_LIMIT"}


def restore_signal_snapshot(signal, snapshot):
    """Display persisted prices/metadata; never recalculate an existing snapshot."""
    signal["side"] = snapshot["direction"]
    signal["signal_number"] = snapshot.get("signal_number")
    signal["entry_type"] = snapshot.get("entry_type", "MARKET")
    signal["entry_price"] = float(snapshot["entry_price"])
    signal["price"] = float(snapshot["entry_price"])
    signal["entry_low"] = float(snapshot["zone_low"]) if snapshot.get("zone_low") is not None else np.nan
    signal["entry_high"] = float(snapshot["zone_high"]) if snapshot.get("zone_high") is not None else np.nan
    signal["sl"] = float(snapshot["stop_loss"])
    signal["invalidation"] = float(snapshot["stop_loss"])
    signal["tps"] = [float(snapshot["tp1"]), float(snapshot["tp2"]), float(snapshot["tp3"])]
    signal["score"] = int(round(float(snapshot["score"])))
    signal["grade"] = snapshot.get("grade") or "—"
    signal["risk_label"] = snapshot.get("risk_level") or "—"
    signal["session"] = snapshot.get("session") or signal.get("session", "Asia")
    signal["candle_time"] = pd.Timestamp(snapshot["candle_time"])
    signal["target_rrs"] = calculate_target_rrs(
        signal["entry_price"], signal["sl"], signal["tps"]
    )
    signal["rr"] = format_rr(signal["target_rrs"][1])
    signal["reason"] = "PERSISTED SIGNAL — ORIGINAL ENTRY / SL / TP SNAPSHOT"
    signal["live_quote_time"] = None  # Stored entry is immutable; do not label it as a fresh quote.
    return signal


def supabase_insert_signal(snapshot):
    if not supabase_ready():
        return None
    url = f"{supabase_url}/rest/v1/signals"
    response = requests.post(
        url, json=snapshot,
        headers=supabase_headers("return=representation"),
        timeout=15,
    )
    # A concurrent refresh may win the UNIQUE(signal_key) insert race.
    if response.status_code == 409:
        existing = supabase_get_signal(snapshot["signal_key"])
        if existing:
            return existing
    response.raise_for_status()
    rows = response.json()
    return rows[0] if rows else snapshot


 

def supabase_publish_signal_atomic(snapshot, entry_snapshot):
    """Create the Market row and its immutable Limit companion in one DB transaction."""
    if not supabase_ready():
        raise RuntimeError("Supabase is required for atomic signal publication.")
    if not supabase_service_role_key:
        raise RuntimeError("Supabase service role key is missing from Secrets.")

    response = requests.post(
        f"{supabase_url}/rest/v1/rpc/publish_signal_snapshot",
        json={"p_signal": snapshot, "p_entry": entry_snapshot},
        headers=supabase_service_headers("return=representation"), timeout=20,
    )
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict):
        raise RuntimeError("Supabase returned an invalid atomic publication response.")
    if result.get("state") == "existing_missing_entry":
        raise RuntimeError(
            "This signal already exists without its original Limit snapshot. "
            "It was not rebuilt from current market data; manual recovery is required."
        )
    if result.get("state") not in ("created", "existing"):
        raise RuntimeError("Supabase did not confirm atomic signal publication.")
    saved = result.get("signal")
    entry = result.get("entry")
    if not isinstance(saved, dict) or not isinstance(entry, dict):
        raise RuntimeError("Supabase did not return both immutable signal snapshots.")
    if saved.get("status") != "ACTIVE":
        raise RuntimeError(
            "This signal already exists but is no longer ACTIVE. "
            "Republishing and Telegram notification are blocked."
        )
    return saved, entry


def supabase_update_outbox(signal_key, values):
    if not supabase_ready() or not supabase_service_role_key:
        raise RuntimeError("Supabase service-role credential is required for Telegram outbox updates.")
    response = requests.patch(
        f"{supabase_url}/rest/v1/telegram_outbox",
        params={"signal_key": f"eq.{signal_key}"}, json=values,
        headers=supabase_service_headers("return=minimal"), timeout=15,
    )
    if not response.ok:
        raise RuntimeError(
            f"Supabase outbox update failed ({response.status_code}): "
            f"{response.text[:1000]}"
        )


def telegram_outbox_send(signal_key, message):
    """Insert a unique outbox row first; send only when this call created it."""
    if not supabase_ready() or not supabase_service_role_key:
        return False, "Supabase service-role credential unavailable; safe Telegram delivery is blocked."
    if not signal_key:
        return False, "Missing persisted signal key; Telegram delivery is blocked."
    base = f"{supabase_url}/rest/v1/telegram_outbox"
    now = datetime.now(timezone.utc).isoformat()
    try:
        ins = requests.post(
            base,
            params={"on_conflict": "signal_key"},
            json={"signal_key": signal_key, "status": "PENDING",
                  "created_at": now, "updated_at": now},
            headers=supabase_service_headers("resolution=ignore-duplicates,return=representation"),
            timeout=15,
        )
        if not ins.ok:
            raise RuntimeError(
                f"Supabase outbox insert failed ({ins.status_code}): "
                f"{ins.text[:1000]}"
            )
        inserted = ins.json()
        if not isinstance(inserted, list) or not inserted:
            return False, "This signal already has an outbox record; duplicate Telegram send prevented."
    except Exception as exc:
        return False, f"Telegram outbox insert failed; message was not sent: {exc}"

    try:
        ok, result = send_telegram(message)
        values = {
            "status": "SENT" if ok else "FAILED",
            "error": None if ok else str(result),
            "telegram_message_id": result.get("message_id") if ok and isinstance(result, dict) else None,
            "sent_at": datetime.now(timezone.utc).isoformat() if ok else None,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        supabase_update_outbox(signal_key, values)
        return ok, "Telegram alert sent." if ok else str(result)
    except requests.exceptions.Timeout:
        try:
            supabase_update_outbox(signal_key, {
                "status": "UNKNOWN",
                "error": "Telegram timeout; delivery ambiguous; automatic retry blocked.",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
        except Exception:
            pass
        return False, "UNKNOWN: Telegram timeout; automatic resend blocked to prevent duplicates."
    except Exception as exc:
        try:
            supabase_update_outbox(signal_key, {
                "status": "UNKNOWN", "error": str(exc),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
        except Exception:
            pass
        return False, f"UNKNOWN: {exc}"

def choose_entry_plan(signal, limit_candidate):
    """Prefer a real structural LIMIT zone; use MARKET only when no valid zone exists."""
    market_price = float(signal["price"])
    atr_value = max(float(signal["atr"]), 1e-9)
    if limit_candidate and limit_candidate.get("limit_available"):
        low = float(limit_candidate.get("entry_low", np.nan))
        high = float(limit_candidate.get("entry_high", np.nan))
        midpoint = float(limit_candidate.get("entry_mid", np.nan))
        stop = float(limit_candidate.get("stop_loss", np.nan))
        targets = [float(limit_candidate.get(k, np.nan)) for k in ("tp1", "tp2", "tp3")]
        zone_valid = (np.isfinite(low) and np.isfinite(high) and np.isfinite(midpoint)
                      and low < high and low <= midpoint <= high
                      and np.isfinite(stop) and all(np.isfinite(v) for v in targets))
        distance_atr = abs(market_price - midpoint) / atr_value if zone_valid else float("inf")
        # Prefer LIMIT when a real, validated structural pullback zone exists and is
        # still reasonably reachable. Never fabricate a zone just to force LIMIT.
        if zone_valid and distance_atr <= 2.25:
            return {"entry_type": "LIMIT", "entry_price": midpoint,
                    "zone_low": low, "zone_high": high,
                    "stop_loss": stop, "tps": targets}
    return {"entry_type": "MARKET", "entry_price": market_price,
            "zone_low": market_price, "zone_high": market_price,
            "stop_loss": float(signal["sl"]), "tps": [float(v) for v in signal["tps"]]}


def persist_market_snapshot(signal, profile, valid_minutes, asset="XAU/USD"):
    """Persist one selected entry plus the legacy companion row for DB compatibility.

    Include publication time in the key so a genuinely new signal after expiry/SL
    can receive a new signal number even when the source candle has not changed.
    """
    if not supabase_ready() or signal["side"] not in ("BUY", "SELL"):
        return None
    now = datetime.now(timezone.utc)
    key = make_signal_key(
        profile, signal["side"], signal["candle_time"],
        asset=asset, publication_time=now.isoformat()
    )
    entry_plan = calculate_limit_snapshot(signal, key, created_at=now.isoformat())
    selected = choose_entry_plan(signal, entry_plan)
    snapshot = {
        "signal_key": key, "asset": asset, "profile": profile,
        "direction": signal["side"], "entry_type": selected["entry_type"],
        "entry_price": selected["entry_price"],
        "zone_low": selected["zone_low"], "zone_high": selected["zone_high"],
        "stop_loss": selected["stop_loss"],
        "tp1": selected["tps"][0], "tp2": selected["tps"][1], "tp3": selected["tps"][2],
        "score": float(signal["score"]), "grade": str(signal["grade"]),
        "risk_level": str(signal["risk_label"]), "session": str(signal["session"]),
        "candle_time": pd.Timestamp(signal["candle_time"]).isoformat(),
        "generated_at": now.isoformat(),
        # Every entry type, including an entered trade, expires by profile validity.
        "expires_at": (now + timedelta(minutes=profile_validity_minutes(profile))).isoformat(),
        "status": "ACTIVE", "extension_count": 0,
    }
    # The existing Supabase RPC still requires its companion payload. It is
    # retained privately for backward compatibility, not offered as a second entry.
    saved, entry_row = supabase_publish_signal_atomic(snapshot, entry_plan)
    if saved.get("asset") != asset:
        raise RuntimeError(
            f"Supabase returned an asset mismatch (expected {asset}, received {saved.get('asset')}). "
            "Signal publication is blocked."
        )
    if str(saved.get("entry_type", selected["entry_type"])).upper() == "MARKET" and not saved.get("trade_opened_at"):
        saved = supabase_mark_trade_open(saved["signal_key"], saved["generated_at"])
    signal["limit_snapshot"] = entry_row
    signal["signal_number"] = saved.get("signal_number")
    signal["entry_type"] = saved.get("entry_type", selected["entry_type"])
    signal["entry_price"] = float(saved["entry_price"])
    signal["entry_low"] = float(saved["zone_low"]) if saved.get("zone_low") is not None else np.nan
    signal["entry_high"] = float(saved["zone_high"]) if saved.get("zone_high") is not None else np.nan
    signal["price"] = signal["entry_price"]
    signal["sl"] = float(saved["stop_loss"])
    signal["tps"] = [float(saved["tp1"]), float(saved["tp2"]), float(saved["tp3"])]
    signal["target_rrs"] = calculate_target_rrs(signal["price"], signal["sl"], signal["tps"])
    signal["rr"] = format_rr(signal["target_rrs"][1])
    return saved


# ----------------------- Telegram alerts --------------------

def send_telegram(message):
    if not telegram_token or not telegram_chat_id:
        return False, "Telegram credentials are missing in Streamlit Secrets."
    url = f"https://api.telegram.org/bot{telegram_token}/sendMessage"
    try:
        response = requests.post(
            url,
            data={"chat_id": telegram_chat_id, "text": message, "disable_web_page_preview": True},
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("ok"):
            return False, "Telegram did not accept the message. Check Chat ID and bot access."
        return True, payload.get("result", {})
    except Exception as exc:
        return False, f"Telegram send failed: {exc}"

def telegram_signal_message(signal, entry_type, entry, sl, tps, note=""):
    side = signal["side"]
    label = "MARKET ENTRY" if entry_type == "MARKET" else "LIMIT ENTRY"
    profile = str(signal.get("profile", "Intraday"))
    profile_label = {"M1 Smart Scalping": "M1 SMART SCALPING", "Scalping": "SCALPING", "Intraday": "INTRADAY", "Swing": "SWING"}.get(profile, profile.upper())
    validity = int(signal.get("valid_minutes", profile_validity_minutes(profile)))
    return (
        f"🇦🇫 AFG GOLD — {label}\n"
        f"Trading Style: {profile_label}\n"
        f"Setup Type: {str(signal.get('setup_type', 'TREND')).upper()}\n"
        f"Symbol: XAU/USD\nDirection: {side}\n"
        f"Entry: {fmt(entry)}\nStop Loss: {fmt(sl)}\n"
        f"TP1: {fmt(tps[0])}\nTP2: {fmt(tps[1])}\nTP3: {fmt(tps[2])}\n"
        f"Score: {signal['score']}/100 | Grade: {signal['grade']}\n"
        f"Session: {signal['session']} | R:R: {signal['rr']}\n"
        f"Structure: {signal.get('structure_bias', 'PERSISTED')} | Structure score: {signal.get('structure_score', '—')}/100\n"
        f"Validity: {validity} minutes\n"
        f"{note}\nNot financial advice. Verify price and risk before trading."
    )

st.sidebar.markdown("## 🟡 AFG GOLD")
st.sidebar.caption("MARKET DATA & STRATEGY SETTINGS")
api_key = api_key_secret or st.sidebar.text_input("Twelve Data API Key", type="password", help="برای ماندگاری، کلید را در Streamlit Cloud → Settings → Secrets ذخیره کن.")
if api_key_secret:
    st.sidebar.success("Twelve Data API key loaded from Secrets")
st.sidebar.markdown("### STRATEGY SETTINGS")
profile = st.sidebar.selectbox("Trading profile", ["M1 Smart Scalping", "Scalping", "Intraday", "Swing"], index=2)
min_score = st.sidebar.slider(
    "Minimum signal score",
    65 if profile == "M1 Smart Scalping" else 40,
    100,
    65 if profile == "M1 Smart Scalping" else 40,
    1,
    key=f"afg_min_score_{profile.lower().replace(' ', '_')}"
)
min_adx = st.sidebar.slider(
    "Minimum ADX trend strength", 10, 35,
    {"M1 Smart Scalping": 18, "Scalping": 18, "Intraday": 20, "Swing": 22}[profile], 1,
    key=f"afg_min_adx_{profile.lower()}"
)
use_session = st.sidebar.checkbox(
    "All sessions enabled (Asia, London, New York & Overlap)",
    value=False,
    disabled=True,
)
valid_minutes = profile_validity_minutes(profile)
st.sidebar.caption(f"Signal validity: {valid_minutes} minutes · Market is reviewed after expiry")
st.sidebar.caption("Profile timing: M1 5m · Scalping 30m · Intraday 30m · Swing 240m")
st.sidebar.caption("Each signal stores its own live rule-weighted score (0–100); this is setup strength, not win probability.")
st.sidebar.markdown("### NEWS EVENT SETTINGS")
news_event_enabled = st.sidebar.checkbox("Enable manual high-impact news event", value=False,
    help="زمان خبر را خودت به وقت کابل وارد کن؛ هیچ تقویم پولی یا خبر ساختگی استفاده نمی‌شود.")
news_event_date = st.sidebar.date_input("News date (Kabul)", value=datetime.now(ZoneInfo("Asia/Kabul")).date(), key="afg_news_date")
news_event_time = st.sidebar.time_input("News time (Kabul)", value=datetime_time(12, 0), key="afg_news_time")
news_event_name = st.sidebar.text_input("News name", value="High-impact economic news", key="afg_news_name")
news_min_score = st.sidebar.slider("Minimum NEWS SIGNAL score", 60, 100, 70, 1, key="afg_news_min_score")
st.sidebar.caption("NEWS SIGNAL window: last 10 minutes before the event. Weak setups remain NO TRADE.")
st.sidebar.caption("AFG HYBRID: live developing 4H movement → confirmed closed 15M BOS/CHoCH → precise closed 1M entry.")
st.sidebar.caption(f"All XAU/USD profiles use the same 4H / 15M / 1M sequence; minimum score {min_score}/100.")
st.sidebar.caption("Entry type is selected from valid structure; no forced MARKET/LIMIT quota.")
st.sidebar.caption("MARKET uses the latest Twelve Data quote. LIMIT uses a confirmed support/resistance zone.")
st.sidebar.caption("TP allocation: TP1 = 50%  ·  TP2 = 30%  ·  TP3 = 20%")
st.sidebar.caption("Risk settings are rule-based. No account balance is requested.")
refresh = st.sidebar.button("↻ RELOAD DASHBOARD", use_container_width=True)
if refresh:
    # Rerun the UI without forcing six immediate API requests.
    st.rerun()

# Two separate clocks:
# - Lifecycle and expiry are checked every minute while the dashboard is open.
# - Candle data remains cached; signal publication follows each profile's validity.
if hasattr(st, "fragment"):
    @st.fragment(run_every="1m")
    def _afg_scheduled_market_check():
        now = datetime.now(timezone.utc)
        last_check = st.session_state.get("_afg_last_market_check")
        if last_check is None or (now - last_check).total_seconds() >= 60:
            st.session_state["_afg_last_market_check"] = now
            st.session_state["_afg_market_check_label"] = now.astimezone(ZoneInfo("Asia/Kabul")).strftime("%Y-%m-%d %H:%M:%S")
            # Candle cache expires after 5 minutes; do not clear it here.
            # The one-minute lifecycle rerun reuses cached market candles.
            st.rerun()
    _afg_scheduled_market_check()
else:
    st.sidebar.caption("Automatic lifecycle checks need Streamlit fragment scheduling. Dashboard reload uses cached candles.")

st.sidebar.caption("Signal lifecycle check: every 1 minute · candle cache: M1 45 seconds / other profiles 5 minutes")
_last_check_label = st.session_state.get("_afg_market_check_label")
if _last_check_label:
    st.sidebar.caption(f"Last market check (Kabul): {_last_check_label}")

# ----------------------- header -----------------------------

st.markdown("<div style='font-size:30px;font-weight:900;color:#eee2ff'>🟡 AFG GOLD</div>", unsafe_allow_html=True)
st.markdown("<div class='small-muted'>SMART HYBRID TREND FOLLOWING · " + ("XAU/USD · M1 SMART SCALPING" if profile == "M1 Smart Scalping" else "XAU/USD + BTC/USD") + "</div>", unsafe_allow_html=True)
st.write("")
session_statuses = market_session_statuses(datetime.now(timezone.utc))

session_cards = []
for name, active in session_statuses.items():
    if active:
        border = "#d6a944"
        color = "#e2b84e"
        background = "#211b0b"
        status = "ACTIVE NOW"
    else:
        border = "#30283b"
        color = "#8d7da8"
        background = "#100b1b"
        status = "INACTIVE"

    session_cards.append(
        f"<div style='border:1px solid {border};background:{background};"
        f"border-radius:12px;padding:12px 10px;text-align:center;'>"
        f"<div style='font-weight:800;color:{color};font-size:13px'>{html.escape(name)}</div>"
        f"<div style='font-size:10px;letter-spacing:1px;color:{color};margin-top:5px'>{status}</div>"
        f"</div>"
    )

st.markdown(
    "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));"
    "gap:8px;margin:10px 0 18px 0'>" + "".join(session_cards) + "</div>",
    unsafe_allow_html=True,
)
if not api_key:
    st.info("Enter your Twelve Data API Key in the left settings panel to load live market candles and calculate a signal.")
    st.warning("The signal card below will populate only after real market data is received. No sample price or fabricated signal is used.")
    st.stop()

try:
    with st.spinner("Loading XAU/USD candles and calculating trend conditions..."):
        entry_tf, trend_tf, confirm_tf = "1min", "15min", "4h"
        entry_label, trend_label, confirm_label = "1M", "15M", "4H"
        entry_data = get_m1_candles(api_key, "1min", 500, symbol="XAU/USD")
        trend_data = get_candles(api_key, "15min", 300, symbol="XAU/USD")
        confirm_data = get_candles(api_key, "4h", 300, symbol="XAU/USD")
        # Keep the most recent successful real candles in this browser session.
        # If Twelve Data throttles a later rerun, the app can still render the
        # last verified market analysis and recover its immutable Supabase signal.
        st.session_state["_afg_last_good_candles"] = {
            "profile": profile,
            "entry": entry_data,
            "trend": trend_data,
            "confirm": confirm_data,
            "timeframes": (entry_tf, trend_tf, confirm_tf, entry_label, trend_label, confirm_label),
        }
        signal = build_hybrid_4h_15m_1m_signal(
            entry_data, trend_data, confirm_data, min_adx, min_score,
            use_session, profile=profile, asset="XAU/USD"
        )
        live_quote, live_quote_time = None, None
        if (signal["side"] in ("BUY", "SELL")
                or st.session_state.get("active_signal_key")):
            try:
                live_quote, live_quote_time = get_live_quote(api_key, "XAU/USD")
            except Exception as quote_exc:
                st.warning(f"Live quote unavailable for immediate SL monitoring: {html.escape(str(quote_exc))}")
        if signal["side"] in ("BUY", "SELL") and live_quote is not None:
            signal = apply_live_quote_to_signal(signal, live_quote, live_quote_time, entry_data)
        m15 = trend_data  # Display the actual 15M structure timeframe.
except Exception as exc:
    last_good = st.session_state.get("_afg_last_good_candles")
    if last_good and last_good.get("profile") == profile:
        entry_data = last_good["entry"]
        trend_data = last_good["trend"]
        confirm_data = last_good["confirm"]
        _, _, _, entry_label, trend_label, confirm_label = last_good["timeframes"]
        m15 = trend_data
        signal = build_hybrid_4h_15m_1m_signal(
            entry_data, trend_data, confirm_data, min_adx, min_score,
            use_session, profile=profile, asset="XAU/USD"
        )
        signal["reason"] = "USING LAST VERIFIED CANDLES — LIVE DATA TEMPORARILY UNAVAILABLE"
        st.warning(f"Twelve Data temporarily unavailable: {html.escape(str(exc))}")
        st.caption("Showing the last successfully received real market candles. The saved active signal is recovered from Supabase below; no new signal is published from stale candles.")
        st.session_state["_afg_data_is_fallback"] = True
    else:
        st.error(f"Market data error: {html.escape(str(exc))}")
        st.caption("No previously verified candles are available in this session. Wait for Twelve Data limits to reset; no fabricated signal will be shown.")
        st.stop()
    # A fallback candle set is display-only. It cannot create a fresh MARKET signal.
    signal["side"] = "WAIT"
    signal["score"] = 0
    signal["reason"] = "LIVE QUOTE UNAVAILABLE — NEW SIGNAL BLOCKED; SHOWING LAST VERIFIED DATA"
else:
    st.session_state["_afg_data_is_fallback"] = False

# The first run may make the initial decision. Later publication/lifecycle decisions
# are rate-limited to the selected profile's validity interval.
_now_for_decision = datetime.now(timezone.utc)
_last_decision = st.session_state.get("_afg_last_decision_review")
_decision_due = (
    _last_decision is None
    or (_now_for_decision - _last_decision).total_seconds() >= (60 if profile == "M1 Smart Scalping" else valid_minutes * 60)
)
if _decision_due:
    st.session_state["_afg_last_decision_review"] = _now_for_decision

# Recover and review the newest persisted signal before considering publication.
# Market closure alone never changes an existing signal snapshot or lifecycle state.
recovered_snapshot = None
if supabase_ready():
    try:
        active_row = supabase_load_latest_active_signal(profile)
        if active_row:
            now_utc = datetime.now(timezone.utc)
            market_is_open_now = bool(signal.get("market_open", False))
            managed_row, lifecycle_state = manage_active_signal(active_row, entry_data, now_utc, live_quote=live_quote, candidate_signal=signal)
            if managed_row is None:
                _decision_due = True
                st.session_state["_afg_last_decision_review"] = now_utc
                st.session_state.pop("signal_signature", None)
                recovered_snapshot = None
                event_state = str((lifecycle_state or {}).get("state", ""))
                previous_direction = str((lifecycle_state or {}).get("previous_direction", "")).upper()
                if event_state in ("LIVE_STOP_LOSS_HIT",) and signal.get("side") == previous_direction:
                    signal["side"] = "WAIT"
                    signal["score"] = 0
                    signal["reason"] = "STOP LOSS HIT — OLD DIRECTION BLOCKED; WAITING FOR A VALID NEW SETUP"
                    signal["grade"] = "—"
                    signal["risk_label"] = "NO TRADE"
                    signal["checks"] = {}
            elif not market_is_open_now and not managed_row.get("trade_opened_at"):
                # Pending gold LIMIT orders are not activated while the gold market is closed.
                recovered_snapshot = managed_row
            else:
                recovered_snapshot = managed_row
    except Exception as lifecycle_exc:
        st.session_state["lifecycle_error"] = str(lifecycle_exc)
        st.error(f"Lifecycle diagnostic: {lifecycle_exc}")
        # Fail closed: do not publish a second signal if lifecycle state cannot be checked.
        signal["side"] = "WAIT"
        signal["reason"] = "SIGNAL BLOCKED — ACTIVE SIGNAL STATE COULD NOT BE VERIFIED"
        signal["score"] = 0
        signal["grade"] = "—"
        signal["risk_label"] = "NO TRADE"
        signal["checks"] = {}
if not recovered_snapshot and not _decision_due and signal["side"] in ("BUY", "SELL"):
    signal["side"] = "WAIT"
    signal["reason"] = f"MARKET CHECK ONLY — NEXT {valid_minutes}-MINUTE {profile.upper()} REVIEW"
    signal["score"] = 0
    signal["grade"] = "—"
    signal["risk_label"] = "NO TRADE"
    signal["checks"] = {}

if recovered_snapshot:
    restore_signal_snapshot(signal, recovered_snapshot)
    try:
        fixed_entry = supabase_get_entry_snapshot(recovered_snapshot["signal_key"])
        if fixed_entry:
            apply_entry_snapshot(signal, fixed_entry)
        else:
            raise RuntimeError("Fixed Limit snapshot is missing for this active signal.")
    except Exception as entry_exc:
        st.session_state["entry_snapshot_error"] = str(entry_exc)
        signal["side"] = "WAIT"
        signal["reason"] = "SIGNAL BLOCKED — FIXED ENTRY SNAPSHOT COULD NOT BE VERIFIED"
        signal["score"] = 0
        signal["grade"] = "—"
        signal["risk_label"] = "NO TRADE"
        signal["checks"] = {}

# Persist the validity timer for the same generated signal during reruns.
signature = (signal["side"], signal["candle_time"].isoformat(), signal["price"], profile)
if st.session_state.get("signal_signature") != signature:
    st.session_state["signal_signature"] = signature
    st.session_state["signal_outcome"] = None
    persisted = None
    if (not recovered_snapshot
            and signal["side"] in ("BUY", "SELL") and signal.get("market_open", False)
            and not st.session_state.get("_afg_data_is_fallback", False)):
        try:
            if not supabase_ready():
                raise RuntimeError("Supabase is required; new signal publication is blocked.")
            persisted = persist_market_snapshot(signal, profile, valid_minutes)
            if not persisted:
                raise RuntimeError("Signal snapshot was not confirmed in Supabase.")
        except Exception as db_exc:
            st.session_state["supabase_error"] = str(db_exc)
            signal["side"] = "WAIT"
            signal["reason"] = "SIGNAL BLOCKED — DATABASE SAVE NOT CONFIRMED"
            signal["score"] = 0
            signal["grade"] = "—"
            signal["risk_label"] = "NO TRADE"
            signal["checks"] = {}
    if persisted:
        signal["price"] = float(persisted["entry_price"])
        signal["entry_low"] = float(persisted["zone_low"]) if persisted.get("zone_low") is not None else np.nan
        signal["entry_high"] = float(persisted["zone_high"]) if persisted.get("zone_high") is not None else np.nan
        signal["sl"] = float(persisted["stop_loss"])
        signal["tps"] = [float(persisted["tp1"]), float(persisted["tp2"]), float(persisted["tp3"])]
        st.session_state["signal_generated_at"] = pd.Timestamp(persisted["generated_at"]).to_pydatetime()
        st.session_state["signal_expires_at"] = pd.Timestamp(persisted["expires_at"]).to_pydatetime()
        st.session_state["active_signal_key"] = persisted["signal_key"]
        st.session_state["signal_trade_opened_at"] = persisted.get("trade_opened_at")
        if signal.get("limit_snapshot"):
            apply_entry_snapshot(signal, signal["limit_snapshot"])
    else:
        st.session_state["signal_generated_at"] = datetime.now(timezone.utc)
        st.session_state["signal_expires_at"] = st.session_state["signal_generated_at"] + timedelta(minutes=valid_minutes)
        st.session_state["active_signal_key"] = make_signal_key(profile, signal["side"], signal["candle_time"]) if signal["side"] in ("BUY", "SELL") else None
    if recovered_snapshot:
        st.session_state["active_signal_key"] = recovered_snapshot["signal_key"]
        st.session_state["signal_trade_opened_at"] = recovered_snapshot.get("trade_opened_at")
        st.session_state["signal_generated_at"] = pd.Timestamp(recovered_snapshot["generated_at"]).to_pydatetime()
        st.session_state["signal_expires_at"] = pd.Timestamp(recovered_snapshot["expires_at"]).to_pydatetime()
    # Send one alert for each persisted signal; telegram_outbox unique key prevents duplicates.
    if not TEST_TELEGRAM_ENABLED:
        st.session_state["telegram_market_status"] = (False, "TEST BRANCH — Telegram sending is intentionally disabled.")
        st.session_state["telegram_limit_status"] = (False, "TEST BRANCH — no Telegram message is sent.")
    elif signal["side"] in ("BUY", "SELL") and signal.get("market_open", False):
        signal["profile"] = profile
        signal["valid_minutes"] = valid_minutes
        selected_type = signal.get("entry_type", "MARKET")
        selected_entry = float(signal.get("entry_price", signal["price"]))
        selected_sl = float(signal["sl"])
        selected_tps = signal["tps"]
        if selected_type == "LIMIT":
            entry_note = (f"LIMIT ZONE: {fmt(signal['entry_low'])} — {fmt(signal['entry_high'])}\n"
                          "Wait for price to enter this zone; no market order is implied.")
        else:
            # Normalize quote time: Twelve Data / Supabase may provide a string,
            # pandas Timestamp, naive datetime, or timezone-aware datetime.
            _quote_time = signal.get("live_quote_time")
            try:
                _quote_time = (
                    pd.Timestamp(_quote_time).to_pydatetime()
                    if _quote_time is not None
                    else datetime.now(timezone.utc)
                )
                if _quote_time.tzinfo is None:
                    _quote_time = _quote_time.replace(tzinfo=timezone.utc)
            except Exception:
                _quote_time = datetime.now(timezone.utc)
            _quote_time_kabul = _quote_time.astimezone(ZoneInfo("Asia/Kabul"))
            entry_note = (
                f"Live MARKET quote from Twelve Data: {fmt(selected_entry)}. "
                f"Quote received at {_quote_time_kabul.strftime('%Y-%m-%d %H:%M:%S')} Kabul time."
            )
        message = telegram_signal_message(signal, selected_type, selected_entry,
                                           selected_sl, selected_tps, entry_note)
        signal_key = st.session_state.get("active_signal_key")
        ok, message_result = telegram_outbox_send(signal_key, message) if signal_key else (False, "Missing persisted signal key.")
        st.session_state["telegram_market_status"] = (ok, message_result)
        st.session_state["telegram_limit_status"] = (False, "Only one entry type is published; no second alert.")
    else:
        st.session_state["telegram_market_status"] = (False, "No new BUY/SELL signal; no Telegram alert sent.")
        st.session_state["telegram_limit_status"] = (False, "No new BUY/SELL signal; no Telegram alert sent.")

generated = st.session_state["signal_generated_at"]
expires = st.session_state.get("signal_expires_at", generated + timedelta(minutes=valid_minutes))
remaining = max(0, int((expires - datetime.now(timezone.utc)).total_seconds()))
_active_trade_open = bool((recovered_snapshot and recovered_snapshot.get("trade_opened_at"))
                          or st.session_state.get("signal_trade_opened_at"))
_countdown_display = f"{remaining//60:02d}:{remaining%60:02d}"
_validity_caption = (
    "TRADE OPEN · MANAGED UNTIL SL / TP3"
    if _active_trade_open and remaining == 0 else f"{valid_minutes}-MINUTE SETUP VALIDITY"
)
if remaining == 0 and signal["side"] != "WAIT" and not _active_trade_open:
    signal["reason"] = "VALIDITY REVIEW DUE — CHECK STRUCTURE BEFORE ANY EXTENSION"

side = signal["side"]
is_buy = side == "BUY"
accent = "#22d879" if is_buy else "#ff596d" if side == "SELL" else "#d6a944"
bg = "#041b0d" if is_buy else "#250911" if side == "SELL" else "#211b0b"
symbol = "🟢" if is_buy else "🔴" if side == "SELL" else "🟡"
rr_display = signal["rr"] if side != "WAIT" else "—"
local_generated = generated.astimezone(ZoneInfo("Asia/Kabul")).strftime("%Y-%m-%d %I:%M %p")

# ----------------------- main signal card -------------------

st.markdown(f"""
<div style="border:3px solid {accent};border-radius:22px;overflow:hidden;
background:#0b0713;box-shadow:0 0 18px {accent}55;margin:8px 0 18px 0">
  <div style="background:{bg};padding:24px 16px;text-align:center;border-bottom:1px solid #30243b">
    <div style="font-family:Georgia,serif;font-size:52px;font-weight:900;letter-spacing:5px;color:{accent}">{side}</div>
    <div style="color:#a995c6;letter-spacing:3px;font-family:monospace;margin-top:3px">
      XAUUSD&nbsp; · &nbsp;{signal['session']}&nbsp; · &nbsp;SIGNAL #{signal.get('signal_number') if signal.get('signal_number') is not None else '—'}&nbsp; · &nbsp;R:R {rr_display}
    </div>
    <div style="display:inline-block;margin-top:16px;padding:10px 20px;border:1px solid {accent}88;
      border-radius:30px;background:#07150e;color:{accent};font-family:monospace;font-weight:bold">
      {symbol} {signal['grade']} — SCORE: {signal['score']}/100 — {signal['risk_label']}
    </div>
    <div style="margin-top:14px;color:#bba7d7;font-family:monospace;letter-spacing:1px">
      📊 TRENDING &nbsp; ⏱ {signal['reason']}
    </div>
    <div style="margin-top:18px;padding:17px 10px;border:1px solid #806b27;border-radius:15px;
      background:#211b0b;color:#e2b84e;font-weight:bold;letter-spacing:2px;font-family:monospace">
      ⏳ AI SAYS: {'NO ACTIVE SETUP' if side == 'WAIT' else 'OPEN TRADE — MANAGING UNTIL SL / TP3' if _active_trade_open and remaining == 0 else f'SIGNAL VALID UNTIL {valid_minutes}-MINUTE REVIEW' if _active_trade_open else 'WAIT FOR ENTRY ZONE' if signal.get('entry_type') == 'LIMIT' else f'MARKET ENTRY — {valid_minutes}-MINUTE VALIDITY'}
    </div>
  </div>
  <div style="display:flex;justify-content:space-between;gap:10px;align-items:center;padding:18px 22px;background:#100b1b;border-bottom:1px solid #30243b">
    <div><div style="font-size:28px;color:{accent};font-family:monospace">{_countdown_display}</div>
      <div class="small-muted">{_validity_caption}</div></div>
    <div style="text-align:right"><div class="small-muted">GENERATED</div>
      <div style="font-size:24px;color:#c6a9ec;font-family:monospace">{local_generated}</div>
      <div class="small-muted">{'TRADE MANAGEMENT ACTIVE' if _active_trade_open and remaining == 0 else f'ENDS AFTER {valid_minutes} MINUTES'}</div></div>
  </div>
  <div style="padding:18px;text-align:center;background:#100b1b;border-bottom:1px solid #30243b">
    <div class="small-muted">{signal.get('entry_type', 'MARKET')} ENTRY PRICE</div>
    <div style="font-size:23px;color:#c9b1ee;font-family:monospace;margin-top:8px">{(fmt(signal['entry_low']) + ' — ' + fmt(signal['entry_high'])) if signal.get('entry_type') == 'LIMIT' else fmt(signal['price'])}</div>
    <div class="small-muted" style="margin-top:5px">{'LIMIT ENTRY ZONE · midpoint ' + fmt(signal['price']) if signal.get('entry_type') == 'LIMIT' else "Twelve Data live quote captured at publication"}</div>
  </div>
  <div style="padding:18px;text-align:center;background:#120914;border-bottom:1px solid #30243b">
    <div class="small-muted">STOP LOSS</div>
    <div style="font-size:24px;color:#ff6677;font-family:monospace;margin-top:8px">{fmt(signal['sl'])}</div>
  </div>
  <div style="padding:18px 14px;background:#0b0713">
    <div class="small-muted" style="text-align:center;margin-bottom:15px">🎯 3-TARGET PROFIT SYSTEM</div>
""", unsafe_allow_html=True)

tp_alloc = [50, 30, 20]
_display_entry = float(signal.get("entry_price", signal.get("price", np.nan)))
_display_rrs = calculate_target_rrs(_display_entry, signal["sl"], signal["tps"])
for i, (tp, alloc, rr) in enumerate(zip(signal["tps"], tp_alloc, _display_rrs), start=1):
    if side == "WAIT":
        hit_label, tp_value = "HIT-RATE: NOT YET MEASURED", "—"
    else:
        tp_value = fmt(tp)
        hit_label = "HISTORICAL HIT-RATE: NOT ENOUGH DATA"
    st.markdown(f"""
    <div style="background:#10101a;border:1px solid #26313b;border-left:4px solid #26d987;
      border-radius:14px;padding:13px 15px;margin:10px 0">
      <div style="display:flex;justify-content:space-between;gap:8px;align-items:center;flex-wrap:wrap">
        <span style="color:#67e6a5;font-family:monospace;font-weight:bold">TP{i} &nbsp; <span style="border:1px solid #299c68;border-radius:20px;padding:3px 8px">{alloc}%</span></span>
        <span style="color:#ad9acb;font-family:monospace">R:R {format_rr(rr)}</span>
        <span style="color:#65e6a4;font-family:monospace;font-size:19px">{tp_value}</span>
      </div>
      <div style="height:5px;background:#24172f;border-radius:8px;margin-top:13px"></div>
      <div style="text-align:right;color:#8e83a4;font-size:10px;margin-top:5px">{hit_label}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown(f"""
  </div>
  <div style="padding:17px;background:#100b1b;border-top:1px solid #30243b">
    <div class="small-muted">INVALIDATION</div>
    <div style="font-size:20px;color:#ff7787;font-family:monospace;margin-top:8px">{fmt(signal['invalidation'])}</div>
  </div>
</div>
""", unsafe_allow_html=True)

# Show only the entry type stored in the immutable signal snapshot.
if side in ("BUY", "SELL"):
    selected_type = signal.get("entry_type", "MARKET")
    st.markdown("### SELECTED ENTRY")
    st.metric(f"{selected_type} ENTRY", fmt(signal.get("entry_price", signal["price"])))
    if selected_type == "LIMIT":
        st.caption(f"Two-price LIMIT zone: {fmt(signal['entry_low'])} — {fmt(signal['entry_high'])} · Wait for price to enter the zone · Expires after {valid_minutes} minutes if untouched")
    else:
        st.caption("Entry price captured from the Twelve Data live quote at publication time")
    st.caption("One entry plan only · No broker order is placed automatically")
    if signal.get("entry_type") == "MARKET" and signal.get("live_quote_time"):
        st.caption(f"Live quote: Twelve Data · received {signal['live_quote_time'].astimezone(ZoneInfo('Asia/Kabul')).strftime('%H:%M:%S')} Kabul time")
    elif signal.get("entry_type") == "LIMIT":
        st.caption("LIMIT price is derived from confirmed candle support/resistance; execution is not broker-confirmed.")

render_directional_zones(signal, "XAU/USD")

# ----------------------- manual NEWS SIGNAL -----------------------
# Event time is supplied by the user in Kabul time. The news setup reuses
# only the current live, rule-based market plan; it never invents a direction
# or price and never sends a Telegram alert from the test branch.
if news_event_enabled:
    _kabul_tz = ZoneInfo("Asia/Kabul")
    _news_event_dt = datetime.combine(news_event_date, news_event_time).replace(tzinfo=_kabul_tz)
    _news_now = datetime.now(_kabul_tz)
    _news_seconds = (_news_event_dt - _news_now).total_seconds()
    _news_minutes = int(_news_seconds // 60)
    st.markdown("---")
    st.markdown("## 📰 NEWS SIGNAL — XAU/USD")
    st.caption(f"{news_event_name.strip() or 'High-impact economic news'} · Event time: {_news_event_dt.strftime('%Y-%m-%d %H:%M')} Kabul")
    if _news_seconds > 60 * 60:
        st.info(f"PRE-NEWS WATCH · {_news_minutes} minutes until the event. No news trade is issued yet.")
    elif _news_seconds > 30 * 60:
        st.warning(f"NEWS RISK RISING · {_news_minutes} minutes remaining. Monitor volatility; do not treat this as an entry signal.")
    elif _news_seconds > 10 * 60:
        st.warning(f"HIGH-RISK PREPARATION · {_news_minutes} minutes remaining. Wait for a valid market setup.")
    elif _news_seconds > 0:
        if signal.get("side") in ("BUY", "SELL") and int(signal.get("score", 0)) >= int(news_min_score) and signal.get("market_open", False):
            _news_side = signal["side"]
            _news_color = "success" if _news_side == "BUY" else "error"
            st.markdown(f"### NEWS {_news_side} · SCORE {signal['score']}/100")
            st.caption(f"{max(0, _news_minutes)} minutes to news · Existing live strategy confirmation; not a prediction of the news outcome.")
            if signal.get("entry_type") == "LIMIT":
                st.metric("NEWS LIMIT ENTRY ZONE", f"{fmt(signal['entry_low'])} — {fmt(signal['entry_high'])}")
                st.caption(f"Midpoint: {fmt(signal.get('entry_price', signal['price']))}")
            else:
                st.metric("NEWS MARKET ENTRY", fmt(signal.get("entry_price", signal["price"])))
            n1, n2, n3, n4 = st.columns(4)
            n1.metric("STOP LOSS", fmt(signal["sl"]))
            n2.metric("TP1", fmt(signal["tps"][0]))
            n3.metric("TP2", fmt(signal["tps"][1]))
            n4.metric("TP3", fmt(signal["tps"][2]))
            st.warning("NEWS RISK: spread and slippage can increase sharply. This is a test-branch display only; no separate database publication or Telegram alert is created.")
        else:
            st.error(f"NO TRADE — NEWS setup did not meet the required score ({news_min_score}/100), market, or direction conditions.")
        st.caption(f"News event in approximately {max(0, _news_minutes)} minutes.")
    elif _news_seconds >= -15 * 60:
        st.error("NEWS RELEASE / POST-NEWS VOLATILITY · Wait for a completed candle and a fresh market confirmation. No automatic chase entry.")
    else:
        st.caption("The selected news event has passed. Change the date/time for the next event.")
else:
    st.caption("NEWS SIGNAL is disabled. Enable it in the sidebar and enter the event time in Kabul time.")

if supabase_ready():
    st.sidebar.success("Supabase credentials loaded")
else:
    st.sidebar.warning("Supabase not connected: add SUPABASE_URL and SUPABASE_KEY in Streamlit Secrets.")
if st.session_state.get("supabase_error"):
    st.warning("Supabase persistence error: " + html.escape(st.session_state["supabase_error"]))
if not signal.get("market_open", False):
    st.warning("GOLD MARKET CLOSED — new BUY/SELL signals and Telegram alerts are blocked. " + signal.get("market_state", ""))

with st.expander("Telegram notification status"):
    result = st.session_state.get("telegram_market_status")
    if result:
        st.write(f"Single signal alert: {'SENT' if result[0] else 'NOT SENT'} — {result[1]}")
    if not telegram_token or not telegram_chat_id:
        st.warning("Add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in Streamlit Cloud → Settings → Secrets.")

# Marking WIN/LOSS confirms the user has manually closed the position; close the active lifecycle too.
active_signal_key = st.session_state.get("active_signal_key")
recorded_outcome = None
outcome_table_ready = False
if supabase_ready() and active_signal_key:
    try:
        recorded_outcome = supabase_get_outcome(active_signal_key)
        outcome_table_ready = True
    except Exception as outcome_exc:
        st.session_state["outcome_storage_error"] = str(outcome_exc)

st.markdown("### TRADE RESULT")
c1, c2 = st.columns(2)
with c1:
    if st.button("✓  MARK WIN", type="primary", disabled=(side == "WAIT" or not active_signal_key or not outcome_table_ready or bool(recorded_outcome))):
        try:
            _closed_at = datetime.now(timezone.utc).isoformat()
            supabase_update_signal(active_signal_key, {
                "status": "INVALIDATED", "closed_at": _closed_at,
                "last_review_at": _closed_at,
                "last_review_reason": "POSITION MANUALLY CLOSED BY USER — WIN RECORDED; READY FOR A NEW SETUP",
            })
            saved = supabase_record_outcome(active_signal_key, "WIN")
            st.session_state["signal_outcome"] = saved["outcome"]
            st.session_state.pop("outcome_storage_error", None)
            st.rerun()
        except Exception as outcome_exc:
            st.session_state["outcome_storage_error"] = str(outcome_exc)
with c2:
    if st.button("✕  MARK LOSS", type="secondary", disabled=(side == "WAIT" or not active_signal_key or not outcome_table_ready or bool(recorded_outcome))):
        try:
            _closed_at = datetime.now(timezone.utc).isoformat()
            supabase_update_signal(active_signal_key, {
                "status": "INVALIDATED", "closed_at": _closed_at,
                "last_review_at": _closed_at,
                "last_review_reason": "POSITION MANUALLY CLOSED BY USER — LOSS RECORDED; READY FOR A NEW SETUP",
            })
            saved = supabase_record_outcome(active_signal_key, "LOSS")
            st.session_state["signal_outcome"] = saved["outcome"]
            st.session_state.pop("outcome_storage_error", None)
            st.rerun()
        except Exception as outcome_exc:
            st.session_state["outcome_storage_error"] = str(outcome_exc)

if recorded_outcome:
    st.info(f"This signal's user-recorded result is {recorded_outcome['outcome']} (saved permanently).")
elif not outcome_table_ready:
    st.warning("Permanent trade-result storage is not available. Apply the supplied signal_outcomes SQL migration in Supabase before recording WIN/LOSS.")
if st.session_state.get("outcome_storage_error"):
    st.error("Trade-result storage error: " + html.escape(st.session_state["outcome_storage_error"]))

# ----------------------- analysis / audit --------------------

st.markdown("### MARKET FILTERS")
m1, m2, m3, m4 = st.columns(4)
m1.metric("XAU/USD", fmt(signal["price"]))
m2.metric(f"{signal['entry_label']} ADX", f"{signal['adx']:.1f}")
m3.metric(f"{signal['entry_label']} RSI", f"{signal['rsi']:.1f}")
m4.metric(f"{signal['entry_label']} ATR", fmt(signal["atr"]))
t1, t2 = st.columns(2)
t1.metric("15M STRUCTURE", signal.get("trend_15m", signal["trend_1h"]))
t2.metric("LIVE 4H BIAS", signal.get("trend_4h", "NEUTRAL"))

with st.expander("Show 4H / 15M / 1M confirmation details"):
    _h4 = signal.get("h4_analysis", {})
    _s15 = signal.get("m15_structure", {})
    _m1 = signal.get("m1_trigger", {})
    st.write(f"**4H live movement:** {_h4.get('reason', '—')} · bias: {_h4.get('bias', '—')} · strength: {_h4.get('score', '—')}/100")
    st.write(f"Body / ATR: {_h4.get('body_atr', '—')} · Body ratio: {_h4.get('body_ratio', '—')} · Speed: {_h4.get('speed_ratio', '—')} · Path up/down: {_h4.get('path_up_count', '—')}/{_h4.get('path_down_count', '—')}")
    st.write(f"Volume pace: {_h4.get('volume_ratio', 'NOT AVAILABLE')} · Source: {_h4.get('volume_label', 'NOT AVAILABLE')}")
    st.write(f"**15M structure:** {_s15.get('validation', '—')} · bias: {_s15.get('bias', '—')} · BOS: {_s15.get('bos', '—')} · CHoCH: {_s15.get('choch', '—')}")
    st.write(f"**1M execution:** {_m1.get('reason', '—')}")
    _zones = signal.get("h4_supply_demand", {})
    _demand, _supply = _zones.get("demand", {}), _zones.get("supply", {})
    st.write("**4H Demand:** " + (f"{fmt(_demand.get('low'))} – {fmt(_demand.get('high'))} · strength {_demand.get('strength')}/100 · touches {_demand.get('touches')} · {'FRESH' if _demand.get('fresh') else 'RETESTED'}" if _demand.get("valid") else "No confirmed active demand zone"))
    st.write("**4H Supply:** " + (f"{fmt(_supply.get('low'))} – {fmt(_supply.get('high'))} · strength {_supply.get('strength')}/100 · touches {_supply.get('touches')} · {'FRESH' if _supply.get('fresh') else 'RETESTED'}" if _supply.get("valid") else "No confirmed active supply zone"))
    st.write("**Zone confluence:** " + str(signal.get("supply_demand_confluence", "ANALYSIS ONLY")))

with st.expander("Show rule-by-rule signal checklist"):
    if signal["checks"]:
        for name, passed in signal["checks"].items():
            st.write(("✅ " if passed else "❌ ") + name)
    else:
        st.write("No trade: at least one required trend-following condition is not satisfied.")
    st.caption("AFG hybrid sequence: developing 4H movement → validated closed 15M BOS/CHoCH → closed 1M execution trigger. Scores measure setup confluence, not win probability.")

with st.expander("Recent XAU/USD candles"):
    st.line_chart(m15.tail(120)["close"], height=220)

st.markdown("### REAL USER-RECORDED RESULTS")
if supabase_ready():
    try:
        outcome_rows = supabase_load_outcomes(100)
        if outcome_rows:
            wins = sum(row["outcome"] == "WIN" for row in outcome_rows)
            losses = sum(row["outcome"] == "LOSS" for row in outcome_rows)
            total = wins + losses
            hit_rate = wins / total * 100 if total else 0
            q1, q2, q3 = st.columns(3)
            q1.metric("RECORDED TRADES", total)
            q2.metric("WINS / LOSSES", f"{wins} / {losses}")
            q3.metric("RECORDED WIN RATE", f"{hit_rate:.1f}%")
            st.dataframe(pd.DataFrame(outcome_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No trade outcomes have been recorded yet. Hit-rate will appear only after you mark actual results.")
    except Exception as outcome_exc:
        st.caption("Outcome history is unavailable until the signal_outcomes migration is applied: " + html.escape(str(outcome_exc)))
else:
    st.caption("Connect Supabase to store and review confirmed trade outcomes across dashboard refreshes.")


# ----------------------- independent BTC/USD panel --------------------
if profile != "M1 Smart Scalping":

    st.markdown("---")
    st.markdown("## ₿ BTC/USD — INDEPENDENT MARKET")
    st.caption("Separate BTC/USD candles, signal key, Supabase snapshot and lifecycle. Bitcoin trades 24/7; Gold market closure does not block BTC.")

    _btc_entry_tf, _btc_trend_tf, _btc_confirm_tf = "1min", "15min", "4h"
    _btc_entry_label, _btc_trend_label, _btc_confirm_label = "1M", "15M", "4H"

    try:
        with st.spinner("Loading independent BTC/USD candles..."):
            _btc_entry_data = get_m1_candles(api_key, _btc_entry_tf, 500, symbol="BTC/USD")
            _btc_trend_data = get_candles(api_key, _btc_trend_tf, 300, symbol="BTC/USD")
            _btc_confirm_data = get_candles(api_key, _btc_confirm_tf, 300, symbol="BTC/USD")
            btc_signal = build_hybrid_4h_15m_1m_signal(
                _btc_entry_data, _btc_trend_data, _btc_confirm_data,
                min_adx, min_score, use_session,
                profile=profile, asset="BTC/USD"
            )
    except Exception as btc_data_exc:
        st.error("BTC/USD data error: " + html.escape(str(btc_data_exc)))
        st.caption("Gold remains independent. Check whether your Twelve Data plan supports BTC/USD.")
        btc_signal = None

    if btc_signal is not None:
        _btc_now = datetime.now(timezone.utc)
        _btc_last_decision = st.session_state.get("_afg_btc_last_decision_review")
        _btc_decision_due = (
            _btc_last_decision is None
            or (_btc_now - _btc_last_decision).total_seconds() >= valid_minutes * 60
        )
        if _btc_decision_due:
            st.session_state["_afg_btc_last_decision_review"] = _btc_now

        _btc_recovered = None
        if supabase_ready():
            try:
                _btc_active_row = supabase_load_latest_active_signal(profile, asset="BTC/USD")
                if _btc_active_row:
                    _btc_managed, _btc_lifecycle_state = manage_active_signal(_btc_active_row, _btc_entry_data, _btc_now)
                    if _btc_managed is None:
                        _btc_decision_due = True
                        st.session_state["_afg_btc_last_decision_review"] = _btc_now
                        st.session_state.pop("_afg_btc_signal_signature", None)
                        _btc_recovered = None
                    else:
                        _btc_recovered = _btc_managed
            except Exception as _btc_lifecycle_exc:
                st.error("BTC lifecycle check failed; new BTC publication is blocked: " + html.escape(str(_btc_lifecycle_exc)))
                btc_signal["side"] = "WAIT"
                btc_signal["reason"] = "BTC SIGNAL BLOCKED — ACTIVE STATE COULD NOT BE VERIFIED"
                btc_signal["score"] = 0
                btc_signal["grade"] = "—"
                btc_signal["risk_label"] = "NO TRADE"
                btc_signal["checks"] = {}

        if not _btc_recovered and not _btc_decision_due and btc_signal["side"] in ("BUY", "SELL"):
            btc_signal["side"] = "WAIT"
            btc_signal["reason"] = f"BTC MARKET CHECK ONLY — NEXT {valid_minutes}-MINUTE {profile.upper()} REVIEW"
            btc_signal["score"] = 0
            btc_signal["grade"] = "—"
            btc_signal["risk_label"] = "NO TRADE"
            btc_signal["checks"] = {}

        if _btc_recovered:
            restore_signal_snapshot(btc_signal, _btc_recovered)
            try:
                _btc_fixed_entry = supabase_get_entry_snapshot(_btc_recovered["signal_key"])
                if not _btc_fixed_entry:
                    raise RuntimeError("BTC fixed entry snapshot is missing.")
                apply_entry_snapshot(btc_signal, _btc_fixed_entry)
            except Exception as _btc_entry_exc:
                st.error("BTC entry snapshot could not be verified: " + html.escape(str(_btc_entry_exc)))
                btc_signal["side"] = "WAIT"
                btc_signal["reason"] = "BTC SIGNAL BLOCKED — ENTRY SNAPSHOT NOT VERIFIED"
                btc_signal["score"] = 0
                btc_signal["grade"] = "—"
                btc_signal["risk_label"] = "NO TRADE"
                btc_signal["checks"] = {}

        _btc_signature = (btc_signal["side"], btc_signal["candle_time"].isoformat(), btc_signal["price"], profile, "BTC/USD")
        if st.session_state.get("_afg_btc_signal_signature") != _btc_signature:
            st.session_state["_afg_btc_signal_signature"] = _btc_signature
            _btc_persisted = None
            if not _btc_recovered and btc_signal["side"] in ("BUY", "SELL"):
                try:
                    if not supabase_ready():
                        raise RuntimeError("Supabase is required; BTC signal publication is blocked.")
                    _btc_persisted = persist_market_snapshot(btc_signal, profile, valid_minutes, asset="BTC/USD")
                    if not _btc_persisted:
                        raise RuntimeError("BTC snapshot was not confirmed in Supabase.")
                except Exception as _btc_db_exc:
                    st.error("BTC publication blocked: " + html.escape(str(_btc_db_exc)))
                    btc_signal["side"] = "WAIT"
                    btc_signal["reason"] = "BTC SIGNAL BLOCKED — DATABASE SAVE NOT CONFIRMED"
                    btc_signal["score"] = 0
                    btc_signal["grade"] = "—"
                    btc_signal["risk_label"] = "NO TRADE"
                    btc_signal["checks"] = {}
            if _btc_persisted:
                btc_signal["profile"] = profile
                btc_signal["valid_minutes"] = valid_minutes
                st.session_state["_afg_btc_signal_generated_at"] = pd.Timestamp(_btc_persisted["generated_at"]).to_pydatetime()
                st.session_state["_afg_btc_signal_expires_at"] = pd.Timestamp(_btc_persisted["expires_at"]).to_pydatetime()
                st.session_state["_afg_btc_active_signal_key"] = _btc_persisted["signal_key"]
                st.session_state["_afg_btc_trade_opened_at"] = _btc_persisted.get("trade_opened_at")
            elif _btc_recovered:
                st.session_state["_afg_btc_active_signal_key"] = _btc_recovered["signal_key"]
                st.session_state["_afg_btc_trade_opened_at"] = _btc_recovered.get("trade_opened_at")
                st.session_state["_afg_btc_signal_generated_at"] = pd.Timestamp(_btc_recovered["generated_at"]).to_pydatetime()
                st.session_state["_afg_btc_signal_expires_at"] = pd.Timestamp(_btc_recovered["expires_at"]).to_pydatetime()
            else:
                st.session_state["_afg_btc_signal_generated_at"] = datetime.now(timezone.utc)
                st.session_state["_afg_btc_signal_expires_at"] = st.session_state["_afg_btc_signal_generated_at"] + timedelta(minutes=valid_minutes)
                st.session_state["_afg_btc_active_signal_key"] = None

            _btc_key = st.session_state.get("_afg_btc_active_signal_key")
            if TEST_TELEGRAM_ENABLED and btc_signal["side"] in ("BUY", "SELL") and _btc_key:
                btc_signal["profile"] = profile
                btc_signal["valid_minutes"] = valid_minutes
                _btc_type = btc_signal.get("entry_type", "MARKET")
                _btc_entry = float(btc_signal.get("entry_price", btc_signal["price"]))
                _btc_note = (f"LIMIT ZONE: {fmt(btc_signal['entry_low'])} — {fmt(btc_signal['entry_high'])}" if _btc_type == "LIMIT"
                             else f"Live MARKET quote: {fmt(_btc_entry)}")
                _btc_message = telegram_signal_message(btc_signal, _btc_type, _btc_entry,
                                                        float(btc_signal["sl"]), btc_signal["tps"], _btc_note)
                _btc_message = _btc_message.replace("XAU/USD", "BTC/USD").replace("AFG GOLD", "AFG GOLD / BTC")
                _btc_ok, _btc_msg_result = telegram_outbox_send(_btc_key, _btc_message)
                st.session_state["_afg_btc_telegram_status"] = (_btc_ok, _btc_msg_result)
            elif btc_signal["side"] not in ("BUY", "SELL"):
                st.session_state["_afg_btc_telegram_status"] = (False, "No new BTC BUY/SELL signal; no Telegram alert sent.")

        _btc_generated = st.session_state.get("_afg_btc_signal_generated_at", datetime.now(timezone.utc))
        _btc_expires = st.session_state.get("_afg_btc_signal_expires_at", _btc_generated + timedelta(minutes=valid_minutes))
        _btc_remaining = max(0, int((_btc_expires - datetime.now(timezone.utc)).total_seconds()))
        _btc_trade_open = bool((_btc_recovered and _btc_recovered.get("trade_opened_at"))
                               or st.session_state.get("_afg_btc_trade_opened_at"))
        _btc_generated_local = _btc_generated.astimezone(ZoneInfo("Asia/Kabul")).strftime("%Y-%m-%d %I:%M %p")
        _btc_side = btc_signal["side"]
        _btc_accent = "#22d879" if _btc_side == "BUY" else "#ff596d" if _btc_side == "SELL" else "#d6a944"
        _btc_bg = "#041b0d" if _btc_side == "BUY" else "#250911" if _btc_side == "SELL" else "#211b0b"
        _btc_symbol = "🟢" if _btc_side == "BUY" else "🔴" if _btc_side == "SELL" else "🟡"
        _btc_cols = st.columns(2)
        with _btc_cols[0]:
            st.markdown(
                f"""<div style="border:2px solid {_btc_accent};border-radius:18px;background:#0b0713;overflow:hidden;padding:18px;text-align:center">
                <div style="background:{_btc_bg};padding:14px;border-radius:12px">
                <div style="font-size:42px;font-weight:900;color:{_btc_accent}">{_btc_side}</div>
                <div style="color:#bba7d7;font-family:monospace">BTC/USD · {html.escape(btc_signal['session'])} · SIGNAL #{btc_signal.get('signal_number') if btc_signal.get('signal_number') is not None else '—'}</div>
                <div style="color:{_btc_accent};margin-top:8px">{_btc_symbol} SCORE {btc_signal['score']}/100 · {btc_signal['grade']}</div>
                </div>
                <div style="padding:14px;color:#c9b1ee;font-family:monospace">ENTRY: {(fmt(btc_signal['entry_low']) + ' — ' + fmt(btc_signal['entry_high'])) if btc_signal.get('entry_type') == 'LIMIT' and pd.notna(btc_signal.get('entry_low')) and pd.notna(btc_signal.get('entry_high')) else fmt(btc_signal['price'])}<br>
                <span style="color:#ff6677">STOP LOSS: {fmt(btc_signal['sl'])}</span><br>
                TP1: {fmt(btc_signal['tps'][0])} · TP2: {fmt(btc_signal['tps'][1])} · TP3: {fmt(btc_signal['tps'][2])}<br>
                GENERATED (KABUL): {_btc_generated_local}<br>
                f'{valid_minutes}-MINUTE {profile.upper()} VALIDITY — {_btc_remaining//60:02d}:{_btc_remaining%60:02d}'</div>
                </div>""",
                unsafe_allow_html=True,
            )
            st.caption("BTC market: OPEN 24/7 · Signal lifecycle is stored separately from XAU/USD.")
        with _btc_cols[1]:
            _b1, _b2, _b3 = st.columns(3)
            _b1.metric("BTC/USD LIVE", fmt(btc_signal["price"]))
            _b2.metric(f"{_btc_entry_label} ADX", f"{btc_signal['adx']:.1f}")
            _b3.metric(f"{_btc_entry_label} RSI", f"{btc_signal['rsi']:.1f}")
            st.metric("BTC ATR", fmt(btc_signal["atr"]))
            st.write("**Trend checks**")
            st.write(f"15M STRUCTURE: {btc_signal.get('trend_15m', 'NEUTRAL')} · LIVE 4H BIAS: {btc_signal.get('trend_4h', 'NEUTRAL')}")
            st.write(btc_signal["reason"])
        with st.expander("Recent BTC/USD candles"):
            st.line_chart(_btc_trend_data.tail(120)["close"], height=220)
        render_directional_zones(btc_signal, "BTC/USD")
        with st.expander("BTC 4H / 15M / 1M confirmation details"):
            _bh4 = btc_signal.get("h4_analysis", {})
            _bs15 = btc_signal.get("m15_structure", {})
            _bm1 = btc_signal.get("m1_trigger", {})
            st.write(f"4H: {_bh4.get('reason', '—')} · strength: {_bh4.get('score', '—')}/100 · volume ratio: {_bh4.get('volume_ratio', 'NOT AVAILABLE')}")
            st.write(f"15M: {_bs15.get('validation', '—')} · BOS: {_bs15.get('bos', '—')} · CHoCH: {_bs15.get('choch', '—')}")
            st.write(f"1M: {_bm1.get('reason', '—')}")
        with st.expander("BTC rule-by-rule checklist"):
            if btc_signal["checks"]:
                for _btc_rule, _btc_passed in btc_signal["checks"].items():
                    st.write(("✅ " if _btc_passed else "❌ ") + _btc_rule)
            else:
                st.write("No BTC trade: waiting for valid trend conditions.")
        with st.expander("BTC Telegram status"):
            _btc_tg_status = st.session_state.get("_afg_btc_telegram_status")
            if _btc_tg_status:
                st.write(f"BTC signal alert: {'SENT' if _btc_tg_status[0] else 'NOT SENT'} — {_btc_tg_status[1]}")
            if not telegram_token or not telegram_chat_id:
                st.warning("Add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in Streamlit Cloud → Settings → Secrets.")


    st.caption("Educational decision-support tool. Backtest and forward-test before risking capital. Market data availability and API limits depend on your Twelve Data account.")
