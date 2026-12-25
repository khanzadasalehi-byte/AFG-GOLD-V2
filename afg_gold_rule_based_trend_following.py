import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import html
import json
import hashlib
import time

# Selected-timeframe entry signals are not fresh entry opportunities indefinitely.
MAX_SIGNAL_AGE_HOURS = 24

# ============================================================
# AFG GOLD | RULE-BASED TREND FOLLOWING
# One-file Streamlit app. Data: Twelve Data (XAU/USD).
# Signals are decision support, not financial advice.
# ============================================================

st.set_page_config(
    page_title="AFG GOLD | XAUUSD",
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
    for n in (20, 50, 200):
        df[f"ema{n}"] = ema(df["close"], n)
    df["rsi"] = rsi(df["close"])
    df["atr"] = atr(df)
    df["adx"] = adx(df)
    # RSI/MACD are optional diagnostics only; they do not affect strategy decisions.
    macd_line = ema(df["close"], 12) - ema(df["close"], 26)
    macd_signal = ema(macd_line, 9)
    df["macd"] = macd_line
    df["macd_signal"] = macd_signal
    df["macd_hist"] = macd_line - macd_signal
    required = ["open", "high", "low", "close", "ema20", "ema50", "ema200",
                "atr", "adx"]
    return df.dropna(subset=required).copy()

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


def adaptive_targets(entry, stop, direction, atr_value=None, structural_levels=(), profile="Unified", trend_label="H1"):
    """Calculate TP1/TP2/TP3 at 1.0R, 1.5R and 2.5R from the selected entry and SL."""
    entry = float(entry)
    stop = float(stop)
    risk = abs(entry - stop)
    direction = int(direction)
    if not np.isfinite(entry) or not np.isfinite(stop) or not np.isfinite(risk) or risk <= 0:
        raise ValueError("Cannot calculate R-multiple targets without a valid entry and stop.")
    if direction not in (-1, 1):
        raise ValueError("Direction must be 1 for BUY or -1 for SELL.")
    if (direction == 1 and stop >= entry) or (direction == -1 and stop <= entry):
        raise ValueError("Stop loss is not on the protective side of entry.")
    multiples = (1.0, 1.5, 2.5)
    return [entry + direction * risk * multiple for multiple in multiples]

def structural_stop(entry, direction, atr_value, candles, profile="Unified"):
    """Place SL beyond the latest confirmed swing with a 0.3 x ATR(14) buffer.

    BUY: latest confirmed swing low minus 0.3 ATR.
    SELL: latest confirmed swing high plus 0.3 ATR.
    The profile argument is retained for backward compatibility only.
    """
    entry = float(entry)
    atr_value = float(atr_value)
    direction = int(direction)
    if direction not in (-1, 1):
        raise ValueError("Direction must be 1 for BUY or -1 for SELL.")
    if not np.isfinite(entry) or not np.isfinite(atr_value) or atr_value <= 0:
        raise ValueError("Entry and ATR(14) must be valid positive market values.")
    required = {"high", "low"}
    if candles is None or not required.issubset(candles.columns):
        raise ValueError("Candle data must contain high and low columns.")

    # Exclude the currently forming candle; identify confirmed 5-candle pivots.
    closed = candles.iloc[:-1].copy() if len(candles) > 1 else candles.copy()
    closed = closed.tail(50)
    if len(closed) < 5:
        raise ValueError("Not enough completed candles to identify a confirmed swing.")
    lows = pd.to_numeric(closed["low"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(closed["high"], errors="coerce").to_numpy(dtype=float)

    if direction > 0:
        pivots = [i for i in range(2, len(lows) - 2)
                  if np.isfinite(lows[i])
                  and lows[i] <= np.nanmin(lows[i-2:i+3])
                  and lows[i] < entry]
        swing = float(lows[pivots[-1]]) if pivots else float(np.nanmin(lows[-12:]))
        stop = swing - (0.30 * atr_value)
        risk = entry - stop
    else:
        pivots = [i for i in range(2, len(highs) - 2)
                  if np.isfinite(highs[i])
                  and highs[i] >= np.nanmax(highs[i-2:i+3])
                  and highs[i] > entry]
        swing = float(highs[pivots[-1]]) if pivots else float(np.nanmax(highs[-12:]))
        stop = swing + (0.30 * atr_value)
        risk = stop - entry

    # Reject invalid/non-protective or excessively wide stops; do not force a trade.
    if not np.isfinite(risk) or risk <= 0 or risk > 4.00 * atr_value:
        raise ValueError(
            f"No valid structural SL: risk={risk:.4f}, ATR(14)={atr_value:.4f}; "
            "the setup is skipped rather than forcing an unsuitable stop."
        )
    if (direction > 0 and not stop < entry) or (direction < 0 and not stop > entry):
        raise ValueError("Structural SL is not on the protective side of the entry.")
    return float(stop)
def apply_live_quote_to_signal(signal, quote, quote_time, entry_candles):
    """Rebase MARKET risk levels and the LIMIT reachability check on the live quote."""
    price = float(quote)
    volatility = float(signal["atr"])
    if len(entry_candles) < 9 or not np.isfinite(volatility) or volatility <= 0:
        raise ValueError("Not enough completed candles to calculate risk from the live quote.")
    direction = 1 if signal["side"] == "BUY" else -1
    profile = signal.get("profile", "Unified")
    signal["price"] = price
    if signal.get("asset") in ("XAU/USD", "BTC/USD") or signal.get("strategy_id") in ("XAU_CLASSIC_H1_M15", "AFG_SHARED_H1_M15", "AFG_SHARED_H1_M15_STANDARD_3ENTRY"):
        risk_distance = 2.0 * volatility
        signal["sl"] = price - direction * risk_distance
        signal["tps"] = [price + direction * risk_distance * multiple for multiple in (1.0, 1.5, 2.5)]
        signal["rr"] = "1:2.50"
    else:
        signal["sl"] = structural_stop(price, direction, volatility, entry_candles, profile)
        signal["tps"] = adaptive_targets(price, signal["sl"], direction, volatility,
                                          signal.get("target_levels", ()), profile,
                                          signal.get("trend_label", "H1"))
    target_rrs = calculate_target_rrs(price, signal["sl"], signal["tps"])
    signal["target_rrs"] = target_rrs
    signal["rr"] = format_rr(target_rrs[2])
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
    
def session_validity_minutes(session):
    """Pending-entry activation window: Asia 30 minutes; all other sessions 45."""
    return 30 if str(session or "").strip().lower() == "asia" else 45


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

# H1 trend setup only; M15 is its entry confirmation. H4 is intentionally disabled.
TIMEFRAME_SPECS = (("15min", "M15"), ("1h", "H1"))
TRADE_TIMEFRAMES = ("H1",)
SIGNAL_TIMEFRAME_PAIRS = (("M15", "H1"),)
HIGHER_CONTEXT = {"H1": "M15"}
TIMEFRAME_INTERVAL = {label: interval for interval, label in TIMEFRAME_SPECS}
PROFILE_TIMEFRAMES = {name: {"pairs": (("15min", "1h", "M15", "H1"),)} for name in ("Scalping", "Intraday", "Swing", "Unified")}

def load_profile_candles(api_key, profile, symbol):
    """Load only M15 confirmation candles and H1 trend candles; H4 is disabled."""
    frames = {}
    failures = []
    for interval, label in TIMEFRAME_SPECS:
        try:
            frame = get_candles(api_key, interval, 300, symbol=symbol)
            if len(frame) >= 205:
                frames[label] = frame
            else:
                failures.append(f"{label}: only {len(frame)} candles; 205 needed for EMA200")
        except Exception as exc:
            failures.append(f"{label}: {exc}")
    if not frames:
        raise RuntimeError("No timeframe data available. " + " | ".join(failures))
    # Compatibility return values; actual selection is performed by the evaluator.
    base = frames.get("H1") if "H1" in frames else next(iter(frames.values()))
    context = frames.get("H4") if "H4" in frames else base
    return base, context, {"frames": frames, "pairs": PROFILE_TIMEFRAMES[profile]["pairs"], "failures": failures}


def add_shared_indicators(frame):
    """Calculate EMA20/50/200 and ATR14 for the shared H1/M15 strategy."""
    data = frame.copy()
    data["ema20"] = ema(data["close"], 20)
    data["ema50"] = ema(data["close"], 50)
    data["ema200"] = ema(data["close"], 200)
    data["atr"] = atr(data, 14)
    return data.dropna(subset=["open", "high", "low", "close", "ema20", "ema50", "ema200", "atr"]).copy()

def build_shared_h1_m15(entry_df, trend_df, min_score=40, asset="XAU/USD"):
    """Standard shared H1 trend filter with independent M15 pullback, breakout and momentum entries."""
    a, b = add_shared_indicators(entry_df), add_shared_indicators(trend_df)
    if len(a) < 30 or len(b) < 205:
        raise ValueError("Shared H1/M15 strategy needs 205 H1 candles and 30 M15 candles.")
    x, prev, h1, h1_prev = a.iloc[-2], a.iloc[-3], b.iloc[-2], b.iloc[-3]
    atr_m15, atr_h1 = float(x.atr), float(h1.atr)
    if not np.isfinite(atr_m15) or atr_m15 <= 0 or not np.isfinite(atr_h1) or atr_h1 <= 0:
        raise ValueError("M15/H1 ATR(14) is unavailable.")

    # Standard H1 trend: price and EMA50 must agree relative to EMA200;
    # EMA50 must slope in trend direction and remain clearly separated from EMA200.
    ema_gap = abs(float(h1.ema50 - h1.ema200))
    separated = ema_gap >= 0.05 * atr_h1
    bull = bool(h1.close > h1.ema200 and h1.ema50 > h1.ema200 and
                h1.ema50 > h1_prev.ema50 and separated)
    bear = bool(h1.close < h1.ema200 and h1.ema50 < h1.ema200 and
                h1.ema50 < h1_prev.ema50 and separated)

    # M15 completed candles only. Each entry method is an alternative, not an extra gate.
    recent = a.iloc[-9:-2]
    pullback_buy = bool(
        (recent.low <= recent.ema50 + 0.20 * recent.atr).any() and
        (recent.close >= recent.ema200).all() and
        x.close > x.ema50 and x.close > x.open
    )
    pullback_sell = bool(
        (recent.high >= recent.ema50 - 0.20 * recent.atr).any() and
        (recent.close <= recent.ema200).all() and
        x.close < x.ema50 and x.close < x.open
    )

    range_rows = a.iloc[-14:-2]
    breakout_buy = bool(x.close > float(range_rows.high.max()) and x.close > x.ema50 and x.close > x.open)
    breakout_sell = bool(x.close < float(range_rows.low.min()) and x.close < x.ema50 and x.close < x.open)

    candle_range = max(float(x.high - x.low), 1e-12)
    body = abs(float(x.close - x.open))
    close_location = (float(x.close - x.low) / candle_range)
    momentum_buy = bool(x.close > x.open and x.close > prev.high and x.close > x.ema50 and
                        body >= 0.50 * candle_range and close_location >= 0.75)
    momentum_sell = bool(x.close < x.open and x.close < prev.low and x.close < x.ema50 and
                         body >= 0.50 * candle_range and close_location <= 0.25)

    methods_buy = [("PULLBACK", pullback_buy), ("BREAKOUT", breakout_buy), ("MOMENTUM", momentum_buy)]
    methods_sell = [("PULLBACK", pullback_sell), ("BREAKOUT", breakout_sell), ("MOMENTUM", momentum_sell)]
    buy_method = next((name for name, ok in methods_buy if ok), None) if bull else None
    sell_method = next((name for name, ok in methods_sell if ok), None) if bear else None
    side = "BUY" if buy_method and not sell_method else "SELL" if sell_method and not buy_method else "WAIT"
    method = buy_method if side == "BUY" else sell_method if side == "SELL" else None
    score = 100 if side in ("BUY", "SELL") else 0
    if score < int(min_score):
        side, score, method = "WAIT", 0, None

    now = datetime.now(timezone.utc)
    session, _ = market_session(now)
    market_open, market_state = gold_market_is_open(now) if asset == "XAU/USD" else (True, "24/7 MARKET")
    if not market_open:
        side, score, method = "WAIT", 0, None
    direction = 1 if side == "BUY" else -1 if side == "SELL" else 0

    market_entry = float(x.close)
    limit_price = float(x.ema50)
    # A pullback may use an EMA50 limit only after the confirmation candle closes.
    limit_valid = bool(direction and method == "PULLBACK" and
                        ((side == "BUY" and limit_price < market_entry) or
                         (side == "SELL" and limit_price > market_entry)))
    entry_type = "LIMIT" if limit_valid else "MARKET"
    entry = limit_price if limit_valid else market_entry
    risk_distance = 2.0 * atr_m15
    sl = entry - direction * risk_distance if direction else np.nan
    tps = [entry + direction * risk_distance * r for r in (1.0, 1.5, 2.5)] if direction else [np.nan] * 3
    trend_dir = "BULLISH" if bull else "BEARISH" if bear else "NEUTRAL"
    checks = {
        "H1 price/EMA50/EMA200 trend alignment": bool(direction and (bull if side == "BUY" else bear)),
        "H1 EMA50 slope and separation": bool(direction and separated),
        "Selected M15 entry method: " + (method or "NONE"): bool(method),
        "M15 completed-candle confirmation": bool(method),
    }
    return {
        "side": side, "score": score, "grade": "A" if direction else "—",
        "risk_label": "RULES VALID — " + (method or "WAIT"), "session": session,
        "market_open": market_open, "market_state": market_state,
        "price": float(entry) if direction else np.nan,
        "market_price": market_entry, "entry_low": float(entry) if direction else np.nan,
        "entry_high": float(entry) if direction else np.nan,
        "pullback_zone_low": limit_price if direction else np.nan,
        "pullback_zone_high": limit_price if direction else np.nan,
        "pullback_ema50": limit_price, "limit_price": limit_price, "entry_type": entry_type,
        "sl": float(sl) if direction else np.nan, "tps": tps,
        "rr": "1:2.50" if direction else "—", "invalidation": float(sl) if direction else np.nan,
        "reason": (f"H1 standard trend + M15 {method} confirmation; {entry_type} selected") if direction else "WAIT — standard H1 trend or completed M15 entry confirmation is missing",
        "checks": checks, "entry_method": method,
        "enabled_entry_methods": ["PULLBACK", "BREAKOUT", "MOMENTUM"],
        "entry_method_status": {"PULLBACK": bool(pullback_buy or pullback_sell),
                                "BREAKOUT": bool(breakout_buy or breakout_sell),
                                "MOMENTUM": bool(momentum_buy or momentum_sell)},
        "rsi": np.nan, "adx": np.nan, "atr": atr_m15, "atr_m15": atr_m15,
        "support_level": np.nan, "resistance_level": np.nan, "target_levels": [],
        "trend_direction": trend_dir, "trend_15m": "—", "trend_1h": trend_dir,
        "trend_4h": "—", "trend_1d": "—", "ema50_trend": float(h1.ema50),
        "ema50_entry": float(x.ema50), "ema20_trend": float(h1.ema20), "ema20_entry": float(x.ema20),
        "entry_label": "M15", "profile": "Unified", "trend_label": "H1",
        "setup_type": "TREND" if direction else "WAIT", "candle_time": a.index[-2],
        "signal_number": None, "stop_atr_multiple": 2.0, "target_r_multiples": [1.0, 1.5, 2.5],
        "exit_on_m15_ema50_cross": False, "exit_on_h1_ema50_cross": False,
        "strategy_id": "AFG_SHARED_H1_M15_STANDARD_3ENTRY",
    }

def build_signal(entry_df, trend_df, min_adx, min_score, use_session,
                 entry_label="M15", trend_label="H1", profile="Unified", asset="XAU/USD"):
    """Shared Rule-Based Trend engine for XAU/USD and BTC/USD: identical H1/M15 rules."""
    if asset in ("XAU/USD", "BTC/USD"):
        return build_shared_h1_m15(entry_df, trend_df, min_score, asset=asset)
    a, b = add_indicators(entry_df), add_indicators(trend_df)
    if min(len(a), len(b)) < 5:
        raise ValueError(f"Not enough {entry_label}/{trend_label} candles for EMA200.")
    x, p = a.iloc[-2], a.iloc[-3]
    trend = b.iloc[-2]
    now = datetime.now(timezone.utc)
    session, _ = market_session(now)
    market_open, market_state = gold_market_is_open(now) if asset == "XAU/USD" else (True, "24/7 MARKET")
    recent = a.iloc[-5:-2]
    trend_bullish = bool(trend.ema20 > trend.ema50 > trend.ema200 and trend.close > trend.ema200)
    trend_bearish = bool(trend.ema20 < trend.ema50 < trend.ema200 and trend.close < trend.ema200)
    pullback_buy = bool((recent["low"] <= recent["ema20"] + 0.25 * recent["atr"]).any())
    pullback_sell = bool((recent["high"] >= recent["ema20"] - 0.25 * recent["atr"]).any())
    resume_buy = bool(x.close > x.open and x.close > p.high and x.close > x.ema20)
    resume_sell = bool(x.close < x.open and x.close < p.low and x.close < x.ema20)
    atr_now = float(x.atr)
    extension = abs(float(x.close) - float(x.ema20)) / atr_now if atr_now > 0 else float("inf")
    not_extended = bool(extension <= 1.0)
    long_checks = {
        f"{trend_label} bullish EMA trend structure": trend_bullish,
        f"{entry_label} recent controlled pullback": pullback_buy,
        f"{entry_label} bullish resumption above prior candle high": resume_buy,
        f"{entry_label} entry not extended (<= 1 ATR from EMA20)": not_extended,
    }
    short_checks = {
        f"{trend_label} bearish EMA trend structure": trend_bearish,
        f"{entry_label} recent controlled pullback": pullback_sell,
        f"{entry_label} bearish resumption below prior candle low": resume_sell,
        f"{entry_label} entry not extended (<= 1 ATR from EMA20)": not_extended,
    }
    def weighted_score(rules):
        v = list(rules.values())
        return int(round(30*bool(v[0]) + 25*bool(v[1]) + 35*bool(v[2]) + 10*bool(v[3])))
    long_score, short_score = weighted_score(long_checks), weighted_score(short_checks)
    side = "BUY" if long_score > short_score else "SELL" if short_score > long_score else "WAIT"
    checks = long_checks if side == "BUY" else short_checks if side == "SELL" else {}
    score = max(long_score, short_score) if side != "WAIT" else 0
    if not market_open or score < min_score or not checks or not all(bool(v) for v in checks.values()):
        side, score = "WAIT", 0
    price, volatility = float(x.close), float(x.atr)
    if not np.isfinite(volatility) or volatility <= 0:
        raise ValueError("ATR could not be calculated from returned candles.")
    closed_a = a.iloc[:-1]
    risk_candles = closed_a.iloc[-20:]
    if len(risk_candles) < 5:
        raise ValueError("Not enough completed candles to identify market structure.")
    lows = pd.to_numeric(closed_a["low"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(closed_a["high"], errors="coerce").to_numpy(dtype=float)
    pivot_lows = [lows[i] for i in range(2, len(lows)-2) if np.isfinite(lows[i]) and lows[i] <= np.nanmin(lows[i-2:i+3])]
    pivot_highs = [highs[i] for i in range(2, len(highs)-2) if np.isfinite(highs[i]) and highs[i] >= np.nanmax(highs[i-2:i+3])]
    below, above = [v for v in pivot_lows[-30:] if v < price], [v for v in pivot_highs[-30:] if v > price]
    support_level = max(below) if below else float(risk_candles["low"].tail(12).min())
    resistance_level = min(above) if above else float(risk_candles["high"].tail(12).max())
    if side in ("BUY", "SELL"):
        direction = 1 if side == "BUY" else -1
        try:
            sl = structural_stop(price, direction, volatility, a, profile)
            risk = abs(price - sl)
            # Require enough structural room for the first target of this trend TF.
            barrier = resistance_level if direction > 0 else support_level
            room = (barrier - price) * direction
            minimum_target_r = 1.0
            if room > 0 and room < minimum_target_r * risk:
                raise ValueError(f"Nearby market structure blocks the minimum {minimum_target_r:.0f}R target.")
        except ValueError as stop_error:
            side, score, checks, direction, sl = "WAIT", 0, {}, 0, np.nan
            reason = f"WAIT — NO VALID EARLY ENTRY / STRUCTURAL SL: {stop_error}"
        entry_low, entry_high = price - 0.10 * volatility, price + 0.10 * volatility
    else:
        sl = entry_low = entry_high = np.nan
        direction = 0
    if side != "WAIT":
        tps = adaptive_targets(price, sl, direction, volatility,
                               [v for v in (pivot_lows[-30:] + pivot_highs[-30:]) if np.isfinite(v)], profile,
                               trend_label)
        rr_values = calculate_target_rrs(price, sl, tps)
        rr_text, invalidation = format_rr(rr_values[2]), sl
        grade = "A+" if score >= 95 else "A" if score >= 85 else "B" if score >= 65 else "C"
        risk_label = "RULES ALIGNED" if score >= 85 else "SETUP VALID"
        reason = "Fresh pullback and confirmed trend resumption; entry is not extended"
    else:
        tps = [np.nan, np.nan, np.nan]
        rr_text, invalidation, grade, risk_label = "—", np.nan, "—", "NO TRADE"
        reason = market_state if not market_open else locals().get("reason", "WAIT — EARLY RULE-BASED TREND CONDITIONS NOT SATISFIED")
    trend_direction = "BULLISH" if trend_bullish else "BEARISH" if trend_bearish else "NEUTRAL"
    return {
        "side": side, "score": score, "grade": grade, "risk_label": risk_label,
        "session": session, "market_open": market_open, "market_state": market_state,
        "price": price, "entry_low": entry_low, "entry_high": entry_high,
        "sl": sl, "tps": tps, "rr": rr_text, "invalidation": invalidation,
        "reason": reason, "checks": checks, "rsi": float(trend.rsi), "adx": float(trend.adx),
        "atr": volatility, "support_level": support_level, "resistance_level": resistance_level,
        "target_levels": sorted(set(float(v) for v in (pivot_lows[-30:] + pivot_highs[-30:]) if np.isfinite(v))),
        "trend_15m": trend_direction if trend_label == "M15" else "—",
        "trend_1h": trend_direction if trend_label == "H1" else "—",
        "trend_4h": trend_direction if trend_label == "H4" else "—",
        "trend_1d": "—", "trend_direction": trend_direction,
        "ema20_trend": float(trend.ema20), "ema20_entry": float(x.ema20),
        "entry_label": entry_label, "profile": profile, "trend_label": trend_label,
        "setup_type": "TREND" if side in ("BUY", "SELL") else "WAIT",
        "candle_time": a.index[-2], "signal_number": None,
    }


def build_rule_based_trend_signal(entry_df, trend_df, min_adx, min_score,
                                 use_session, profile="Unified", asset="XAU/USD",
                                 entry_label="M15", trend_label="H1"):
    """Run the single Rule-Based Trend engine on the selected profile pair."""
    if min(len(entry_df), len(trend_df)) < 40:
        raise ValueError(f"Rule-Based Trend Following needs sufficient {entry_label}/{trend_label} candles.")
    signal = build_signal(
        entry_df, trend_df, min_adx, min_score, use_session,
        entry_label, trend_label, profile, asset
    )
    signal["asset"] = asset
    if asset in ("XAU/USD", "BTC/USD"):
        signal["strategy_id"] = "AFG_SHARED_H1_M15"
    signal["limit_reference_buy"] = np.nan
    signal["limit_reference_sell"] = np.nan
    signal["entry_label"] = entry_label
    signal["trend_label"] = trend_label
    signal["profile"] = profile
    signal["asset"] = asset
    signal["setup_type"] = "TREND" if signal.get("side") in ("BUY", "SELL") else "WAIT"
    # The strategy name is the overall decision, not an extra indicator gate.
    # Keep the checklist limited to measurable Rule-Based Trend conditions.
    signal["checks"] = dict(signal.get("checks") or {})
    return signal


def evaluate_best_rule_based_candidate(api_key, asset, min_score=40, use_session=False):
    """Evaluate only the H1 trend setup confirmed by M15."""
    frames, failures = {}, []
    for interval, label in TIMEFRAME_SPECS:
        try:
            frame = get_candles(api_key, interval, 300, symbol=asset)
            if len(frame) < 205:
                raise ValueError(f"Only {len(frame)} {label} candles; 205 required for EMA200")
            frames[label] = frame
        except Exception as exc:
            failures.append(f"{label}: {exc}")
    candidates = []
    for entry_label, trend_label in SIGNAL_TIMEFRAME_PAIRS:
        if entry_label not in frames or trend_label not in frames:
            continue
        try:
            c = build_rule_based_trend_signal(frames[entry_label], frames[trend_label], 20, min_score,
                use_session, profile="Unified", asset=asset, entry_label=entry_label, trend_label=trend_label)
            c["selected_entry_timeframe"], c["selected_trend_timeframe"] = entry_label, trend_label
            c["_entry_data"], c["_trend_data"] = frames[entry_label], frames[trend_label]
            c["_tf_config"] = {"entry_interval": TIMEFRAME_INTERVAL[entry_label],
                "trend_interval": TIMEFRAME_INTERVAL[trend_label], "entry_label": entry_label,
                "trend_label": trend_label, "entry_output": 300, "trend_output": 300}
            atr_value = max(float(c.get("atr", 0) or 0), 1e-12)
            extension = abs(float(c.get("price", 0)) - float(c.get("ema50_entry", 0))) / atr_value
            c["entry_extension_atr"] = extension
            tp3_distance = abs(float((c.get("tps") or [0, 0, 0])[2]) - float(c.get("price", 0)))
            c["trade_capacity_atr"] = tp3_distance / atr_value
            c["opportunity_rank"] = (int(c.get("score", 0)), -extension,
                                      1 if trend_label == "H4" else 0,
                                      pd.Timestamp(c.get("candle_time")).timestamp() if c.get("candle_time") is not None else 0.0)
            candidates.append(c)
        except Exception as exc:
            failures.append(f"{entry_label}/{trend_label}: {exc}")
    valid = [c for c in candidates if c.get("side") in ("BUY", "SELL")]
    selected = max(valid, key=lambda c: c["opportunity_rank"]) if valid else (candidates[0] if candidates else None)
    if selected is None:
        raise RuntimeError("No usable non-scalping timeframe setup. " + " | ".join(failures))
    selected["profile"] = "Unified"
    selected["candidate_count"] = len(valid)
    selected["candidate_failures"] = failures
    selected["_available_frames"] = frames
    selected["scanned_timeframes"] = list(frames.keys())
    return selected

def has_meaningful_non_scalping_capacity(signal, frames):
    """Validate that only H1 trend with M15 confirmation is selected."""
    # M15 is a confirmation timeframe, not an independent scalping signal.
    return signal.get("entry_label") == "M15" and signal.get("trend_label") == "H1"


def timeframe_direction(frame, label):
    """Classify the latest completed candle with the app's EMA trend rule."""
    data = add_indicators(frame)
    if len(data) < 5:
        raise ValueError(f"Not enough {label} candles for EMA200 direction confirmation.")
    candle = data.iloc[-2]
    if candle.ema20 > candle.ema50 and candle.close > candle.ema200:
        return "BUY"
    if candle.ema20 < candle.ema50 and candle.close < candle.ema200:
        return "SELL"
    return "NEUTRAL"


def apply_intraday_direction_gate(signal, h1_df=None):
    """Compatibility pass-through: no mandatory multi-timeframe agreement."""
    signal["direction_timeframes"] = {}
    signal["direction_label"] = "RULE-BASED SCORE ONLY"
    signal["checks"] = dict(signal.get("checks") or {})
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
    """Display a Shadow Zone only when a valid structural zone exists."""
    buy_zone = directional_zone(signal, "BUY")
    sell_zone = directional_zone(signal, "SELL")
    if not buy_zone and not sell_zone:
        return

    st.markdown(f"### {asset_label} — SHADOW ZONE")
    if buy_zone:
        st.markdown("**🟢 BUY SHADOW ZONE**")
        st.metric("Support range", f"{fmt(buy_zone[0])} — {fmt(buy_zone[1])}")
        st.caption("Based on completed-candle swing support; valid only while price remains above the zone.")
    if sell_zone:
        st.markdown("**🔴 SELL SHADOW ZONE**")
        st.metric("Resistance range", f"{fmt(sell_zone[0])} — {fmt(sell_zone[1])}")
        st.caption("Based on completed-candle swing resistance; valid only while price remains below the zone.")
    st.caption("Shadow Zone appears only when a valid structural zone is detected; it is not a separate signal strategy.")

# ----------------------- secure settings --------------------

# Prefer Streamlit Cloud Secrets so credentials survive browser refreshes.
def secret_value(name):
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""

api_key_secret = secret_value("TWELVE_DATA_API_KEY")
telegram_token = secret_value("TELEGRAM_BOT_TOKEN")

# Shared candle cache: Streamlit and GitHub Actions Scanner read the same
# Supabase rows, avoiding duplicate Twelve Data credits for identical candles.
# Candles are based on completed bars; keep shared data until shortly before the
# next bar close so the app and independent scanner do not spend duplicate credits.
_SHARED_CANDLE_TTLS = {"1min": 50, "1m": 50, "5min": 260, "15min": 885, "30min": 1785, "1h": 3585, "2h": 7185, "4h": 14385, "1day": 86385, "1week": 604785, "1month": 2591985}
_SHARED_CANDLE_TABLE = "market_data_cache"


def _shared_candle_cache_key(api_key, symbol, interval, outputsize):
    material = f"{api_key}|{symbol}|{interval}|{int(outputsize)}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _shared_cache_headers(prefer=None):
    key = str(supabase_service_role_key or "").strip()
    headers = {"apikey": key, "Content-Type": "application/json"}
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    if prefer:
        headers["Prefer"] = prefer
    return headers


def _reserve_twelve_data_credit():
    """Reserve a shared account-wide API slot (app + GitHub scanner) in Supabase."""
    if not (supabase_url and supabase_service_role_key):
        raise RuntimeError("Shared Twelve Data rate guard unavailable: configure SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in Streamlit Secrets.")
    try:
        response = requests.post(
            f"{supabase_url}/rest/v1/rpc/afg_reserve_twelve_data_credit",
            json={"p_limit": 7, "p_window_seconds": 60},
            headers=_shared_cache_headers(), timeout=(2, 4),
        )
        response.raise_for_status()
        allowed = response.json()
        if allowed is not True:
            raise RuntimeError("Shared Twelve Data limit reached (7 requests per rolling minute); waiting for next scan cycle.")
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reserve a shared Twelve Data API slot; request safely blocked: {exc}") from exc


def _shared_candle_cache_read(cache_key, ttl_seconds):
    """Read the shared candle row; log failures instead of silently hiding them."""
    if not (supabase_url and supabase_service_role_key):
        print("Shared candle cache unavailable: missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY in Streamlit Secrets.")
        return None
    try:
        response = requests.get(
            f"{supabase_url}/rest/v1/{_SHARED_CANDLE_TABLE}",
            params={"select": "payload,fetched_at", "cache_key": f"eq.{cache_key}"},
            headers=_shared_cache_headers(), timeout=(2, 4),
        )
        response.raise_for_status()
        rows = response.json()
        if not rows:
            return None
        row = rows[0]
        fetched_at = datetime.fromisoformat(str(row["fetched_at"]).replace("Z", "+00:00"))
        age = (datetime.now(timezone.utc) - fetched_at).total_seconds()
        payload = row.get("payload")
        if age <= ttl_seconds and isinstance(payload, dict) and isinstance(payload.get("values"), list):
            return payload
        print(f"Shared candle cache expired or invalid: key={cache_key[:12]} age={age:.1f}s ttl={ttl_seconds}s")
    except requests.RequestException as exc:
        print(f"Shared candle cache read failed: {exc}")
    except Exception as exc:
        print(f"Shared candle cache read error: {type(exc).__name__}: {exc}")
    return None


def _shared_candle_cache_write(cache_key, payload):
    """Persist candles and verify Supabase accepted the upsert."""
    if not (supabase_url and supabase_service_role_key):
        print("Shared candle cache write skipped: missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY in Streamlit Secrets.")
        return False
    try:
        response = requests.post(
            f"{supabase_url}/rest/v1/{_SHARED_CANDLE_TABLE}",
            params={"on_conflict": "cache_key"},
            json={"cache_key": cache_key, "payload": payload, "fetched_at": datetime.now(timezone.utc).isoformat()},
            headers=_shared_cache_headers("resolution=merge-duplicates,return=minimal"),
            timeout=(2, 4),
        )
        response.raise_for_status()
        print(f"Shared candle cache write successful: key={cache_key[:12]}")
        return True
    except requests.RequestException as exc:
        print(f"Shared candle cache write failed: {exc}")
    except Exception as exc:
        print(f"Shared candle cache write error: {type(exc).__name__}: {exc}")
    # Cache persistence is an optimization; a Supabase cache outage must
    # never prevent a valid market-data request or strategy evaluation.
    return False


def get_live_quote(api_key, symbol="XAU/USD"):
    """Fetch a fresh spot quote from Twelve Data for live stop monitoring.

    Returns (price, retrieved_at_utc_iso). The timestamp records when this
    app retrieved the quote; it is not represented as an exchange timestamp.
    """
    key = str(api_key or api_key_secret or "").strip()
    if not key:
        raise RuntimeError("Missing Twelve Data API key (TWELVE_DATA_API_KEY).")

    quote_cache = st.session_state.setdefault("_afg_live_quote_cache", {})
    quote_key = (hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], symbol)
    cached_quote = quote_cache.get(quote_key)
    if cached_quote and time.time() - cached_quote[0] <= 10:
        return cached_quote[1], cached_quote[2]
    _reserve_twelve_data_credit()
    params = {"symbol": symbol, "apikey": key, "format": "JSON"}
    try:
        response = requests.get(
            "https://api.twelvedata.com/price", params=params, timeout=(4, 8)
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Twelve Data live quote request failed: {exc}") from exc

    if response.status_code == 429:
        raise RuntimeError(f"Twelve Data rate limit while requesting live quote for {symbol}.")
    response.raise_for_status()
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError("Twelve Data returned a non-JSON live quote response.") from exc

    if not isinstance(payload, dict) or "price" not in payload:
        message = payload.get("message", payload.get("code", "price field missing")) if isinstance(payload, dict) else "invalid response"
        raise RuntimeError(f"Twelve Data live quote for {symbol}: {message}")
    try:
        price = float(payload["price"])
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Twelve Data returned an invalid live price for {symbol}.") from exc
    if not np.isfinite(price) or price <= 0:
        raise RuntimeError(f"Twelve Data returned a non-positive or non-finite live price for {symbol}.")

    retrieved_at = datetime.now(timezone.utc).isoformat()
    quote_cache[quote_key] = (time.time(), price, retrieved_at)
    return price, retrieved_at


def get_candles(api_key, interval, outputsize, symbol="XAU/USD"):
    """Fetch OHLC candles with per-session caching and a fast 429 circuit breaker.

    Cached candles are used only within their short freshness window. If the
    provider rate-limits the account, no retry storm is started and no stale
    cache is returned as fresh data.
    """
    key = str(api_key or api_key_secret or "").strip()
    if not key:
        raise RuntimeError("Missing Twelve Data API key (TWELVE_DATA_API_KEY).")

    now = time.time()
    cache = st.session_state.setdefault("_afg_candle_cache", {})
    cooldown_until = float(st.session_state.get("_afg_twelve_data_cooldown_until", 0) or 0)
    cache_key = (hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], symbol, interval, int(outputsize))
    ttl = _SHARED_CANDLE_TTLS.get(interval, 120)
    cached = cache.get(cache_key)
    if cached and now - cached[0] <= ttl:
        return cached[1].copy()

    shared_key = _shared_candle_cache_key(key, symbol, interval, outputsize)
    shared_payload = _shared_candle_cache_read(
        shared_key, _SHARED_CANDLE_TTLS.get(interval, 120)
    )
    if shared_payload:
        print(f"Shared candle cache hit: {symbol} {interval}")
        shared_frame = pd.DataFrame(shared_payload["values"])
        for column in ("open", "high", "low", "close"):
            shared_frame[column] = pd.to_numeric(shared_frame[column], errors="coerce")
        shared_frame["datetime"] = pd.to_datetime(shared_frame["datetime"], utc=True, errors="coerce")
        shared_frame = shared_frame.dropna(subset=["datetime", "open", "high", "low", "close"])
        if not shared_frame.empty:
            shared_result = shared_frame.sort_values("datetime").drop_duplicates(subset=["datetime"]).set_index("datetime")
            cache[cache_key] = (time.time(), shared_result.copy())
            return shared_result
        print(f"Shared candle cache payload unusable: {symbol} {interval}; requesting fresh candles.")
    else:
        print(f"Shared candle cache miss: {symbol} {interval}; checking shared API allowance.")

    if now < cooldown_until:
        remaining = max(1, int(cooldown_until - now))
        raise RuntimeError(f"Twelve Data account is rate-limited; retry paused for {remaining} seconds.")

    # One shared reservation per real provider call; cache hits consume no credits.
    _reserve_twelve_data_credit()
    params = {
        "symbol": symbol, "interval": interval, "outputsize": int(outputsize),
        "apikey": key, "format": "JSON", "timezone": "UTC",
    }
    try:
        response = requests.get(
            "https://api.twelvedata.com/time_series", params=params, timeout=(4, 8)
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Twelve Data candle request failed for {symbol} {interval}: {exc}") from exc

    if response.status_code == 429:
        st.session_state["_afg_twelve_data_cooldown_until"] = time.time() + 60
        raise RuntimeError(f"Twelve Data rate limit for {symbol} {interval}; retry paused for 60 seconds.")
    response.raise_for_status()
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError("Twelve Data returned a non-JSON candle response.") from exc
    if not isinstance(payload, dict) or "values" not in payload:
        message = payload.get("message", payload.get("code", "no candle data")) if isinstance(payload, dict) else "invalid API response"
        if isinstance(payload, dict) and (str(payload.get("code", "")) == "429" or "rate limit" in str(message).lower()):
            st.session_state["_afg_twelve_data_cooldown_until"] = time.time() + 60
            raise RuntimeError("Twelve Data rate limit; retry paused for 60 seconds.")
        raise RuntimeError(f"Twelve Data {symbol} {interval}: {message}")

    frame = pd.DataFrame(payload["values"])
    required = ["datetime", "open", "high", "low", "close"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise RuntimeError(f"Twelve Data response is missing: {', '.join(missing)}.")
    for column in ("open", "high", "low", "close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    frame = frame.dropna(subset=required)
    if frame.empty:
        raise RuntimeError(f"Twelve Data returned no usable candles for {symbol} {interval}.")
    frame = frame.sort_values("datetime").drop_duplicates(subset=["datetime"])
    result = frame.set_index("datetime")
    cache[cache_key] = (time.time(), result.copy())
    shared_values = frame.copy()
    shared_values["datetime"] = shared_values["datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    _shared_candle_cache_write(shared_key, {"values": shared_values.to_dict(orient="records")})
    return result


telegram_chat_id = secret_value("TELEGRAM_CHAT_ID")

# Telegram delivery is handled only by the GitHub Actions Scanner.
# The website remains display-only to prevent duplicate Telegram messages.
TEST_TELEGRAM_ENABLED = False  # Telegram delivery is owned by the independent scanner.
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

def supabase_load_recent_signal_history(limit=100):
    """Load saved signal snapshots so refreshes never hide previous outcomes."""
    if not supabase_ready():
        raise RuntimeError("Supabase is required to load persistent signal history.")
    response = requests.get(
        f"{supabase_url}/rest/v1/signals",
        params={"select": "signal_number,asset,profile,direction,entry_price,stop_loss,tp1,tp2,tp3,status,generated_at,closed_at,last_review_reason",
                "order": "generated_at.desc", "limit": str(max(1, min(int(limit), 200)))},
        headers=supabase_service_headers(), timeout=15)
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise RuntimeError("Supabase returned invalid signal history.")
    return rows


def signal_history_label(row):
    reason = str(row.get("last_review_reason") or "").upper()
    status = str(row.get("status") or "UNKNOWN").upper()
    reached = [f"TP{i}" for i in (1, 2, 3) if f"TP{i} HIT" in reason]
    if "SL HIT" in reason or "STOP LOSS" in reason:
        return "SL HIT" + (" — " + ", ".join(reached) + " ALSO REACHED" if reached else "")
    if "TP3 HIT" in reason or "TARGET COMPLETED" in reason:
        return "TP3 HIT — COMPLETED"
    if "REPLACED" in reason:
        return (", ".join(reached) + " HIT — REPLACED; NO FINAL SL/TP3") if reached else "REPLACED — NO FINAL SL/TP3"
    if "STALE SIGNAL" in reason or "ENTRY WINDOW EXPIRED" in reason:
        return "STALE — ENTRY WINDOW EXPIRED; OUTCOME UNVERIFIED"
    if "TP2 HIT" in reason:
        return "TP2 HIT — TRADE CONTINUED"
    if "TP1 HIT" in reason:
        return "TP1 HIT — TRADE CONTINUED"
    if "WIN RECORDED" in reason: return "WIN — MANUALLY RECORDED"
    if "LOSS RECORDED" in reason: return "LOSS — MANUALLY RECORDED"
    if status == "ACTIVE": return "ACTIVE — OUTCOME PENDING"
    if status == "INVALIDATED": return "CLOSED — CHECK REVIEW REASON"
    return status


def supabase_load_latest_active_signal(profile=None, asset="XAU/USD"):
    """Recover newest ACTIVE signal for an asset; optional profile narrows legacy lookups."""
    if not supabase_ready():
        raise RuntimeError("Supabase is required to recover active signal snapshots.")
    if not supabase_service_role_key:
        raise RuntimeError("Supabase service role key is missing from Secrets.")
    response = requests.get(
        f"{supabase_url}/rest/v1/signals",
        params={
            "select": "*",
            "asset": f"eq.{asset}",
            **({"profile": f"eq.{profile}"} if profile else {}),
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
    """Build a LIMIT zone for legacy strategies; Shared H1/M15 strategy uses its selected MARKET/LIMIT entry."""
    if signal.get("strategy_id") in ("XAU_CLASSIC_H1_M15", "AFG_SHARED_H1_M15", "AFG_SHARED_H1_M15_STANDARD_3ENTRY"):
        side = str(signal.get("side", "WAIT")).upper()
        limit_price = float(signal.get("limit_price", signal.get("pullback_ema50", np.nan)))
        market = float(signal.get("market_price", signal["price"]))
        atr_value = float(signal.get("atr_m15", signal.get("atr", np.nan)))
        valid = bool(side in ("BUY", "SELL") and np.isfinite(limit_price) and
                     np.isfinite(atr_value) and atr_value > 0 and
                     ((side == "BUY" and limit_price < market) or
                      (side == "SELL" and limit_price > market)))
        if valid:
            direction = 1 if side == "BUY" else -1
            risk = 2.0 * atr_value
            stop = limit_price - direction * risk
            targets = [limit_price + direction * risk * multiple for multiple in (1.0, 1.5, 2.5)]
            return {"signal_key":signal_key,"limit_available":True,
                    "entry_low":limit_price,"entry_high":limit_price,"entry_mid":limit_price,
                    "stop_loss":stop,"tp1":targets[0],"tp2":targets[1],"tp3":targets[2],
                    "created_at":created_at or datetime.now(timezone.utc).isoformat()}
        market_risk = 2.0 * atr_value
        direction = 1 if side == "BUY" else -1
        stop = market - direction * market_risk
        targets = [market + direction * market_risk * multiple for multiple in (1.0, 1.5, 2.5)]
        return {"signal_key":signal_key,"limit_available":False,
                "entry_low":market,"entry_high":market,"entry_mid":market,
                "stop_loss":stop,"tp1":targets[0],"tp2":targets[1],"tp3":targets[2],
                "created_at":created_at or datetime.now(timezone.utc).isoformat()}
    market = float(signal["price"])
    atr_value = float(signal["atr"])
    side = signal["side"]
    profile = signal.get("profile", "Unified")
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
        if not np.isfinite(risk_distance) or risk_distance <= 0:
            available = False
            row["limit_available"] = False
        else:
            limit_tps = adaptive_targets(midpoint, structural_sl, direction, atr_value,
                                         signal.get("target_levels", ()), profile,
                                         signal.get("trend_label", "H1"))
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


def trade_progress_event(active_row, candles):
    """Track TP1/TP2 milestones and terminal SL/TP3 on completed post-entry candles.

    When SL and a target occur in the same OHLC candle, SL wins conservatively
    because candle data cannot prove which price was reached first.
    """
    try:
        direction = str(active_row.get("direction", "")).upper()
        opened = active_row.get("trade_opened_at") or active_row.get("generated_at")
        later = closed_candles_after(candles, opened)
        if later.empty or direction not in ("BUY", "SELL"):
            return [], None
        sl = float(active_row["stop_loss"])
        targets = [float(active_row[k]) for k in ("tp1", "tp2", "tp3")]
        reached = []
        for ts, candle in later.iterrows():
            lo, hi = float(candle["low"]), float(candle["high"])
            sl_hit = lo <= sl if direction == "BUY" else hi >= sl
            if sl_hit:
                return reached, {"status": "INVALIDATED", "reason": "SL HIT — SIGNAL CLOSED; OUTCOME RECORDED", "time": pd.Timestamp(ts).isoformat()}
            for index, target in enumerate(targets, start=1):
                hit = hi >= target if direction == "BUY" else lo <= target
                token = f"TP{index} HIT"
                if hit and token not in reached:
                    reached.append(token)
                if index == 3 and token in reached:
                    return reached, {"status": "INVALIDATED", "reason": "TP3 HIT — TARGET COMPLETED; OUTCOME RECORDED", "time": pd.Timestamp(ts).isoformat()}
        return reached, None
    except (KeyError, TypeError, ValueError, IndexError):
        return [], None


def _saved_target_milestones(active_row):
    reason = str(active_row.get("last_review_reason") or "").upper()
    return [f"TP{i} HIT" for i in (1, 2) if f"TP{i} HIT" in reason]


def _compose_signal_review(milestones, suffix=None):
    parts = list(milestones)
    if suffix:
        parts.append(suffix)
    return "; ".join(parts) if parts else (suffix or "TRADE OPEN — OUTCOME PENDING")

def profile_validity_minutes(profile, session="Asia"):
    """Real pending-entry activation window, selected from the signal session."""
    return session_validity_minutes(session)


def manage_active_signal(active_row, candles, now_utc, live_quote=None, candidate_signal=None, h1_candles=None):
    """Persist target milestones and terminal results before replacing an old signal."""
    entry_type = str(active_row.get("entry_type", "MARKET")).upper()
    opened_at = active_row.get("trade_opened_at")

    # Activate MARKET immediately; LIMIT only after its zone is actually touched.
    if not opened_at and entry_type == "MARKET":
        active_row = supabase_mark_trade_open(active_row["signal_key"], active_row["generated_at"])
        opened_at = active_row.get("trade_opened_at") or active_row["generated_at"]
    if not opened_at and entry_type == "LIMIT":
        # Retire pre-update pending snapshots: old rows may carry the former 1:2.5
        # target, duplicate TP prices, "Not filtered" session, or a far-future expiry.
        # They must not remain live under the new 1.0R/1.5R/2.5R + session TTL rules.
        try:
            _legacy_entry = float(active_row.get("entry_price"))
            _legacy_sl = float(active_row.get("stop_loss"))
            _legacy_risk = abs(_legacy_entry - _legacy_sl)
            _legacy_targets = [float(active_row.get(k)) for k in ("tp1", "tp2", "tp3")]
            _legacy_rrs = [abs(v - _legacy_entry) / _legacy_risk for v in _legacy_targets] if _legacy_risk > 0 else []
            _target_ok = len(_legacy_rrs) == 3 and all(
                abs(a - b) <= 0.03 for a, b in zip(_legacy_rrs, (1.0, 1.5, 2.5))
            )
            _session_name = str(active_row.get("session") or "").strip()
            _session_ok = _session_name in ("Asia", "London", "New York", "London–New York Overlap")
            _generated = pd.Timestamp(active_row.get("generated_at"))
            _generated = _generated.tz_localize("UTC") if _generated.tzinfo is None else _generated.tz_convert("UTC")
            _ttl = session_validity_minutes(_session_name if _session_ok else market_session(_generated)[0])
            _stored_expiry = pd.Timestamp(active_row.get("expires_at"))
            _stored_expiry = _stored_expiry.tz_localize("UTC") if _stored_expiry.tzinfo is None else _stored_expiry.tz_convert("UTC")
            _expiry_ok = 0 <= (_stored_expiry - _generated).total_seconds() <= (_ttl + 2) * 60
            if not (_target_ok and _session_ok and _expiry_ok):
                _closed = pd.Timestamp(now_utc).tz_convert("UTC").isoformat()
                supabase_update_signal(active_row["signal_key"], {
                    "status": "INVALIDATED", "closed_at": _closed,
                    "last_review_at": _closed,
                    "last_review_reason": "LEGACY PENDING LIMIT INVALIDATED — UPDATED SESSION AND 1.0R/1.5R/2.5R RULES REQUIRE A NEW SIGNAL",
                })
                return None, {"state": "LEGACY_PENDING_INVALIDATED"}
        except Exception as _legacy_exc:
            # Do not silently keep an un-verifiable legacy order active.
            _closed = pd.Timestamp(now_utc).tz_convert("UTC").isoformat()
            supabase_update_signal(active_row["signal_key"], {
                "status": "INVALIDATED", "closed_at": _closed,
                "last_review_at": _closed,
                "last_review_reason": "LEGACY PENDING LIMIT INVALIDATED — SNAPSHOT COULD NOT BE VERIFIED",
            })
            return None, {"state": "LEGACY_PENDING_INVALIDATED", "error": str(_legacy_exc)}
        # A pending entry must activate within its session-specific real-time window.
        try:
            expiry = pd.Timestamp(active_row.get("expires_at"))
            expiry = expiry.tz_localize("UTC") if expiry.tzinfo is None else expiry.tz_convert("UTC")
            touched_before_deadline = False
            try:
                prior_touch = find_limit_entry_touch(active_row, candles)
                if prior_touch:
                    touch_stamp = pd.Timestamp(prior_touch)
                    touch_stamp = touch_stamp.tz_localize("UTC") if touch_stamp.tzinfo is None else touch_stamp.tz_convert("UTC")
                    touched_before_deadline = touch_stamp <= expiry
            except Exception:
                touched_before_deadline = False
            if pd.Timestamp(now_utc).tz_convert("UTC") >= expiry and not touched_before_deadline:
                close_at = pd.Timestamp(now_utc).isoformat()
                supabase_update_signal(active_row["signal_key"], {
                    "status":"INVALIDATED", "closed_at":close_at,
                    "last_review_at":close_at,
                    "last_review_reason":"PENDING LIMIT EXPIRED — NOT ACTIVATED WITHIN SESSION WINDOW",
                })
                return None, {"state":"PENDING_LIMIT_EXPIRED"}
        except Exception as expiry_exc:
            if not active_row.get("expires_at"):
                raise RuntimeError("Pending LIMIT has no persisted expiry timestamp; refusing unsafe continuation.") from expiry_exc
        # Pending XAU LIMIT is cancelled if a completed H1 candle closes across H1 EMA50.
        if active_row.get("strategy_id") in ("XAU_CLASSIC_H1_M15", "AFG_SHARED_H1_M15", "AFG_SHARED_H1_M15_STANDARD_3ENTRY") or active_row.get("asset") == "XAU/USD":
            try:
                h1_data = add_shared_indicators(h1_candles) if h1_candles is not None else None
                h1_last = h1_data.iloc[-2] if h1_data is not None and len(h1_data) >= 3 else None
                pending_side = str(active_row.get("direction", "")).upper()
                h1_cancel = bool(h1_last is not None and (
                    (pending_side == "BUY" and float(h1_last.close) < float(h1_last.ema50)) or
                    (pending_side == "SELL" and float(h1_last.close) > float(h1_last.ema50))))
                if h1_cancel:
                    close_at = pd.Timestamp(h1_data.index[-2]).isoformat()
                    supabase_update_signal(active_row["signal_key"], {
                        "status":"INVALIDATED", "closed_at":close_at,
                        "last_review_at":now_utc.isoformat(),
                        "last_review_reason":"PENDING LIMIT CANCELLED — H1 CLOSED ACROSS H1 EMA50",
                    })
                    return None, {"state":"H1_EMA50_LIMIT_CANCELLED"}
            except Exception:
                pass
            # Recalculate a pending LIMIT once per newly completed M15 candle.
            try:
                m15_data = add_shared_indicators(candles)
                m15_last = m15_data.iloc[-2] if len(m15_data) >= 3 else None
                if m15_last is not None:
                    candle_stamp = pd.Timestamp(m15_data.index[-2]).isoformat()
                    marker = f"LIMIT EMA50 REPRICED: {candle_stamp}"
                    prior_reason = str(active_row.get("last_review_reason") or "")
                    new_limit = float(m15_last.ema50)
                    current_market = float(m15_last.close)
                    side = str(active_row.get("direction", "")).upper()
                    valid_side = (side == "BUY" and new_limit < current_market) or (side == "SELL" and new_limit > current_market)
                    if marker not in prior_reason and valid_side:
                        direction = 1 if side == "BUY" else -1
                        risk = 2.0 * float(m15_last.atr)
                        new_sl = new_limit - direction * risk
                        new_tps = [new_limit + direction * risk * multiple for multiple in (1.0, 1.5, 2.5)]
                        patch = {"entry_price":new_limit,"zone_low":new_limit,"zone_high":new_limit,
                                 "stop_loss":new_sl,"tp1":new_tps[0],"tp2":new_tps[1],"tp3":new_tps[2],
                                 "last_review_at":now_utc.isoformat(),"last_review_reason":marker}
                        response = requests.patch(
                            f"{supabase_url}/rest/v1/signals",
                            params={"signal_key":f"eq.{active_row['signal_key']}","status":"eq.ACTIVE"},
                            json=patch, headers=supabase_service_headers(), timeout=15)
                        response.raise_for_status()
                        active_row.update(patch)
            except Exception:
                pass
        touch_time = find_limit_entry_touch(active_row, candles)
        if touch_time:
            if limit_entry_candle_stop_hit(active_row, candles, touch_time):
                supabase_update_signal(active_row["signal_key"], {
                    "status": "INVALIDATED", "closed_at": touch_time,
                    "last_review_at": now_utc.isoformat(),
                    "last_review_reason": "SL HIT ON LIMIT ENTRY CANDLE — CONSERVATIVE CLOSE; OUTCOME RECORDED",
                })
                return None, {"state": "STOPPED_ON_ENTRY_CANDLE"}
            active_row = supabase_mark_trade_open(active_row["signal_key"], touch_time)
            opened_at = active_row.get("trade_opened_at") or touch_time

    milestones = _saved_target_milestones(active_row)
    if opened_at:
        newly_reached, candle_terminal = trade_progress_event(active_row, candles)
        milestones = list(dict.fromkeys(milestones + newly_reached))

        # A completed-candle terminal result is authoritative and is checked
        # before replacement, so a new signal cannot erase the old outcome.
        if candle_terminal:
            terminal_token = "TP3 HIT" if "TP3" in candle_terminal["reason"] else "SL HIT"
            reason = _compose_signal_review(milestones, terminal_token if terminal_token not in milestones else "")
            supabase_update_signal(active_row["signal_key"], {
                "status": "INVALIDATED", "closed_at": candle_terminal["time"],
                "last_review_at": now_utc.isoformat(),
                "last_review_reason": reason + "; OUTCOME RECORDED",
            })
            candle_terminal["previous_direction"] = str(active_row.get("direction", "")).upper()
            return None, candle_terminal

        # Current quote can confirm a live SL between completed candles.
        try:
            quote = float(live_quote) if live_quote is not None else np.nan
            stop = float(active_row["stop_loss"])
            side = str(active_row.get("direction", "")).upper()
            live_sl_hit = np.isfinite(quote) and (quote <= stop if side == "BUY" else quote >= stop)
        except (TypeError, ValueError, KeyError):
            live_sl_hit = False
        if live_sl_hit:
            reason = _compose_signal_review(milestones, "SL HIT") + "; LIVE QUOTE CROSSED STOP LOSS; OUTCOME RECORDED"
            supabase_update_signal(active_row["signal_key"], {
                "status": "INVALIDATED", "closed_at": now_utc.isoformat(),
                "last_review_at": now_utc.isoformat(), "last_review_reason": reason,
            })
            return None, {"state": "LIVE_STOP_LOSS_HIT", "reason": reason,
                        "previous_direction": str(active_row.get("direction", "")).upper()}

        # Trend exit is evaluated after SL/TP checks: completed-candle EMA50 exit
        # closes any trade that has not already hit its fixed 1.0R / 1.5R / 2.5R targets or SL.
        if active_row.get("strategy_id") in ("XAU_CLASSIC_H1_M15", "AFG_SHARED_H1_M15", "AFG_SHARED_H1_M15_STANDARD_3ENTRY") or active_row.get("asset") == "XAU/USD":
            try:
                m15_data = add_shared_indicators(candles)
                m15_last = m15_data.iloc[-2] if len(m15_data) >= 3 else None
                active_side = str(active_row.get("direction", "")).upper()
                crossed = bool(m15_last is not None and (
                    (active_side == "BUY" and float(m15_last.close) < float(m15_last.ema50)) or
                    (active_side == "SELL" and float(m15_last.close) > float(m15_last.ema50))))
                if crossed:
                    close_at = pd.Timestamp(m15_data.index[-2]).isoformat()
                    reason = _compose_signal_review(milestones, "EXIT — COMPLETED M15 CANDLE CLOSED ACROSS M15 EMA50")
                    supabase_update_signal(active_row["signal_key"], {
                        "status":"INVALIDATED", "closed_at":close_at,
                        "last_review_at":now_utc.isoformat(), "last_review_reason":reason,
                    })
                    return None, {"state":"M15_EMA50_EXIT", "reason":reason}
            except Exception:
                pass

        # Persist newly reached partial targets even while the trade remains open.
        old_milestones = _saved_target_milestones(active_row)
        if milestones != old_milestones:
            supabase_update_signal(active_row["signal_key"], {
                "last_review_at": now_utc.isoformat(),
                "last_review_reason": _compose_signal_review(milestones, "TRADE OPEN — OUTCOME PENDING"),
            })
            active_row["last_review_reason"] = _compose_signal_review(milestones, "TRADE OPEN — OUTCOME PENDING")

    # Do not expire an active trend signal by age. Keep it active until SL, TP3,
    # or a valid opposite-direction Rule-Based Trend setup is confirmed.

    # Only after checking the old trade's candle history/results may a newer
    # valid setup replace it. Preserve reached TP milestones in the close reason.
    if isinstance(candidate_signal, dict):
        candidate_side = str(candidate_signal.get("side", "WAIT")).upper()
        candidate_market_open = bool(candidate_signal.get("market_open", True))
        active_side = str(active_row.get("direction", "")).upper()
        try:
            candidate_candle = pd.Timestamp(candidate_signal.get("candle_time"))
            active_candle = pd.Timestamp(active_row.get("candle_time"))
            candidate_candle = candidate_candle.tz_localize("UTC") if candidate_candle.tzinfo is None else candidate_candle.tz_convert("UTC")
            active_candle = active_candle.tz_localize("UTC") if active_candle.tzinfo is None else active_candle.tz_convert("UTC")
            is_new_setup = candidate_candle > active_candle
        except Exception:
            is_new_setup = False
        # Same-direction candles are continuation, not replacement. Keep the
        # original signal snapshot active until SL/TP3, or a genuinely valid
        # opposite-direction setup appears. This prevents 1-minute rescans
        # from repeatedly replacing an unchanged BUY/SELL trade.
        if candidate_side in ("BUY", "SELL") and candidate_market_open and candidate_side != active_side:
            replacement_reason = _compose_signal_review(
                milestones, f"REPLACED BY NEW VALID {candidate_side} SETUP — NO TERMINAL SL/TP3 BEFORE REPLACEMENT"
            )
            supabase_update_signal(active_row["signal_key"], {
                "status": "INVALIDATED", "closed_at": now_utc.isoformat(),
                "last_review_at": now_utc.isoformat(), "last_review_reason": replacement_reason,
            })
            return None, {"state": "REPLACED_BY_NEW_VALID_SETUP", "reason": replacement_reason,
                        "previous_direction": active_side, "new_direction": candidate_side}

    return (active_row, {"state": "OPEN"}) if opened_at else (active_row, {"state": "PENDING_LIMIT"})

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
    signal["rr"] = format_rr(signal["target_rrs"][2])
    # Historical checklist must come from the same database snapshot as the
    # original entry. Never leave the current candle evaluation attached to an
    # older persisted signal. Legacy rows without strategy_checks are explicitly
    # marked unavailable rather than displaying today's checks as historical.
    _saved_checks = snapshot.get("strategy_checks")
    if isinstance(_saved_checks, dict) and _saved_checks:
        signal["checks"] = {str(k): bool(v) for k, v in _saved_checks.items()}
        signal["checks_snapshot_available"] = True
    else:
        signal["checks"] = {}
        signal["checks_snapshot_available"] = False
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
    # The existing SQL RPC may use an explicit INSERT column list. Persist the
    # JSONB checklist through REST after the RPC so both site and scanner use
    # the same schema without silently dropping the historical validation.
    _checks = snapshot.get("strategy_checks") or {}
    _checks_response = requests.patch(
        f"{supabase_url}/rest/v1/signals",
        params={"signal_key": f"eq.{snapshot['signal_key']}"},
        json={"strategy_checks": _checks},
        headers=supabase_service_headers("return=representation"), timeout=15,
    )
    _checks_response.raise_for_status()
    _checks_rows = _checks_response.json()
    if not isinstance(_checks_rows, list) or not _checks_rows:
        raise RuntimeError("Supabase did not confirm saving the signal's historical rule checklist.")
    saved = _checks_rows[0]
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
    """Claim one signal_key atomically; retry only confirmed FAILED deliveries.

    SENT/PENDING/UNKNOWN rows are never resent. UNKNOWN means Telegram may have
    accepted the message, so retrying could create a duplicate.
    """
    if not supabase_ready() or not supabase_service_role_key:
        return False, "Supabase service-role credential unavailable; safe Telegram delivery is blocked."
    if not signal_key:
        return False, "Missing persisted signal key; Telegram delivery is blocked."
    # A signal without its persisted database number must never be announced.
    import re
    number_match = re.search(r"(?m)^Signal Number: #([0-9]+)\s*$", str(message))
    if not number_match:
        return False, "Missing persisted signal number; Telegram delivery is blocked."
    base = f"{supabase_url}/rest/v1/telegram_outbox"
    now = datetime.now(timezone.utc).isoformat()
    try:
        ins = requests.post(
            base,
            params={"on_conflict": "signal_key"},
            json={"signal_key": signal_key, "status": "PENDING",
                  "message_payload": {"text": message},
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
            # A definite Telegram rejection is safe to retry. Claim FAILED with
            # one conditional UPDATE so the website and scanner cannot both win.
            retry = requests.patch(
                base,
                params={"signal_key": f"eq.{signal_key}", "status": "eq.FAILED"},
                json={"status": "PENDING", "error_message": None,
                      "telegram_message_id": None, "sent_at": None,
                      "updated_at": now},
                headers=supabase_service_headers("return=representation"),
                timeout=15,
            )
            if not retry.ok:
                raise RuntimeError(
                    f"Supabase failed-delivery claim failed ({retry.status_code}): "
                    f"{retry.text[:1000]}"
                )
            claimed = retry.json()
            if not isinstance(claimed, list) or not claimed:
                return False, "This signal is already SENT, PENDING, or UNKNOWN; duplicate send prevented."
    except Exception as exc:
        return False, f"Telegram outbox claim failed; message was not sent: {exc}"

    try:
        ok, result = send_telegram(message)
        values = {
            "status": "SENT" if ok else "FAILED",
            "error_message": None if ok else str(result),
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
                "error_message": "Telegram timeout; delivery ambiguous; automatic retry blocked.",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
        except Exception:
            pass
        return False, "UNKNOWN: Telegram timeout; automatic resend blocked to prevent duplicates."
    except Exception as exc:
        try:
            supabase_update_outbox(signal_key, {
                "status": "UNKNOWN", "error_message": str(exc),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
        except Exception:
            pass
        return False, f"UNKNOWN: {exc}"

def choose_entry_plan(signal, limit_candidate):
    """Shared H1/M15 strategy uses its selected MARKET/LIMIT entry; legacy strategies may use validated LIMIT zones."""
    market_price = float(signal["price"])
    if signal.get("strategy_id") in ("XAU_CLASSIC_H1_M15", "AFG_SHARED_H1_M15", "AFG_SHARED_H1_M15_STANDARD_3ENTRY"):
        market_price = float(signal.get("market_price", signal["price"]))
        if limit_candidate and limit_candidate.get("limit_available"):
            price = float(limit_candidate["entry_mid"])
            distance_atr = abs(market_price - price) / max(float(signal.get("atr_m15", signal.get("atr", 1.0))), 1e-9)
            if distance_atr <= 2.25:
                return {"entry_type":"LIMIT","entry_price":price,"zone_low":price,"zone_high":price,
                        "stop_loss":float(limit_candidate["stop_loss"]),
                        "tps":[float(limit_candidate[k]) for k in ("tp1","tp2","tp3")]}
        return {"entry_type":"MARKET","entry_price":market_price,"zone_low":market_price,"zone_high":market_price,
                "stop_loss":float(signal["sl"]),"tps":[float(v) for v in signal["tps"]]}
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

    Include publication time in the key so each genuinely new strategy setup
    can receive a new signal number without duplicating the same setup.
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
        "entry_timeframe": str(signal.get("entry_label", "—")),
        "trend_timeframe": str(signal.get("trend_label", "—")),
        "candle_time": pd.Timestamp(signal["candle_time"]).isoformat(),
        # Immutable rule results evaluated for this exact signal/candle.
        "strategy_checks": {str(k): bool(v) for k, v in (signal.get("checks") or {}).items()},
        "generated_at": now.isoformat(),
        # Persist the session-specific deadline used to expire an unactivated LIMIT entry.
        "expires_at": (now + timedelta(minutes=profile_validity_minutes(profile, signal.get("session")))).isoformat(),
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
    signal["checks_snapshot_available"] = bool(snapshot.get("strategy_checks"))
    signal["signal_number"] = saved.get("signal_number")
    signal["entry_type"] = saved.get("entry_type", selected["entry_type"])
    signal["entry_price"] = float(saved["entry_price"])
    signal["entry_low"] = float(saved["zone_low"]) if saved.get("zone_low") is not None else np.nan
    signal["entry_high"] = float(saved["zone_high"]) if saved.get("zone_high") is not None else np.nan
    signal["price"] = signal["entry_price"]
    signal["sl"] = float(saved["stop_loss"])
    signal["tps"] = [float(saved["tp1"]), float(saved["tp2"]), float(saved["tp3"])]
    signal["target_rrs"] = calculate_target_rrs(signal["price"], signal["sl"], signal["tps"])
    signal["rr"] = format_rr(signal["target_rrs"][2])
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

def direction_summary(signal):
    directions = signal.get("direction_timeframes") or {}
    if directions:
        parts = []
        for timeframe, direction in directions.items():
            label = "BULLISH" if direction == "BUY" else "BEARISH" if direction == "SELL" else "NEUTRAL"
            parts.append(f"{timeframe} {label}")
        return " | ".join(parts)
    return f"{signal.get('trend_label', 'Trend')} {signal.get('trend_direction', '—')}"


def telegram_signal_message(signal, entry_type, entry, sl, tps, note=""):
    side = signal["side"]
    label = "MARKET ENTRY" if entry_type == "MARKET" else "LIMIT ENTRY"
    profile = str(signal.get("profile", "Unified"))
    profile_label = "UNIFIED"
    signal_number = signal.get("signal_number")
    risk_distance = abs(float(entry) - float(sl))
    rr_parts = [f"TP{i+1} 1:{abs(float(tps[i])-float(entry))/risk_distance:.2f}" for i in range(3)] if risk_distance > 0 else [f"TP{i+1} —" for i in range(3)]
    return (
        f"🇦🇫 AFG GOLD — {label}\n"
        f"Signal Number: #{signal_number if signal_number is not None else 'MISSING'}\n"
        f"Trading Style: {profile_label}\n"
        f"Setup Type: {'TREND' if side in ('BUY', 'SELL') else 'WAIT'}\n"
        f"Symbol: XAU/USD\nDirection: {side}\n"
        f"Entry: {fmt(entry)}\nStop Loss: {fmt(sl)}\n"
        f"TP1: {fmt(tps[0])}\nTP2: {fmt(tps[1])}\nTP3: {fmt(tps[2])}\n"
        f"Score: {signal['score']}/100 | Grade: {signal['grade']}\n"
        f"Session: {signal['session']} | R:R: {' | '.join(rr_parts)}\n"
        f"Direction trend ({signal.get('direction_label', signal.get('trend_label', '—'))}): {direction_summary(signal)}\n"
        f"Trend Timeframe: {signal.get('trend_label', '—')}\n"
        f"Entry Confirmation: {signal.get('entry_label', '—')}\n"
        f"Signal remains active until a new valid strategy setup replaces it.\n"
        f"{note}\nNot financial advice. Verify price and risk before trading."
    )

st.sidebar.markdown("## 🟡 AFG GOLD")
st.sidebar.caption("MARKET DATA & STRATEGY SETTINGS")
api_key = api_key_secret or st.sidebar.text_input("Twelve Data API Key", type="password", help="برای ماندگاری، کلید را در Streamlit Cloud → Settings → Secrets ذخیره کن.")
if api_key_secret:
    st.sidebar.success("Twelve Data API key loaded from Secrets")
st.sidebar.markdown("### STRATEGY SETTINGS")
# One unified signal stream is used for each asset.
profile = "Unified"  # one unified strategy stream per asset
# ADX and RSI are displayed as diagnostics only; neither is a mandatory signal gate.
min_score = 40
min_adx = 20
st.sidebar.caption("Trading profile: UNIFIED — H1 trend setup with M15 entry confirmation.")
st.sidebar.caption("Minimum signal score: 40/100. Every mandatory Rule-Based Trend condition must also pass; otherwise WAIT.")
use_session = st.sidebar.checkbox(
    "All sessions enabled (Asia, London, New York & Overlap)",
    value=False,
    disabled=True,
)
valid_minutes = profile_validity_minutes(profile, market_session(datetime.now(timezone.utc))[0])
st.sidebar.caption("Only H1 trend setup is eligible. M15 is used only to confirm entry; it never generates an independent signal. H4 is disabled.")
st.sidebar.caption("One Rule-Based Trend strategy only. Score must be at least 40/100 AND every mandatory condition must pass; otherwise WAIT.")
st.sidebar.caption("Duplicate protection uses the saved signal identity; repeated price refreshes do not create duplicate alerts.")
st.sidebar.caption("ONE STRATEGY ONLY: Rule-Based Trend Following. RSI/MACD are display-only diagnostics; they never gate or score signals.")
st.sidebar.caption(f"H1 trend scan with M15 confirmation · minimum score {min_score}/100.")
st.sidebar.caption("Entry type is selected from valid structure; no forced MARKET/LIMIT quota.")
st.sidebar.caption("MARKET uses the latest Twelve Data quote. LIMIT uses a confirmed support/resistance zone.")
st.sidebar.caption("TP levels: TP1 = 1.0R  ·  TP2 = 1.5R  ·  TP3 = 2.5R (Final R:R = 1:2.5)")
st.sidebar.caption("Shared XAU/BTC H1/M15: EMA50/EMA200 trend, Pullback/Breakout/Momentum entries, SL = 2.0 × M15 ATR(14), TP = 1.0R / 1.5R / 2.5R (final R:R 1:2.5).")
refresh = st.sidebar.button("↻ RELOAD DASHBOARD", use_container_width=True)
if refresh:
    # Rerun the UI without forcing six immediate API requests.
    st.rerun()

# Market/lifecycle checks run every minute while the dashboard is open.
# Candle data remains cached; new signals are published only on valid strategy setups.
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

st.sidebar.caption("Signal lifecycle: every 1 minute · selected timeframe is saved with each signal · older signals move to history as STALE")
_last_check_label = st.session_state.get("_afg_market_check_label")
if _last_check_label:
    st.sidebar.caption(f"Last market check (Kabul): {_last_check_label}")

# ----------------------- header -----------------------------

st.markdown("<div style='font-size:30px;font-weight:900;color:#eee2ff'>🟡 AFG GOLD</div>", unsafe_allow_html=True)
st.markdown("<div class='small-muted'>RULE-BASED TREND FOLLOWING · XAU/USD + BTC/USD</div>", unsafe_allow_html=True)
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
        signal = evaluate_best_rule_based_candidate(api_key, "XAU/USD", min_score, use_session)
        profile = signal["profile"]
        min_adx = 20
        _xau_frames = signal.pop("_available_frames", {})
        entry_data, trend_data, tf_config = signal.pop("_entry_data"), signal.pop("_trend_data"), signal.pop("_tf_config")
        confirmation_data = None  # No separate confirmation request; selected TF frames are already loaded.
        entry_tf, trend_tf = tf_config["entry_interval"], tf_config["trend_interval"]
        entry_label, trend_label = tf_config["entry_label"], tf_config["trend_label"]
        # Keep the most recent successful real candles in this browser session.
        # If Twelve Data throttles a later rerun, the app can still render the
        # last verified market analysis and recover its immutable Supabase signal.
        st.session_state["_afg_last_good_candles"] = {
            "profile": profile,
            "entry": entry_data,
            "trend": trend_data,
            "confirmation": confirmation_data,
            "timeframes": (entry_tf, trend_tf, entry_label, trend_label),
        }
        live_quote, live_quote_time = None, None
        if (signal["side"] in ("BUY", "SELL")
                or st.session_state.get("active_signal_key")):
            try:
                live_quote, live_quote_time = get_live_quote(api_key, "XAU/USD")
            except Exception as quote_exc:
                st.warning(f"Live quote unavailable for immediate SL monitoring: {html.escape(str(quote_exc))}")
        if signal["side"] in ("BUY", "SELL") and live_quote is not None:
            try:
                signal = apply_live_quote_to_signal(signal, live_quote, live_quote_time, entry_data)
                if not has_meaningful_non_scalping_capacity(signal, signal.get("_available_frames")):
                    raise ValueError("Live entry no longer offers sufficient non-scalping movement capacity.")
            except ValueError as risk_exc:
                # A structural-stop validation failure is a strategy WAIT, not a Twelve Data outage.
                signal["side"] = "WAIT"
                signal["score"] = 0
                signal["grade"] = "—"
                signal["risk_label"] = "NO TRADE"
                signal["sl"] = np.nan
                signal["tps"] = [np.nan, np.nan, np.nan]
                signal["rr"] = "—"
                signal["reason"] = f"WAIT — NO VALID STRUCTURAL SL AT LIVE ENTRY: {risk_exc}"
                signal["checks"] = dict(signal.get("checks") or {})
                signal["checks"]["Valid structural SL at live entry"] = False
                st.warning(f"Setup skipped: {html.escape(str(risk_exc))}")
        elif signal["side"] in ("BUY", "SELL") and live_quote is None:
            signal["side"] = "WAIT"
            signal["score"] = 0
            signal["grade"] = "—"
            signal["risk_label"] = "NO TRADE"
            signal["sl"] = np.nan
            signal["tps"] = [np.nan, np.nan, np.nan]
            signal["rr"] = "—"
            signal["reason"] = "SIGNAL BLOCKED — FRESH LIVE QUOTE UNAVAILABLE"
            signal["checks"] = dict(signal.get("checks") or {})
            signal["checks"]["Fresh live quote available"] = False
        m15 = entry_data  # M15 is the entry-confirmation timeframe.
except Exception as exc:
    last_good = st.session_state.get("_afg_last_good_candles")
    if last_good and last_good.get("profile") == profile:
        entry_data = last_good["entry"]
        trend_data = last_good["trend"]
        confirmation_data = last_good.get("confirmation")
        _, _, entry_label, trend_label = last_good["timeframes"]
        m15 = entry_data
        signal = build_rule_based_trend_signal(
            entry_data, trend_data, min_adx, min_score,
            use_session, profile=profile, asset="XAU/USD",
            entry_label=entry_label, trend_label=trend_label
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

# Evaluate the sole Rule-Based Trend checklist on every scheduled market check.
# No daily quota or fixed signal schedule: publish only when the Rule-Based Trend setup is valid.
_now_for_decision = datetime.now(timezone.utc)
_decision_due = True
st.session_state["_afg_last_decision_review"] = _now_for_decision

# Recover and review the newest persisted signal before considering publication.
# Market closure alone never changes an existing signal snapshot or lifecycle state.
recovered_snapshot = None
if supabase_ready():
    try:
        active_row = supabase_load_latest_active_signal(None, asset="XAU/USD")
        if active_row:
            now_utc = datetime.now(timezone.utc)
            active_profile = str(active_row.get("profile", profile))
            active_entry_label = str(active_row.get("entry_timeframe") or "H1")
            active_entry_data = _xau_frames.get(active_entry_label) if active_entry_label else None
            if (active_entry_data is None and active_profile == profile
                    and entry_label == active_entry_label):
                active_entry_data = entry_data
            if active_entry_data is None:
                raise RuntimeError(
                    f"Lifecycle candles for active XAU {active_profile} "
                    f"({active_entry_label or 'unknown timeframe'}) were not available "
                    "in the current Twelve Data response. No extra API request was made; "
                    "active signal was left unchanged."
                )
            market_is_open_now = bool(signal.get("market_open", False))
            managed_row, lifecycle_state = manage_active_signal(
                active_row, active_entry_data, now_utc, live_quote=live_quote,
                candidate_signal=signal, h1_candles=_xau_frames.get("H1")
            )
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

# Persist one identity per strategy setup. Price changes within an unfinished candle do not
# create duplicates; a changed direction or a newer completed setup candle can.
signature = (signal["side"], pd.Timestamp(signal["candle_time"]).isoformat(), profile)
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
            st.session_state["signal_signature"] = None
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
        signal["signal_number"] = recovered_snapshot.get("signal_number")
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
_active_trade_open = bool((recovered_snapshot and recovered_snapshot.get("trade_opened_at"))
                          or st.session_state.get("signal_trade_opened_at"))
_signal_expiry = st.session_state.get("signal_expires_at", generated + timedelta(minutes=profile_validity_minutes(profile, signal.get("session"))))
_signal_remaining = max(0, int((_signal_expiry - datetime.now(timezone.utc)).total_seconds()))
_countdown_display = ("NO ACTIVE SETUP" if signal["side"] == "WAIT" else "TRADE ACTIVE" if _active_trade_open else f"{_signal_remaining // 60:02d}:{_signal_remaining % 60:02d}" if signal.get("entry_type") == "LIMIT" else "ENTRY READY")
_validity_caption = "LIMIT ACTIVATION DEADLINE · ASIA 30 MIN / OTHER SESSIONS 45 MIN" if not _active_trade_open else "ENTRY ACTIVATED · MANAGED UNTIL EXIT"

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
      ⏳ AI SAYS: {'NO ACTIVE SETUP' if side == 'WAIT' else 'ACTIVE — WAIT FOR SL, TP3 OR TREND REVERSAL' if _active_trade_open else 'WAIT FOR ENTRY ZONE' if signal.get('entry_type') == 'LIMIT' else 'ACTIVE UNTIL SL / TP3 / TREND REVERSAL'}
    </div>
  </div>
  <div style="display:flex;justify-content:space-between;gap:10px;align-items:center;padding:18px 22px;background:#100b1b;border-bottom:1px solid #30243b">
    <div><div style="font-size:28px;color:{accent};font-family:monospace">{_countdown_display}</div>
      <div class="small-muted">{_validity_caption}</div></div>
    <div style="text-align:right"><div class="small-muted">GENERATED</div>
      <div style="font-size:24px;color:#c6a9ec;font-family:monospace">{local_generated}</div>
      <div class="small-muted">{'NO ACTIVE ENTRY' if side == 'WAIT' else 'TRADE ACTIVE · UNTIL SL' if _active_trade_open else ('EXPIRES IN ' + f'{_signal_remaining // 60:02d}:{_signal_remaining % 60:02d}' if signal.get('entry_type') == 'LIMIT' else 'MARKET ENTRY READY')}</div></div>
  </div>
  <div style="padding:18px;text-align:center;background:#100b1b;border-bottom:1px solid #30243b">
    <div class="small-muted">{'NO ACTIVE ENTRY' if side == 'WAIT' else signal.get('entry_type', 'MARKET') + ' ENTRY PRICE'}</div>
    <div style="font-size:23px;color:#c9b1ee;font-family:monospace;margin-top:8px">{'—' if side == 'WAIT' else ((fmt(signal['entry_low']) + ' — ' + fmt(signal['entry_high'])) if signal.get('entry_type') == 'LIMIT' else fmt(signal['price']))}</div>
    <div class="small-muted" style="margin-top:5px">{'No valid setup — waiting for standard conditions' if side == 'WAIT' else ('LIMIT ENTRY ZONE · midpoint ' + fmt(signal['price']) if signal.get('entry_type') == 'LIMIT' else "Twelve Data live quote captured at publication")}</div>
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

# Browser-side countdown uses the exact persisted UTC expiry timestamp and ticks every second.
if side in ("BUY", "SELL") and signal.get("entry_type") == "LIMIT" and not _active_trade_open:
    _expiry_ms = int(_signal_expiry.timestamp() * 1000)
    components.html(f"""
    <div style="background:#100b1b;border:1px solid #6f5a8e;border-radius:12px;padding:10px 14px;text-align:center;color:#c9b1ee;font-family:monospace">
      <div style="font-size:11px;letter-spacing:2px;color:#9a87b8">REAL-TIME LIMIT ACTIVATION COUNTDOWN</div>
      <div id="afg-limit-countdown" style="font-size:26px;font-weight:800;margin-top:4px">--:--</div>
      <div id="afg-limit-countdown-state" style="font-size:10px;color:#a995c6">Asia 30 min · London / New York / Overlap 45 min</div>
    </div>
    <script>
      const deadline = {_expiry_ms};
      const timer = document.getElementById('afg-limit-countdown');
      const state = document.getElementById('afg-limit-countdown-state');
      let interval = null;
      function tickAfgTimer() {{
        const left = Math.max(0, deadline - Date.now());
        const mins = Math.floor(left / 60000);
        const secs = Math.floor((left % 60000) / 1000);
        timer.textContent = String(mins).padStart(2,'0') + ':' + String(secs).padStart(2,'0');
        if (left <= 0) {{ state.textContent = 'EXPIRED · WAITING FOR THE NEXT VALID SETUP'; if (interval) clearInterval(interval); }}
      }}
      tickAfgTimer();
      interval = setInterval(tickAfgTimer, 1000);
    </script>
    """, height=90)


# Show only the entry type stored in the immutable signal snapshot.
if side in ("BUY", "SELL"):
    selected_type = signal.get("entry_type", "MARKET")
    st.markdown("### SELECTED ENTRY")
    st.metric(f"{selected_type} ENTRY", fmt(signal.get("entry_price", signal["price"])))
    if selected_type == "LIMIT":
        st.caption(f"Two-price LIMIT zone: {fmt(signal['entry_low'])} — {fmt(signal['entry_high'])} · Wait for price to enter the zone · Remains active until entry or a new valid setup replaces it")
    else:
        st.caption("Entry price captured from the Twelve Data live quote at publication time")
    st.caption("One entry plan only · No broker order is placed automatically")
    if signal.get("entry_type") == "MARKET" and signal.get("live_quote_time"):
        st.caption(f"Live quote: Twelve Data · received {signal['live_quote_time'].astimezone(ZoneInfo('Asia/Kabul')).strftime('%H:%M:%S')} Kabul time")
    elif signal.get("entry_type") == "LIMIT":
        st.caption("LIMIT price is derived from confirmed candle support/resistance; execution is not broker-confirmed.")

render_directional_zones(signal, "XAU/USD")

# No separate NEWS strategy or signal publisher is present. All BUY/SELL alerts
# originate exclusively from the Rule-Based Trend Following engine.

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

st.markdown("### PERSISTENT SIGNAL HISTORY — XAU/USD & BTC/USD")
st.caption("All saved signals remain visible after refresh and after newer signals are published. ACTIVE means outcome is pending.")
if supabase_ready():
    try:
        _history_rows = supabase_load_recent_signal_history(100)
        _history_view = [{
            "Signal": f"#{r.get('signal_number') or '—'}", "Asset": r.get("asset", "—"),
            "Profile": r.get("profile", "—"), "Direction": r.get("direction", "—"),
            "Entry": r.get("entry_price"), "SL": r.get("stop_loss"),
            "TP1": r.get("tp1"), "TP2": r.get("tp2"), "TP3": r.get("tp3"),
            "Result / Status": signal_history_label(r), "Created (UTC)": r.get("generated_at", "—"),
            "Closed (UTC)": r.get("closed_at") or "—",
            "Last review": r.get("last_review_reason") or "Awaiting outcome"
        } for r in _history_rows]
        if _history_view:
            st.dataframe(pd.DataFrame(_history_view), use_container_width=True, hide_index=True)
        else:
            st.info("No saved signals are available yet.")
    except Exception as _history_exc:
        st.error("Signal history could not be loaded: " + html.escape(str(_history_exc)))
else:
    st.warning("Connect Supabase to preserve signal history across refreshes.")

st.markdown("### MARKET FILTERS")
m1, m2, m3, m4 = st.columns(4)
m1.metric("XAU/USD", fmt(signal["price"]))
m2.metric("TREND TIMEFRAME", signal.get("selected_trend_timeframe") or signal.get("trend_label", "—"))
m3.metric(f"{signal['entry_label']} RSI", f"{signal['rsi']:.1f}")
m4.metric(f"{signal['entry_label']} ATR", fmt(signal["atr"]))
t1, t2 = st.columns(2)
t1.metric("DIRECTION TREND", direction_summary(signal))
t2.metric("RULE-BASED SCORE", f"{signal.get('score', 0)}/100")


with st.expander("Show rule-by-rule signal checklist"):
    if signal.get("checks_snapshot_available") and signal["checks"]:
        st.caption("Historical validation saved when this signal was generated.")
        for name, passed in signal["checks"].items():
            st.write(("✅ " if passed else "❌ ") + name)
    elif signal.get("side") in ("BUY", "SELL"):
        st.warning("Historical validation unavailable for this saved signal. Current market checks are not proof of the original setup.")
    else:
        st.write("No trade: at least one required trend-following condition is not satisfied.")
    st.caption(("Selected setup: H1 trend with M15 confirmation. " if signal.get("side") in ("BUY", "SELL") else "Evaluating H1 with M15 confirmation; no valid setup currently. ") + "Only the Rule-Based Trend checklist determines BUY / SELL / WAIT; scores are not win probabilities.")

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
if profile == "Unified":

    st.markdown("---")
    st.markdown("## ₿ BTC/USD — INDEPENDENT MARKET")
    st.caption("Separate BTC/USD candles, signal key, Supabase snapshot and lifecycle. Bitcoin trades 24/7; Gold market closure does not block BTC.")

    try:
        with st.spinner("Evaluating automatic BTC/USD Rule-Based Trend candidates..."):
            btc_signal = evaluate_best_rule_based_candidate(api_key, "BTC/USD", min_score, use_session)
            _btc_profile = btc_signal["profile"]
            _btc_entry_data = btc_signal.pop("_entry_data")
            _btc_trend_data = btc_signal.pop("_trend_data")
            _btc_tf_config = btc_signal.pop("_tf_config")
            _btc_entry_label, _btc_trend_label = _btc_tf_config["entry_label"], _btc_tf_config["trend_label"]
            _btc_frames = btc_signal.pop("_available_frames", {})
            _btc_confirmation_data = None  # Avoid an unused duplicate H1 API request.
    except Exception as btc_data_exc:
        st.error("BTC/USD data error: " + html.escape(str(btc_data_exc)))
        st.caption("Gold remains independent. Check whether your Twelve Data plan supports BTC/USD.")
        btc_signal = None

    if btc_signal is not None:
        _btc_now = datetime.now(timezone.utc)
        _btc_decision_due = True
        st.session_state["_afg_btc_last_decision_review"] = _btc_now

        _btc_recovered = None
        if supabase_ready():
            try:
                _btc_active_row = supabase_load_latest_active_signal(None, asset="BTC/USD")
                if _btc_active_row:
                    _btc_active_profile = str(_btc_active_row.get("profile", _btc_profile))
                    _btc_active_entry_label = str(_btc_active_row.get("entry_timeframe") or "H1")
                    _btc_management_candles = (
                        _btc_frames.get(_btc_active_entry_label)
                        if _btc_active_entry_label else None
                    )
                    # The selected pair is also a valid fallback only when its entry
                    # timeframe exactly matches the active signal's profile.
                    if (_btc_management_candles is None
                            and _btc_active_profile == _btc_profile
                            and _btc_entry_label == _btc_active_entry_label):
                        _btc_management_candles = _btc_entry_data
                    if _btc_management_candles is None:
                        raise RuntimeError(
                            f"Lifecycle candles for active BTC { _btc_active_profile } "
                            f"({ _btc_active_entry_label or 'unknown timeframe' }) "
                            "were not available in the current Twelve Data response. "
                            "No extra API request was made; active signal was left unchanged."
                        )
                    _btc_managed, _btc_lifecycle_state = manage_active_signal(
                        _btc_active_row, _btc_management_candles, _btc_now,
                        candidate_signal=btc_signal
                    )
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

        # A new BTC signal must use a fresh BTC/USD spot quote, not the last
        # completed H1 candle close. Rebase SL/TP before selecting MARKET/LIMIT.
        if not _btc_recovered and btc_signal["side"] in ("BUY", "SELL"):
            try:
                _btc_live_quote, _btc_live_quote_time = get_live_quote(api_key, "BTC/USD")
                btc_signal = apply_live_quote_to_signal(
                    btc_signal, _btc_live_quote, _btc_live_quote_time, _btc_entry_data
                )
                if not has_meaningful_non_scalping_capacity(btc_signal, btc_signal.get("_available_frames")):
                    raise ValueError("Live entry no longer offers sufficient non-scalping movement capacity.")
                btc_signal["live_quote_source"] = "Twelve Data /price"
            except Exception as _btc_quote_exc:
                st.error("BTC signal blocked: fresh live quote unavailable: " + html.escape(str(_btc_quote_exc)))
                btc_signal["side"] = "WAIT"
                btc_signal["score"] = 0
                btc_signal["grade"] = "—"
                btc_signal["risk_label"] = "NO TRADE"
                btc_signal["sl"] = np.nan
                btc_signal["tps"] = [np.nan, np.nan, np.nan]
                btc_signal["rr"] = "—"
                btc_signal["reason"] = "BTC SIGNAL BLOCKED — FRESH LIVE QUOTE UNAVAILABLE"
                btc_signal["checks"] = dict(btc_signal.get("checks") or {})
                btc_signal["checks"]["Fresh live quote available"] = False

        _btc_valid_minutes = profile_validity_minutes(_btc_profile, btc_signal.get("session", "Asia"))
        _btc_signature = (btc_signal["side"], btc_signal["candle_time"].isoformat(), _btc_profile, "BTC/USD")
        if st.session_state.get("_afg_btc_signal_signature") != _btc_signature:
            st.session_state["_afg_btc_signal_signature"] = _btc_signature
            _btc_persisted = None
            if not _btc_recovered and btc_signal["side"] in ("BUY", "SELL"):
                try:
                    if not supabase_ready():
                        raise RuntimeError("Supabase is required; BTC signal publication is blocked.")
                    _btc_persisted = persist_market_snapshot(
                        btc_signal, _btc_profile, _btc_valid_minutes, asset="BTC/USD"
                    )
                    if not _btc_persisted:
                        raise RuntimeError("BTC snapshot was not confirmed in Supabase.")
                except Exception as _btc_db_exc:
                    st.error("BTC publication blocked: " + html.escape(str(_btc_db_exc)))
                    st.session_state["_afg_btc_signal_signature"] = None
                    btc_signal["side"] = "WAIT"
                    btc_signal["reason"] = "BTC SIGNAL BLOCKED — DATABASE SAVE NOT CONFIRMED"
                    btc_signal["score"] = 0
                    btc_signal["grade"] = "—"
                    btc_signal["risk_label"] = "NO TRADE"
                    btc_signal["checks"] = {}
            if _btc_persisted:
                btc_signal["profile"] = _btc_profile
                btc_signal["valid_minutes"] = _btc_valid_minutes
                st.session_state["_afg_btc_signal_generated_at"] = pd.Timestamp(_btc_persisted["generated_at"]).to_pydatetime()
                st.session_state["_afg_btc_signal_expires_at"] = pd.Timestamp(_btc_persisted["expires_at"]).to_pydatetime()
                st.session_state["_afg_btc_active_signal_key"] = _btc_persisted["signal_key"]
                st.session_state["_afg_btc_trade_opened_at"] = _btc_persisted.get("trade_opened_at")
            elif _btc_recovered:
                btc_signal["signal_number"] = _btc_recovered.get("signal_number")
                st.session_state["_afg_btc_active_signal_key"] = _btc_recovered["signal_key"]
                st.session_state["_afg_btc_trade_opened_at"] = _btc_recovered.get("trade_opened_at")
                st.session_state["_afg_btc_signal_generated_at"] = pd.Timestamp(_btc_recovered["generated_at"]).to_pydatetime()
                st.session_state["_afg_btc_signal_expires_at"] = pd.Timestamp(_btc_recovered["expires_at"]).to_pydatetime()
            else:
                st.session_state["_afg_btc_signal_generated_at"] = datetime.now(timezone.utc)
                st.session_state["_afg_btc_signal_expires_at"] = st.session_state["_afg_btc_signal_generated_at"] + timedelta(minutes=_btc_valid_minutes)
                st.session_state["_afg_btc_active_signal_key"] = None

            _btc_key = st.session_state.get("_afg_btc_active_signal_key")
            if TEST_TELEGRAM_ENABLED and btc_signal["side"] in ("BUY", "SELL") and _btc_key:
                btc_signal["profile"] = _btc_profile
                btc_signal["valid_minutes"] = _btc_valid_minutes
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
        _btc_expires = st.session_state.get("_afg_btc_signal_expires_at", _btc_generated + timedelta(minutes=_btc_valid_minutes))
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
                {'NO ACTIVE SETUP' if btc_signal.get('side') == 'WAIT' else 'TRADE ACTIVE · UNTIL EXIT' if _btc_trade_open else (f'LIMIT EXPIRES IN {_btc_remaining // 60:02d}:{_btc_remaining % 60:02d}' if btc_signal.get('entry_type') == 'LIMIT' else 'MARKET ENTRY READY')}</div>
                </div>""",
                unsafe_allow_html=True,
            )
            st.caption("BTC market: OPEN 24/7 · Signal lifecycle is stored separately from XAU/USD.")
        if btc_signal.get("side") in ("BUY", "SELL") and btc_signal.get("entry_type") == "LIMIT" and not _btc_trade_open:
            _btc_expiry_ms = int(_btc_expires.timestamp() * 1000)
            components.html(f"""
            <div style="background:#100b1b;border:1px solid #6f5a8e;border-radius:10px;padding:8px;text-align:center;color:#c9b1ee;font-family:monospace">
              <div style="font-size:10px;color:#9a87b8">BTC REAL-TIME LIMIT COUNTDOWN</div>
              <div id="afg-btc-countdown" style="font-size:22px;font-weight:800">--:--</div>
            </div>
            <script>
              const deadlineBtc = {_btc_expiry_ms};
              const timerBtc = document.getElementById('afg-btc-countdown');
              let intervalBtc = null;
              function tickBtc() {{ const left=Math.max(0,deadlineBtc-Date.now()); timerBtc.textContent=String(Math.floor(left/60000)).padStart(2,'0')+':'+String(Math.floor((left%60000)/1000)).padStart(2,'0'); if(left<=0 && intervalBtc) clearInterval(intervalBtc); }}
              tickBtc(); intervalBtc=setInterval(tickBtc,1000);
            </script>
            """, height=68)

        with _btc_cols[1]:
            _b1, _b2, _b3 = st.columns(3)
            _b1.metric("BTC/USD LIVE", fmt(btc_signal["price"]))
            _b2.metric(f"{_btc_entry_label} ADX", f"{btc_signal['adx']:.1f}")
            _b3.metric(f"{_btc_entry_label} RSI", f"{btc_signal['rsi']:.1f}")
            st.metric("BTC ATR", fmt(btc_signal["atr"]))
            st.write("**Trend checks**")
            st.write(f"DIRECTION TREND: {direction_summary(btc_signal)}")
            st.write(btc_signal["reason"])
        with st.expander("Recent BTC/USD candles"):
            st.line_chart(_btc_trend_data.tail(120)["close"], height=220)
        render_directional_zones(btc_signal, "BTC/USD")
        with st.expander("BTC rule-by-rule checklist"):
            if btc_signal.get("checks_snapshot_available") and btc_signal["checks"]:
                st.caption("Historical validation saved when this signal was generated.")
                for _btc_rule, _btc_passed in btc_signal["checks"].items():
                    st.write(("✅ " if _btc_passed else "❌ ") + _btc_rule)
            elif btc_signal.get("side") in ("BUY", "SELL"):
                st.warning("Historical validation unavailable for this saved BTC signal. Current market checks are not proof of the original setup.")
            else:
                st.write("No BTC trade: waiting for valid trend conditions.")
        with st.expander("BTC Telegram status"):
            _btc_tg_status = st.session_state.get("_afg_btc_telegram_status")
            if _btc_tg_status:
                st.write(f"BTC signal alert: {'SENT' if _btc_tg_status[0] else 'NOT SENT'} — {_btc_tg_status[1]}")
            if not telegram_token or not telegram_chat_id:
                st.warning("Add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in Streamlit Cloud → Settings → Secrets.")


    st.caption("Educational decision-support tool. Backtest and forward-test before risking capital. Market data availability and API limits depend on your Twelve Data account.")
