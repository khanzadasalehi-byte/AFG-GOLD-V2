import streamlit as st
import pandas as pd
import numpy as np
import requests
import hashlib
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

# ============================================================
# AFG GOLD V2 — NEW SINGLE-FILE STREAMLIT APPLICATION
# XAU/USD | Rule-Based Multi-Timeframe Trend Following
# ============================================================

st.set_page_config(
    page_title="AFG GOLD V2 | XAUUSD",
    page_icon="🟡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp { background:#090611; color:#e6d8fa; }
[data-testid="stSidebar"] { background:#17141e; border-right:1px solid #4b3b5e; }
.block-container { max-width:1150px; padding-top:1.2rem; }
div[data-testid="stMetric"] {
  background:#100b1b; border:1px solid #49345d;
  padding:12px; border-radius:12px;
}
.gold-title { color:#e5bd55; font-size:32px; font-weight:900; }
.small-muted { color:#a28dbb; font-size:11px; letter-spacing:2px; }
</style>
""", unsafe_allow_html=True)

ASSETS = {"XAUUSD": "XAU/USD", "BTCUSD": "BTC/USD"}
ASSET = ASSETS["XAUUSD"]  # Default asset; active asset is selected in the dashboard.
PROFILES = {
    "Scalping": {"validity_minutes": 30, "timeframe": "5min", "min_score": 40, "adx_min": 18},
    "Intraday": {"validity_minutes": 60, "timeframe": "15min", "min_score": 40, "adx_min": 20},
    "Swing": {"validity_minutes": 240, "timeframe": "1h", "min_score": 40, "adx_min": 22},
}
TP_ALLOCATIONS = [50, 30, 20]
TP_R_MULTIPLES = [1.42, 2.24, 3.00]

def get_secret(name):
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""

TWELVE_DATA_API_KEY = get_secret("TWELVE_DATA_API_KEY")
TELEGRAM_BOT_TOKEN = get_secret("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = get_secret("TELEGRAM_CHAT_ID")
SUPABASE_URL = get_secret("SUPABASE_URL").rstrip("/")
SUPABASE_KEY = get_secret("SUPABASE_KEY")

def utc_now():
    return datetime.now(timezone.utc)

def iso_time(value):
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()

def parse_time(value):
    if not value:
        return None
    result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc)

def get_market_session(now=None):
    now = now or utc_now()
    london = now.astimezone(ZoneInfo("Europe/London"))
    new_york = now.astimezone(ZoneInfo("America/New_York"))
    london_active = 8 <= london.hour < 17
    new_york_active = 8 <= new_york.hour < 17
    if london_active and new_york_active:
        return "London–New York Overlap"
    if london_active:
        return "London"
    if new_york_active:
        return "New York"
    # Asia is represented as its own session state, not as Sydney.
    tokyo = now.astimezone(ZoneInfo("Asia/Tokyo"))
    if 8 <= tokyo.hour < 18:
        return "Asia"
    return "Asia"

def gold_market_is_open(now=None):
    """Approximate standard OTC gold schedule; broker holidays may differ."""
    now = now or utc_now()
    ny = now.astimezone(ZoneInfo("America/New_York"))
    weekday = ny.weekday()
    minute = ny.hour * 60 + ny.minute
    if weekday == 5:
        return False
    if weekday == 4 and minute >= 17 * 60:
        return False
    if weekday == 6 and minute < 18 * 60:
        return False
    if 17 * 60 <= minute < 18 * 60:
        return False
    return True

def asset_market_is_open(asset, now=None):
    # BTC/USD trades continuously; gold follows the approximate OTC schedule above.
    return True if asset == ASSETS["BTCUSD"] else gold_market_is_open(now)

# ---------------- Indicators ----------------

def calculate_ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calculate_atr(df, period=14):
    prev = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev).abs(),
        (df["low"] - prev).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()

def calculate_adx(df, period=14):
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0), index=df.index)
    atr = calculate_atr(df, period).replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / denom
    return dx.ewm(alpha=1 / period, adjust=False).mean()

def add_indicators(df):
    data = df.copy()
    for period in (20, 50, 200):
        data[f"ema{period}"] = calculate_ema(data["close"], period)
    data["rsi"] = calculate_rsi(data["close"])
    data["atr"] = calculate_atr(data)
    data["adx"] = calculate_adx(data)
    return data.replace([np.inf, -np.inf], np.nan).dropna().copy()

# ---------------- Twelve Data ----------------

@st.cache_data(ttl=60, show_spinner=False)
def get_candles(api_key, asset, interval, outputsize=500):
    if not api_key:
        raise ValueError("TWELVE_DATA_API_KEY در Streamlit Secrets تنظیم نشده است.")
    response = requests.get(
        "https://api.twelvedata.com/time_series",
        params={
            "symbol": asset, "interval": interval,
            "outputsize": outputsize, "apikey": api_key,
            "format": "JSON", "timezone": "UTC",
        },
        timeout=25,
    )
    response.raise_for_status()
    payload = response.json()
    if "values" not in payload:
        raise ValueError(payload.get("message", "داده بازار دریافت نشد."))
    data = pd.DataFrame(payload["values"])
    for col in ("open", "high", "low", "close"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["datetime"] = pd.to_datetime(data["datetime"], utc=True, errors="coerce")
    data = data.dropna(subset=["datetime", "open", "high", "low", "close"])
    return data.sort_values("datetime").set_index("datetime")

def format_price(value):
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):,.2f}"

def make_signal_key(asset, profile, direction, candle_time):
    raw = f"{asset}|{profile}|{direction}|{candle_time.isoformat()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

# ---------------- Analysis ----------------

def get_trend(data):
    if data is None or len(data) < 205:
        return "NEUTRAL"
    r = data.iloc[-1]
    if r["close"] > r["ema20"] > r["ema50"] > r["ema200"]:
        return "BULLISH"
    if r["close"] < r["ema20"] < r["ema50"] < r["ema200"]:
        return "BEARISH"
    return "NEUTRAL"

def analyze_market_structure(data, lookback=20):
    if data is None or len(data) < lookback * 2:
        return {"direction": "NEUTRAL", "higher_high": False, "higher_low": False,
                "lower_high": False, "lower_low": False}
    recent = data.iloc[-lookback:]
    previous = data.iloc[-lookback * 2:-lookback]
    hh = recent["high"].max() > previous["high"].max()
    hl = recent["low"].min() > previous["low"].min()
    lh = recent["high"].max() < previous["high"].max()
    ll = recent["low"].min() < previous["low"].min()
    direction = "BULLISH" if hh and hl else "BEARISH" if lh and ll else "NEUTRAL"
    return {"direction": direction, "higher_high": bool(hh), "higher_low": bool(hl),
            "lower_high": bool(lh), "lower_low": bool(ll)}

def analyze_advanced_confluences(data, direction):
    """Detect practical price-action confluences using closed OHLC candles only."""
    empty = {"bos": False, "choch": False, "liquidity_sweep": False,
             "fvg": False, "order_block": False, "supply_demand": False,
             "false_breakout": False}
    if data is None or len(data) < 30:
        return empty
    x = data.iloc[:-1].tail(30)
    cur, prev = data.iloc[-1], data.iloc[-2]
    prior = x.iloc[:-3]
    if len(prior) < 10:
        return empty
    swing_high = float(prior["high"].tail(15).max())
    swing_low = float(prior["low"].tail(15).min())
    bullish = direction == "BUY"
    bos = bool(cur["close"] > swing_high if bullish else cur["close"] < swing_low)
    # A character change is a close through the opposite-side recent structure.
    opposite_high = float(prior["high"].tail(8).max())
    opposite_low = float(prior["low"].tail(8).min())
    choch = bool(cur["close"] > opposite_high and prev["close"] <= opposite_high) if bullish else bool(cur["close"] < opposite_low and prev["close"] >= opposite_low)
    liquidity_sweep = bool(cur["low"] < swing_low and cur["close"] > swing_low) if bullish else bool(cur["high"] > swing_high and cur["close"] < swing_high)
    # Three-candle imbalance (FVG), directionally aligned.
    a, c = data.iloc[-3], data.iloc[-1]
    fvg = bool(c["low"] > a["high"]) if bullish else bool(c["high"] < a["low"])
    # Last opposing candle before current directional displacement.
    recent = data.iloc[-6:-1]
    opposing = recent[recent["close"] < recent["open"]] if bullish else recent[recent["close"] > recent["open"]]
    order_block = bool(not opposing.empty and abs(float(cur["close"])-float(cur["open"])) >= float(cur["atr"])*0.5)
    # Demand/supply proximity: recent swing zone within 0.6 ATR of price.
    atr_value = float(cur["atr"]) if np.isfinite(cur["atr"]) else 0.0
    supply_demand = bool(atr_value > 0 and (abs(float(cur["close"])-swing_low) <= atr_value*0.6 if bullish else abs(float(cur["close"])-swing_high) <= atr_value*0.6))
    # A wick beyond structure that closes back inside is a failed breakout.
    false_breakout = liquidity_sweep
    return {"bos": bos, "choch": choch, "liquidity_sweep": liquidity_sweep,
            "fvg": fvg, "order_block": order_block,
            "supply_demand": supply_demand, "false_breakout": false_breakout,
            "swing_high": swing_high, "swing_low": swing_low}

def analyze_momentum(data):
    if data is None or len(data) < 3:
        return "NEUTRAL"
    cur, prev = data.iloc[-1], data.iloc[-2]
    if cur["rsi"] > 52 and cur["close"] > cur["ema20"] and cur["ema20"] > prev["ema20"]:
        return "BULLISH"
    if cur["rsi"] < 48 and cur["close"] < cur["ema20"] and cur["ema20"] < prev["ema20"]:
        return "BEARISH"
    return "NEUTRAL"

def analyze_pullback(data, direction):
    if data is None or len(data) < 5:
        return False
    recent, cur = data.iloc[-5:], data.iloc[-1]
    atr = cur["atr"]
    if not np.isfinite(atr) or atr <= 0:
        return False
    if direction == "BULLISH":
        touched = recent["low"].min() <= recent["ema20"].max() + atr * 0.25
        return bool(touched and cur["close"] > cur["ema20"] and cur["close"] >= cur["open"])
    if direction == "BEARISH":
        touched = recent["high"].max() >= recent["ema20"].min() - atr * 0.25
        return bool(touched and cur["close"] < cur["ema20"] and cur["close"] <= cur["open"])
    return False

def analyze_volatility(data):
    if data is None or len(data) < 30:
        return "UNKNOWN"
    avg = data["atr"].iloc[-30:].mean()
    if not np.isfinite(avg) or avg <= 0:
        return "UNKNOWN"
    ratio = data["atr"].iloc[-1] / avg
    if ratio > 1.8:
        return "VERY_HIGH"
    if ratio > 1.3:
        return "HIGH"
    if ratio < 0.55:
        return "LOW"
    return "NORMAL"

def calculate_weighted_score(direction, trend_4h, trend_1h, trend_entry,
                             structure, momentum, pullback, volatility, adx, confluences=None):
    """100-point multi-timeframe and price-action score."""
    if direction not in ("BUY", "SELL"):
        return 0, {}
    expected = "BULLISH" if direction == "BUY" else "BEARISH"
    c = confluences or {}
    points = {
        "higher_timeframe": 20 if trend_4h == expected else 0,
        "medium_timeframe": 15 if trend_1h == expected else 0,
        "entry_timeframe": 10 if trend_entry == expected else 0,
        "structure": 10 if structure.get("direction") == expected else 0,
        "momentum": 10 if momentum == expected else 0,
        "pullback": 10 if pullback else 0,
        "bos_choch": 8 if (c.get("bos") or c.get("choch")) else 0,
        "liquidity_sweep": 5 if c.get("liquidity_sweep") else 0,
        "fvg": 4 if c.get("fvg") else 0,
        "order_block": 4 if c.get("order_block") else 0,
        "supply_demand": 4 if c.get("supply_demand") else 0,
    }
    score = sum(points.values())
    if volatility == "VERY_HIGH": score -= 12
    elif volatility in ("HIGH", "UNKNOWN"): score -= 5
    if not np.isfinite(adx): score -= 5
    elif adx < 15: score -= 12
    elif adx < 20: score -= 5
    return max(0, min(100, int(round(score)))), points

def determine_grade(score):
    if score >= 90: return "A+"
    if score >= 80: return "A"
    if score >= 70: return "B"
    if score >= 60: return "C"
    if score >= 40: return "D"
    return "NO TRADE"

def determine_risk_level(score, volatility):
    if volatility == "VERY_HIGH": return "HIGH"
    if score >= 80 and volatility not in ("HIGH", "UNKNOWN"): return "LOW"
    if score >= 60: return "MODERATE"
    return "HIGH"

def analyze_profile(profile, data_4h, data_1h, data_15m, data_entry):
    if profile not in PROFILES:
        raise ValueError("سبک معاملاتی ناشناخته است.")
    if any(d is None or len(d) < 205 for d in (data_4h, data_1h, data_15m, data_entry)):
        return {"direction": "WAIT", "score": 0, "grade": "NO TRADE",
                "reason": "تعداد کندل کافی نیست."}
    t4, t1, t15, te = map(get_trend, (data_4h, data_1h, data_15m, data_entry))
    cur = data_entry.iloc[-1]
    structure = analyze_market_structure(data_entry)
    momentum = analyze_momentum(data_entry)
    volatility = analyze_volatility(data_entry)
    adx = float(cur["adx"])
    if t4 == "BULLISH" and t1 == "BULLISH":
        direction = "BUY"
    elif t4 == "BEARISH" and t1 == "BEARISH":
        direction = "SELL"
    else:
        return {"direction": "WAIT", "score": 0, "grade": "NO TRADE",
                "reason": "روند تایم‌فریم‌های بالاتر هم‌جهت نیست.",
                "trend_4h": t4, "trend_1h": t1, "trend_15m": t15}
    expected = "BULLISH" if direction == "BUY" else "BEARISH"
    pullback = analyze_pullback(data_entry, expected)
    confluences = analyze_advanced_confluences(data_entry, direction)
    score, details = calculate_weighted_score(
        direction, t4, t1, te, structure, momentum, pullback, volatility, adx, confluences
    )
    if adx < PROFILES[profile]["adx_min"]:
        score = max(0, score - 8)
    if score < PROFILES[profile]["min_score"]:
        direction = "WAIT"
    return {
        "direction": direction, "score": score, "grade": determine_grade(score),
        "risk_level": determine_risk_level(score, volatility),
        "trend_4h": t4, "trend_1h": t1, "trend_15m": t15,
        "entry_trend": te, "structure": structure, "momentum": momentum,
        "pullback": pullback, "volatility": volatility, "adx": adx,
        "confluences": confluences, "score_details": details,
        "reason": "شرایط تحلیلی تأیید شد." if direction != "WAIT" else "امتیاز کمتر از حداقل ۴۰ است.",
    }

# ---------------- Entry / SL / TP ----------------

def market_entry_quota_allows(asset, profile):
    """Keep Market entries at or below 10% of the latest 30 signals per asset/profile."""
    try:
        rows = supabase_request("GET", "signals", {
            "select": "entry_type", "asset": f"eq.{asset}",
            "profile": f"eq.{profile}", "order": "generated_at.desc", "limit": "30",
        })
        total = len(rows)
        market_count = sum(1 for row in rows if row.get("entry_type") == "MARKET")
        return (market_count + 1) / (total + 1) <= 0.10
    except Exception:
        # If the historical ratio cannot be checked, fail safe to Limit.
        return False

def determine_entry_type(direction, data, analysis=None, market_allowed=False):
    """Limit-first policy; Market is reserved for rare, high-conviction continuation."""
    expected = "BULLISH" if direction == "BUY" else "BEARISH"
    cur = data.iloc[-1]
    atr_value = float(cur["atr"])
    pullback = analyze_pullback(data, expected)
    score = int((analysis or {}).get("score", 0))
    strong_continuation = (
        market_allowed and not pullback and score >= 88 and float(cur["adx"]) >= 28
        and abs(float(cur["close"])-float(cur["ema20"])) <= atr_value*0.30
        and (analysis or {}).get("momentum") == expected
    )
    return "MARKET" if strong_continuation else "LIMIT"

def calculate_trade_levels(direction, entry_type, market_price, atr, data=None):
    if direction not in ("BUY", "SELL") or entry_type not in ("MARKET", "LIMIT"):
        raise ValueError("نوع ورود یا جهت معامله نامعتبر است.")
    market_price, atr = float(market_price), float(atr)
    if not np.isfinite(market_price) or not np.isfinite(atr) or market_price <= 0 or atr <= 0:
        raise ValueError("قیمت یا ATR معتبر نیست.")
    if entry_type == "MARKET":
        entry_price, zone_low, zone_high = round(market_price, 2), None, None
        reference = entry_price
    else:
        # Pullback limit zone is placed against the prevailing direction.
        center = market_price - atr * 0.35 if direction == "BUY" else market_price + atr * 0.35
        half = atr * 0.08
        zone_low, zone_high = round(center-half, 2), round(center+half, 2)
        entry_price = None
        reference = (zone_low + zone_high) / 2
    # Structure-based stop: beyond the recent swing with an ATR safety buffer.
    swing_low = swing_high = None
    if data is not None and len(data) >= 12:
        recent = data.iloc[-12:-1]
        swing_low, swing_high = float(recent["low"].min()), float(recent["high"].max())
    if direction == "BUY":
        candidate_sl = (swing_low - atr*0.20) if swing_low is not None else reference-atr*1.5
        risk = reference-candidate_sl
        if risk < atr*0.65 or risk > atr*3.0: candidate_sl = reference-atr*1.5
        risk = reference-candidate_sl
        tps = [reference + risk*r for r in TP_R_MULTIPLES]
    else:
        candidate_sl = (swing_high + atr*0.20) if swing_high is not None else reference+atr*1.5
        risk = candidate_sl-reference
        if risk < atr*0.65 or risk > atr*3.0: candidate_sl = reference+atr*1.5
        risk = candidate_sl-reference
        tps = [reference - risk*r for r in TP_R_MULTIPLES]
    return {
        "entry_type": entry_type, "entry_price": entry_price,
        "zone_low": zone_low, "zone_high": zone_high,
        "stop_loss": round(candidate_sl, 2), "tp1": round(tps[0], 2),
        "tp2": round(tps[1], 2), "tp3": round(tps[2], 2),
    }

def build_signal(asset, profile, analysis, data_entry, now=None):
    now = now or utc_now()
    if not asset_market_is_open(asset, now) or analysis.get("direction") not in ("BUY", "SELL"):
        return None
    if analysis.get("score", 0) < 40 or data_entry is None or data_entry.empty:
        return None
    cur = data_entry.iloc[-1]
    direction = analysis["direction"]
    market_allowed = market_entry_quota_allows(asset, profile)
    entry_type = determine_entry_type(direction, data_entry, analysis, market_allowed)
    if entry_type not in ("MARKET", "LIMIT"):
        return None
    levels = calculate_trade_levels(direction, entry_type, cur["close"], cur["atr"], data_entry)
    candle_time = data_entry.index[-1].to_pydatetime()
    expiry = now + timedelta(minutes=PROFILES[profile]["validity_minutes"])
    return {
        "signal_key": make_signal_key(asset, profile, direction, candle_time),
        "asset": asset, "profile": profile, "direction": direction,
        "entry_type": levels["entry_type"], "entry_price": levels["entry_price"],
        "zone_low": levels["zone_low"], "zone_high": levels["zone_high"],
        "stop_loss": levels["stop_loss"], "tp1": levels["tp1"],
        "tp2": levels["tp2"], "tp3": levels["tp3"],
        "score": int(analysis["score"]), "grade": analysis["grade"],
        "risk_level": analysis["risk_level"], "session": get_market_session(now),
        "candle_time": iso_time(candle_time), "generated_at": iso_time(now),
        "expires_at": iso_time(expiry), "status": "PENDING",
        "extension_count": 0, "last_review_at": iso_time(now), "last_review_reason": "بازبینی بعدی ۴۵ دقیقه پس از انتشار.",
        "trade_opened_at": None, "closed_at": None,
    }

def signal_entry_text(signal):
    if signal.get("entry_type") == "MARKET":
        return f"MARKET: {format_price(signal.get('entry_price'))}"
    return f"LIMIT ZONE: {format_price(signal.get('zone_low'))} - {format_price(signal.get('zone_high'))}"

def format_signal_message(signal):
    side = "🟢 BUY" if signal["direction"] == "BUY" else "🔴 SELL"
    return (
        "🟡 AFG GOLD V2\n\n"
        f"Signal #: {signal.get('signal_number', 'pending')}\n"
        f"Asset: {signal['asset']}\nProfile: {signal['profile']}\n"
        f"Direction: {side}\n{signal_entry_text(signal)}\n"
        f"SL: {format_price(signal['stop_loss'])}\n"
        f"TP1: {format_price(signal['tp1'])}\n"
        f"TP2: {format_price(signal['tp2'])}\n"
        f"TP3: {format_price(signal['tp3'])}\n"
        f"Score: {signal['score']}/100 | Grade: {signal['grade']}\n"
        f"Risk: {signal['risk_level']} | Session: {signal['session']}\n"
        f"Published: {signal['generated_at']}\nExpires: {signal['expires_at']}\n\n"
        "Analytical signal only. No broker order has been placed."
    )

# ---------------- Supabase persistence ----------------

def supabase_headers():
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise ValueError("تنظیمات Supabase در Streamlit Secrets ناقص است.")
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
    }

def supabase_request(method, table, params=None, payload=None, prefer=None):
    headers = supabase_headers()
    if prefer:
        headers["Prefer"] = prefer
    response = requests.request(
        method, f"{SUPABASE_URL}/rest/v1/{table}",
        headers=headers, params=params, json=payload, timeout=20,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Supabase {table}: HTTP {response.status_code}: {response.text[:400]}")
    return response.json() if response.text.strip() else []

def get_next_signal_number(asset):
    if asset not in ("XAUUSD", "BTCUSD"):
        raise ValueError("دارایی برای شماره‌گذاری معتبر نیست.")

    response = requests.post(
        f"{SUPABASE_URL}/rest/v1/rpc/next_signal_number",
        headers=supabase_headers(),
        json={"p_asset": asset},
        timeout=20,
    )

    if response.status_code >= 400:
        raise RuntimeError(
            f"دریافت شماره سیگنال ناموفق بود: "
            f"{response.status_code}: {response.text[:400]}"
        )

        number = response.json()

    if not isinstance(number, int) or number < 1:
        raise RuntimeError("شماره سیگنال دریافتی معتبر نیست.")

    return number


def get_existing_signal(key):
    rows = supabase_request("GET", "signals", {
        "select": "*", "signal_key": f"eq.{key}", "limit": "1"
    })
    return rows[0] if rows else None

def save_signal_immutable(signal):
    existing = get_existing_signal(signal["signal_key"])
    if existing:
        return existing, False

    signal_to_save = dict(signal)
    signal_to_save["signal_number"] = get_next_signal_number(
        signal_to_save["asset"]
    )

    rows = supabase_request(
        "POST",
        "signals",
        {"on_conflict": "signal_key"},
        signal_to_save,
        prefer="resolution=ignore-duplicates,return=representation",
    )

    if rows:
        return rows[0], True

    existing = get_existing_signal(signal["signal_key"])
    if existing:
        return existing, False

    raise RuntimeError("ثبت سیگنال تأیید نشد.")

def get_active_signals(asset=None):
    params = {
        "select": "*", "status": "in.(PENDING,ACTIVE)",
        "order": "generated_at.desc", "limit": "100",
    }
    if asset:
        params["asset"] = f"eq.{asset}"
    return supabase_request("GET", "signals", params)

def update_signal_lifecycle(key, changes):
    allowed = {
        "status", "expires_at", "extension_count", "last_review_at",
        "last_review_reason", "trade_opened_at", "closed_at",
    }
    if not changes or not set(changes).issubset(allowed):
        raise ValueError("تلاش برای تغییر فیلدهای ثابت سیگنال رد شد.")
    return supabase_request("PATCH", "signals", {"signal_key": f"eq.{key}"}, changes, "return=minimal")

# ---------------- Telegram outbox: conservative at-most-once ----------------

def get_outbox_record(key):
    rows = supabase_request("GET", "telegram_outbox", {
        "select": "*", "signal_key": f"eq.{key}", "limit": "1",
    })
    return rows[0] if rows else None

def update_outbox(key, status, error=None, message_id=None):
    changes = {"status": status, "updated_at": iso_time(utc_now())}
    if error is not None:
        changes["error_message"] = str(error)[:900]
    if message_id is not None:
        changes["telegram_message_id"] = message_id
    if status == "SENT":
        changes["sent_at"] = iso_time(utc_now())
    return supabase_request("PATCH", "telegram_outbox", {"signal_key": f"eq.{key}"}, changes, "return=minimal")

def send_telegram_once(signal_key, message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return {"sent": False, "status": "NOT_CONFIGURED"}
    # Create unique outbox row before any Telegram request. If a row exists,
    # never resend automatically, including PREPARED/SENDING/UNKNOWN states.
    existing = get_outbox_record(signal_key)
    if existing:
        return {"sent": False, "status": existing.get("status", "EXISTS"),
                "reason": "رکورد قبلی outbox موجود است؛ ارسال مجدد خودکار ممنوع است."}
    payload = {"signal_key": signal_key, "status": "SENDING",
               "message_payload": {"text": message}}
    try:
        inserted = supabase_request(
            "POST", "telegram_outbox", {"on_conflict": "signal_key"}, payload,
            "resolution=ignore-duplicates,return=representation",
        )
    except Exception as exc:
        return {"sent": False, "status": "OUTBOX_ERROR", "reason": str(exc)}
    if not inserted:
        return {"sent": False, "status": "EXISTS", "reason": "Outbox duplicate; not sent."}
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        response = requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=15)
        body = response.json()
    except Exception as exc:
        try:
            update_outbox(signal_key, "UNKNOWN", f"نتیجه ارسال نامشخص: {exc}")
        except Exception:
            pass
        return {"sent": False, "status": "UNKNOWN", "reason": str(exc)}
    if response.ok and body.get("ok"):
        message_id = body.get("result", {}).get("message_id")
        update_outbox(signal_key, "SENT", message_id=message_id)
        return {"sent": True, "status": "SENT"}
    update_outbox(signal_key, "FAILED", body.get("description", "Telegram rejected request"))
    return {"sent": False, "status": "FAILED", "reason": body.get("description")}

def publish_signal(signal):
    if not asset_market_is_open(signal.get("asset", ASSET)):
        return {"published": False, "reason": "بازار دارایی بسته است."}
    # Never publish an opposite/new signal over an unresolved signal of the same profile.
    current = get_active_signals(signal.get("asset", ASSET))
    unresolved = [x for x in current if x.get("profile") == signal.get("profile") and x.get("status") == "PENDING"]
    if unresolved:
        return {"published": False, "reason": "برای این دارایی و سبک، سیگنال قبلی هنوز فعال/در انتظار است؛ ابتدا وضعیت همان سیگنال بررسی می‌شود."}
    saved, inserted = save_signal_immutable(signal)
    if not inserted:
        return {"published": False, "reason": "این سیگنال قبلاً ثبت شده است.", "signal": saved}
    telegram = send_telegram_once(saved["signal_key"], format_signal_message(saved))
    # Market entries become analytically ACTIVE at publication time.
    # This changes lifecycle status only; the published price snapshot stays fixed.
    if saved.get("entry_type") == "MARKET":
        now = utc_now()
        update_signal_lifecycle(saved["signal_key"], {
            "status": "ACTIVE",
            "trade_opened_at": iso_time(now),
            "last_review_at": iso_time(now),
            "last_review_reason": "Market entry analytically activated at publication; no broker order placed.",
        })
        saved["status"] = "ACTIVE"
        saved["trade_opened_at"] = iso_time(now)
    return {"published": True, "signal": saved, "telegram": telegram}

# ---------------- Signal review and lifecycle ----------------

def review_pending_signal(signal, current_data, analysis):
    if signal.get("status") != "PENDING" or signal.get("entry_type") != "LIMIT":
        return "NO_ACTION"
    now = utc_now()
    last_review = parse_time(signal.get("last_review_at")) or parse_time(signal.get("generated_at"))
    if last_review is not None and now < last_review + timedelta(minutes=45):
        return "NOT_DUE"
    expiry = parse_time(signal.get("expires_at"))
    if expiry is None:
        return "REVIEW_DEFERRED"
    if not asset_market_is_open(signal.get("asset", ASSET), now) or current_data is None or current_data.empty:
        return "REVIEW_DEFERRED"
    direction = signal["direction"]
    expected = "BULLISH" if direction == "BUY" else "BEARISH"
    structure = analysis.get("structure", {})
    trend_valid = (
        analysis.get("trend_4h") == expected
        and analysis.get("trend_1h") == expected
        and structure.get("direction") == expected
    )
    price = float(current_data.iloc[-1]["close"])
    low, high = float(signal["zone_low"]), float(signal["zone_high"])
    actionable = price > high if direction == "BUY" else price < low
    if trend_valid and actionable:
        count = int(signal.get("extension_count") or 0)
        new_expiry = max(expiry, now + timedelta(minutes=PROFILES[signal["profile"]]["validity_minutes"]))
        update_signal_lifecycle(signal["signal_key"], {
            "expires_at": iso_time(new_expiry), "extension_count": count + 1,
            "last_review_at": iso_time(now),
            "last_review_reason": "بازبینی ۴۵ دقیقه‌ای: ساختار معتبر است؛ Entry/SL/TP و جهت ثابت ماندند.",
        })
        return "EXTENDED"
    update_signal_lifecycle(signal["signal_key"], {
        "status": "INVALIDATED", "last_review_at": iso_time(now),
        "last_review_reason": "ساختار نامعتبر یا محدوده ورود ثابت دیگر قابل اقدام نیست.",
    })
    return "INVALIDATED"

def check_limit_fill(signal, candle):
    if signal.get("status") != "PENDING" or signal.get("entry_type") != "LIMIT":
        return False
    candle_time = candle.name.to_pydatetime()
    published = parse_time(signal.get("generated_at"))
    if published and candle_time <= published:
        return False
    low, high = float(signal["zone_low"]), float(signal["zone_high"])
    return bool(float(candle["low"]) <= high and float(candle["high"]) >= low)

def manage_signal_lifecycle(signal, current_data, analysis):
    if signal.get("status") != "PENDING" or current_data is None or len(current_data) < 2:
        return "NO_ACTION"
    if signal.get("entry_type") == "LIMIT" and check_limit_fill(signal, current_data.iloc[-1]):
        now = utc_now()
        update_signal_lifecycle(signal["signal_key"], {
            "status": "ACTIVE", "trade_opened_at": iso_time(now),
            "last_review_at": iso_time(now),
            "last_review_reason": "تماس کندل با محدوده Limit تخمین زده شد؛ تأیید بروکر نیست.",
        })
        return "ESTIMATED_FILL"
    expiry = parse_time(signal.get("expires_at"))
    last_review = parse_time(signal.get("last_review_at")) or parse_time(signal.get("generated_at"))
    review_due = bool(last_review and utc_now() >= last_review + timedelta(minutes=45))
    expiry_due = bool(expiry and utc_now() >= expiry)
    if review_due or expiry_due:
        return review_pending_signal(signal, current_data, analysis)
    return "PENDING"

def get_countdown(expires_at):
    expiry = parse_time(expires_at)
    if expiry is None:
        return "نامشخص"
    seconds = int((expiry - utc_now()).total_seconds())
    if seconds <= 0:
        return "زمان بازبینی رسیده"
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

# ---------------- Data loading ----------------

def load_profile_data(asset, profile):
    d4 = add_indicators(get_candles(TWELVE_DATA_API_KEY, asset, "4h"))
    d1 = add_indicators(get_candles(TWELVE_DATA_API_KEY, asset, "1h"))
    d15 = add_indicators(get_candles(TWELVE_DATA_API_KEY, asset, "15min"))
    de = add_indicators(get_candles(TWELVE_DATA_API_KEY, asset, PROFILES[profile]["timeframe"]))
    return d4, d1, d15, de

# ---------------- Dashboard ----------------

def display_signal(signal):
    side = signal.get("direction", "—")
    st.markdown("### " + ("🟢 BUY" if side == "BUY" else "🔴 SELL" if side == "SELL" else side))
    c1, c2, c3 = st.columns(3)
    c1.metric("سبک", signal.get("profile", "—"))
    c2.metric("امتیاز", f"{signal.get('score', 0)}/100")
    c3.metric("درجه", signal.get("grade", "—"))
    st.write("**ورود:**", signal_entry_text(signal))
    a, b = st.columns(2)
    a.metric("Stop Loss", format_price(signal.get("stop_loss")))
    b.metric("Risk", signal.get("risk_level", "—"))
    x, y, z = st.columns(3)
    x.metric("TP1", format_price(signal.get("tp1")))
    y.metric("TP2", format_price(signal.get("tp2")))
    z.metric("TP3", format_price(signal.get("tp3")))
    st.caption(f"Session: {signal.get('session', '—')} | Status: {signal.get('status', '—')}")
    st.caption(f"Expiry: {signal.get('expires_at', '—')} | Countdown: {get_countdown(signal.get('expires_at'))}")
    st.caption(f"Signal Number: {signal.get('signal_number', 'برای شماره‌گذاری پایدار، SQL migration لازم است')}")
    st.caption(f"Signal Key: {str(signal.get('signal_key', ''))[:16]}")

st.markdown('<div class="small-muted">RULE-BASED MULTI-TIMEFRAME TREND FOLLOWING</div>', unsafe_allow_html=True)
st.markdown('<div class="gold-title">🟡 AFG GOLD V2</div>', unsafe_allow_html=True)
now = utc_now()
st.sidebar.markdown("## 🟡 AFG GOLD V2")
selected_asset_label = st.sidebar.selectbox("بخش دارایی", list(ASSETS.keys()), index=0)
selected_asset = ASSETS[selected_asset_label]
st.caption(f"{selected_asset} • سیستم تحلیل تکنیکال قانون‌محور")
market_open = asset_market_is_open(selected_asset, now)
c1, c2, c3 = st.columns(3)
c1.metric("دارایی", selected_asset_label)
c2.metric("وضعیت بازار", "OPEN" if market_open else "CLOSED")
c3.metric("سشن", get_market_session(now))

selected_profile = st.sidebar.selectbox("سبک معامله", list(PROFILES.keys()), index=1)
st.sidebar.caption(f"اعتبار: {PROFILES[selected_profile]['validity_minutes']} دقیقه")
st.sidebar.caption("حداقل امتیاز سیگنال: 40 از 100")
if st.sidebar.button("🔄 تازه‌سازی داشبورد"):
    st.cache_data.clear()
    st.rerun()

st.subheader("وضعیت تنظیمات")
s1, s2, s3 = st.columns(3)
s1.write("Twelve Data: " + ("تنظیم شده" if TWELVE_DATA_API_KEY else "کلید موجود نیست"))
s2.write("Supabase: " + ("تنظیم شده" if SUPABASE_URL and SUPABASE_KEY else "کلید موجود نیست"))
s3.write("Telegram: " + ("تنظیم شده" if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID else "کلید موجود نیست"))
st.caption("وضعیت تنظیم‌شده به معنی آزمایش موفق اتصال نیست؛ اتصال هنگام اجرا بررسی می‌شود.")

st.divider()
st.subheader("موتور تولید سیگنال")
if not market_open:
    st.warning("بازار دارایی بسته است؛ تولید سیگنال جدید و اعلان تلگرام غیرفعال است.")
if st.button("⚡ تحلیل بازار و تولید سیگنال", type="primary", disabled=not market_open):
    try:
        with st.spinner("در حال دریافت داده و تحلیل تایم‌فریم‌ها..."):
            d4, d1, d15, de = load_profile_data(selected_asset, selected_profile)
            analysis = analyze_profile(selected_profile, d4, d1, d15, de)
            st.session_state["latest_analysis"] = analysis
            candidate = build_signal(selected_asset, selected_profile, analysis, de)
            if candidate is None:
                st.info("سیگنالی پیدا نشد؛ شرایط بازار یا حداقل امتیاز ۴۰ تأیید نشد.")
            else:
                result = publish_signal(candidate)
                if result.get("published"):
                    st.success("سیگنال در Supabase ثبت شد.")
                    st.session_state["latest_signal"] = result["signal"]
                    tg = result.get("telegram", {})
                    if tg.get("sent"):
                        st.success("اعلان تلگرام ارسال شد.")
                    else:
                        st.warning("وضعیت تلگرام: " + str(tg.get("status", "نامشخص")))
                    if candidate["entry_type"] == "MARKET":
                        st.info("ورود Market به‌صورت تحلیلی فعال شد؛ هیچ سفارش بروکری ثبت نشده است.")
                else:
                    st.info(result.get("reason", "سیگنال منتشر نشد."))
    except Exception as exc:
        st.error(f"خطا در تحلیل یا ذخیره‌سازی: {exc}")

if "latest_analysis" in st.session_state:
    a = st.session_state["latest_analysis"]
    st.divider()
    st.subheader("جزئیات تحلیل")
    q1, q2, q3 = st.columns(3)
    q1.metric("روند 4H", a.get("trend_4h", "—"))
    q2.metric("روند 1H", a.get("trend_1h", "—"))
    q3.metric("روند 15M", a.get("trend_15m", "—"))
    st.write("Momentum:", a.get("momentum", "—"))
    st.write("Advanced price action:", a.get("confluences", "—"))
    st.write("Volatility:", a.get("volatility", "—"))
    st.write("ADX:", round(a["adx"], 2) if a.get("adx") is not None else "—")
    st.write("نتیجه:", a.get("reason", "—"))

st.divider()
st.subheader("سیگنال‌های ذخیره‌شده")
try:
    records = get_active_signals(selected_asset)
    if not records:
        st.info("سیگنال فعال یا در انتظار وجود ندارد.")
    for item in records:
        with st.expander(f"{item.get('direction')} | {item.get('profile')} | {item.get('status')}"):
            display_signal(item)
except Exception as exc:
    st.error(f"خواندن سیگنال‌ها از Supabase ناموفق بود: {exc}")

st.divider()
st.markdown("""
<div style="text-align:center;color:#a28dbb;">
AFG GOLD V2<br>
Rule-Based Multi-Timeframe Trend Following<br>
XAU/USD • BTC/USD
</div>
""", unsafe_allow_html=True)
st.caption(
    "این نرم‌افزار ابزار تحلیلی است و سفارش بروکری اجرا نمی‌کند. "
    "برخورد کندل با محدوده Limit فقط تخمین است، نه تأیید اجرای بروکر. "
    "زمان‌بندی بازار تقریبی است و تعطیلات/وقفه‌های خاص بروکر ممکن است متفاوت باشد."
)

# ---------------- Automatic 45-minute market scan ----------------
def run_45m_scan():
    outcomes = []
    for asset in ASSETS.values():
        if not asset_market_is_open(asset):
            continue
        try:
            active = get_active_signals(asset)
        except Exception:
            active = []
        # Review due pending Limit signals without changing their published snapshot.
        for old in active:
            if old.get("status") == "PENDING" and old.get("entry_type") == "LIMIT":
                try:
                    old_profile = old.get("profile", "Intraday")
                    d4, d1, d15, de = load_profile_data(asset, old_profile)
                    old_analysis = analyze_profile(old_profile, d4, d1, d15, de)
                    outcome = manage_signal_lifecycle(old, de, old_analysis)
                    if outcome not in ("NO_ACTION", "PENDING", "NOT_DUE"):
                        outcomes.append(f"{asset} {old_profile}: {outcome}")
                except Exception as exc:
                    outcomes.append(f"{asset}: review error: {exc}")
        # Evaluate each of the three independent trading profiles.
        for profile in PROFILES:
            try:
                d4, d1, d15, de = load_profile_data(asset, profile)
                analysis = analyze_profile(profile, d4, d1, d15, de)
                candidate = build_signal(asset, profile, analysis, de)
                if candidate:
                    result = publish_signal(candidate)
                    if result.get("published"):
                        outcomes.append(f"{asset} {profile}: signal #{result['signal'].get('signal_number', 'saved')}")
            except Exception as exc:
                outcomes.append(f"{asset} {profile}: scan error: {exc}")
    return outcomes

# Streamlit fragments provide a 45-minute timer while the dashboard session is open.
# On older Streamlit versions, this safely falls back to a scan on page refresh.
if hasattr(st, "fragment"):
    @st.fragment(run_every=timedelta(minutes=45))
    def _scheduled_45m_scan():
        try:
            scan_results = run_45m_scan()
            if scan_results:
                st.caption("بازبینی خودکار ۴۵ دقیقه‌ای: " + " | ".join(scan_results[:8]))
            else:
                st.caption("بازبینی خودکار ۴۵ دقیقه‌ای انجام شد؛ سیگنال جدید معتبر پیدا نشد.")
        except Exception as exc:
            st.warning(f"بازبینی خودکار انجام نشد: {exc}")
    _scheduled_45m_scan()
else:
    st.caption("برای اجرای خودکار دقیق ۴۵ دقیقه‌ای، Streamlit را به نسخه دارای st.fragment ارتقا دهید؛ در این نسخه بازبینی هنگام Refresh انجام می‌شود.")
