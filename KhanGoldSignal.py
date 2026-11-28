import streamlit as st
import pandas as pd
import numpy as np
import requests
import hashlib
import json
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

# ============================================================
# AFG GOLD V2 — SINGLE FILE
# XAU/USD + BTC/USD | Rule-Based Multi-Timeframe Trend Following
# Analytical only: does not place broker orders.
# ============================================================

st.set_page_config(
    page_title="AFG GOLD V2",
    page_icon="🟡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp {background:#090611;color:#e9def6}
[data-testid="stSidebar"] {background:#17131f;border-right:1px solid #493653}
.block-container {max-width:1220px;padding-top:1.1rem;padding-bottom:2rem}
div[data-testid="stMetric"] {background:#100b1b;border:1px solid #49345d;padding:12px;border-radius:12px}
.gold-title {color:#e5bd55;font-size:31px;font-weight:900;letter-spacing:.3px}
.small-muted {color:#a28dbb;font-size:11px;letter-spacing:1.5px}
.signal-card {background:#100b1b;border:1px solid #49345d;border-radius:14px;padding:14px 16px}
div.stButton>button[kind="primary"] {background:#b58a36;border-color:#b58a36;color:#160f1d}
</style>
""", unsafe_allow_html=True)

ASSETS = {
    "XAU/USD": {
        "symbol": "XAU/USD", "label": "Gold", "digits": 2,
        "market": "GOLD", "session_timezone": "America/New_York",
    },
    "BTC/USD": {
        "symbol": "BTC/USD", "label": "Bitcoin", "digits": 2,
        "market": "CRYPTO", "session_timezone": "UTC",
    },
}
PROFILES = {
    "Scalping": {"validity_minutes": 30, "timeframe": "5min", "adx_min": 18},
    "Intraday": {"validity_minutes": 60, "timeframe": "15min", "adx_min": 20},
    "Swing": {"validity_minutes": 240, "timeframe": "1h", "adx_min": 22},
}
TP_R_MULTIPLES = (1.4, 2.2, 3.0)
MIN_SCORE = 40
# Limit-first policy. Market entries are disabled by default to avoid chasing price.
ALLOW_MARKET_ENTRIES = False
MAX_DATA_AGE_MINUTES = {"5min": 20, "15min": 45, "1h": 180, "4h": 600}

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
    try:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)
        return result.astimezone(timezone.utc)
    except Exception:
        return None

def format_price(value, asset):
    if value is None or pd.isna(value):
        return "—"
    digits = ASSETS.get(asset, {}).get("digits", 2)
    return f"{float(value):,.{digits}f}"

def make_signal_key(asset, profile, direction, candle_time):
    raw = f"{asset}|{profile}|{direction}|{candle_time.isoformat()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def gold_market_is_open(now=None):
    """Approximate OTC gold schedule; broker holidays/maintenance may differ."""
    now = now or utc_now()
    ny = now.astimezone(ZoneInfo("America/New_York"))
    wd, minute = ny.weekday(), ny.hour * 60 + ny.minute
    if wd == 5 or (wd == 4 and minute >= 17 * 60) or (wd == 6 and minute < 18 * 60):
        return False
    if 17 * 60 <= minute < 18 * 60:
        return False
    return True

def asset_market_is_open(asset, now=None):
    return True if asset == "BTC/USD" else gold_market_is_open(now)

def get_market_session(now=None):
    now = now or utc_now()
    london = now.astimezone(ZoneInfo("Europe/London"))
    ny = now.astimezone(ZoneInfo("America/New_York"))
    la, na = 8 <= london.hour < 17, 8 <= ny.hour < 17
    if la and na:
        return "London–New York Overlap"
    if la:
        return "London"
    if na:
        return "New York"
    return "Asia"

# ---------------- Indicators ----------------

def calculate_ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    ag = gain.ewm(alpha=1 / period, adjust=False).mean()
    al = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = ag / al.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def calculate_atr(df, period=14):
    prev = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev).abs(),
        (df["low"] - prev).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()

def calculate_adx(df, period=14):
    up, down = df["high"].diff(), -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0), index=df.index)
    atr = calculate_atr(df, period).replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
    den = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / den
    return dx.ewm(alpha=1 / period, adjust=False).mean()

def add_indicators(df):
    d = df.copy()
    for p in (20, 50, 200):
        d[f"ema{p}"] = calculate_ema(d["close"], p)
    d["rsi"] = calculate_rsi(d["close"])
    d["atr"] = calculate_atr(d)
    d["adx"] = calculate_adx(d)
    d["volume_sma"] = d["volume"].rolling(20).mean() if "volume" in d else np.nan
    return d.replace([np.inf, -np.inf], np.nan).dropna(subset=[
        "ema20", "ema50", "ema200", "rsi", "atr", "adx"
    ]).copy()

# ---------------- Market data ----------------

@st.cache_data(ttl=45, show_spinner=False)
def get_candles(api_key, symbol, interval, outputsize=500):
    if not api_key:
        raise ValueError("TWELVE_DATA_API_KEY در Streamlit Secrets تنظیم نشده است.")
    response = requests.get(
        "https://api.twelvedata.com/time_series",
        params={
            "symbol": symbol, "interval": interval,
            "outputsize": outputsize, "apikey": api_key,
            "format": "JSON", "timezone": "UTC",
        },
        timeout=25,
    )
    response.raise_for_status()
    payload = response.json()
    if "values" not in payload:
        raise ValueError(payload.get("message", "داده بازار دریافت نشد."))
    frame = pd.DataFrame(payload["values"])
    for col in ("open", "high", "low", "close"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if "volume" in frame:
        frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce")
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["datetime", "open", "high", "low", "close"])
    frame = frame.sort_values("datetime").set_index("datetime")
    if len(frame) < 220:
        raise ValueError(f"داده کافی برای {symbol} / {interval} موجود نیست.")
    return frame

def load_profile_data(asset, profile):
    symbol = ASSETS[asset]["symbol"]
    d4 = add_indicators(get_candles(TWELVE_DATA_API_KEY, symbol, "4h"))
    d1 = add_indicators(get_candles(TWELVE_DATA_API_KEY, symbol, "1h"))
    d15 = add_indicators(get_candles(TWELVE_DATA_API_KEY, symbol, "15min"))
    de = add_indicators(get_candles(TWELVE_DATA_API_KEY, symbol, PROFILES[profile]["timeframe"]))
    return d4, d1, d15, de

def data_is_fresh(data, interval):
    if data is None or data.empty:
        return False
    age = (utc_now() - data.index[-1].to_pydatetime()).total_seconds() / 60
    return age <= MAX_DATA_AGE_MINUTES.get(interval, 180)

# ---------------- Analysis engine ----------------

def get_trend(data):
    if data is None or len(data) < 205:
        return "NEUTRAL"
    r = data.iloc[-1]
    if r.close > r.ema20 > r.ema50 > r.ema200:
        return "BULLISH"
    if r.close < r.ema20 < r.ema50 < r.ema200:
        return "BEARISH"
    return "NEUTRAL"

def analyze_market_structure(data, lookback=20):
    if data is None or len(data) < lookback * 2:
        return {"direction": "NEUTRAL", "swing_high": None, "swing_low": None,
                "higher_high": False, "higher_low": False, "lower_high": False, "lower_low": False}
    recent, previous = data.iloc[-lookback:], data.iloc[-2 * lookback:-lookback]
    rh, ph = float(recent.high.max()), float(previous.high.max())
    rl, pl = float(recent.low.min()), float(previous.low.min())
    hh, hl, lh, ll = rh > ph, rl > pl, rh < ph, rl < pl
    direction = "BULLISH" if hh and hl else "BEARISH" if lh and ll else "NEUTRAL"
    # Recent local swing levels, excluding the currently forming candle.
    return {
        "direction": direction, "swing_high": float(data.high.iloc[-lookback-1:-1].max()),
        "swing_low": float(data.low.iloc[-lookback-1:-1].min()),
        "higher_high": bool(hh), "higher_low": bool(hl),
        "lower_high": bool(lh), "lower_low": bool(ll),
    }

def analyze_momentum(data):
    if data is None or len(data) < 3:
        return "NEUTRAL"
    c, p = data.iloc[-1], data.iloc[-2]
    if c.rsi >= 52 and c.close > c.ema20 and c.ema20 > p.ema20:
        return "BULLISH"
    if c.rsi <= 48 and c.close < c.ema20 and c.ema20 < p.ema20:
        return "BEARISH"
    return "NEUTRAL"

def analyze_pullback(data, direction):
    if data is None or len(data) < 6:
        return False
    c, recent = data.iloc[-1], data.iloc[-6:]
    atr = float(c.atr)
    if not np.isfinite(atr) or atr <= 0:
        return False
    if direction == "BULLISH":
        touched = float(recent.low.min()) <= float(recent.ema20.max()) + atr * .20
        return bool(touched and c.close > c.ema20 and c.close >= c.open)
    if direction == "BEARISH":
        touched = float(recent.high.max()) >= float(recent.ema20.min()) - atr * .20
        return bool(touched and c.close < c.ema20 and c.close <= c.open)
    return False

def volatility_state(data):
    avg = data.atr.iloc[-30:].mean()
    if not np.isfinite(avg) or avg <= 0:
        return "UNKNOWN"
    ratio = float(data.atr.iloc[-1] / avg)
    if ratio > 1.8: return "VERY_HIGH"
    if ratio > 1.3: return "HIGH"
    if ratio < .55: return "LOW"
    return "NORMAL"

def calculate_score(direction, t4, t1, t15, te, structure, momentum, pullback, volatility, adx):
    expected = "BULLISH" if direction == "BUY" else "BEARISH"
    parts = {
        "روند 4H": 20 if t4 == expected else 0,
        "روند 1H": 15 if t1 == expected else 0,
        "روند 15M": 10 if t15 == expected else 0,
        "تایم‌فریم ورود": 10 if te == expected else 0,
        "ساختار بازار": 15 if structure["direction"] == expected else 0,
        "مومنتوم": 15 if momentum == expected else 0,
        "پولبک": 10 if pullback else 0,
        "قدرت روند": 5 if np.isfinite(adx) and adx >= 25 else 3 if np.isfinite(adx) and adx >= 20 else 0,
    }
    score = sum(parts.values())
    if volatility == "VERY_HIGH": score -= 12
    elif volatility in ("HIGH", "UNKNOWN"): score -= 5
    return max(0, min(100, int(score))), parts

def determine_grade(score):
    if score >= 90: return "A+"
    if score >= 80: return "A"
    if score >= 70: return "B"
    if score >= 60: return "C"
    if score >= MIN_SCORE: return "D"
    return "NO TRADE"

def analyze_profile(profile, d4, d1, d15, de):
    intervals = [("4h", d4), ("1h", d1), ("15min", d15), (PROFILES[profile]["timeframe"], de)]
    if any(not data_is_fresh(d, interval) for interval, d in intervals):
        return {"direction": "WAIT", "score": 0, "grade": "NO TRADE",
                "reason": "داده کافی یا تازه نیست؛ از صدور سیگنال خودداری شد."}
    t4, t1, t15, te = map(get_trend, (d4, d1, d15, de))
    if t4 == t1 == "BULLISH":
        direction = "BUY"
    elif t4 == t1 == "BEARISH":
        direction = "SELL"
    else:
        return {"direction": "WAIT", "score": 0, "grade": "NO TRADE",
                "reason": "روند تایم‌فریم‌های بالاتر هم‌جهت نیست.",
                "trend_4h": t4, "trend_1h": t1, "trend_15m": t15}
    expected = "BULLISH" if direction == "BUY" else "BEARISH"
    structure = analyze_market_structure(de)
    momentum = analyze_momentum(de)
    pullback = analyze_pullback(de, expected)
    vol = volatility_state(de)
    adx = float(de.iloc[-1].adx)
    score, parts = calculate_score(direction, t4, t1, t15, te, structure, momentum, pullback, vol, adx)
    eligible = score >= MIN_SCORE and adx >= PROFILES[profile]["adx_min"] and vol != "VERY_HIGH"
    return {
        "direction": direction if eligible else "WAIT",
        "score": score, "grade": determine_grade(score),
        "risk_level": "HIGH" if vol in ("VERY_HIGH", "HIGH") else "LOW" if score >= 80 else "MODERATE",
        "trend_4h": t4, "trend_1h": t1, "trend_15m": t15, "entry_trend": te,
        "structure": structure, "momentum": momentum, "pullback": pullback,
        "volatility": vol, "adx": adx, "score_details": parts,
        "reason": "شرایط تحلیلی تأیید شد." if eligible else "امتیاز یا کیفیت شرایط برای ورود کافی نیست.",
    }

# ---------------- Structure-based Limit / risk levels ----------------

def build_limit_levels(asset, direction, data):
    """
    Candidate limit zone is anchored to the EMA20 pullback and recent swing.
    SL is beyond structural invalidation with ATR buffer.
    Targets use nearby structure when available, otherwise conservative R multiples.
    These are analytical estimates, not guaranteed fills or execution prices.
    """
    c = data.iloc[-1]
    price, atr = float(c.close), float(c.atr)
    if not np.isfinite(price) or not np.isfinite(atr) or price <= 0 or atr <= 0:
        return None
    digits = ASSETS[asset]["digits"]
    structure = analyze_market_structure(data)
    recent = data.iloc[-21:-1]
    if direction == "BUY":
        support = float(recent.low.min())
        ema = float(c.ema20)
        # A buy limit is placed below market, at the overlap of EMA pullback and support area.
        center = min(price - atr * .08, max(support, ema - atr * .12))
        half = max(atr * .06, price * .00015)
        low, high = center - half, center + half
        if high >= price or price - high > atr * 1.15:
            return None
        sl = min(support - atr * .22, low - atr * .55)
        risk = ((low + high) / 2) - sl
        if risk <= 0 or risk > atr * 2.5:
            return None
        ref = (low + high) / 2
        candidates = [float(recent.high.iloc[-10:].max()), ref + risk * 2.2, ref + risk * 3.0]
        targets = []
        for candidate in candidates:
            target = max(candidate, ref + risk * 1.25)
            if not targets or target > targets[-1] + risk * .15:
                targets.append(target)
        while len(targets) < 3:
            targets.append(ref + risk * TP_R_MULTIPLES[len(targets)])
        tps = targets[:3]
        if (tps[0] - ref) / risk < 1.2:
            return None
    else:
        resistance = float(recent.high.max())
        ema = float(c.ema20)
        center = max(price + atr * .08, min(resistance, ema + atr * .12))
        half = max(atr * .06, price * .00015)
        low, high = center - half, center + half
        if low <= price or low - price > atr * 1.15:
            return None
        sl = max(resistance + atr * .22, high + atr * .55)
        risk = sl - ((low + high) / 2)
        if risk <= 0 or risk > atr * 2.5:
            return None
        ref = (low + high) / 2
        candidates = [float(recent.low.iloc[-10:].min()), ref - risk * 2.2, ref - risk * 3.0]
        targets = []
        for candidate in candidates:
            target = min(candidate, ref - risk * 1.25)
            if not targets or target < targets[-1] - risk * .15:
                targets.append(target)
        while len(targets) < 3:
            targets.append(ref - risk * TP_R_MULTIPLES[len(targets)])
        tps = targets[:3]
        if (ref - tps[0]) / risk < 1.2:
            return None
    return {
        "entry_type": "LIMIT", "entry_price": None,
        "zone_low": round(low, digits), "zone_high": round(high, digits),
        "stop_loss": round(sl, digits), "tp1": round(tps[0], digits),
        "tp2": round(tps[1], digits), "tp3": round(tps[2], digits),
        "reference_entry": round(ref, digits),
        "risk_distance": round(risk, digits),
    }

def build_signal(asset, profile, analysis, data, now=None):
    now = now or utc_now()
    if not asset_market_is_open(asset, now):
        return None
    if analysis.get("direction") not in ("BUY", "SELL") or analysis.get("score", 0) < MIN_SCORE:
        return None
    if data is None or data.empty:
        return None
    direction = analysis["direction"]
    levels = build_limit_levels(asset, direction, data)
    # Do not invent a limit if there is no defensible structural zone.
    if levels is None:
        if not ALLOW_MARKET_ENTRIES:
            return None
        c = data.iloc[-1]
        px, atr = float(c.close), float(c.atr)
        risk = atr * 1.5
        digits = ASSETS[asset]["digits"]
        if direction == "BUY":
            sl, tps = px-risk, [px+risk*r for r in TP_R_MULTIPLES]
        else:
            sl, tps = px+risk, [px-risk*r for r in TP_R_MULTIPLES]
        levels = {"entry_type":"MARKET", "entry_price":round(px,digits),
                  "zone_low":None, "zone_high":None, "stop_loss":round(sl,digits),
                  "tp1":round(tps[0],digits), "tp2":round(tps[1],digits),
                  "tp3":round(tps[2],digits), "reference_entry":round(px,digits),
                  "risk_distance":round(risk,digits)}
    candle_time = data.index[-1].to_pydatetime()
    expiry = now + timedelta(minutes=PROFILES[profile]["validity_minutes"])
    signal = {
        "signal_key": make_signal_key(asset, profile, direction, candle_time),
        "asset": asset, "profile": profile, "direction": direction,
        "entry_type": levels["entry_type"], "entry_price": levels["entry_price"],
        "zone_low": levels["zone_low"], "zone_high": levels["zone_high"],
        "stop_loss": levels["stop_loss"], "tp1": levels["tp1"],
        "tp2": levels["tp2"], "tp3": levels["tp3"],
        "score": int(analysis["score"]), "grade": analysis["grade"],
        "risk_level": analysis["risk_level"],
        "session": get_market_session(now) if asset == "XAU/USD" else "Crypto 24/7",
        "candle_time": iso_time(candle_time), "generated_at": iso_time(now),
        "expires_at": iso_time(expiry), "status": "PENDING",
        "extension_count": 0, "last_review_at": None, "last_review_reason": None,
        "trade_opened_at": None, "closed_at": None,
    }
    return signal

def entry_text(signal):
    if signal.get("entry_type") == "MARKET":
        return f"MARKET: {format_price(signal.get('entry_price'), signal.get('asset'))}"
    a = signal.get("asset")
    return f"LIMIT: {format_price(signal.get('zone_low'), a)} – {format_price(signal.get('zone_high'), a)}"

def format_signal_message(signal):
    side = "🟢 BUY" if signal["direction"] == "BUY" else "🔴 SELL"
    asset = signal["asset"]
    return (
        f"🟡 AFG GOLD V2\n\nAsset: {asset}\nProfile: {signal['profile']}\n"
        f"Direction: {side}\n{entry_text(signal)}\n"
        f"SL: {format_price(signal['stop_loss'], asset)}\n"
        f"TP1: {format_price(signal['tp1'], asset)}\n"
        f"TP2: {format_price(signal['tp2'], asset)}\n"
        f"TP3: {format_price(signal['tp3'], asset)}\n"
        f"Score: {signal['score']}/100 | Grade: {signal['grade']}\n"
        f"Risk: {signal['risk_level']} | Session: {signal['session']}\n"
        f"Published: {signal['generated_at']}\nExpires: {signal['expires_at']}\n\n"
        "Analytical signal only. No broker order has been placed."
    )

# ---------------- Supabase ----------------

def supabase_headers():
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise ValueError("تنظیمات Supabase در Streamlit Secrets ناقص است.")
    return {"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}",
            "Content-Type": "application/json"}

def supabase_request(method, table, params=None, payload=None, prefer=None):
    headers = supabase_headers()
    if prefer:
        headers["Prefer"] = prefer
    response = requests.request(method, f"{SUPABASE_URL}/rest/v1/{table}",
        headers=headers, params=params, json=payload, timeout=20)
    if response.status_code >= 400:
        raise RuntimeError(f"Supabase {table}: HTTP {response.status_code}: {response.text[:300]}")
    return response.json() if response.text.strip() else []

def get_existing_signal(key):
    rows = supabase_request("GET", "signals", {
        "select":"*", "signal_key":f"eq.{key}", "limit":"1"})
    return rows[0] if rows else None

def save_signal_immutable(signal):
    old = get_existing_signal(signal["signal_key"])
    if old:
        return old, False
    rows = supabase_request("POST", "signals", {"on_conflict":"signal_key"}, signal,
        "resolution=ignore-duplicates,return=representation")
    if rows:
        return rows[0], True
    old = get_existing_signal(signal["signal_key"])
    if old:
        return old, False
    raise RuntimeError("ثبت سیگنال تأیید نشد.")

def get_active_signals(asset=None):
    params = {"select":"*", "status":"in.(PENDING,ACTIVE)", "order":"generated_at.desc", "limit":"100"}
    if asset:
        params["asset"] = f"eq.{asset}"
    return supabase_request("GET", "signals", params)

def update_signal_lifecycle(key, changes):
    allowed = {"status","expires_at","extension_count","last_review_at",
               "last_review_reason","trade_opened_at","closed_at"}
    if not changes or not set(changes).issubset(allowed):
        raise ValueError("تغییر فیلدهای ثابت سیگنال مجاز نیست.")
    return supabase_request("PATCH","signals",{"signal_key":f"eq.{key}"},changes,"return=minimal")

def get_outbox_record(key):
    rows = supabase_request("GET","telegram_outbox",{
        "select":"*","signal_key":f"eq.{key}","limit":"1"})
    return rows[0] if rows else None

def update_outbox(key, status, error=None, message_id=None):
    ch = {"status":status,"updated_at":iso_time(utc_now())}
    if error is not None: ch["error_message"] = str(error)[:900]
    if message_id is not None: ch["telegram_message_id"] = message_id
    if status == "SENT": ch["sent_at"] = iso_time(utc_now())
    return supabase_request("PATCH","telegram_outbox",{"signal_key":f"eq.{key}"},ch,"return=minimal")

def send_telegram_once(signal_key, message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return {"sent":False,"status":"NOT_CONFIGURED"}
    if get_outbox_record(signal_key):
        return {"sent":False,"status":"EXISTS","reason":"ارسال تکراری خودکار ممنوع است."}
    payload = {"signal_key":signal_key,"status":"SENDING","message_payload":{"text":message}}
    inserted = supabase_request("POST","telegram_outbox",{"on_conflict":"signal_key"},payload,
        "resolution=ignore-duplicates,return=representation")
    if not inserted:
        return {"sent":False,"status":"EXISTS"}
    try:
        r = requests.post(f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id":TELEGRAM_CHAT_ID,"text":message},timeout=15)
        body = r.json()
    except Exception as exc:
        try: update_outbox(signal_key,"UNKNOWN",str(exc))
        except Exception: pass
        return {"sent":False,"status":"UNKNOWN"}
    if r.ok and body.get("ok"):
        update_outbox(signal_key,"SENT",message_id=body.get("result",{}).get("message_id"))
        return {"sent":True,"status":"SENT"}
    update_outbox(signal_key,"FAILED",body.get("description","Telegram rejected request"))
    return {"sent":False,"status":"FAILED","reason":body.get("description")}

def publish_signal(signal):
    if not asset_market_is_open(signal["asset"]):
        return {"published":False,"reason":"بازار بسته است."}
    saved, inserted = save_signal_immutable(signal)
    if not inserted:
        return {"published":False,"reason":"این سیگنال قبلاً ثبت شده است.","signal":saved}
    telegram = send_telegram_once(saved["signal_key"],format_signal_message(saved))
    return {"published":True,"signal":saved,"telegram":telegram}

# ---------------- Lifecycle review ----------------

def check_limit_fill(signal, candle):
    if signal.get("status") != "PENDING" or signal.get("entry_type") != "LIMIT":
        return False
    ct = candle.name.to_pydatetime()
    pub = parse_time(signal.get("generated_at"))
    if pub and ct <= pub:
        return False
    return bool(float(candle.low) <= float(signal["zone_high"]) and
                float(candle.high) >= float(signal["zone_low"]))

def review_pending_signal(signal, current_data, analysis):
    if signal.get("status") != "PENDING" or signal.get("entry_type") != "LIMIT":
        return "NO_ACTION"
    now = utc_now()
    exp = parse_time(signal.get("expires_at"))
    if exp is None or now < exp:
        return "NOT_DUE"
    asset = signal.get("asset","XAU/USD")
    if not asset_market_is_open(asset,now) or current_data is None or current_data.empty:
        return "REVIEW_DEFERRED"
    expected = "BULLISH" if signal["direction"] == "BUY" else "BEARISH"
    structure = analysis.get("structure",{})
    trend_valid = analysis.get("trend_4h") == expected and analysis.get("trend_1h") == expected
    px = float(current_data.iloc[-1].close)
    lo, hi = float(signal["zone_low"]), float(signal["zone_high"])
    actionable = px > hi if signal["direction"] == "BUY" else px < lo
    if trend_valid and structure.get("direction") == expected and actionable:
        count = int(signal.get("extension_count") or 0)
        expiry = now + timedelta(minutes=PROFILES[signal["profile"]]["validity_minutes"])
        update_signal_lifecycle(signal["signal_key"],{
            "expires_at":iso_time(expiry),"extension_count":count+1,
            "last_review_at":iso_time(now),
            "last_review_reason":"ساختار معتبر؛ محدوده ثابت ورود هنوز قابل اقدام است."})
        return "EXTENDED"
    update_signal_lifecycle(signal["signal_key"],{
        "status":"INVALIDATED","last_review_at":iso_time(now),
        "last_review_reason":"ساختار یا قابلیت اقدام محدوده ثابت ورود از بین رفته است."})
    return "INVALIDATED"

def manage_lifecycle_for_asset(asset, profile, d4, d1, d15, de):
    records = get_active_signals(asset)
    analysis = analyze_profile(profile,d4,d1,d15,de)
    events = []
    for signal in records:
        if signal.get("profile") != profile or signal.get("status") != "PENDING":
            continue
        if signal.get("entry_type") == "LIMIT" and check_limit_fill(signal,de.iloc[-1]):
            now = utc_now()
            update_signal_lifecycle(signal["signal_key"],{
                "status":"ACTIVE","trade_opened_at":iso_time(now),
                "last_review_at":iso_time(now),
                "last_review_reason":"تماس کندل با محدوده ثبت شد؛ پرشدن واقعی بروکر تأیید نشده است."})
            events.append("تماس تخمینی با محدوده Limit")
        else:
            result = review_pending_signal(signal,de,analysis)
            if result not in ("NOT_DUE","NO_ACTION"):
                events.append(result)
    return events

def countdown(expires):
    exp = parse_time(expires)
    if not exp: return "نامشخص"
    sec = int((exp-utc_now()).total_seconds())
    if sec <= 0: return "زمان بازبینی رسیده"
    h, r = divmod(sec,3600)
    m,s = divmod(r,60)
    return f"{h:02d}:{m:02d}:{s:02d}"

# ---------------- Dashboard ----------------

def display_signal(signal):
    asset = signal.get("asset","XAU/USD")
    direction = signal.get("direction","—")
    st.markdown("### " + ("🟢 BUY" if direction=="BUY" else "🔴 SELL" if direction=="SELL" else direction))
    c1,c2,c3 = st.columns(3)
    c1.metric("دارایی",asset)
    c2.metric("سبک",signal.get("profile","—"))
    c3.metric("امتیاز",f"{signal.get('score',0)}/100")
    st.write("**ورود:**",entry_text(signal))
    a,b = st.columns(2)
    a.metric("Stop Loss",format_price(signal.get("stop_loss"),asset))
    b.metric("وضعیت",signal.get("status","—"))
    x,y,z = st.columns(3)
    x.metric("TP1",format_price(signal.get("tp1"),asset))
    y.metric("TP2",format_price(signal.get("tp2"),asset))
    z.metric("TP3",format_price(signal.get("tp3"),asset))
    number = signal.get("id")
    st.caption(f"شماره سیگنال: #{number if number is not None else 'در انتظار ثبت'}")
    st.caption(f"درجه: {signal.get('grade','—')} | ریسک: {signal.get('risk_level','—')} | سشن: {signal.get('session','—')}")
    st.caption(f"اعتبار: {countdown(signal.get('expires_at'))} | شناسه: {str(signal.get('signal_key',''))[:12]}")

st.markdown('<div class="small-muted">RULE-BASED MULTI-TIMEFRAME TREND FOLLOWING</div>',unsafe_allow_html=True)
st.markdown('<div class="gold-title">🟡 AFG GOLD V2</div>',unsafe_allow_html=True)
st.caption("XAU/USD • BTC/USD | تحلیل چندتایم‌فریمی قانون‌محور")

now = utc_now()
with st.sidebar:
    st.markdown("## 🟡 AFG GOLD V2")
    selected_asset = st.selectbox("دارایی",list(ASSETS.keys()))
    selected_profile = st.selectbox("سبک معامله",list(PROFILES.keys()),index=1)
    st.caption(f"اعتبار سیگنال: {PROFILES[selected_profile]['validity_minutes']} دقیقه")
    st.caption(f"حداقل امتیاز: {MIN_SCORE}/100")
    st.caption("ورود Limit اولویت دارد؛ بدون ناحیه معتبر سیگنال صادر نمی‌شود.")
    if st.button("🔄 تازه‌سازی داشبورد"):
        st.cache_data.clear()
        st.rerun()

market_open = asset_market_is_open(selected_asset,now)
c1,c2,c3 = st.columns(3)
c1.metric("دارایی انتخاب‌شده",selected_asset)
c2.metric("وضعیت بازار","OPEN" if market_open else "CLOSED")
c3.metric("سشن",get_market_session(now) if selected_asset=="XAU/USD" else "Crypto 24/7")

with st.expander("وضعیت اتصال‌ها",expanded=False):
    x,y,z = st.columns(3)
    x.write("Twelve Data: " + ("تنظیم شده" if TWELVE_DATA_API_KEY else "نیاز به کلید"))
    y.write("Supabase: " + ("تنظیم شده" if SUPABASE_URL and SUPABASE_KEY else "نیاز به تنظیم"))
    z.write("Telegram: " + ("تنظیم شده" if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID else "نیاز به تنظیم"))
    st.caption("تنظیم بودن کلیدها به معنی آزمایش موفق اتصال نیست.")

st.divider()
st.subheader("تحلیل و تولید سیگنال")
if not market_open:
    st.warning("بازار طلا بسته است؛ تولید سیگنال جدید متوقف شده است.")
if st.button("⚡ تحلیل بازار",type="primary",disabled=not market_open):
    try:
        with st.spinner("دریافت داده زنده و تحلیل..."):
            d4,d1,d15,de = load_profile_data(selected_asset,selected_profile)
            analysis = analyze_profile(selected_profile,d4,d1,d15,de)
            st.session_state["analysis"] = analysis
            lifecycle_events = manage_lifecycle_for_asset(selected_asset,selected_profile,d4,d1,d15,de)
            if lifecycle_events:
                st.session_state["lifecycle_events"] = lifecycle_events
            candidate = build_signal(selected_asset,selected_profile,analysis,de)
            if candidate is None:
                st.info("سیگنال مناسب پیدا نشد. سیستم برای جلوگیری از ورود ضعیف منتظر می‌ماند.")
            else:
                result = publish_signal(candidate)
                if result.get("published"):
                    st.success("سیگنال جدید در Supabase ثبت شد.")
                    st.session_state["latest_signal"] = result["signal"]
                    tg = result.get("telegram",{})
                    if tg.get("sent"):
                        st.success("اعلان تلگرام ارسال شد.")
                    else:
                        st.warning("وضعیت تلگرام: "+str(tg.get("status","نامشخص")))
                else:
                    st.info(result.get("reason","سیگنال منتشر نشد."))
    except Exception as exc:
        st.error(f"خطا در تحلیل یا ذخیره‌سازی: {exc}")

if st.session_state.get("lifecycle_events"):
    st.caption("بررسی سیگنال‌های قبلی: " + "، ".join(st.session_state["lifecycle_events"]))

if "analysis" in st.session_state:
    a = st.session_state["analysis"]
    with st.expander("جزئیات تحلیل",expanded=False):
        p,q,r = st.columns(3)
        p.metric("روند 4H",a.get("trend_4h","—"))
        q.metric("روند 1H",a.get("trend_1h","—"))
        r.metric("روند 15M",a.get("trend_15m","—"))
        st.write("Momentum:",a.get("momentum","—"))
        st.write("Volatility:",a.get("volatility","—"))
        st.write("ADX:",round(a["adx"],2) if a.get("adx") is not None else "—")
        st.write("نتیجه:",a.get("reason","—"))
        if a.get("score_details"):
            st.json(a["score_details"])

st.divider()
st.subheader("سیگنال‌های فعال")
try:
    records = get_active_signals(selected_asset)
    if not records:
        st.info("سیگنال فعالی برای این دارایی وجود ندارد.")
    for item in records:
        with st.expander(f"{item.get('direction')} | {item.get('profile')} | {item.get('status')}"):
            display_signal(item)
except Exception as exc:
    st.error(f"خواندن سیگنال‌ها از Supabase ناموفق بود: {exc}")

st.divider()
st.markdown("""
<div style="text-align:center;color:#a28dbb;font-size:12px">
AFG GOLD V2<br>Rule-Based Multi-Timeframe Trend Following<br>
XAU/USD + BTC/USD
</div>
""",unsafe_allow_html=True)
st.caption(
    "این نرم‌افزار فقط ابزار تحلیل است و سفارش بروکری اجرا نمی‌کند. "
    "برخورد کندل با محدوده Limit فقط تخمین است و تأیید اجرای بروکر نیست. "
    "قیمت‌های Entry/SL/TP برآوردهای تحلیلی بر اساس داده و ساختار هستند و تضمین دقت یا سودآوری نیستند. "
    "برنامه تعطیلات و وقفه‌های خاص بروکر طلا را به‌طور کامل نمی‌شناسد."
)
