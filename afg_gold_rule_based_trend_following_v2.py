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

ASSET = "XAU/USD"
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
def get_candles(api_key, interval, outputsize=500):
    if not api_key:
        raise ValueError("TWELVE_DATA_API_KEY در Streamlit Secrets تنظیم نشده است.")
    response = requests.get(
        "https://api.twelvedata.com/time_series",
        params={
            "symbol": ASSET, "interval": interval,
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

def make_signal_key(profile, direction, candle_time):
    raw = f"{ASSET}|{profile}|{direction}|{candle_time.isoformat()}"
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
                             structure, momentum, pullback, volatility, adx):
    """Maximum 100; signal eligibility threshold is 40 for every profile."""
    if direction not in ("BUY", "SELL"):
        return 0, {}
    expected = "BULLISH" if direction == "BUY" else "BEARISH"
    points = {
        "higher_timeframe": 25 if trend_4h == expected else 0,
        "medium_timeframe": 20 if trend_1h == expected else 0,
        "entry_timeframe": 15 if trend_entry == expected else 0,
        "structure": 15 if structure.get("direction") == expected else 0,
        "momentum": 15 if momentum == expected else 0,
        "pullback": 10 if pullback else 0,
    }
    score = sum(points.values())
    if volatility == "VERY_HIGH":
        score -= 12
    elif volatility in ("HIGH", "UNKNOWN"):
        score -= 5
    if not np.isfinite(adx):
        score -= 5
    elif adx < 15:
        score -= 12
    elif adx < 20:
        score -= 5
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
    score, details = calculate_weighted_score(
        direction, t4, t1, te, structure, momentum, pullback, volatility, adx
    )
    if score < PROFILES[profile]["min_score"]:
        direction = "WAIT"
    return {
        "direction": direction, "score": score, "grade": determine_grade(score),
        "risk_level": determine_risk_level(score, volatility),
        "trend_4h": t4, "trend_1h": t1, "trend_15m": t15,
        "entry_trend": te, "structure": structure, "momentum": momentum,
        "pullback": pullback, "volatility": volatility, "adx": adx,
        "score_details": details,
        "reason": "شرایط تحلیلی تأیید شد." if direction != "WAIT" else "امتیاز کمتر از حداقل ۴۰ است.",
    }

# ---------------- Entry / SL / TP ----------------

def determine_entry_type(direction, data):
    expected = "BULLISH" if direction == "BUY" else "BEARISH"
    if analyze_pullback(data, expected):
        return "LIMIT"
    cur = data.iloc[-1]
    if abs(cur["close"] - cur["ema20"]) > cur["atr"] * 1.25:
        return "WAIT"
    return "MARKET"

def calculate_trade_levels(direction, entry_type, market_price, atr):
    if direction not in ("BUY", "SELL") or entry_type not in ("MARKET", "LIMIT"):
        raise ValueError("نوع ورود یا جهت معامله نامعتبر است.")
    market_price, atr = float(market_price), float(atr)
    if not np.isfinite(market_price) or not np.isfinite(atr) or market_price <= 0 or atr <= 0:
        raise ValueError("قیمت یا ATR معتبر نیست.")
    if entry_type == "MARKET":
        entry_price, zone_low, zone_high = round(market_price, 2), None, None
        reference = entry_price
    else:
        center = market_price - atr * 0.35 if direction == "BUY" else market_price + atr * 0.35
        half = atr * 0.10
        zone_low, zone_high = round(center - half, 2), round(center + half, 2)
        entry_price = None
        reference = (zone_low + zone_high) / 2
    distance = atr * 1.5
    if direction == "BUY":
        sl = reference - distance
        tps = [reference + distance * r for r in TP_R_MULTIPLES]
    else:
        sl = reference + distance
        tps = [reference - distance * r for r in TP_R_MULTIPLES]
    return {
        "entry_type": entry_type, "entry_price": entry_price,
        "zone_low": zone_low, "zone_high": zone_high,
        "stop_loss": round(sl, 2), "tp1": round(tps[0], 2),
        "tp2": round(tps[1], 2), "tp3": round(tps[2], 2),
    }

def build_signal(profile, analysis, data_entry, now=None):
    now = now or utc_now()
    if not gold_market_is_open(now) or analysis.get("direction") not in ("BUY", "SELL"):
        return None
    if analysis.get("score", 0) < 40 or data_entry is None or data_entry.empty:
        return None
    cur = data_entry.iloc[-1]
    direction = analysis["direction"]
    entry_type = determine_entry_type(direction, data_entry)
    if entry_type not in ("MARKET", "LIMIT"):
        return None
    levels = calculate_trade_levels(direction, entry_type, cur["close"], cur["atr"])
    candle_time = data_entry.index[-1].to_pydatetime()
    expiry = now + timedelta(minutes=PROFILES[profile]["validity_minutes"])
    return {
        "signal_key": make_signal_key(profile, direction, candle_time),
        "asset": ASSET, "profile": profile, "direction": direction,
        "entry_type": levels["entry_type"], "entry_price": levels["entry_price"],
        "zone_low": levels["zone_low"], "zone_high": levels["zone_high"],
        "stop_loss": levels["stop_loss"], "tp1": levels["tp1"],
        "tp2": levels["tp2"], "tp3": levels["tp3"],
        "score": int(analysis["score"]), "grade": analysis["grade"],
        "risk_level": analysis["risk_level"], "session": get_market_session(now),
        "candle_time": iso_time(candle_time), "generated_at": iso_time(now),
        "expires_at": iso_time(expiry), "status": "PENDING",
        "extension_count": 0, "last_review_at": None, "last_review_reason": None,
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

def get_existing_signal(key):
    rows = supabase_request("GET", "signals", {
        "select": "*", "signal_key": f"eq.{key}", "limit": "1"
    })
    return rows[0] if rows else None

def save_signal_immutable(signal):
    existing = get_existing_signal(signal["signal_key"])
    if existing:
        return existing, False
    rows = supabase_request(
        "POST", "signals", {"on_conflict": "signal_key"}, signal,
        prefer="resolution=ignore-duplicates,return=representation",
    )
    if rows:
        return rows[0], True
    existing = get_existing_signal(signal["signal_key"])
    if existing:
        return existing, False
    raise RuntimeError("ثبت سیگنال تأیید نشد.")

def get_active_signals():
    return supabase_request("GET", "signals", {
        "select": "*", "status": "in.(PENDING,ACTIVE)",
        "order": "generated_at.desc", "limit": "100",
    })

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
    if not gold_market_is_open():
        return {"published": False, "reason": "بازار بسته است."}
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
    expiry = parse_time(signal.get("expires_at"))
    if expiry is None or now < expiry:
        return "NOT_DUE"
    if not gold_market_is_open(now) or current_data is None or current_data.empty:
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
        new_expiry = now + timedelta(minutes=PROFILES[signal["profile"]]["validity_minutes"])
        update_signal_lifecycle(signal["signal_key"], {
            "expires_at": iso_time(new_expiry), "extension_count": count + 1,
            "last_review_at": iso_time(now),
            "last_review_reason": "ساختار معتبر است؛ محدوده ورود ثابت و قابل اقدام باقی مانده است.",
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
    if expiry and utc_now() >= expiry:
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

def load_profile_data(profile):
    d4 = add_indicators(get_candles(TWELVE_DATA_API_KEY, "4h"))
    d1 = add_indicators(get_candles(TWELVE_DATA_API_KEY, "1h"))
    d15 = add_indicators(get_candles(TWELVE_DATA_API_KEY, "15min"))
    de = add_indicators(get_candles(TWELVE_DATA_API_KEY, PROFILES[profile]["timeframe"]))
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
    st.caption(f"Signal ID: {str(signal.get('signal_key', ''))[:16]}")

st.markdown('<div class="small-muted">RULE-BASED MULTI-TIMEFRAME TREND FOLLOWING</div>', unsafe_allow_html=True)
st.markdown('<div class="gold-title">🟡 AFG GOLD V2</div>', unsafe_allow_html=True)
st.caption("XAU/USD • سیستم تحلیل تکنیکال قانون‌محور")

now = utc_now()
market_open = gold_market_is_open(now)
c1, c2, c3 = st.columns(3)
c1.metric("دارایی", ASSET)
c2.metric("وضعیت بازار", "OPEN" if market_open else "CLOSED")
c3.metric("سشن", get_market_session(now))

st.sidebar.markdown("## 🟡 AFG GOLD V2")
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
    st.warning("بازار طلا بسته است؛ تولید سیگنال جدید و اعلان تلگرام غیرفعال است.")
if st.button("⚡ تحلیل بازار و تولید سیگنال", type="primary", disabled=not market_open):
    try:
        with st.spinner("در حال دریافت داده و تحلیل تایم‌فریم‌ها..."):
            d4, d1, d15, de = load_profile_data(selected_profile)
            analysis = analyze_profile(selected_profile, d4, d1, d15, de)
            st.session_state["latest_analysis"] = analysis
            candidate = build_signal(selected_profile, analysis, de)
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
    st.write("Volatility:", a.get("volatility", "—"))
    st.write("ADX:", round(a["adx"], 2) if a.get("adx") is not None else "—")
    st.write("نتیجه:", a.get("reason", "—"))

st.divider()
st.subheader("سیگنال‌های ذخیره‌شده")
try:
    records = get_active_signals()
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
XAU/USD ONLY
</div>
""", unsafe_allow_html=True)
st.caption(
    "این نرم‌افزار ابزار تحلیلی است و سفارش بروکری اجرا نمی‌کند. "
    "برخورد کندل با محدوده Limit فقط تخمین است، نه تأیید اجرای بروکر. "
    "زمان‌بندی بازار تقریبی است و تعطیلات/وقفه‌های خاص بروکر ممکن است متفاوت باشد."
)
