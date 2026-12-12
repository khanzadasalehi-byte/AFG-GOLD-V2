"""AFG GOLD autonomous market scanner.

Runs independently of Streamlit. It uses the same Rule-Based Trend Following
functions and thresholds as the website, scans XAU/USD and BTC/USD for all
three profiles, persists immutable snapshots to Supabase, and sends Telegram
alerts through the shared telegram_outbox duplicate guard. Timeframe pairs are evaluated dynamically.
"""
import os
import sys
import time
import hashlib
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests
import pandas as pd
import numpy as np

TIMEOUT = 25
OUTPUT_M1 = 500
OUTPUT_M15 = 300
OUTPUT_H1 = 300
OUTPUT_H4 = 300
OUTPUT_D1 = 300
PROFILE_ADX = {"Scalping": 20, "Intraday": 20, "Swing": 20}
ASSETS = ("XAU/USD", "BTC/USD")
PROFILES = ("Scalping", "Intraday", "Swing")
ALLOCATIONS = (50, 30, 20)


def required_env(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing GitHub Actions secret: {name}")
    return value

TWELVE_DATA_API_KEY = required_env("TWELVE_DATA_API_KEY")
SUPABASE_URL = required_env("SUPABASE_URL").rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = required_env("SUPABASE_SERVICE_ROLE_KEY")
TELEGRAM_BOT_TOKEN = required_env("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = required_env("TELEGRAM_CHAT_ID")

# Functions copied from the canonical Streamlit file use these same globals.
supabase_url = SUPABASE_URL
supabase_service_role_key = SUPABASE_SERVICE_ROLE_KEY


def supabase_ready():
    return bool(SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY)


def supabase_service_headers(prefer=None):
    headers = {"apikey": SUPABASE_SERVICE_ROLE_KEY, "Content-Type": "application/json"}
    if SUPABASE_SERVICE_ROLE_KEY.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {SUPABASE_SERVICE_ROLE_KEY}"
    if prefer:
        headers["Prefer"] = prefer
    return headers


def fetch_candles(symbol, interval, outputsize):
    params = {
        "symbol": symbol, "interval": interval, "outputsize": outputsize,
        "apikey": TWELVE_DATA_API_KEY, "format": "JSON", "timezone": "UTC",
    }
    response = None
    for attempt in range(3):
        response = requests.get("https://api.twelvedata.com/time_series", params=params, timeout=TIMEOUT)
        if response.status_code != 429:
            break
        retry_after = response.headers.get("Retry-After")
        try:
            wait_seconds = float(retry_after) if retry_after else 20 * (attempt + 1)
        except (TypeError, ValueError):
            wait_seconds = 20 * (attempt + 1)
        if attempt < 2:
            time.sleep(min(max(wait_seconds, 5), 60))
    if response is None or response.status_code == 429:
        raise RuntimeError(f"Twelve Data rate limit for {symbol} {interval}; no signal generated.")
    response.raise_for_status()
    payload = response.json()
    if "values" not in payload:
        raise RuntimeError(f"Twelve Data {symbol} {interval}: {payload.get('message', payload.get('code', 'no candle data'))}")
    frame = pd.DataFrame(payload["values"])
    for col in ("open", "high", "low", "close"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["datetime", "open", "high", "low", "close"])
    if frame.empty:
        raise RuntimeError(f"Twelve Data returned no usable candles for {symbol} {interval}.")
    return frame.sort_values("datetime").set_index("datetime")


def get_live_quote(symbol):
    response = requests.get(
        "https://api.twelvedata.com/price",
        params={"symbol": symbol, "apikey": TWELVE_DATA_API_KEY}, timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    if "price" not in payload:
        raise RuntimeError(payload.get("message", "Live quote unavailable"))
    price = float(payload["price"])
    if not np.isfinite(price) or price <= 0:
        raise RuntimeError("Twelve Data returned an invalid live quote.")
    return price, datetime.now(timezone.utc)


def supabase_get_latest_active(asset, profile):
    response = requests.get(
        f"{SUPABASE_URL}/rest/v1/signals",
        params={"select":"*", "asset":f"eq.{asset}", "profile":f"eq.{profile}",
                "status":"eq.ACTIVE", "order":"generated_at.desc", "limit":"1"},
        headers=supabase_service_headers(), timeout=TIMEOUT,
    )
    response.raise_for_status()
    rows=response.json()
    return rows[0] if rows else None


def supabase_get_active_signals_for_asset(asset):
    """Return all active profile snapshots for one asset, newest first."""
    response = requests.get(
        f"{SUPABASE_URL}/rest/v1/signals",
        params={"select":"*", "asset":f"eq.{asset}", "status":"eq.ACTIVE",
                "order":"generated_at.desc", "limit":"20"},
        headers=supabase_service_headers(), timeout=TIMEOUT,
    )
    response.raise_for_status()
    rows = response.json()
    return rows if isinstance(rows, list) else []


def supabase_find_same_setup(asset, profile, side, candle_time):
    stamp = pd.Timestamp(candle_time).isoformat()
    response = requests.get(
        f"{SUPABASE_URL}/rest/v1/signals",
        params={"select":"signal_key,status", "asset":f"eq.{asset}",
                "profile":f"eq.{profile}", "direction":f"eq.{side}",
                "candle_time":f"eq.{stamp}", "limit":"1"},
        headers=supabase_service_headers(), timeout=TIMEOUT,
    )
    response.raise_for_status()
    rows=response.json()
    return rows[0] if rows else None


def supabase_update_outbox(signal_key, values):
    response = requests.patch(
        f"{SUPABASE_URL}/rest/v1/telegram_outbox",
        params={"signal_key":f"eq.{signal_key}"}, json=values,
        headers=supabase_service_headers("return=minimal"), timeout=TIMEOUT,
    )
    response.raise_for_status()


def send_telegram(message):
    response=requests.post(
        f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
        data={"chat_id":TELEGRAM_CHAT_ID,"text":message,"disable_web_page_preview":True},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    payload=response.json()
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram rejected message: {payload}")
    return payload.get("result",{})


def send_once(signal, saved):
    key=str(saved.get("signal_key") or "")
    if not key:
        raise RuntimeError("Supabase did not return signal_key; Telegram blocked.")
    # Claim is shared with the website's outbox: only one sender can win.
    now=datetime.now(timezone.utc).isoformat()
    response=requests.post(
        f"{SUPABASE_URL}/rest/v1/telegram_outbox",
        params={"on_conflict":"signal_key"},
        json={"signal_key":key,"status":"PENDING","created_at":now,"updated_at":now},
        headers=supabase_service_headers("resolution=ignore-duplicates,return=representation"),
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    claimed=response.json()
    if not isinstance(claimed,list) or not claimed:
        print(f"{key}: Telegram already claimed by website/scanner; duplicate blocked.")
        return False
    try:
        result=send_telegram(telegram_signal_message(signal, signal["entry_type"],
            signal["entry_price"], signal["sl"], signal["tps"],
            (f"LIMIT ZONE: {signal['entry_low']:,.2f} — {signal['entry_high']:,.2f}" if signal["entry_type"]=="LIMIT"
             else f"Live MARKET quote: {signal['entry_price']:,.2f}")))
        supabase_update_outbox(key,{"status":"SENT","error":None,
            "telegram_message_id":result.get("message_id"),"sent_at":datetime.now(timezone.utc).isoformat(),
            "updated_at":datetime.now(timezone.utc).isoformat()})
        print(f"Telegram sent: {saved.get('asset')} / {saved.get('profile')} / {saved.get('direction')} / #{saved.get('signal_number')}")
        return True
    except Exception as exc:
        # A timeout/connection failure can be ambiguous; never auto-resend.
        try:
            supabase_update_outbox(key,{"status":"UNKNOWN","error":str(exc)[:1000],
                "updated_at":datetime.now(timezone.utc).isoformat()})
        except Exception as db_exc:
            print(f"WARNING: could not mark outbox UNKNOWN: {db_exc}",file=sys.stderr)
        raise RuntimeError(f"Telegram result ambiguous/failed; automatic resend blocked: {exc}")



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
    # MACD is a confirmation indicator inside the same Rule-Based Trend engine.
    macd_line = ema(df["close"], 12) - ema(df["close"], 26)
    macd_signal = ema(macd_line, 9)
    df["macd"] = macd_line
    df["macd_signal"] = macd_signal
    df["macd_hist"] = macd_line - macd_signal
    required = ["open", "high", "low", "close", "ema20", "ema50", "ema200",
                "rsi", "atr", "adx", "macd", "macd_signal", "macd_hist"]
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

def adaptive_targets(entry, stop, direction, atr_value=None, structural_levels=(), profile="Intraday"):
    """Return staged Rule-Based Trend targets at fixed risk multiples: 1R, 1.5R, 2R.

    The final target is exactly 2R from entry. ATR, structure and profile do not
    move profit targets; the stop distance alone defines R.
    """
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
    return [entry + direction * risk * multiple for multiple in (1.0, 1.5, 2.0)]

def structural_stop(entry, direction, atr_value, candles, profile="Intraday"):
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

    # Reject stops that are implausibly close or too far away; never force a trade.
    if not np.isfinite(risk) or risk < 0.50 * atr_value or risk > 4.00 * atr_value:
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
    profile = signal.get("profile", "Intraday")
    signal["price"] = price
    signal["sl"] = structural_stop(price, direction, volatility, entry_candles, profile)
    signal["tps"] = adaptive_targets(price, signal["sl"], direction, volatility,
                                      signal.get("target_levels", ()), profile)
    target_rrs = calculate_target_rrs(price, signal["sl"], signal["tps"])
    signal["target_rrs"] = target_rrs
    signal["rr"] = format_rr(target_rrs[2])
    signal["entry_low"] = price - 0.12 * volatility
    signal["entry_high"] = price + 0.12 * volatility
    signal["live_quote_time"] = quote_time
    signal["live_quote_source"] = "Twelve Data /price"
    return signal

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

def build_signal(entry_df, trend_df, min_adx, min_score, use_session,
                 entry_label="1M", trend_label="15M", profile="Intraday", asset="XAU/USD"):
    """The only signal engine; each profile supplies its own confirmed entry/trend pair."""
    a = add_indicators(entry_df)
    b = add_indicators(trend_df)
    if min(len(a), len(b)) < 5:
        raise ValueError(f"Not enough historical {entry_label} and {trend_label} candles for indicator calculations.")

    # Evaluate only the latest completed candles from the selected profile pair.
    x, p = a.iloc[-2], a.iloc[-3]
    trend = b.iloc[-2]
    now = datetime.now(timezone.utc)
    session, in_session = market_session(now)
    market_open, market_state = gold_market_is_open(now) if asset == "XAU/USD" else (True, "24/7 MARKET")

    # Mandatory Rule-Based Trend conditions. The engine may test different
    # timeframe pairs; no single pair is hard-coded as the only valid choice.
    recent = a.iloc[-5:-2]
    trend_bullish = trend.ema20 > trend.ema50 > trend.ema200 and trend.close > trend.ema200
    trend_bearish = trend.ema20 < trend.ema50 < trend.ema200 and trend.close < trend.ema200
    entry_bullish = x.ema20 > x.ema50 > x.ema200 and x.close > x.ema200
    entry_bearish = x.ema20 < x.ema50 < x.ema200 and x.close < x.ema200
    pullback_buy = bool((recent["low"] <= recent["ema20"] + 0.35 * recent["atr"]).any())
    pullback_sell = bool((recent["high"] >= recent["ema20"] - 0.35 * recent["atr"]).any())
    macd_buy = x.macd > x.macd_signal and x.macd_hist > 0
    macd_sell = x.macd < x.macd_signal and x.macd_hist < 0
    long_checks = {
        f"{trend_label} bullish EMA20/50/200 trend": bool(trend_bullish),
        f"{entry_label} bullish EMA20/50/200 alignment": bool(entry_bullish),
        "ADX(14) >= 20": bool(x.adx >= 20),
        "RSI(14) bullish zone 50-68": bool(50 <= x.rsi <= 68),
        "MACD(12,26,9) bullish confirmation": bool(macd_buy),
        "Recent pullback toward EMA20": pullback_buy,
        "Bullish trend-momentum resumption": bool(x.close > x.open and x.close > p.close and x.close > x.ema20),
        "Price above EMA20": bool(x.close > x.ema20),
    }
    short_checks = {
        f"{trend_label} bearish EMA20/50/200 trend": bool(trend_bearish),
        f"{entry_label} bearish EMA20/50/200 alignment": bool(entry_bearish),
        "ADX(14) >= 20": bool(x.adx >= 20),
        "RSI(14) bearish zone 32-50": bool(32 <= x.rsi <= 50),
        "MACD(12,26,9) bearish confirmation": bool(macd_sell),
        "Recent pullback toward EMA20": pullback_sell,
        "Bearish trend-momentum resumption": bool(x.close < x.open and x.close < p.close and x.close < x.ema20),
        "Price below EMA20": bool(x.close < x.ema20),
    }
    def weighted_score(rules, direction):
        values = list(rules.values())
        # The hard gates are binary; this score ranks only the strength of a
        # setup that is otherwise being evaluated. It is not win probability.
        rsi_ideal = 59.0 if direction == "BUY" else 41.0
        rsi_quality = max(0.5, 1.0 - abs(float(x.rsi) - rsi_ideal) / 18.0)
        adx_quality = min(max(float(x.adx) / 35.0, 0.0), 1.0)
        parts = [
            20.0 * bool(values[0]), 15.0 * bool(values[1]),
            15.0 * adx_quality, 10.0 * rsi_quality,
            10.0 * bool(values[4]), 10.0 * bool(values[5]),
            10.0 * bool(values[6]), 10.0 * bool(values[7]),
        ]
        return int(round(sum(parts)))

    long_score = weighted_score(long_checks, "BUY")
    short_score = weighted_score(short_checks, "SELL")
    side = "BUY" if long_score > short_score else "SELL" if short_score > long_score else "WAIT"
    checks = long_checks if side == "BUY" else short_checks if side == "SELL" else {}
    score = max(long_score, short_score) if side != "WAIT" else 0
    setup_type = "TREND"
    pair_alignment_failed = side in ("BUY", "SELL") and not ((side == "BUY" and entry_bullish and trend_bullish) or (side == "SELL" and entry_bearish and trend_bearish))
    if use_session and not in_session:
        side = "WAIT"
    if not market_open:
        side = "WAIT"
    # Score threshold is an additional gate; every listed strategy condition is mandatory.
    if score < min_score or not checks or not all(bool(passed) for passed in checks.values()):
        side = "WAIT"
    if side == "WAIT":
        score = 0


    price = float(x.close)
    volatility = float(x.atr)
    if not np.isfinite(volatility) or volatility <= 0:
        raise ValueError("ATR could not be calculated from the returned candles.")
    closed_a = a.iloc[:-1]
    risk_candles = closed_a.iloc[-20:]
    if len(risk_candles) < 5:
        raise ValueError("Not enough completed candles to identify market structure.")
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
    if side in ("BUY", "SELL"):
        direction = 1 if side == "BUY" else -1
        try:
            sl = structural_stop(price, direction, volatility, a, profile)
        except ValueError as stop_error:
            side = "WAIT"
            score = 0
            checks = {}
            direction = 0
            sl = np.nan
            reason = f"WAIT — NO VALID STRUCTURAL STOP: {stop_error}"
        entry_low, entry_high = price - 0.12 * volatility, price + 0.12 * volatility
    else:
        sl = risk = entry_low = entry_high = np.nan
        direction = 0
    if side != "WAIT":
        tps = adaptive_targets(price, sl, direction, volatility,
                               [v for v in (pivot_lows[-30:] + pivot_highs[-30:]) if np.isfinite(v)], profile)
        rr_values = calculate_target_rrs(price, sl, tps)
        rr_text = format_rr(rr_values[2])
        invalidation = sl
        grade = "A+" if score >= 90 else "A" if score >= 80 else "B" if score >= 65 else "C"
        risk_label = "LOW RISK" if score >= 90 else "MODERATE RISK" if score >= 65 else "HIGHER RISK"
        reason = "Rule-Based Trend conditions aligned" if score >= 85 else "Rule-Based Trend setup confirmed"
    else:
        tps = [np.nan, np.nan, np.nan]
        rr_text, invalidation, grade, risk_label = "—", np.nan, "—", "NO TRADE"
        reason = (market_state if not market_open else
                  "WAIT: selected entry and trend timeframe directions are not aligned" if pair_alignment_failed else
                  "WAIT FOR A VALID TREND SETUP")
    trend_direction = ("BULLISH" if trend.ema20 > trend.ema50 and trend.close > trend.ema200
                       else "BEARISH" if trend.ema20 < trend.ema50 and trend.close < trend.ema200
                       else "NEUTRAL")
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
        "trend_15m": trend_direction if trend_label == "15M" else "—",
        "trend_1h": trend_direction if trend_label == "1H" else "—",
        "trend_4h": trend_direction if trend_label == "4H" else "—",
        "trend_1d": trend_direction if trend_label == "1D" else "—",
        "trend_direction": trend_direction,
        "ema20_trend": float(trend.ema20), "ema20_entry": float(x.ema20), "entry_label": entry_label,
        "profile": profile, "trend_label": trend_label,
        "setup_type": setup_type if side != "WAIT" else "WAIT",
        "candle_time": a.index[-2],
        "signal_number": None,
    }

def build_rule_based_trend_signal(entry_df, base_trend_df, min_adx, min_score,
                                 use_session, profile="Intraday", asset="XAU/USD",
                                 entry_label="1M", base_trend_label="15M"):
    """Run the unchanged Rule-Based Trend scoring engine on the profile's entry TF."""
    if min(len(entry_df), len(base_trend_df)) < 205:
        raise ValueError(f"Rule-Based Trend needs at least 205 {entry_label}/{base_trend_label} candles.")
    signal = build_signal(
        entry_df, base_trend_df, min_adx, min_score, use_session,
        entry_label, base_trend_label, profile, asset
    )
    signal["limit_reference_buy"] = np.nan
    signal["limit_reference_sell"] = np.nan
    signal["entry_label"] = entry_label
    signal["trend_label"] = base_trend_label
    signal["profile"] = profile
    signal["asset"] = asset
    signal["setup_type"] = "TREND" if signal.get("side") in ("BUY", "SELL") else "WAIT"
    signal["checks"] = dict(signal.get("checks") or {})
    signal["checks"]["Rule-Based Trend Following"] = signal.get("side") in ("BUY", "SELL")
    return signal


def timeframe_trend(frame, label):
    """Classify a completed higher timeframe candle using the app's EMA trend rule."""
    if frame is None or len(frame) < 205:
        raise ValueError(f"Not enough raw {label} candles to calculate EMA200 trend.")
    data = add_indicators(frame)
    if len(data) < 5:
        raise ValueError(f"Not enough valid {label} candles after EMA200 calculation.")
    candle = data.iloc[-2]  # newest provider candle may still be forming
    if candle.ema20 > candle.ema50 and candle.close > candle.ema200:
        return "BUY"
    if candle.ema20 < candle.ema50 and candle.close < candle.ema200:
        return "SELL"
    return "NEUTRAL"


PROFILE_TIMEFRAMES = {
    "Scalping": {"direction": ("M15", "M1"), "entry": "M1", "base": "M15"},
    "Intraday": {"direction": ("H4", "H1"), "entry": "H1", "base": "H4"},
    "Swing": {"direction": ("D1", "H4"), "entry": "H4", "base": "D1"},
}


def apply_profile_direction_gate(signal, profile, candles_by_tf):
    """Require the designated higher timeframes to agree with the signal direction."""
    signal["checks"] = dict(signal.get("checks") or {})
    if profile == "Intraday":
        h4 = timeframe_trend(candles_by_tf["H4"], "H4")
        h1 = timeframe_trend(candles_by_tf["H1"], "H1")
        signal["direction_timeframes"] = {"H4": h4, "H1": h1}
        signal["direction_label"] = "H4 + H1 AGREEMENT"
        signal["trend_4h"] = "BULLISH" if h4 == "BUY" else "BEARISH" if h4 == "SELL" else "NEUTRAL"
        signal["trend_1h"] = "BULLISH" if h1 == "BUY" else "BEARISH" if h1 == "SELL" else "NEUTRAL"
        aligned = signal.get("side") in ("BUY", "SELL") and h4 == signal["side"] and h1 == signal["side"]
        signal["checks"]["H4/H1 direction agreement"] = aligned
        if signal.get("side") in ("BUY", "SELL") and not aligned:
            signal.update({"side": "WAIT", "score": 0, "grade": "—", "risk_label": "NO TRADE",
                           "sl": np.nan, "tps": [np.nan, np.nan, np.nan], "rr": "—",
                           "invalidation": np.nan, "setup_type": "WAIT",
                           "reason": "WAIT: H4 and H1 are not aligned."})
    else:
        signal["direction_timeframes"] = {}
        signal["direction_label"] = "PROFILE TREND CONFIRMATION"
    return signal


def fmt(v):
    return "—" if pd.isna(v) else f"{v:,.2f}"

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
    profile = signal.get("profile", "Intraday")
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
                                         signal.get("target_levels", ()), profile)
            row.update({"entry_low": low, "entry_high": high, "entry_mid": midpoint,
                        "stop_loss": structural_sl, "tp1": limit_tps[0],
                        "tp2": limit_tps[1], "tp3": limit_tps[2]})
    return row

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

def profile_validity_minutes(profile):
    """Compatibility value for the legacy expires_at database field.

    Signals do not expire by a timer. They remain active until a new valid
    strategy setup replaces them, or the strategy records a terminal outcome.
    The far-future timestamp is only a schema-compatible sentinel.
    """
    return 100 * 365 * 24 * 60

def manage_active_signal(active_row, candles, now_utc, live_quote=None, candidate_signal=None):
    """Persist target milestones and terminal results before replacing an old signal."""
    entry_type = str(active_row.get("entry_type", "MARKET")).upper()
    opened_at = active_row.get("trade_opened_at")

    # Activate MARKET immediately; LIMIT only after its zone is actually touched.
    if not opened_at and entry_type == "MARKET":
        active_row = supabase_mark_trade_open(active_row["signal_key"], active_row["generated_at"])
        opened_at = active_row.get("trade_opened_at") or active_row["generated_at"]
    if not opened_at and entry_type == "LIMIT":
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

        # Persist newly reached partial targets even while the trade remains open.
        old_milestones = _saved_target_milestones(active_row)
        if milestones != old_milestones:
            supabase_update_signal(active_row["signal_key"], {
                "last_review_at": now_utc.isoformat(),
                "last_review_reason": _compose_signal_review(milestones, "TRADE OPEN — OUTCOME PENDING"),
            })
            active_row["last_review_reason"] = _compose_signal_review(milestones, "TRADE OPEN — OUTCOME PENDING")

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
        "candle_time": pd.Timestamp(signal["candle_time"]).isoformat(),
        "generated_at": now.isoformat(),
        # Legacy schema compatibility only; the application does not expire signals by time.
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
    signal["rr"] = format_rr(signal["target_rrs"][2])
    return saved

def telegram_signal_message(signal, entry_type, entry, sl, tps, note=""):
    side = signal["side"]
    label = "MARKET ENTRY" if entry_type == "MARKET" else "LIMIT ENTRY"
    profile = str(signal.get("profile", "Intraday"))
    profile_label = {"Scalping": "SCALPING", "Intraday": "INTRADAY", "Swing": "SWING"}.get(profile, profile.upper())
    signal_number = signal.get("signal_number")
    trend_parts = []
    for tf, direction in signal.get("direction_timeframes", {}).items():
        trend_label = "BULLISH" if direction == "BUY" else "BEARISH" if direction == "SELL" else "NEUTRAL"
        trend_parts.append(f"{tf} {trend_label}")
    trend_text = " | ".join(trend_parts) or "—"
    return (
        f"🇦🇫 AFG GOLD — {label}\n"
        f"Signal Number: #{signal_number if signal_number is not None else 'MISSING'}\n"
        f"Trading Style: {profile_label}\n"
        f"Setup Type: {str(signal.get('setup_type', 'TREND')).upper()}\n"
        f"Symbol: XAU/USD\nDirection: {side}\n"
        f"Entry: {fmt(entry)}\nStop Loss: {fmt(sl)}\n"
        f"TP1: {fmt(tps[0])}\nTP2: {fmt(tps[1])}\nTP3: {fmt(tps[2])}\n"
        f"Score: {signal['score']}/100 | Grade: {signal['grade']}\n"
        f"Session: {signal['session']} | R:R: {signal['rr']}\n"
        f"Direction trend ({signal.get('direction_label', '—')}): {trend_text}\n"
        f"Entry confirmation: {signal.get('entry_label', '—')}\n"
        f"Signal remains active until a new valid strategy setup replaces it.\n"
        f"{note}\nNot financial advice. Verify price and risk before trading."
    )



def publish_and_notify(signal, asset, profile):
    saved = persist_market_snapshot(signal, profile, profile_validity_minutes(profile), asset=asset)
    if not saved:
        raise RuntimeError("Supabase did not confirm signal publication.")
    # Use immutable values returned from Supabase, not locally guessed values.
    signal["signal_number"] = saved.get("signal_number")
    if signal["signal_number"] is None:
        raise RuntimeError("Supabase did not allocate signal_number; Telegram blocked.")
    signal["entry_type"] = str(saved.get("entry_type", "MARKET")).upper()
    signal["entry_price"] = float(saved["entry_price"])
    signal["price"] = signal["entry_price"]
    signal["entry_low"] = float(saved["zone_low"]) if saved.get("zone_low") is not None else np.nan
    signal["entry_high"] = float(saved["zone_high"]) if saved.get("zone_high") is not None else np.nan
    signal["sl"] = float(saved["stop_loss"])
    signal["tps"] = [float(saved["tp1"]),float(saved["tp2"]),float(saved["tp3"])]
    signal["rr"] = format_rr(calculate_target_rrs(signal["price"],signal["sl"],signal["tps"])[2])
    signal["profile"] = profile
    signal["asset"] = asset
    signal["signal_number"] = saved.get("signal_number")
    if asset == "BTC/USD":
        # Keep the same message template but correctly label the BTC asset.
        original = telegram_signal_message
        message = original(signal, signal["entry_type"], signal["entry_price"],signal["sl"],signal["tps"],
            (f"LIMIT ZONE: {signal['entry_low']:,.2f} — {signal['entry_high']:,.2f}" if signal["entry_type"]=="LIMIT" else f"Live MARKET quote: {signal['entry_price']:,.2f}"))
        message = message.replace("XAU/USD", "BTC/USD").replace("AFG GOLD", "AFG GOLD / BTC")
        # send_once normally builds the message; use a one-off equivalent with BTC labels.
        _send_saved_message(saved, message)
    else:
        send_once(signal,saved)
    return saved


def _send_saved_message(saved,message):
    key=str(saved.get("signal_key") or "")
    now=datetime.now(timezone.utc).isoformat()
    response=requests.post(f"{SUPABASE_URL}/rest/v1/telegram_outbox",params={"on_conflict":"signal_key"},
        json={"signal_key":key,"status":"PENDING","created_at":now,"updated_at":now},
        headers=supabase_service_headers("resolution=ignore-duplicates,return=representation"),timeout=TIMEOUT)
    response.raise_for_status()
    if not response.json():
        print(f"{key}: Telegram already claimed; duplicate blocked.")
        return False
    try:
        result=send_telegram(message)
        supabase_update_outbox(key,{"status":"SENT","error":None,"telegram_message_id":result.get("message_id"),
            "sent_at":datetime.now(timezone.utc).isoformat(),"updated_at":datetime.now(timezone.utc).isoformat()})
        print(f"Telegram sent: BTC/USD / {saved.get('profile')} / {saved.get('direction')} / #{saved.get('signal_number')}")
        return True
    except Exception as exc:
        try: supabase_update_outbox(key,{"status":"UNKNOWN","error":str(exc)[:1000],"updated_at":datetime.now(timezone.utc).isoformat()})
        except Exception: pass
        raise


def scan_one(asset, profile, candles_by_tf, active_override=None, candidate_override=None):
    config = PROFILE_TIMEFRAMES[profile]
    entry_tf = config["entry"]
    base_tf = config["base"]
    interval_map = {"M1": "1min", "M15": "15min", "H1": "1h", "H4": "4h", "D1": "1day"}
    entry_candles = candles_by_tf[entry_tf]
    signal = candidate_override or build_rule_based_trend_signal(
        entry_candles, candles_by_tf[base_tf], PROFILE_ADX[profile], 40, False,
        profile=profile, asset=asset, entry_label=entry_tf, base_trend_label=base_tf
    )
    selected_entry_tf = signal.get("selected_entry_timeframe", entry_tf)
    entry_candles = candles_by_tf.get(selected_entry_tf, entry_candles)
    # Entry/base pair agreement is already enforced inside the shared Rule-Based Trend engine.
    signal["profile"] = profile
    signal["asset"] = asset
    live_quote=None
    if active_override is not None:
        active = active_override if active_override is not False else None
    else:
        active=supabase_get_latest_active(asset,profile)
    if asset=="XAU/USD":
        if signal["side"] in ("BUY","SELL") or active:
            try:
                live_quote,quote_time=get_live_quote(asset)
                if signal["side"] in ("BUY","SELL"):
                    signal=apply_live_quote_to_signal(signal,live_quote,quote_time,entry_candles)
            except Exception as exc:
                if signal["side"] in ("BUY","SELL"):
                    print(f"{asset}/{profile}: live quote unavailable; new signal blocked: {exc}")
                    signal["side"]="WAIT"
                    signal["score"]=0
                live_quote=None
    now=datetime.now(timezone.utc)
    if active:
        active_profile = str(active.get("profile", profile))
        active_entry_tf = PROFILE_TIMEFRAMES.get(active_profile, config)["entry"]
        management_candles = candles_by_tf[active_entry_tf]
        managed,state=manage_active_signal(active,management_candles,now,live_quote=live_quote,candidate_signal=signal)
        if managed is not None:
            print(f"{asset}/{profile}: existing signal #{managed.get('signal_number')} remains {state.get('state')}.")
            return False
        print(f"{asset}/{profile}: previous active signal closed/replaced ({state.get('state')}).")

    if signal["side"] not in ("BUY","SELL") or (asset=="XAU/USD" and not signal.get("market_open",False)):
        failed_checks = [name for name, passed in (signal.get("checks") or {}).items() if not passed]
        print(
            f"{asset}/{profile}: WAIT — {signal.get('reason', 'No valid setup')}; "
            f"market state={signal.get('market_state','24/7')}; "
            f"direction={signal.get('direction_timeframes',{})}; "
            f"score={signal.get('score', 0)}; "
            f"failed={failed_checks or ['score/entry conditions']}."
        )
        return False

    existing=supabase_find_same_setup(asset,profile,signal["side"],signal["candle_time"])
    if existing:
        print(f"{asset}/{profile}: same setup already exists ({existing.get('status')}); duplicate publication blocked.")
        return False

    saved=publish_and_notify(signal,asset,profile)
    print(f"{asset}/{profile}: published {signal['side']} score={signal['score']} #{saved.get('signal_number')}.")
    return True


def main():
    # Evaluate all legacy timeframe profiles, then publish at most one best
    # valid Rule-Based Trend setup per asset and scan cycle.
    interval_specs = {
        "M1": ("1min", OUTPUT_M1), "M15": ("15min", OUTPUT_M15),
        "H1": ("1h", OUTPUT_H1), "H4": ("4h", OUTPUT_H4), "D1": ("1day", OUTPUT_D1),
    }
    profiles = ("Intraday", "Scalping", "Swing")
    profile_rank = {"Intraday": 0, "Scalping": 1, "Swing": 2}
    total_sent = 0
    errors = []

    for asset in ASSETS:
        candles_by_tf = {}
        try:
            for label, (interval, outputsize) in interval_specs.items():
                candles_by_tf[label] = fetch_candles(asset, interval, outputsize)
        except Exception as exc:
            errors.append(f"{asset} market data: {exc}")
            print(f"{asset}: market data unavailable: {exc}", file=sys.stderr)
            continue

        try:
            active_rows = supabase_get_active_signals_for_asset(asset)
        except Exception as exc:
            errors.append(f"{asset} active-signal lookup: {exc}")
            print(f"{asset}: cannot verify existing active signals; publication blocked: {exc}", file=sys.stderr)
            continue

        # An existing active trade has priority over a new candidate, regardless
        # of its legacy profile. Never open another profile while one is active.
        if active_rows:
            active_rows = sorted(active_rows, key=lambda r: str(r.get("generated_at", "")), reverse=True)
            if len(active_rows) > 1:
                print(f"{asset}: {len(active_rows)} legacy ACTIVE rows found; managing the newest only and blocking new publication until duplicates are resolved.")
                # Do not risk opening a second trade while legacy active rows coexist.
                continue
            active = active_rows[0]
            active_profile = str(active.get("profile", ""))
            if active_profile not in PROFILE_TIMEFRAMES:
                print(f"{asset}: active row has unknown profile {active_profile!r}; new publication blocked.")
                continue
            try:
                scan_one(asset, active_profile, candles_by_tf, active_override=active)
            except Exception as exc:
                errors.append(f"{asset}/{active_profile} active management: {exc}")
                print(f"{asset}/{active_profile}: active management failed; new publication blocked: {exc}", file=sys.stderr)
            # scan_one manages the existing signal and deliberately does not
            # evaluate a second profile in the same cycle.
            continue

        candidates = []
        timeframe_labels = ["M1", "M15", "H1", "H4", "D1"]
        profile_rank = {"Intraday": 0, "Scalping": 1, "Swing": 2}
        for entry_tf in ("M1", "H1", "H4"):
            i = timeframe_labels.index(entry_tf)
            for trend_tf in timeframe_labels[i+1:]:
                profile = "Scalping" if entry_tf in ("M1", "M15") else "Intraday" if entry_tf == "H1" else "Swing"
                try:
                    signal = build_rule_based_trend_signal(
                        candles_by_tf[entry_tf], candles_by_tf[trend_tf], PROFILE_ADX[profile], 40, False,
                        profile=profile, asset=asset, entry_label=entry_tf, base_trend_label=trend_tf
                    )
                    signal["selected_entry_timeframe"] = entry_tf
                    signal["selected_trend_timeframe"] = trend_tf
                    if signal.get("side") in ("BUY", "SELL") and (asset != "XAU/USD" or signal.get("market_open", False)):
                        candidates.append(signal)
                    else:
                        print(f"{asset}/{entry_tf}->{trend_tf}: no valid candidate; score={signal.get('score', 0)}")
                except Exception as exc:
                    errors.append(f"{asset}/{entry_tf}->{trend_tf}: {exc}")
                    print(f"{asset}/{entry_tf}->{trend_tf}: candidate evaluation failed: {exc}", file=sys.stderr)

        if not candidates:
            print(f"{asset}: no valid Rule-Based Trend candidate; nothing published.")
            continue

        selected = sorted(candidates, key=lambda x: (-int(x.get("score", 0)), profile_rank.get(x.get("profile"), 99)))[0]
        selected_profile = selected["profile"]
        print(f"{asset}: selected {selected_profile} {selected['side']} score={selected.get('score')} from {len(candidates)} valid candidate(s).")
        try:
            sent = scan_one(asset, selected_profile, candles_by_tf, active_override=False, candidate_override=selected)
            if sent:
                total_sent += 1
        except Exception as exc:
            errors.append(f"{asset}/{selected_profile}: {exc}")
            print(f"{asset}/{selected_profile} scanner error: {exc}", file=sys.stderr)

    print(f"Independent scanner finished. New signals sent: {total_sent}.")
    if errors:
        raise RuntimeError("Some scanner checks failed: " + " | ".join(errors))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"SCANNER FATAL ERROR: {exc}",file=sys.stderr)
        raise
