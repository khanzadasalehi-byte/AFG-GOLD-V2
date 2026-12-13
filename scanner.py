"""AFG GOLD independent market scanner.

Uses the same Rule-Based Trend Following rules as the Streamlit app:
1-minute execution candles + 15-minute trend candles, minimum score 40,
profile ADX thresholds 18/20/22, and the same structural entry/SL/TP logic.

This worker runs without Streamlit. It scans XAU/USD and BTC/USD for all
three profiles, persists immutable snapshots through the existing Supabase
RPC, and delivers through the shared telegram_outbox deduplication table.
"""
import os
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

TIMEOUT = 12
TWELVE_DATA_URL = "https://api.twelvedata.com"
ASSETS = ("XAU/USD", "BTC/USD")
PROFILES = {
    "Scalping": {"entry": "M1", "trend": "M15"},
    "Intraday": {"entry": "H1", "trend": "H4"},
    "Swing": {"entry": "H4", "trend": "D1"},
}
TIMEFRAMES = {
    "M1": ("1min", 500), "M15": ("15min", 300),
    "H1": ("1h", 300), "H4": ("4h", 300), "D1": ("1day", 300),
}
MIN_SCORE = 40
USE_SESSION_FILTER = False  # Same as the disabled checkbox in the website.
OUTPUTSIZE_M1 = 500
OUTPUTSIZE_M15 = 300
KABUL = ZoneInfo("Asia/Kabul")

# Twelve Data applies limits at account/API-key level. Once one endpoint returns
# HTTP 429 (or the equivalent API error), stop ALL further market-data requests
# in this process; never retry immediately and worsen the account-wide limit.
TWELVE_DATA_RATE_LIMITED = False
TWELVE_DATA_RETRY_AFTER = None


class TwelveDataRateLimit(RuntimeError):
    pass


def _mark_twelve_data_rate_limited(response=None, payload=None):
    global TWELVE_DATA_RATE_LIMITED, TWELVE_DATA_RETRY_AFTER
    TWELVE_DATA_RATE_LIMITED = True
    retry_after = response.headers.get("Retry-After") if response is not None else None
    if not retry_after and isinstance(payload, dict):
        retry_after = payload.get("retry_after") or payload.get("reset")
    TWELVE_DATA_RETRY_AFTER = str(retry_after) if retry_after else None
    suffix = f"; Retry-After={TWELVE_DATA_RETRY_AFTER}s" if TWELVE_DATA_RETRY_AFTER else ""
    raise TwelveDataRateLimit(
        "Twelve Data account is rate-limited; all further market-data requests "
        f"are paused for this scanner run{suffix}"
    )


def _raise_if_twelve_data_paused():
    if TWELVE_DATA_RATE_LIMITED:
        raise TwelveDataRateLimit(
            "Twelve Data account is already rate-limited; no additional request sent"
        )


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


def utc_now():
    return datetime.now(timezone.utc)


def supabase_headers(prefer=None):
    headers = {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Content-Type": "application/json",
    }
    if SUPABASE_SERVICE_ROLE_KEY.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {SUPABASE_SERVICE_ROLE_KEY}"
    if prefer:
        headers["Prefer"] = prefer
    return headers


def sb_get(table, params):
    response = requests.get(
        f"{SUPABASE_URL}/rest/v1/{table}",
        params=params, headers=supabase_headers(), timeout=TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, list):
        raise RuntimeError(f"Unexpected Supabase response from {table}")
    return data


def sb_patch(table, params, payload, prefer="return=representation"):
    response = requests.patch(
        f"{SUPABASE_URL}/rest/v1/{table}",
        params=params, json=payload,
        headers=supabase_headers(prefer), timeout=TIMEOUT,
    )
    response.raise_for_status()
    if response.text:
        try:
            return response.json()
        except ValueError:
            return []
    return []


def fetch_candles(symbol, interval, outputsize):
    _raise_if_twelve_data_paused()
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVE_DATA_API_KEY,
        "format": "JSON",
        "timezone": "UTC",
    }
    try:
        response = requests.get(
            f"{TWELVE_DATA_URL}/time_series",
            params=params, timeout=(4, 8),
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Twelve Data connection failed for {symbol} {interval}: {exc}"
        ) from exc

    if response.status_code == 429:
        _mark_twelve_data_rate_limited(response=response)
    response.raise_for_status()
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(f"Twelve Data returned invalid JSON for {symbol} {interval}") from exc

    # Twelve Data can report quota exhaustion inside a JSON error payload too.
    message = str(payload.get("message", "")) if isinstance(payload, dict) else ""
    code = str(payload.get("code", "")) if isinstance(payload, dict) else ""
    if code in {"429", "4290"} or "rate limit" in message.lower() or "api credits" in message.lower():
        _mark_twelve_data_rate_limited(response=response, payload=payload)
    if not isinstance(payload, dict) or "values" not in payload:
        raise RuntimeError(
            f"Twelve Data {symbol} {interval}: "
            f"{message or code or 'No candle values'}"
        )
    frame = pd.DataFrame(payload["values"])
    for column in ("open", "high", "low", "close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["datetime", "open", "high", "low", "close"])
    return frame.sort_values("datetime").set_index("datetime")


def fetch_live_quote(symbol):
    _raise_if_twelve_data_paused()
    try:
        response = requests.get(
            f"{TWELVE_DATA_URL}/price",
            params={"symbol": symbol, "apikey": TWELVE_DATA_API_KEY},
            timeout=(4, 8),
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Twelve Data live quote connection failed for {symbol}: {exc}") from exc
    if response.status_code == 429:
        _mark_twelve_data_rate_limited(response=response)
    response.raise_for_status()
    payload = response.json()
    message = str(payload.get("message", "")) if isinstance(payload, dict) else ""
    code = str(payload.get("code", "")) if isinstance(payload, dict) else ""
    if code in {"429", "4290"} or "rate limit" in message.lower() or "api credits" in message.lower():
        _mark_twelve_data_rate_limited(response=response, payload=payload)
    if not isinstance(payload, dict) or "price" not in payload:
        raise RuntimeError(message or "Live quote unavailable")
    price = float(payload["price"])
    if not np.isfinite(price) or price <= 0:
        raise RuntimeError("Twelve Data returned an invalid live quote")
    return price, utc_now()


# ---------------- Indicators: kept equivalent to the website ----------------

def ema(series, n):
    return series.ewm(span=n, adjust=False).mean()


def rsi(series, n=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    result = result.mask((loss == 0) & (gain > 0), 100.0)
    result = result.mask((gain == 0) & (loss > 0), 0.0)
    return result


def atr(frame, n=14):
    prev_close = frame["close"].shift(1)
    tr = pd.concat([
        frame["high"] - frame["low"],
        (frame["high"] - prev_close).abs(),
        (frame["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()


def adx(frame, n=14):
    up = frame["high"].diff()
    down = -frame["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=frame.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=frame.index)
    a = atr(frame, n).replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1/n, adjust=False).mean() / a
    minus_di = 100 * minus_dm.ewm(alpha=1/n, adjust=False).mean() / a
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1/n, adjust=False).mean()


def add_indicators(frame):
    frame = frame.copy()
    for n in (20, 50, 200):
        frame[f"ema{n}"] = ema(frame["close"], n)
    frame["rsi"] = rsi(frame["close"])
    frame["atr"] = atr(frame)
    frame["adx"] = adx(frame)
    macd_line = ema(frame["close"], 12) - ema(frame["close"], 26)
    macd_signal = ema(macd_line, 9)
    frame["macd"] = macd_line
    frame["macd_signal"] = macd_signal
    frame["macd_hist"] = macd_line - macd_signal
    required = [
        "open", "high", "low", "close", "ema20", "ema50", "ema200",
        "rsi", "atr", "adx", "macd", "macd_signal", "macd_hist",
    ]
    return frame.dropna(subset=required).copy()


# ---------------- Market sessions and gold schedule ----------------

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
        "London–New York Overlap": overlap,
    }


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
    ny = now_utc.astimezone(ZoneInfo("America/New_York"))
    if ny.weekday() == 5:
        return False, "WEEKEND MARKET CLOSURE"
    if ny.weekday() == 4 and ny.hour >= 17:
        return False, "WEEKEND MARKET CLOSURE"
    if ny.weekday() == 6 and ny.hour < 18:
        return False, "WEEKEND MARKET CLOSURE"
    if ny.weekday() < 5 and ny.hour == 17:
        return False, "DAILY MAINTENANCE WINDOW"
    return True, "MARKET OPEN"


# ---------------- Targets and strategy: same website rule set ----------------

def calculate_target_rrs(entry, stop, targets):
    risk = abs(float(entry) - float(stop))
    if not np.isfinite(risk) or risk <= 0:
        return [np.nan, np.nan, np.nan]
    return [abs(float(target) - float(entry)) / risk for target in targets]


def format_rr(value):
    return f"1:{float(value):.2f}" if np.isfinite(value) else "—"


def adaptive_targets(entry, stop, direction, atr_value=None, structural_levels=()):
    """Website-compatible fixed Rule-Based Trend targets: 1R, 1.5R and 2R."""
    entry, stop, direction = float(entry), float(stop), int(direction)
    risk = abs(entry - stop)
    if not np.isfinite(risk) or risk <= 0 or direction not in (-1, 1):
        raise ValueError("Cannot calculate R-multiple targets without valid entry/SL")
    if (direction == 1 and stop >= entry) or (direction == -1 and stop <= entry):
        raise ValueError("Stop loss is not on the protective side of entry")
    return [entry + direction * risk * multiple for multiple in (1.0, 1.5, 2.0)]


def structural_stop(entry, direction, atr_value, candles, profile="Intraday"):
    """Confirmed 5-candle swing +/- 0.3 ATR, with the app's 0.5–4 ATR risk gate."""
    entry, direction, atr_value = float(entry), int(direction), float(atr_value)
    closed = candles.iloc[:-1].tail(50) if len(candles) > 1 else candles.tail(50)
    if len(closed) < 5 or not np.isfinite(atr_value) or atr_value <= 0:
        raise ValueError("Insufficient completed candles or invalid ATR for structural SL")
    lows = pd.to_numeric(closed["low"], errors="coerce").to_numpy(float)
    highs = pd.to_numeric(closed["high"], errors="coerce").to_numpy(float)
    if direction == 1:
        pivots = [i for i in range(2, len(lows)-2) if np.isfinite(lows[i])
                  and lows[i] <= np.nanmin(lows[i-2:i+3]) and lows[i] < entry]
        swing = float(lows[pivots[-1]]) if pivots else float(np.nanmin(lows[-12:]))
        stop = swing - 0.30 * atr_value
        risk = entry - stop
    elif direction == -1:
        pivots = [i for i in range(2, len(highs)-2) if np.isfinite(highs[i])
                  and highs[i] >= np.nanmax(highs[i-2:i+3]) and highs[i] > entry]
        swing = float(highs[pivots[-1]]) if pivots else float(np.nanmax(highs[-12:]))
        stop = swing + 0.30 * atr_value
        risk = stop - entry
    else:
        raise ValueError("Direction must be BUY=1 or SELL=-1")
    if not np.isfinite(risk) or risk < 0.50 * atr_value or risk > 4.00 * atr_value:
        raise ValueError("No valid structural SL within the 0.5–4.0 ATR risk range")
    return float(stop)

def build_signal(entry_df, trend_df, min_adx, min_score, asset, profile="Intraday",
                 entry_label="1M", trend_label="15M"):
    """Same mandatory Rule-Based Trend engine and risk model as the Streamlit app."""
    a, b = add_indicators(entry_df), add_indicators(trend_df)
    if min(len(a), len(b)) < 40:
        raise ValueError(f"Not enough historical {entry_label}/{trend_label} candles")
    x, previous, trend = a.iloc[-2], a.iloc[-3], b.iloc[-2]
    now = utc_now()
    session, in_session = market_session(now)
    market_open, market_state = gold_market_is_open(now) if asset == "XAU/USD" else (True, "24/7 MARKET")

    trend_bull = bool(trend.ema20 > trend.ema50 > trend.ema200 and trend.close > trend.ema200)
    trend_bear = bool(trend.ema20 < trend.ema50 < trend.ema200 and trend.close < trend.ema200)
    entry_bull = bool(x.ema20 > x.ema50 > x.ema200 and x.close > x.ema200)
    entry_bear = bool(x.ema20 < x.ema50 < x.ema200 and x.close < x.ema200)
    recent = a.iloc[-5:-2]
    pullback_buy = bool((recent["low"] <= recent["ema20"] + 0.35 * recent["atr"]).any())
    pullback_sell = bool((recent["high"] >= recent["ema20"] - 0.35 * recent["atr"]).any())
    macd_buy = bool(x.macd > x.macd_signal and x.macd_hist > 0)
    macd_sell = bool(x.macd < x.macd_signal and x.macd_hist < 0)
    long_checks = {
        f"{entry_label} bullish EMA20/50/200 alignment": entry_bull,
        "ADX(14) >= 20": bool(x.adx >= 20),
        "RSI(14) bullish zone 50-68": bool(50 <= x.rsi <= 68),
        "MACD(12,26,9) bullish confirmation": macd_buy,
        "Recent pullback toward EMA20": pullback_buy,
        "Bullish trend-momentum resumption": bool(x.close > x.open and x.close > previous.close and x.close > x.ema20),
        "Price above EMA20": bool(x.close > x.ema20),
    }
    short_checks = {
        f"{entry_label} bearish EMA20/50/200 alignment": entry_bear,
        "ADX(14) >= 20": bool(x.adx >= 20),
        "RSI(14) bearish zone 32-50": bool(32 <= x.rsi <= 50),
        "MACD(12,26,9) bearish confirmation": macd_sell,
        "Recent pullback toward EMA20": pullback_sell,
        "Bearish trend-momentum resumption": bool(x.close < x.open and x.close < previous.close and x.close < x.ema20),
        "Price below EMA20": bool(x.close < x.ema20),
    }
    def score_for(rules, direction):
        vals = list(rules.values())
        ideal = 59.0 if direction == "BUY" else 41.0
        rsi_quality = max(0.5, 1.0 - abs(float(x.rsi) - ideal) / 18.0)
        adx_quality = min(max(float(x.adx) / 35.0, 0.0), 1.0)
        # Companion timeframe is informational only; no same-direction gate.
        return int(round(sum((20.0 * bool(vals[0]), 20.0 * adx_quality,
            10.0 * rsi_quality, 15.0 * bool(vals[3]), 10.0 * bool(vals[4]),
            15.0 * bool(vals[5]), 10.0 * bool(vals[6])))))

    buy_score, sell_score = score_for(long_checks, "BUY"), score_for(short_checks, "SELL")
    side = "BUY" if buy_score > sell_score else "SELL" if sell_score > buy_score else "WAIT"
    checks = long_checks if side == "BUY" else short_checks if side == "SELL" else {}
    score = max(buy_score, sell_score) if side != "WAIT" else 0
    if USE_SESSION_FILTER and not in_session:
        side = "WAIT"
    if not market_open or score < min_score or not checks or not all(checks.values()):
        side = "WAIT"
    if side == "WAIT":
        score = 0

    price, volatility = float(x.close), float(x.atr)
    if not np.isfinite(volatility) or volatility <= 0:
        raise ValueError("ATR could not be calculated")
    closed = a.iloc[:-1]
    risk_candles = closed.iloc[-20:]
    if len(risk_candles) < 5:
        raise ValueError("Not enough completed candles for structural SL")
    lows = pd.to_numeric(closed["low"], errors="coerce").to_numpy(float)
    highs = pd.to_numeric(closed["high"], errors="coerce").to_numpy(float)
    pivot_lows = [lows[i] for i in range(2, len(lows)-2)
                  if np.isfinite(lows[i]) and lows[i] <= np.nanmin(lows[i-2:i+3])]
    pivot_highs = [highs[i] for i in range(2, len(highs)-2)
                   if np.isfinite(highs[i]) and highs[i] >= np.nanmax(highs[i-2:i+3])]
    below, above = [v for v in pivot_lows if v < price], [v for v in pivot_highs if v > price]
    support = max(below) if below else float(risk_candles["low"].tail(12).min())
    resistance = min(above) if above else float(risk_candles["high"].tail(12).max())
    stop, direction = np.nan, 0
    if side in ("BUY", "SELL"):
        direction = 1 if side == "BUY" else -1
        stop_lows = pd.to_numeric(closed.tail(50)["low"], errors="coerce").to_numpy(float)
        stop_highs = pd.to_numeric(closed.tail(50)["high"], errors="coerce").to_numpy(float)
        if direction > 0:
            pivots = [i for i in range(2, len(stop_lows)-2) if np.isfinite(stop_lows[i])
                      and stop_lows[i] <= np.nanmin(stop_lows[i-2:i+3]) and stop_lows[i] < price]
            swing = float(stop_lows[pivots[-1]]) if pivots else float(np.nanmin(stop_lows[-12:]))
            stop = swing - 0.30 * volatility
            risk = price - stop
        else:
            pivots = [i for i in range(2, len(stop_highs)-2) if np.isfinite(stop_highs[i])
                      and stop_highs[i] >= np.nanmax(stop_highs[i-2:i+3]) and stop_highs[i] > price]
            swing = float(stop_highs[pivots[-1]]) if pivots else float(np.nanmax(stop_highs[-12:]))
            stop = swing + 0.30 * volatility
            risk = stop - price
        if not np.isfinite(risk) or risk < 0.50 * volatility or risk > 4.00 * volatility:
            side, score, checks, direction, stop = "WAIT", 0, {}, 0, np.nan
    if side in ("BUY", "SELL"):
        risk = abs(price - stop)
        targets = [price + direction * risk * r for r in (1.0, 1.5, 2.0)]
        rr = format_rr(2.0)
        grade = "A+" if score >= 90 else "A" if score >= 80 else "B" if score >= 65 else "C"
        risk_label = "LOW RISK" if score >= 90 else "MODERATE RISK" if score >= 65 else "HIGHER RISK"
        reason = "Rule-Based Trend conditions aligned"
    else:
        targets, rr, grade, risk_label = [np.nan]*3, "—", "—", "NO TRADE"
        reason = market_state if not market_open else "WAIT FOR A VALID TREND SETUP"
    trend_dir = "BULLISH" if trend_bull else "BEARISH" if trend_bear else "NEUTRAL"
    return {
        "side": side, "score": score, "grade": grade, "risk_label": risk_label,
        "session": session, "market_open": market_open, "market_state": market_state,
        "price": price, "sl": stop, "tps": targets, "rr": rr, "reason": reason,
        "checks": checks, "rsi": float(x.rsi), "adx": float(x.adx), "atr": volatility,
        "support_level": support, "resistance_level": resistance,
        "target_levels": sorted(set(float(v) for v in pivot_lows + pivot_highs if np.isfinite(v))),
        "trend_15m": trend_dir if trend_label == "15M" else "—",
        "trend_1h": trend_dir if trend_label == "H1" else "—",
        "trend_4h": trend_dir if trend_label == "H4" else "—",
        "trend_1d": trend_dir if trend_label == "D1" else "—",
        "trend_direction": trend_dir, "candle_time": a.index[-2],
        "profile": profile, "asset": asset, "setup_type": "TREND" if side in ("BUY", "SELL") else "WAIT",
    }

def apply_live_quote_to_signal(signal, quote, entry_candles):
    price, volatility = float(quote), float(signal["atr"])
    direction = 1 if signal["side"] == "BUY" else -1
    stop = structural_stop(price, direction, volatility, entry_candles, signal.get("profile", "Intraday"))
    targets = adaptive_targets(price, stop, direction, volatility)
    signal["price"], signal["sl"], signal["tps"] = price, stop, targets
    signal["rr"] = format_rr(calculate_target_rrs(price, stop, targets)[2])
    signal["live_quote_time"] = utc_now()
    return signal


# ---------------- Supabase snapshots and lifecycle ----------------

def profile_validity_minutes(profile):
    # Existing app stores a far-future sentinel; lifecycle is not timer-expired.
    return 100 * 365 * 24 * 60


def get_active_signal(asset, profile):
    rows = sb_get("signals", {
        "select": "*",
        "asset": f"eq.{asset}",
        "profile": f"eq.{profile}",
        "status": "eq.ACTIVE",
        "order": "generated_at.desc",
        "limit": "1",
    })
    return rows[0] if rows else None


def update_signal_lifecycle(signal_key, status, reason, closed_at):
    payload = {
        "p_signal_key": signal_key,
        "p_status": status,
        "p_expires_at": None,
        "p_extension_count": None,
        "p_last_review_at": closed_at,
        "p_last_review_reason": reason,
        "p_closed_at": closed_at,
    }
    response = requests.post(
        f"{SUPABASE_URL}/rest/v1/rpc/update_signal_lifecycle",
        json=payload, headers=supabase_headers(), timeout=20,
    )
    response.raise_for_status()
    result = response.json()
    if not result:
        raise RuntimeError("Supabase did not confirm active-signal lifecycle update")


def publish_signal_atomic(snapshot, entry_snapshot):
    response = requests.post(
        f"{SUPABASE_URL}/rest/v1/rpc/publish_signal_snapshot",
        json={"p_signal": snapshot, "p_entry": entry_snapshot},
        headers=supabase_headers("return=representation"), timeout=25,
    )
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict):
        raise RuntimeError("Invalid atomic publication response from Supabase")
    if result.get("state") == "existing_missing_entry":
        raise RuntimeError("Existing signal has no original entry snapshot; manual recovery required")
    if result.get("state") not in ("created", "existing"):
        raise RuntimeError(f"Signal publication not confirmed: {result}")
    saved, entry = result.get("signal"), result.get("entry")
    if not isinstance(saved, dict) or not isinstance(entry, dict):
        raise RuntimeError("Supabase did not return both immutable snapshots")
    if saved.get("status") != "ACTIVE":
        raise RuntimeError("Signal already exists but is not ACTIVE; Telegram delivery blocked")
    if saved.get("asset") != snapshot["asset"] or saved.get("profile") != snapshot["profile"]:
        raise RuntimeError("Supabase returned an asset/profile mismatch")
    return saved, entry


def mark_market_trade_open(signal_row):
    if signal_row.get("trade_opened_at"):
        return signal_row
    now = utc_now().isoformat()
    rows = sb_patch(
        "signals",
        {"signal_key": f"eq.{signal_row['signal_key']}", "status": "eq.ACTIVE"},
        {
            "trade_opened_at": signal_row["generated_at"],
            "last_review_at": now,
            "last_review_reason": "ENTRY ACTIVATED BY MARKET PRICE TOUCH",
        },
    )
    if not rows:
        refreshed = sb_get("signals", {
            "select": "*", "signal_key": f"eq.{signal_row['signal_key']}", "limit": "1",
        })
        if not refreshed:
            raise RuntimeError("Could not verify MARKET signal activation")
        return refreshed[0]
    return rows[0]



def closed_candles_after(candles, value):
    """Completed candles strictly later than the supplied UTC timestamp."""
    if candles is None or len(candles) < 2:
        return pd.DataFrame()
    idx = pd.to_datetime(candles.index, utc=True, errors="coerce")
    stamp = timestamp(value)
    out = candles.loc[idx > stamp].copy()
    return out.iloc[:-1] if len(out) > 1 else pd.DataFrame()


def find_limit_entry_touch(active_row, candles):
    """Find the first completed M1 candle intersecting the saved LIMIT zone."""
    try:
        low = float(active_row["zone_low"])
        high = float(active_row["zone_high"])
        later = closed_candles_after(candles, active_row["generated_at"])
        if later.empty or not np.isfinite(low) or not np.isfinite(high) or low >= high:
            return None
        touched = (
            (pd.to_numeric(later["low"], errors="coerce") <= high)
            & (pd.to_numeric(later["high"], errors="coerce") >= low)
        )
        if not touched.any():
            return None
        return pd.Timestamp(later.index[touched.argmax()]).isoformat()
    except Exception:
        return None


def limit_entry_candle_stop_hit(active_row, candles, touch_time):
    try:
        stamp = timestamp(touch_time)
        idx = pd.to_datetime(candles.index, utc=True, errors="coerce")
        matches = candles.loc[idx == stamp]
        if matches.empty:
            return False
        candle = matches.iloc[0]
        stop = float(active_row["stop_loss"])
        direction = str(active_row.get("direction", "")).upper()
        return (
            float(candle["low"]) <= stop
            if direction == "BUY"
            else float(candle["high"]) >= stop
        )
    except Exception:
        return False


def terminal_trade_event(active_row, candles):
    """Close on SL or TP3 using only completed candles after entry; SL wins ties."""
    try:
        direction = str(active_row.get("direction", "")).upper()
        opened = active_row.get("trade_opened_at") or active_row.get("generated_at")
        later = closed_candles_after(candles, opened)
        if later.empty:
            return None
        stop = float(active_row["stop_loss"])
        tp3 = float(active_row["tp3"])
        for ts, candle in later.iterrows():
            low, high = float(candle["low"]), float(candle["high"])
            sl_hit = low <= stop if direction == "BUY" else high >= stop
            tp_hit = high >= tp3 if direction == "BUY" else low <= tp3
            if sl_hit:
                return {
                    "status": "INVALIDATED", "reason": "STOP LOSS HIT",
                    "time": pd.Timestamp(ts).isoformat(),
                }
            if tp_hit:
                return {
                    "status": "INVALIDATED", "reason": "TP3 HIT — TARGET COMPLETED",
                    "time": pd.Timestamp(ts).isoformat(),
                }
    except Exception:
        return None
    return None


def manage_active_trade(active_row, candles, live_quote=None):
    """Keep scanner-side LIMIT activation and SL/TP3 lifecycle aligned with the app."""
    opened_at = active_row.get("trade_opened_at")
    entry_type = str(active_row.get("entry_type", "MARKET")).upper()

    if not opened_at and entry_type == "MARKET":
        active_row = mark_market_trade_open(active_row)
        opened_at = active_row.get("trade_opened_at") or active_row["generated_at"]

    if not opened_at and entry_type == "LIMIT":
        touch_time = find_limit_entry_touch(active_row, candles)
        if touch_time:
            if limit_entry_candle_stop_hit(active_row, candles, touch_time):
                reason = "STOP LOSS ALSO TOUCHED IN LIMIT ENTRY CANDLE; CONSERVATIVE CLOSE"
                update_signal_lifecycle(
                    active_row["signal_key"], "INVALIDATED", reason, touch_time
                )
                return None, "STOPPED_ON_ENTRY_CANDLE"
            rows = sb_patch(
                "signals",
                {"signal_key": f"eq.{active_row['signal_key']}", "status": "eq.ACTIVE"},
                {
                    "trade_opened_at": touch_time,
                    "last_review_at": utc_now().isoformat(),
                    "last_review_reason": "ENTRY ACTIVATED BY COMPLETED M1 CANDLE TOUCH",
                },
            )
            if rows:
                active_row = rows[0]
            opened_at = active_row.get("trade_opened_at") or touch_time

    if opened_at:
        if live_quote is not None:
            try:
                q = float(live_quote)
                stop = float(active_row["stop_loss"])
                direction = str(active_row.get("direction", "")).upper()
                live_hit = q <= stop if direction == "BUY" else q >= stop
            except (TypeError, ValueError, KeyError):
                live_hit = False
            if live_hit:
                close_time = utc_now().isoformat()
                update_signal_lifecycle(
                    active_row["signal_key"], "INVALIDATED",
                    "LIVE QUOTE CROSSED STOP LOSS; SIGNAL CLOSED", close_time,
                )
                return None, "LIVE_STOP_LOSS_HIT"

        event = terminal_trade_event(active_row, candles)
        if event:
            update_signal_lifecycle(
                active_row["signal_key"], event["status"],
                event["reason"], event["time"],
            )
            return None, event["reason"]

        return active_row, "OPEN"

    return active_row, "PENDING_LIMIT"

def calculate_limit_snapshot(signal, signal_key, created_at):
    market = float(signal["price"])
    atr_value = float(signal["atr"])
    side = signal["side"]
    half_width = max(atr_value * 0.15, abs(market) * 0.00005)
    if side == "BUY":
        level = float(signal.get("support_level", np.nan))
        low, high = level - half_width, level + half_width
        available = np.isfinite(level) and high < market - 0.05 * atr_value
        direction = 1
        structural_sl = low - 0.35 * atr_value
    elif side == "SELL":
        level = float(signal.get("resistance_level", np.nan))
        low, high = level - half_width, level + half_width
        available = np.isfinite(level) and low > market + 0.05 * atr_value
        direction = -1
        structural_sl = high + 0.35 * atr_value
    else:
        low = high = structural_sl = np.nan
        available, direction = False, 0
    row = {
        "signal_key": signal_key,
        "limit_available": bool(available),
        "created_at": created_at,
    }
    if available:
        midpoint = (low + high) / 2.0
        risk_distance = abs(midpoint - structural_sl)
        if not np.isfinite(risk_distance) or risk_distance < 0.5 * atr_value:
            row["limit_available"] = False
        else:
            targets = adaptive_targets(
                midpoint, structural_sl, direction, atr_value,
                signal.get("target_levels", ()),
            )
            row.update({
                "entry_low": low, "entry_high": high, "entry_mid": midpoint,
                "stop_loss": structural_sl, "tp1": targets[0],
                "tp2": targets[1], "tp3": targets[2],
            })
    return row


def choose_entry_plan(signal, limit_row):
    market_price = float(signal["price"])
    atr_value = max(float(signal["atr"]), 1e-9)
    if limit_row.get("limit_available"):
        low, high = float(limit_row["entry_low"]), float(limit_row["entry_high"])
        midpoint, stop = float(limit_row["entry_mid"]), float(limit_row["stop_loss"])
        targets = [float(limit_row[k]) for k in ("tp1", "tp2", "tp3")]
        valid = (
            np.isfinite(low) and np.isfinite(high) and np.isfinite(midpoint)
            and low < high and low <= midpoint <= high
            and np.isfinite(stop) and all(np.isfinite(v) for v in targets)
        )
        distance_atr = abs(market_price - midpoint) / atr_value if valid else float("inf")
        if valid and distance_atr <= 2.25:
            return {
                "entry_type": "LIMIT", "entry_price": midpoint,
                "zone_low": low, "zone_high": high,
                "stop_loss": stop, "tps": targets,
            }
    return {
        "entry_type": "MARKET", "entry_price": market_price,
        "zone_low": market_price, "zone_high": market_price,
        "stop_loss": float(signal["sl"]), "tps": [float(v) for v in signal["tps"]],
    }


def make_signal_key(asset, profile, side, candle_time, publication_time):
    raw = (
        f"{asset}|{profile}|{side}|{pd.Timestamp(candle_time).isoformat()}|"
        f"{pd.Timestamp(publication_time).isoformat()}"
    )
    import hashlib
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def persist_signal(signal, asset, profile):
    now = utc_now()
    now_iso = now.isoformat()
    key = make_signal_key(asset, profile, signal["side"], signal["candle_time"], now_iso)
    entry_row = calculate_limit_snapshot(signal, key, now_iso)
    selected = choose_entry_plan(signal, entry_row)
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
        "generated_at": now_iso,
        "expires_at": (now + timedelta(minutes=profile_validity_minutes(profile))).isoformat(),
        "status": "ACTIVE", "extension_count": 0,
    }
    saved, saved_entry = publish_signal_atomic(snapshot, entry_row)
    if saved["entry_type"] == "MARKET" and not saved.get("trade_opened_at"):
        saved = mark_market_trade_open(saved)
    return saved, saved_entry


# ---------------- Telegram outbox: same unique signal_key guard ----------------

def format_price(value):
    return f"{float(value):,.2f}"


def build_telegram_message(row):
    asset = row["asset"]
    profile = row["profile"]
    side = row["direction"]
    entry_type = row["entry_type"]
    number = row.get("signal_number")
    if number is None:
        raise ValueError("Signal number missing; Telegram delivery blocked")
    entry = float(row["entry_price"])
    stop = float(row["stop_loss"])
    targets = [float(row["tp1"]), float(row["tp2"]), float(row["tp3"])]
    if entry_type == "LIMIT":
        low, high = float(row["zone_low"]), float(row["zone_high"])
        if low > high:
            raise ValueError("Invalid LIMIT zone")
        entry_text = f"{format_price(low)} — {format_price(high)}"
    else:
        entry_text = format_price(entry)
    risk = abs(entry - stop)
    rr = f"1:{abs(targets[2] - entry) / risk:.2f}" if risk > 0 else "—"
    asset_label = "GOLD" if asset == "XAU/USD" else "BTC"
    generated = pd.Timestamp(row["generated_at"])
    if generated.tzinfo is None:
        generated = generated.tz_localize("UTC")
    generated_local = generated.tz_convert("Asia/Kabul").strftime("%Y-%m-%d %I:%M %p")
    return "\n".join([
        f"🇦🇫 AFG GOLD / {asset_label} — {entry_type} ENTRY",
        f"Trading Style: {profile.upper()}",
        f"Symbol: {asset}",
        f"Direction: {side}",
        f"Signal Number: #{number}",
        "",
        f"Entry: {entry_text}",
        f"Stop Loss: {format_price(stop)}",
        f"TP1: {format_price(targets[0])}",
        f"TP2: {format_price(targets[1])}",
        f"TP3: {format_price(targets[2])}",
        "",
        f"Score: {int(round(float(row['score'])))}/100 | Grade: {row.get('grade') or '—'}",
        f"Session: {row.get('session') or '—'} | R:R: {rr}",
        "",
        "Signal remains active until a new valid strategy setup replaces it.",
        "Not financial advice. Verify price and risk before trading.",
        f"Generated (Kabul): {generated_local}",
    ])


def update_outbox(signal_key, values):
    # Actual Supabase schema uses error (not error).
    response = requests.patch(
        f"{SUPABASE_URL}/rest/v1/telegram_outbox",
        params={"signal_key": f"eq.{signal_key}"},
        json=values, headers=supabase_headers("return=minimal"),
        timeout=TIMEOUT,
    )
    response.raise_for_status()


def send_telegram(message):
    response = requests.post(
        f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
        data={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message,
            "disable_web_page_preview": True,
        },
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError("Telegram rejected the message")
    return payload.get("result", {})


def claim_outbox(signal_key):
    now = utc_now().isoformat()
    response = requests.post(
        f"{SUPABASE_URL}/rest/v1/telegram_outbox",
        params={"on_conflict": "signal_key"},
        json={
            "signal_key": signal_key, "status": "PENDING",
            "created_at": now, "updated_at": now,
        },
        headers=supabase_headers("resolution=ignore-duplicates,return=representation"),
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    inserted = response.json()
    if isinstance(inserted, list) and inserted:
        return True

    # Only a definite FAILED state can be reclaimed. SENT/PENDING/UNKNOWN
    # remain blocked to avoid duplicate Telegram messages.
    retry = requests.patch(
        f"{SUPABASE_URL}/rest/v1/telegram_outbox",
        params={"signal_key": f"eq.{signal_key}", "status": "eq.FAILED"},
        json={
            "status": "PENDING", "error": None,
            "telegram_message_id": None, "sent_at": None,
            "updated_at": now,
        },
        headers=supabase_headers("return=representation"),
        timeout=TIMEOUT,
    )
    retry.raise_for_status()
    claimed = retry.json()
    return isinstance(claimed, list) and bool(claimed)


def deliver_signal(row):
    key = str(row.get("signal_key") or "").strip()
    if not key:
        raise ValueError("Missing signal_key")
    if row.get("status") != "ACTIVE":
        return False
    message = build_telegram_message(row)
    if not claim_outbox(key):
        print(f"Outbox already SENT/PENDING/UNKNOWN; duplicate blocked: {key}")
        return False
    try:
        result = send_telegram(message)
    except requests.exceptions.Timeout as exc:
        try:
            update_outbox(key, {
                "status": "UNKNOWN",
                "error": f"Telegram timeout; delivery ambiguous; resend blocked: {exc}"[:1000],
                "updated_at": utc_now().isoformat(),
            })
        except Exception as db_exc:
            print(f"Could not record UNKNOWN outbox state for {key}: {db_exc}")
        print(f"Telegram delivery UNKNOWN; automatic resend blocked: {key}")
        return False
    except requests.exceptions.HTTPError as exc:
        # A Telegram HTTP rejection is a definite failure and can be retried.
        update_outbox(key, {
            "status": "FAILED", "error": str(exc)[:1000],
            "updated_at": utc_now().isoformat(),
        })
        print(f"Telegram rejected message: {exc}")
        return False
    except requests.exceptions.RequestException as exc:
        # Network failure may occur after Telegram accepted the request.
        try:
            update_outbox(key, {
                "status": "UNKNOWN",
                "error": f"Network outcome uncertain; resend blocked: {exc}"[:1000],
                "updated_at": utc_now().isoformat(),
            })
        except Exception:
            pass
        return False

    # Telegram has accepted the message. Never mark FAILED if only the
    # subsequent database update fails; doing so could permit a duplicate.
    update_outbox(key, {
        "status": "SENT",
        "error": None,
        "telegram_message_id": result.get("message_id"),
        "sent_at": utc_now().isoformat(),
        "updated_at": utc_now().isoformat(),
    })
    print(f"Telegram sent: {key} #{row.get('signal_number')}")
    return True


# ---------------- Scanner orchestration ----------------

def timestamp(value):
    result = pd.Timestamp(value)
    if result.tzinfo is None:
        return result.tz_localize("UTC")
    return result.tz_convert("UTC")


def should_replace(active_row, candidate):
    """Replace only when a valid candidate is based on a newer completed candle.

    Direction reversals and genuinely newer same-direction setups both qualify;
    repeated scans of the same candle never replace the active snapshot.
    """
    if not active_row:
        return True
    new_side = str(candidate.get("side", "WAIT")).upper()
    if new_side not in ("BUY", "SELL") or not candidate.get("market_open", True):
        return False
    try:
        new_candle = pd.Timestamp(candidate.get("candle_time"))
        old_candle = pd.Timestamp(active_row.get("candle_time"))
        if new_candle.tzinfo is None:
            new_candle = new_candle.tz_localize("UTC")
        else:
            new_candle = new_candle.tz_convert("UTC")
        if old_candle.tzinfo is None:
            old_candle = old_candle.tz_localize("UTC")
        else:
            old_candle = old_candle.tz_convert("UTC")
        return new_candle > old_candle
    except Exception:
        return False


def process_asset_profile(asset, profile, entry_df, trend_df, live_quote=None,
                          candidate_signal=None, allow_publish=True, force_retire=False):
    cfg = PROFILES[profile]
    candidate = candidate_signal or build_signal(
        entry_df, trend_df, 20, MIN_SCORE, asset, profile,
        cfg["entry"], cfg["trend"]
    )
    candidate["profile"] = profile

    # Website XAU flow rebases the setup on a real Twelve Data quote before
    # storing its immutable snapshot. One quote is shared across profiles in
    # this scan cycle to avoid unnecessary Twelve Data requests.
    if asset == "XAU/USD" and candidate["side"] in ("BUY", "SELL"):
        if live_quote is None:
            raise RuntimeError("Live XAU quote unavailable; new signal publication blocked")
        candidate = apply_live_quote_to_signal(candidate, live_quote, entry_df)

    active = get_active_signal(asset, profile)
    if active:
        # Do not close/replace an old trade until its completed candles and SL/TP3
        # outcome have been reviewed first.
        if asset == "XAU/USD" and not candidate["market_open"]:
            return f"{asset}/{profile}: gold closed; active snapshot left unchanged"
        managed, lifecycle = manage_active_trade(
            active, entry_df,
            live_quote=live_quote if asset == "XAU/USD" else None,
        )
        if managed is None:
            print(f"{asset}/{profile}: previous signal closed ({lifecycle})")
            active = None
        elif candidate["market_open"] and (should_replace(active, candidate) or force_retire):
            close_time = utc_now().isoformat()
            reason = (
                f"REPLACED BY NEW VALID {candidate['side']} RULE-BASED TREND SETUP"
                if should_replace(active, candidate) else
                "RETIRED — A SINGLE STRONGER PROFILE WAS SELECTED FOR THIS ASSET"
            )
            update_signal_lifecycle(active["signal_key"], "INVALIDATED", reason, close_time)
            print(f"{asset}/{profile}: previous ACTIVE snapshot closed after lifecycle review")
            active = None
        else:
            return f"{asset}/{profile}: existing ACTIVE signal retained ({lifecycle})"

    if not allow_publish:
        return f"{asset}/{profile}: evaluated for lifecycle only; not selected for publication"
    if candidate["side"] not in ("BUY", "SELL"):
        return f"{asset}/{profile}: WAIT; no signal created"
    if not candidate["market_open"]:
        return f"{asset}/{profile}: gold market closed; new signal blocked"

    saved, _entry = persist_signal(candidate, asset, profile)
    print(
        f"New signal stored: {asset} {profile} {saved.get('direction')} "
        f"#{saved.get('signal_number')} key={saved.get('signal_key')}"
    )
    return f"{asset}/{profile}: created signal #{saved.get('signal_number')}"


def deliver_recent_active_signals():
    """Send only newest active XAU; hold BTC while gold is open and release newest when closed."""
    rows = sb_get("signals", {
        "select": "*", "status": "eq.ACTIVE", "order": "generated_at.desc", "limit": "300",
    })
    gold_open, _ = gold_market_is_open(utc_now())
    def eligible(row, asset):
        return (row.get("asset") == asset and row.get("profile") in PROFILES
                and row.get("direction") in ("BUY", "SELL")
                and row.get("signal_number") is not None)
    xau_rows = [r for r in rows if eligible(r, "XAU/USD")]
    btc_rows = [r for r in rows if eligible(r, "BTC/USD")]
    selected = xau_rows[:1]
    selected_btc = [] if gold_open else btc_rows[:1]
    selected += selected_btc
    sent = 0
    for row in reversed(selected):
        try:
            if deliver_signal(row):
                sent += 1
        except Exception as exc:
            print(f"Signal delivery safely skipped: {row.get('signal_key')} | {exc}")
    print(f"BTC Telegram policy: {'HELD — GOLD OPEN' if gold_open else ('LATEST ACTIVE BTC RELEASED' if selected_btc else 'NO ACTIVE BTC TO RELEASE')}")
    return len(selected), sent

def main():
    print(f"AFG independent scanner started: {utc_now().astimezone(KABUL):%Y-%m-%d %H:%M:%S} Kabul")
    for asset in ASSETS:
        if TWELVE_DATA_RATE_LIMITED:
            break
        frames = {}
        # Fetch each unique timeframe once. A rate-limit response halts all further calls.
        for label in ("H1", "H4", "D1", "M15", "M1"):
            interval, size = TIMEFRAMES[label]
            try:
                frames[label] = fetch_candles(asset, interval, size)
                print(f"{asset}: {label} loaded ({len(frames[label])} candles)")
            except TwelveDataRateLimit as exc:
                print(f"{asset}: ACCOUNT-WIDE RATE LIMIT; stopping all market scans: {exc}")
                break
            except Exception as exc:
                print(f"{asset}: {label} unavailable: {exc}")
        if TWELVE_DATA_RATE_LIMITED:
            break

        shared_quote = None
        if asset == "XAU/USD":
            try:
                shared_quote, _ = fetch_live_quote(asset)
            except TwelveDataRateLimit as exc:
                print(f"{asset}: ACCOUNT-WIDE RATE LIMIT during quote; publication halted: {exc}")
                break
            except Exception as exc:
                print(f"{asset}: live quote unavailable; new XAU publications blocked: {exc}")

        candidates = {}
        for profile, cfg in PROFILES.items():
            entry_label, trend_label = cfg["entry"], cfg["trend"]
            if entry_label not in frames or trend_label not in frames:
                print(f"{asset}/{profile}: WAIT — required pair {entry_label}/{trend_label} unavailable")
                continue
            try:
                candidate = build_signal(frames[entry_label], frames[trend_label], 20,
                                         MIN_SCORE, asset, profile, entry_label, trend_label)
                candidate["profile"] = profile
                if asset == "XAU/USD" and candidate["side"] in ("BUY", "SELL"):
                    if shared_quote is None:
                        candidate["side"] = "WAIT"
                        candidate["score"] = 0
                        candidate["reason"] = "LIVE QUOTE UNAVAILABLE — NEW XAU SIGNAL BLOCKED"
                    else:
                        candidate = apply_live_quote_to_signal(candidate, shared_quote, frames[entry_label])
                candidates[profile] = candidate
                print(f"{asset}/{profile}: {candidate['side']} score={candidate['score']} ({entry_label}/{trend_label})")
            except Exception as exc:
                print(f"{asset}/{profile}: evaluation failed safely: {exc}")

        valid = [(p, c) for p, c in candidates.items() if c.get("side") in ("BUY", "SELL")]
        rank = {"Intraday": 0, "Scalping": 1, "Swing": 2}
        selected_profile = (sorted(valid, key=lambda item: (-int(item[1].get("score", 0)), rank[item[0]]))[0][0]
                            if valid else None)
        if selected_profile is None:
            # If there is no fresh setup, keep only the newest existing profile
            # snapshot for this asset; retire legacy parallel profile snapshots
            # after each one has received its lifecycle review.
            existing = []
            for old_profile in PROFILES:
                try:
                    old_row = get_active_signal(asset, old_profile)
                    if old_row:
                        existing.append((old_profile, old_row))
                except Exception as exc:
                    print(f"{asset}/{old_profile}: active snapshot lookup failed: {exc}")
            if existing:
                selected_profile = max(existing, key=lambda item: item[1].get("generated_at", ""))[0]
                print(f"{asset}: no new setup; retaining newest existing profile {selected_profile}")
        if selected_profile and valid:
            print(f"{asset}: selected ONE profile for publication: {selected_profile}")
        # Review every profile's existing ACTIVE row, but publish only the single
        # strongest candidate for this asset. This prevents three simultaneous profiles.
        for profile, cfg in PROFILES.items():
            if profile not in candidates:
                # If no fresh pair, do not alter an active snapshot without lifecycle candles.
                continue
            try:
                result = process_asset_profile(
                    asset, profile, frames[cfg["entry"]], frames[cfg["trend"]],
                    live_quote=shared_quote, candidate_signal=candidates[profile],
                    allow_publish=(profile == selected_profile),
                    force_retire=bool(selected_profile and profile != selected_profile),
                )
                print(result)
            except Exception as exc:
                print(f"{asset}/{profile}: scanner lifecycle/publication error: {exc}")

    if TWELVE_DATA_RATE_LIMITED:
        print("Fresh market data unavailable; no new signal was evaluated or published in this run.")
    checked, sent = deliver_recent_active_signals()
    print(f"Recent active signals checked: {checked} | Telegram messages sent: {sent}")
    print("AFG independent scanner finished")


if __name__ == "__main__":
    main()
