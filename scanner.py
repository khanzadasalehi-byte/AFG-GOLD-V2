"""AFG GOLD independent market scanner.

Uses the same unified Rule-Based Trend Following engine as the Streamlit app:
Automatic H4/D1, M15/H4 or M5/H1 selection. EMA structure and ADX strength
are mandatory trend filters; pullback and momentum resumption are mandatory
entry conditions. RSI/MACD are diagnostics only. Minimum score 40 and ADX 20.
One active signal stream is maintained independently for XAU/USD and BTC/USD.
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
PROFILE = "Unified"
MIN_ADX = 20
MIN_SCORE = 40
MAX_SIGNAL_AGE_HOURS = 24
USE_SESSION_FILTER = False  # Same as the disabled checkbox in the website.
OUTPUTSIZE_H1 = 300
OUTPUTSIZE_H4 = 300
AUTO_TIMEFRAME_SPECS = (("4h", "1day", "H4", "1D"), ("15min", "4h", "M15", "H4"), ("5min", "1h", "M5", "H1"))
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
    frame["macd_signal"] = ema(macd_line, 9)
    frame["macd"] = macd_line
    frame["macd_hist"] = macd_line - frame["macd_signal"]
    required = ["open", "high", "low", "close", "ema20", "ema50", "ema200", "atr", "adx"]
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


def adaptive_targets(entry, stop, direction, atr_value=None, structural_levels=(), profile="Unified"):
    entry, stop = float(entry), float(stop)
    risk = abs(entry - stop)
    direction = int(direction)
    if not np.isfinite(risk) or risk <= 0 or direction not in (-1, 1):
        raise ValueError("Cannot calculate R-multiple targets without a valid stop")
    if (direction == 1 and stop >= entry) or (direction == -1 and stop <= entry):
        raise ValueError("Stop loss is not on the protective side of entry")
    return [entry + direction * risk * multiple for multiple in (1.0, 1.5, 2.0)]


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

    # Reject stops that are implausibly close or too far away; never force a trade.
    if not np.isfinite(risk) or risk < 0.50 * atr_value or risk > 4.00 * atr_value:
        raise ValueError(
            f"No valid structural SL: risk={risk:.4f}, ATR(14)={atr_value:.4f}; "
            "the setup is skipped rather than forcing an unsuitable stop."
        )
    if (direction > 0 and not stop < entry) or (direction < 0 and not stop > entry):
        raise ValueError("Structural SL is not on the protective side of the entry.")
    return float(stop)

def build_signal(entry_df, trend_df, min_adx, min_score, asset, entry_label="M5", trend_label="H1"):
    """Canonical Rule-Based Trend decision engine shared with the website."""
    profile = "Unified"
    a = add_indicators(entry_df)
    b = add_indicators(trend_df)
    if min(len(a), len(b)) < 5:
        raise ValueError(f"Not enough historical {entry_label} and {trend_label} candles for indicator calculations.")

    # Last fully completed candles only. Trend indicators are read exclusively
    # from the higher timeframe; entry timeframe is used for timing and risk.
    x, p = a.iloc[-2], a.iloc[-3]
    trend = b.iloc[-2]
    now = datetime.now(timezone.utc)
    session, in_session = market_session(now)
    market_open, market_state = gold_market_is_open(now) if asset == "XAU/USD" else (True, "24/7 MARKET")
    recent = a.iloc[-5:-2]

    trend_bullish = bool(trend.ema20 > trend.ema50 > trend.ema200 and trend.close > trend.ema200)
    trend_bearish = bool(trend.ema20 < trend.ema50 < trend.ema200 and trend.close < trend.ema200)
    trend_adx_ok = bool(trend.adx >= float(min_adx))

    # Entry timeframe detects retracement toward EMA20 and resumption.
    pullback_buy = bool((recent["low"] <= recent["ema20"] + 0.35 * recent["atr"]).any())
    pullback_sell = bool((recent["high"] >= recent["ema20"] - 0.35 * recent["atr"]).any())
    resume_buy = bool(x.close > x.open and x.close > p.close)
    resume_sell = bool(x.close < x.open and x.close < p.close)

    long_checks = {
        f"{trend_label} EMA20 > EMA50 > EMA200 and close > EMA200": trend_bullish,
        f"{trend_label} ADX(14) >= {float(min_adx):g}": trend_adx_ok,
        f"{entry_label} recent pullback toward EMA20": pullback_buy,
        f"{entry_label} bullish momentum resumption": resume_buy,
    }
    short_checks = {
        f"{trend_label} EMA20 < EMA50 < EMA200 and close < EMA200": trend_bearish,
        f"{trend_label} ADX(14) >= {float(min_adx):g}": trend_adx_ok,
        f"{entry_label} recent pullback toward EMA20": pullback_sell,
        f"{entry_label} bearish momentum resumption": resume_sell,
    }

    def weighted_score(rules):
        vals = list(rules.values())
        adx_quality = min(max(float(trend.adx) / 40.0, 0.0), 1.0)
        # Score: 20 trend structure, 20 ADX quality, 30 pullback, 30 resumption.
        return int(round(20.0 * bool(vals[0]) + 20.0 * adx_quality
                         + 30.0 * bool(vals[2]) + 30.0 * bool(vals[3])))

    long_score, short_score = weighted_score(long_checks), weighted_score(short_checks)
    side = "BUY" if long_score > short_score else "SELL" if short_score > long_score else "WAIT"
    checks = long_checks if side == "BUY" else short_checks if side == "SELL" else {}
    score = max(long_score, short_score) if side != "WAIT" else 0

    # Session is deliberately not a blocker. Gold market closure still blocks XAU only.
    if not market_open:
        side = "WAIT"
    if score < min_score or not checks or not all(bool(v) for v in checks.values()):
        side = "WAIT"
    if side == "WAIT":
        score = 0

    price = float(x.close)
    volatility = float(x.atr)
    if not np.isfinite(volatility) or volatility <= 0:
        raise ValueError("ATR could not be calculated from the returned entry candles.")
    closed_a = a.iloc[:-1]
    risk_candles = closed_a.iloc[-20:]
    if len(risk_candles) < 5:
        raise ValueError("Not enough completed entry candles to identify market structure.")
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
            side, score, checks, direction, sl = "WAIT", 0, {}, 0, np.nan
            reason = f"WAIT — NO VALID STRUCTURAL STOP: {stop_error}"
        entry_low, entry_high = price - 0.12 * volatility, price + 0.12 * volatility
    else:
        sl = entry_low = entry_high = np.nan
        direction = 0
    if side != "WAIT":
        tps = adaptive_targets(price, sl, direction, volatility,
                               [v for v in (pivot_lows[-30:] + pivot_highs[-30:]) if np.isfinite(v)], profile)
        rr_values = calculate_target_rrs(price, sl, tps)
        rr_text = format_rr(rr_values[2])
        invalidation = sl
        grade = "A+" if score >= 90 else "A" if score >= 80 else "B" if score >= 65 else "C"
        risk_label = "LOW RISK" if score >= 90 else "MODERATE RISK" if score >= 65 else "HIGHER RISK"
        reason = "Higher-timeframe trend filters and entry confirmation aligned"
    else:
        tps = [np.nan, np.nan, np.nan]
        rr_text, invalidation, grade, risk_label = "—", np.nan, "—", "NO TRADE"
        reason = market_state if not market_open else "WAIT — ALL RULE-BASED TREND CONDITIONS NOT SATISFIED"
    trend_direction = "BULLISH" if trend_bullish else "BEARISH" if trend_bearish else "NEUTRAL"
    return {
        "side": side, "score": score, "grade": grade, "risk_label": risk_label,
        "session": session, "market_open": market_open, "market_state": market_state,
        "price": price, "entry_low": entry_low, "entry_high": entry_high,
        "sl": sl, "tps": tps, "rr": rr_text, "invalidation": invalidation,
        "reason": reason, "checks": checks, "rsi": float(trend.rsi), "adx": float(trend.adx),
        "atr": volatility, "support_level": support_level,
        "resistance_level": resistance_level,
        "target_levels": sorted(set(float(v) for v in (pivot_lows[-30:] + pivot_highs[-30:]) if np.isfinite(v))),
        "trend_15m": trend_direction if trend_label == "15M" else "—",
        "trend_1h": trend_direction if trend_label == "H1" else "—",
        "trend_4h": trend_direction if trend_label == "H4" else "—",
        "trend_1d": trend_direction if trend_label == "1D" else "—",
        "trend_direction": trend_direction,
        "ema20_trend": float(trend.ema20), "ema20_entry": float(x.ema20),
        "entry_label": entry_label, "profile": profile, "trend_label": trend_label,
        "setup_type": "TREND" if side in ("BUY", "SELL") else "WAIT",
        "candle_time": a.index[-2], "signal_number": None,
    }


def apply_live_quote_to_signal(signal, quote, entry_candles):
    """Use the same confirmed swing + 0.3 ATR SL and 1R/1.5R/2R targets as the site."""
    price = float(quote)
    volatility = float(signal["atr"])
    if len(entry_candles) < 9 or not np.isfinite(volatility) or volatility <= 0:
        raise ValueError("Not enough completed candles to calculate risk from the live quote")
    direction = 1 if signal["side"] == "BUY" else -1
    signal["price"] = price
    signal["sl"] = structural_stop(price, direction, volatility, entry_candles)
    signal["tps"] = adaptive_targets(price, signal["sl"], direction, volatility,
                                      signal.get("target_levels", ()))
    target_rrs = calculate_target_rrs(price, signal["sl"], signal["tps"])
    signal["rr"] = format_rr(target_rrs[2])
    signal["live_quote_time"] = utc_now()
    return signal


# ---------------- Supabase snapshots and lifecycle ----------------

def profile_validity_minutes(profile="Unified"):
    # Unified signals remain active until strategy lifecycle closes/replaces them.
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
    """Find the first completed H1 candle intersecting the saved LIMIT zone."""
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


def trade_progress_event(active_row, candles):
    """Track TP1/TP2 and terminal SL/TP3 on completed post-entry candles."""
    try:
        direction = str(active_row.get("direction", "")).upper()
        opened = active_row.get("trade_opened_at") or active_row.get("generated_at")
        later = closed_candles_after(candles, opened)
        if later.empty or direction not in ("BUY", "SELL"):
            return [], None
        stop = float(active_row["stop_loss"])
        targets = [float(active_row[k]) for k in ("tp1", "tp2", "tp3")]
        reached = []
        for ts, candle in later.iterrows():
            low, high = float(candle["low"]), float(candle["high"])
            sl_hit = low <= stop if direction == "BUY" else high >= stop
            if sl_hit:
                return reached, {"status": "INVALIDATED", "reason": "SL HIT — SIGNAL CLOSED; OUTCOME RECORDED", "time": pd.Timestamp(ts).isoformat()}
            for index, target in enumerate(targets, start=1):
                hit = high >= target if direction == "BUY" else low <= target
                token = f"TP{index} HIT"
                if hit and token not in reached:
                    reached.append(token)
                if index == 3 and token in reached:
                    return reached, {"status": "INVALIDATED", "reason": "TP3 HIT — TARGET COMPLETED; OUTCOME RECORDED", "time": pd.Timestamp(ts).isoformat()}
        return reached, None
    except (KeyError, TypeError, ValueError, IndexError):
        return [], None


def saved_target_milestones(active_row):
    reason = str(active_row.get("last_review_reason") or "").upper()
    return [f"TP{i} HIT" for i in (1, 2) if f"TP{i} HIT" in reason]


def compose_signal_review(milestones, suffix=None):
    parts = list(milestones)
    if suffix:
        parts.append(suffix)
    return "; ".join(parts) if parts else (suffix or "TRADE OPEN — OUTCOME PENDING")


def manage_active_trade(active_row, candles, live_quote=None):
    """Match website activation, milestone, terminal and stale lifecycle rules."""
    opened_at = active_row.get("trade_opened_at")
    entry_type = str(active_row.get("entry_type", "MARKET")).upper()

    if not opened_at and entry_type == "MARKET":
        active_row = mark_market_trade_open(active_row)
        opened_at = active_row.get("trade_opened_at") or active_row["generated_at"]

    if not opened_at and entry_type == "LIMIT":
        touch_time = find_limit_entry_touch(active_row, candles)
        if touch_time:
            if limit_entry_candle_stop_hit(active_row, candles, touch_time):
                reason = "SL HIT ON LIMIT ENTRY CANDLE — CONSERVATIVE CLOSE; OUTCOME RECORDED"
                update_signal_lifecycle(active_row["signal_key"], "INVALIDATED", reason, touch_time)
                return None, "STOPPED_ON_ENTRY_CANDLE"
            rows = sb_patch(
                "signals",
                {"signal_key": f"eq.{active_row['signal_key']}", "status": "eq.ACTIVE"},
                {"trade_opened_at": touch_time,
                 "last_review_at": utc_now().isoformat(),
                 "last_review_reason": "ENTRY ACTIVATED BY COMPLETED CANDLE LIMIT-ZONE TOUCH"},
            )
            if rows:
                active_row = rows[0]
            opened_at = active_row.get("trade_opened_at") or touch_time

    milestones = saved_target_milestones(active_row)
    if opened_at:
        newly_reached, terminal = trade_progress_event(active_row, candles)
        milestones = list(dict.fromkeys(milestones + newly_reached))
        if terminal:
            token = "TP3 HIT" if "TP3" in terminal["reason"] else "SL HIT"
            reason = compose_signal_review(milestones, token if token not in milestones else "")
            update_signal_lifecycle(active_row["signal_key"], terminal["status"],
                                    reason + "; OUTCOME RECORDED", terminal["time"])
            return None, reason + "; OUTCOME RECORDED"

        try:
            quote = float(live_quote) if live_quote is not None else np.nan
            stop = float(active_row["stop_loss"])
            direction = str(active_row.get("direction", "")).upper()
            live_hit = np.isfinite(quote) and (quote <= stop if direction == "BUY" else quote >= stop)
        except (TypeError, ValueError, KeyError):
            live_hit = False
        if live_hit:
            reason = compose_signal_review(milestones, "SL HIT") + "; LIVE QUOTE CROSSED STOP LOSS; OUTCOME RECORDED"
            update_signal_lifecycle(active_row["signal_key"], "INVALIDATED", reason, utc_now().isoformat())
            return None, reason

        old_milestones = saved_target_milestones(active_row)
        if milestones != old_milestones:
            review = compose_signal_review(milestones, "TRADE OPEN — OUTCOME PENDING")
            rows = sb_patch("signals", {"signal_key": f"eq.{active_row['signal_key']}", "status": "eq.ACTIVE"},
                            {"last_review_at": utc_now().isoformat(), "last_review_reason": review})
            if rows:
                active_row = rows[0]
            else:
                active_row["last_review_reason"] = review

    try:
        age_hours = (utc_now() - timestamp(active_row["generated_at"])).total_seconds() / 3600.0
    except Exception:
        age_hours = 0.0
    if age_hours >= MAX_SIGNAL_AGE_HOURS:
        close_time = utc_now().isoformat()
        reason = compose_signal_review(milestones, f"STALE SIGNAL — ENTRY WINDOW EXPIRED AFTER {MAX_SIGNAL_AGE_HOURS} HOURS; BROKER POSITION NOT CLOSED; TRADE OUTCOME UNVERIFIED")
        update_signal_lifecycle(active_row["signal_key"], "INVALIDATED", reason, close_time)
        return None, reason

    return active_row, "OPEN" if opened_at else "PENDING_LIMIT"

def calculate_limit_snapshot(signal, signal_key, created_at):
    """Mirror the website LIMIT-zone calculation exactly."""
    market = float(signal["price"])
    atr_value = float(signal["atr"])
    side = signal["side"]
    profile = signal.get("profile", PROFILE)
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
        available, direction = False, 0
    row = {"signal_key": signal_key, "limit_available": bool(available), "created_at": created_at}
    if available:
        midpoint = (low + high) / 2.0
        risk_distance = abs(midpoint - structural_sl)
        if not np.isfinite(risk_distance) or risk_distance < 0.5 * atr_value:
            row["limit_available"] = False
        else:
            targets = adaptive_targets(midpoint, structural_sl, direction, atr_value,
                                       signal.get("target_levels", ()), profile)
            row.update({"entry_low": low, "entry_high": high, "entry_mid": midpoint,
                        "stop_loss": structural_sl, "tp1": targets[0],
                        "tp2": targets[1], "tp3": targets[2]})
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
        "entry_timeframe": str(signal.get("entry_label", "—")),
        "trend_timeframe": str(signal.get("trend_label", "—")),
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
    rr = f"1:{abs(targets[1] - entry) / risk:.2f}" if risk > 0 else "—"
    asset_label = "GOLD" if asset == "XAU/USD" else "BTC"
    generated = pd.Timestamp(row["generated_at"])
    if generated.tzinfo is None:
        generated = generated.tz_localize("UTC")
    generated_local = generated.tz_convert("Asia/Kabul").strftime("%Y-%m-%d %I:%M %p")
    return "\n".join([
        f"🇦🇫 AFG GOLD / {asset_label} — {entry_type} ENTRY",
        "Trading Style: UNIFIED",
        f"Setup Type: {'TREND' if side in ('BUY', 'SELL') else 'WAIT'}",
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
        f"Selected entry timeframe: {row.get('entry_timeframe') or '—'}",
        f"Trend context timeframe: {row.get('trend_timeframe') or '—'}",
        "",
        "Signal remains active until a new valid strategy setup replaces it.",
        "Not financial advice. Verify price and risk before trading.",
        f"Generated (Kabul): {generated_local}",
    ])


def update_outbox(signal_key, values):
    # Actual Supabase schema uses the `error` column.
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
    if not active_row:
        return True
    new_side = str(candidate.get("side", "WAIT")).upper()
    if new_side not in ("BUY", "SELL"):
        return False
    active_side = str(active_row.get("direction", "")).upper()
    # Same-direction candles are continuation; only a valid opposite setup replaces.
    return new_side != active_side


def process_asset(asset, entry_df, trend_df=None, live_quote=None, prebuilt_candidate=None):
    profile = PROFILE
    candidate = prebuilt_candidate or build_signal(entry_df, trend_df, MIN_ADX, MIN_SCORE, asset)
    candidate["profile"] = profile

    if asset == "XAU/USD" and candidate["side"] in ("BUY", "SELL"):
        if live_quote is None:
            raise RuntimeError("Live XAU quote unavailable; new signal publication blocked")
        candidate = apply_live_quote_to_signal(candidate, live_quote, entry_df)

    rows = sb_get("signals", {
        "select": "*", "asset": f"eq.{asset}", "status": "eq.ACTIVE",
        "order": "generated_at.desc", "limit": "1",
    })
    active = rows[0] if rows else None
    if active:
        # Match the website: inspect the old signal's own entry timeframe and
        # record SL/TP milestones before considering any replacement.
        lifecycle_frames = candidate.get("_available_frames") or {}
        active_tf = str(active.get("entry_timeframe") or "H1")
        lifecycle_candles = lifecycle_frames.get(active_tf)
        if lifecycle_candles is None:
            raise RuntimeError(f"Lifecycle candles for active {asset} {active_tf} are unavailable; active signal left unchanged")
        managed, lifecycle = manage_active_trade(
            active, lifecycle_candles,
            live_quote=live_quote if asset == "XAU/USD" else None,
        )
        if managed is not None:
            if should_replace(managed, candidate) and candidate.get("market_open", True):
                close_time = utc_now().isoformat()
                milestones = saved_target_milestones(managed)
                reason = compose_signal_review(milestones, f"REPLACED BY NEW VALID {candidate['side']} RULE-BASED TREND SETUP")
                update_signal_lifecycle(managed["signal_key"], "INVALIDATED", reason, close_time)
                print(f"Previous signal closed for opposite-side replacement: {managed['signal_key']}")
            else:
                return f"{asset}/{profile}: existing ACTIVE signal retained ({lifecycle})"
        else:
            print(f"{asset}/{profile}: previous signal closed ({lifecycle})")

    if candidate["side"] not in ("BUY", "SELL"):
        return f"{asset}/{profile}: WAIT; no signal created"
    if not candidate.get("market_open", True):
        return f"{asset}/{profile}: gold market closed; new signal blocked"

    saved, _entry = persist_signal(candidate, asset, profile)
    print(f"New signal stored: {asset} {profile} {saved.get('direction')} #{saved.get('signal_number')} key={saved.get('signal_key')}")
    return f"{asset}/{profile}: created signal #{saved.get('signal_number')}"


def deliver_recent_active_signals():
    # Recovery path: if a run stopped after DB publication but before Telegram,
    # re-check recent ACTIVE rows. Outbox dedupe prevents double delivery.
    cutoff = (utc_now() - timedelta(minutes=60)).isoformat()
    rows = sb_get("signals", {
        "select": "*",
        "status": "eq.ACTIVE",
        "generated_at": f"gte.{cutoff}",
        "order": "generated_at.asc",
        "limit": "200",
    })
    sent = 0
    for row in rows:
        if row.get("asset") not in ASSETS or row.get("profile") != PROFILE:
            continue
        if row.get("direction") not in ("BUY", "SELL") or row.get("signal_number") is None:
            continue
        try:
            if deliver_signal(row):
                sent += 1
        except Exception as exc:
            print(f"Signal delivery safely skipped: {row.get('signal_key')} | {exc}")
    return len(rows), sent


def evaluate_auto_timeframe(asset):
    """Fetch shared TF frames once and choose the highest-scoring valid setup."""
    frames, failures, candidates = {}, [], []
    intervals = ("5min", "15min", "1h", "4h", "1day")
    for interval in intervals:
        try:
            frame = fetch_candles(asset, interval, 300)
            label = {"5min": "M5", "15min": "M15", "1h": "H1", "4h": "H4", "1day": "1D"}[interval]
            if len(frame) < 205:
                raise RuntimeError(f"Only {len(frame)} {label} candles; 205 required for EMA200")
            frames[interval] = frame
        except Exception as exc:
            failures.append(f"{interval}: {exc}")
            if isinstance(exc, TwelveDataRateLimit):
                raise
    for entry_interval, trend_interval, entry_label, trend_label in AUTO_TIMEFRAME_SPECS:
        entry, trend = frames.get(entry_interval), frames.get(trend_interval)
        if entry is None or trend is None:
            continue
        try:
            candidate = build_signal(entry, trend, MIN_ADX, MIN_SCORE, asset,
                                     entry_label=entry_label, trend_label=trend_label)
            candidate["selected_entry_timeframe"] = entry_label
            candidate["selected_trend_timeframe"] = trend_label
            candidate["_entry_data"] = entry
            candidates.append(candidate)
        except Exception as exc:
            failures.append(f"{entry_label}/{trend_label}: {exc}")
    if not candidates:
        raise RuntimeError("No timeframe pair could be evaluated: " + " | ".join(failures))
    valid = [c for c in candidates if c.get("side") in ("BUY", "SELL")]
    directions = {c.get("side") for c in valid}
    slower_preference = {"M5": 0, "M15": 1, "H4": 2}
    chosen = max(valid, key=lambda c: (int(c.get("score", 0)), slower_preference.get(c["entry_label"], -1))) if valid else candidates[0]
    if len(directions) > 1:
        chosen = dict(chosen)
        chosen.update({"side": "WAIT", "score": 0, "grade": "—", "risk_label": "NO TRADE",
                       "sl": np.nan, "tps": [np.nan, np.nan, np.nan], "rr": "—",
                       "setup_type": "WAIT", "reason": "WAIT — VALID TIMEFRAME CANDIDATES DISAGREE ON DIRECTION",
                       "checks": {"Timeframe candidates agree on direction": False}})
    elif not valid:
        chosen["reason"] = "WAIT FOR A VALID RULE-BASED TREND SETUP — AUTO TIMEFRAME SCAN"
        chosen["selected_entry_timeframe"] = "SCANNING"
        chosen["selected_trend_timeframe"] = "—"
    chosen["candidate_count"] = len(valid)
    chosen["candidate_failures"] = failures
    chosen["_available_frames"] = {"M5": frames.get("5min"), "M15": frames.get("15min"),
                                   "H1": frames.get("1h"), "H4": frames.get("4h"), "1D": frames.get("1day")}
    chosen["_entry_data"] = chosen.get("_entry_data", chosen.get("_entry_data"))
    return chosen


def main():
    print(f"AFG independent scanner started: {utc_now().astimezone(KABUL):%Y-%m-%d %H:%M:%S} Kabul")
    market_data = {}
    for asset in ASSETS:
        try:
            market_data[asset] = evaluate_auto_timeframe(asset)
            chosen = market_data[asset]
            print(f"{asset}: selected {chosen['entry_label']} entry / {chosen['trend_label']} context; valid candidates={chosen['candidate_count']}")
        except TwelveDataRateLimit as exc:
            print(f"{asset}: Twelve Data account-wide rate limit; remaining API scans paused: {exc}")
            break
        except Exception as exc:
            print(f"{asset}: market scan skipped safely: {exc}")

    for asset, candidate in market_data.items():
        if TWELVE_DATA_RATE_LIMITED:
            break
        shared_quote = None
        if asset == "XAU/USD":
            try:
                active_rows_for_quote = sb_get("signals", {
                    "select": "signal_key", "asset": "eq.XAU/USD", "status": "eq.ACTIVE",
                    "order": "generated_at.desc", "limit": "1",
                })
                has_active_xau = bool(active_rows_for_quote)
                if candidate["side"] in ("BUY", "SELL") or has_active_xau:
                    shared_quote, _ = fetch_live_quote(asset)
            except TwelveDataRateLimit as quote_exc:
                print(f"{asset}: account-wide rate limit during quote; publication paused: {quote_exc}")
                break
            except Exception as quote_exc:
                print(f"{asset}: live quote unavailable; new XAU signals blocked: {quote_exc}")
        if TWELVE_DATA_RATE_LIMITED:
            break
        try:
            result = process_asset(
                asset, candidate["_entry_data"], None,
                live_quote=shared_quote, prebuilt_candidate=candidate
            )
            print(result)
        except Exception as exc:
            print(f"{asset}/{PROFILE}: scanner error; no unsafe publication: {exc}")

    checked, sent = deliver_recent_active_signals()
    print(f"Recent active signals checked: {checked} | Telegram messages sent: {sent}")
    print("AFG independent scanner finished")


if __name__ == "__main__":
    main()
