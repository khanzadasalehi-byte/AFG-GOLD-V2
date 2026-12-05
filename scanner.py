"""AFG GOLD standalone GitHub Actions scanner.

Uses the same single Rule-Based Trend Following engine as the latest
Streamlit source: completed 1M + 15M candles, six weighted checks,
minimum score 40, and A+/A/B/C grades. No 4H data or alternate strategy.
Scans XAU/USD and BTC/USD independently and sends Telegram alerts for both.
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

API_URL = "https://api.twelvedata.com/time_series"
STATE_FILE = Path(".afg_gold_scanner_state.json")
MIN_SCORE = 40
MIN_ADX = 16
USE_SESSION_FILTER = True
OUTPUT_SIZE_1M = 500
OUTPUT_SIZE_15M = 300
TIMEOUT = 25
ASSETS = ("XAU/USD", "BTC/USD")


def ema(series, n):
    return series.ewm(span=n, adjust=False).mean()


def atr(df, n=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def rsi(series, n=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def adx(df, n=14):
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    average_range = atr(df, n).replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / average_range
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / average_range
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df):
    df = df.copy()
    for n in (20, 50, 200):
        df[f"ema{n}"] = ema(df["close"], n)
    df["rsi"] = rsi(df["close"])
    df["atr"] = atr(df)
    df["adx"] = adx(df)
    required = ["open", "high", "low", "close", "ema20", "ema50", "ema200", "rsi", "atr", "adx"]
    return df.dropna(subset=required).copy()


def fetch_candles(api_key, symbol, interval, outputsize):
    params = {
        "symbol": symbol, "interval": interval, "outputsize": outputsize,
        "apikey": api_key, "format": "JSON", "timezone": "UTC",
    }
    response = requests.get(API_URL, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    if "values" not in payload:
        message = payload.get("message") or payload.get("code") or str(payload)
        raise RuntimeError(f"Twelve Data {symbol} {interval}: {message}")
    df = pd.DataFrame(payload["values"])
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    df = df.dropna(subset=["datetime", "open", "high", "low", "close"])
    return df.sort_values("datetime").set_index("datetime")


def market_session(now_utc):
    london = now_utc.astimezone(ZoneInfo("Europe/London"))
    new_york = now_utc.astimezone(ZoneInfo("America/New_York"))
    tokyo = now_utc.astimezone(ZoneInfo("Asia/Tokyo"))
    asia_open = 9 <= tokyo.hour < 18
    london_open = 8 <= london.hour < 17
    ny_open = 8 <= new_york.hour < 17
    if london_open and ny_open:
        return "London–New York Overlap", True
    if london_open:
        return "London", True
    if ny_open:
        return "New York", True
    if asia_open:
        return "Asia", True
    return "Asia", False


def gold_market_is_open(now_utc):
    ny = now_utc.astimezone(ZoneInfo("America/New_York"))
    if ny.weekday() == 5 or (ny.weekday() == 4 and ny.hour >= 17) or (ny.weekday() == 6 and ny.hour < 18):
        return False, "WEEKEND MARKET CLOSURE"
    if ny.weekday() < 5 and ny.hour == 17:
        return False, "DAILY MAINTENANCE WINDOW"
    return True, "MARKET OPEN"


def calculate_target_rrs(entry, stop, targets):
    risk = abs(float(entry) - float(stop))
    if not np.isfinite(risk) or risk <= 0:
        raise ValueError("Invalid stop distance; cannot calculate targets.")
    return [abs(float(target) - float(entry)) / risk for target in targets]


def adaptive_targets(entry, stop, direction, atr_value, structural_levels=()):
    risk = abs(float(entry) - float(stop))
    atr_value = max(float(atr_value), 1e-9)
    if not np.isfinite(risk) or risk <= 0:
        raise ValueError("Cannot calculate targets without valid stop distance.")
    floors = [max(1.0 * risk, 0.8 * atr_value), max(1.8 * risk, 1.6 * atr_value), max(2.7 * risk, 2.5 * atr_value)]
    caps = [max(1.8 * risk, 1.5 * atr_value), max(2.8 * risk, 2.5 * atr_value), max(4.0 * risk, 3.8 * atr_value)]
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
        distances.append(structural if structural is not None else floor)
    return [float(entry) + int(direction) * d for d in distances]


def grade_for_score(score):
    return "A+" if score >= 90 else "A" if score >= 80 else "B" if score >= 65 else "C" if score >= 40 else "—"


def build_signal(m1_df, m15_df, asset):
    """Port of latest Streamlit build_signal: one Rule-Based Trend engine only."""
    a, b = add_indicators(m1_df), add_indicators(m15_df)
    if min(len(a), len(b)) < 5:
        raise ValueError("Not enough historical 1M/15M candles for indicator calculations.")

    # Match Streamlit: evaluate the latest completed 1M and 15M candles.
    x, previous = a.iloc[-2], a.iloc[-3]
    trend = b.iloc[-2]
    now = datetime.now(timezone.utc)
    session, in_session = market_session(now)
    market_open, market_state = gold_market_is_open(now) if asset == "XAU/USD" else (True, "24/7 MARKET")

    long_checks = {
        "15M bullish trend": trend.ema20 > trend.ema50 and trend.close > trend.ema200,
        "1M EMA alignment": x.ema20 > x.ema50,
        "ADX trend strength": x.adx >= MIN_ADX,
        "RSI bullish momentum": 50 <= x.rsi <= 72,
        "Bullish candle confirmation": x.close > x.open and x.close > previous.high,
        "Price above 1M EMA20": x.close > x.ema20,
    }
    short_checks = {
        "15M bearish trend": trend.ema20 < trend.ema50 and trend.close < trend.ema200,
        "1M EMA alignment": x.ema20 < x.ema50,
        "ADX trend strength": x.adx >= MIN_ADX,
        "RSI bearish momentum": 28 <= x.rsi <= 50,
        "Bearish candle confirmation": x.close < x.open and x.close < previous.low,
        "Price below 1M EMA20": x.close < x.ema20,
    }
    weights = [2.5, 1.5, 1.5, 1.0, 1.5, 1.0]

    def weighted_score(rules):
        return sum(w for w, passed in zip(weights, rules.values()) if passed) / sum(weights) * 100

    long_score, short_score = weighted_score(long_checks), weighted_score(short_checks)
    side = "BUY" if long_score > short_score else "SELL" if short_score > long_score else "WAIT"
    checks = long_checks if side == "BUY" else short_checks if side == "SELL" else {}
    score = int(round(max(long_score, short_score))) if side != "WAIT" else 0

    if USE_SESSION_FILTER and not in_session:
        side = "WAIT"
    if not market_open:
        side = "WAIT"
    if score < MIN_SCORE or not checks:
        side = "WAIT"
    if side == "WAIT":
        score = 0

    price, volatility = float(x.close), float(x.atr)
    if not np.isfinite(volatility) or volatility <= 0:
        raise ValueError("ATR could not be calculated.")

    closed = a.iloc[:-1]
    risk_candles = closed.iloc[-20:]
    if len(risk_candles) < 5:
        raise ValueError("Not enough completed candles for market structure.")
    lows = pd.to_numeric(closed["low"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(closed["high"], errors="coerce").to_numpy(dtype=float)
    pivot_lows = [lows[i] for i in range(2, len(lows)-2) if np.isfinite(lows[i]) and lows[i] <= np.nanmin(lows[i-2:i+3])]
    pivot_highs = [highs[i] for i in range(2, len(highs)-2) if np.isfinite(highs[i]) and highs[i] >= np.nanmax(highs[i-2:i+3])]
    below = [v for v in pivot_lows[-30:] if v < price]
    above = [v for v in pivot_highs[-30:] if v > price]
    support = max(below) if below else float(risk_candles["low"].tail(12).min())
    resistance = min(above) if above else float(risk_candles["high"].tail(12).max())

    if side == "BUY":
        swing = float(closed["low"].tail(8).min())
        risk = max(price - min(swing, price - 1.35 * volatility), 0.65 * volatility)
        sl, direction = price - risk, 1
    elif side == "SELL":
        swing = float(closed["high"].tail(8).max())
        risk = max(max(swing, price + 1.35 * volatility) - price, 0.65 * volatility)
        sl, direction = price + risk, -1
    else:
        return {"side": "WAIT", "score": 0, "grade": "—", "session": session,
                "price": price, "candle_time": b.index[-2].isoformat(), "reason": market_state if not market_open else "WAIT"}

    target_levels = [v for v in pivot_lows[-30:] + pivot_highs[-30:] if np.isfinite(v)]
    tps = adaptive_targets(price, sl, direction, volatility, target_levels)
    grade = grade_for_score(score)
    return {
        "side": side, "score": score, "grade": grade, "session": session,
        "price": price, "entry_low": price - 0.12 * volatility,
        "entry_high": price + 0.12 * volatility, "sl": sl, "tps": tps,
        "rr": f"1:{calculate_target_rrs(price, sl, tps)[1]:.2f}",
        "candle_time": b.index[-2].isoformat(),
        "trigger_candle_time": x.name.isoformat(),
        "rsi": float(x.rsi), "adx": float(x.adx),
        "atr": volatility, "support_level": support, "resistance_level": resistance,
    }


def fmt(value):
    return f"{float(value):,.2f}"


def build_telegram_message(signal, asset):
    return "\n".join([
        "🇦🇫 AFG GOLD — RULE-BASED TREND SIGNAL",
        f"Symbol: {asset}",
        f"Signal Number: #{signal['signal_number']}",
        f"Direction: {signal['side']}",
        f"Score: {signal['score']}/100 | Grade: {signal['grade']}",
        f"Session: {signal['session']}",
        "",
        f"Entry Zone: {fmt(signal['entry_low'])} — {fmt(signal['entry_high'])}",
        f"Stop Loss: {fmt(signal['sl'])}",
        f"TP1: {fmt(signal['tps'][0])}",
        f"TP2: {fmt(signal['tps'][1])}",
        f"TP3: {fmt(signal['tps'][2])}",
        f"Risk/Reward (TP2): {signal['rr']}",
        f"RSI: {signal['rsi']:.1f} | ADX: {signal['adx']:.1f}",
        f"Completed 15M candle: {signal['candle_time']}",
        "Engine: Rule-Based Trend Following only",
    ])


def send_telegram(message):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID GitHub secret.")
    response = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data={"chat_id": chat_id, "text": message, "disable_web_page_preview": True},
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram rejected the message: {payload}")
    return payload.get("result", {})


def read_state():
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def scan_asset(api_key, asset):
    m1 = fetch_candles(api_key, asset, "1min", OUTPUT_SIZE_1M)
    m15 = fetch_candles(api_key, asset, "15min", OUTPUT_SIZE_15M)
    return build_signal(m1, m15, asset)


def main():
    api_key = os.getenv("TWELVE_DATA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing TWELVE_DATA_API_KEY GitHub secret.")

    state = read_state()
    state.setdefault("signals", {})
    existing_numbers = [
        int(item.get("signal_number", 0))
        for item in state["signals"].values()
        if isinstance(item, dict) and str(item.get("signal_number", "")).isdigit()
    ]
    state.setdefault("next_signal_number", max(existing_numbers, default=0) + 1)
    sent_count = 0
    errors = []

    # Scan both assets independently. A BTC error does not suppress a valid gold alert.
    for asset in ASSETS:
        try:
            signal = scan_asset(api_key, asset)
            print(f"{asset}: side={signal['side']} score={signal['score']} grade={signal['grade']} candle={signal['candle_time']}")
            if signal["side"] == "WAIT":
                print(f"{asset}: no qualifying Rule-Based Trend setup.")
                continue

            # Identify a setup by direction and the completed 1M trigger candle.
            # Re-running on the same trigger candle is a duplicate; a later valid
            # trigger candle in the same direction is a new opportunity.
            key = f"{signal['side']}|{signal['trigger_candle_time']}"
            previous = state["signals"].get(asset, {})
            if previous.get("key") == key:
                print(f"{asset}: exact same setup already notified; duplicate blocked.")
                continue

            # One-time migration guard for the previous scanner key (side|15M candle).
            old_key = f"{signal['side']}|{signal['candle_time']}"
            if previous.get("key") == old_key:
                previous["key"] = key
                previous["trigger_candle_time"] = signal["trigger_candle_time"]
                state["signals"][asset] = previous
                print(f"{asset}: same already-notified 15M setup migrated; duplicate blocked once.")
                continue

            # Migrate the legacy XAU-only state key from the previous scanner.
            legacy_candle = state.get("last_gold_candle") if asset == "XAU/USD" else None
            if legacy_candle and legacy_candle == signal["candle_time"]:
                state["signals"][asset] = {
                    "key": key, "side": signal["side"], "candle_time": signal["candle_time"],
                    "trigger_candle_time": signal["trigger_candle_time"],
                    "grade": signal["grade"], "sent_at": "migrated-existing-alert",
                }
                state.pop("last_gold_candle", None)
                print(f"{asset}: previous scanner already alerted this candle; legacy duplicate blocked once.")
                continue

            # New direction or a later valid 1M trigger candle is a new opportunity.
            # No TP/SL/expiry wait is imposed.
            signal_number = int(state.get("next_signal_number", 1))
            signal["signal_number"] = signal_number
            message = build_telegram_message(signal, asset)
            result = send_telegram(message)
            state["signals"][asset] = {
                "key": key, "side": signal["side"], "candle_time": signal["candle_time"],
                "trigger_candle_time": signal["trigger_candle_time"],
                "signal_number": signal_number, "grade": signal["grade"],
                "telegram_message_id": result.get("message_id"),
                "sent_at": datetime.now(timezone.utc).isoformat(),
            }
            state["next_signal_number"] = signal_number + 1
            sent_count += 1
            print(f"{asset}: Telegram alert #{signal_number} sent; previous active setup superseded by latest valid setup.")
        except Exception as exc:
            errors.append(f"{asset}: {exc}")
            print(f"{asset} scan error: {exc}", file=sys.stderr)

    # Save state after processing both assets so one asset's error cannot erase the other's result.
    write_state(state)
    print(f"Scanner finished. Telegram alerts sent: {sent_count}.")
    if errors:
        raise RuntimeError("One or more asset scans failed: " + " | ".join(errors))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"SCANNER ERROR: {exc}", file=sys.stderr)
        raise
