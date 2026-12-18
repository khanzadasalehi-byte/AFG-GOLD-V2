"""AFG GOLD independent market scanner.

Uses the same unified Rule-Based Trend Following engine as the Streamlit app:
all timeframes M1–Monthly may trigger when projected movement is meaningful (not scalping). SL is structural with an ATR buffer; TP1/TP2/TP3 are 2R/3R/4R. Minimum score 40.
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
TIMEFRAME_SPECS = (("1min","M1"),("5min","M5"),("15min","M15"),("30min","M30"),("1h","H1"),("2h","H2"),("4h","H4"),("8h","H8"),("12h","H12"),("1day","D1"),("1week","W1"),("1month","MN"))
TRADE_TIMEFRAMES = tuple(label for _interval,label in TIMEFRAME_SPECS)
HIGHER_CONTEXT = {"M1":"M5","M5":"M15","M15":"M30","M30":"H1","H1":"H2","H2":"H4","H4":"H8","H8":"H12","H12":"D1","D1":"W1","W1":"MN","MN":"MN"}
MIN_SUBHOUR_TP3_H1_ATR = 1.5
TIMEFRAME_INTERVAL = {label: interval for interval,label in TIMEFRAME_SPECS}
MIN_ADX = 20
MIN_SCORE = 40
MAX_SIGNAL_AGE_HOURS = 24
USE_SESSION_FILTER = False  # Same as the disabled checkbox in the website.
OUTPUTSIZE_H1 = 300
OUTPUTSIZE_H4 = 300
AUTO_TIMEFRAME_SPECS = (("1h", "4h", "H1", "H4"),)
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


# Shared Twelve Data candle cache. The website uses the same table and key
# format, so only one side normally spends a credit for a given candle set.
SHARED_CANDLE_TABLE = "market_data_cache"
# Match the website TTLs; candles are cached until shortly before the next bar close.
SHARED_CANDLE_TTLS = {"1min": 50, "1m": 50, "5min": 260, "15min": 885, "30min": 1785, "1h": 3585, "2h": 7185, "4h": 14385, "1day": 86385, "1week": 604785, "1month": 2591985}


def shared_candle_cache_key(symbol, interval, outputsize):
    import hashlib
    material = f"{TWELVE_DATA_API_KEY}|{symbol}|{interval}|{int(outputsize)}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def shared_candle_cache_read(cache_key, ttl_seconds):
    try:
        rows = sb_get(SHARED_CANDLE_TABLE, {
            "select": "payload,fetched_at", "cache_key": f"eq.{cache_key}", "limit": "1"
        })
        if not rows:
            return None
        row = rows[0]
        fetched_at = datetime.fromisoformat(str(row["fetched_at"]).replace("Z", "+00:00"))
        age = (utc_now() - fetched_at).total_seconds()
        payload = row.get("payload")
        if age <= ttl_seconds and isinstance(payload, dict) and isinstance(payload.get("values"), list):
            return payload
    except Exception as exc:
        print(f"Shared candle cache read skipped: {exc}")
    return None


def shared_candle_cache_write(cache_key, payload):
    try:
        response = requests.post(
            f"{SUPABASE_URL}/rest/v1/{SHARED_CANDLE_TABLE}",
            params={"on_conflict": "cache_key"},
            json={"cache_key": cache_key, "payload": payload, "fetched_at": utc_now().isoformat()},
            headers=supabase_headers("resolution=merge-duplicates,return=minimal"),
            timeout=(2, 4),
        )
        response.raise_for_status()
    except Exception as exc:
        print(f"Shared candle cache write skipped: {exc}")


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


def reserve_twelve_data_credit():
    """Atomically reserve a shared per-minute slot also used by Streamlit."""
    response = requests.post(
        f"{SUPABASE_URL}/rest/v1/rpc/afg_reserve_twelve_data_credit",
        json={"p_limit": 7, "p_window_seconds": 60},
        headers=supabase_headers(), timeout=(2, 4),
    )
    response.raise_for_status()
    if response.json() is not True:
        raise RuntimeError("Shared Twelve Data limit reached (7 requests per rolling minute); this scan cycle is deferred.")


def fetch_candles(symbol, interval, outputsize):
    """Read shared fresh candles first; call Twelve Data only on a cache miss."""
    _raise_if_twelve_data_paused()
    cache_key = shared_candle_cache_key(symbol, interval, outputsize)
    cached_payload = shared_candle_cache_read(
        cache_key, SHARED_CANDLE_TTLS.get(interval, 120)
    )
    if cached_payload:
        frame = pd.DataFrame(cached_payload["values"])
        for column in ("open", "high", "low", "close"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
        frame = frame.dropna(subset=["datetime", "open", "high", "low", "close"])
        if not frame.empty:
            print(f"{symbol} {interval}: shared Supabase candle cache hit")
            return frame.sort_values("datetime").drop_duplicates(subset=["datetime"]).set_index("datetime")

    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVE_DATA_API_KEY,
        "format": "JSON",
        "timezone": "UTC",
    }
    # Cache hits consume no credits; reserve only immediately before a real API call.
    reserve_twelve_data_credit()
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
    frame = frame.sort_values("datetime").drop_duplicates(subset=["datetime"])
    if frame.empty:
        raise RuntimeError(f"Twelve Data returned no usable candles for {symbol} {interval}")
    shared_values = frame.copy()
    shared_values["datetime"] = shared_values["datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    shared_candle_cache_write(cache_key, {"values": shared_values.to_dict(orient="records")})
    return frame.set_index("datetime")


def fetch_live_quote(symbol):
    _raise_if_twelve_data_paused()
    reserve_twelve_data_credit()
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


def adaptive_targets(entry, stop, direction, atr_value=None, structural_levels=(), profile=PROFILE):
    """Return staged Rule-Based Trend targets at fixed risk multiples: 2R, 3R, 4R.

    The final target is exactly 4R from entry. ATR, structure and profile do not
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
    return [entry + direction * risk * multiple for multiple in (2.0, 3.0, 4.0)]
def structural_stop(entry, direction, atr_value, candles, profile=PROFILE):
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
def build_signal(entry_df, trend_df, min_adx, min_score, asset,
                 entry_label="M15", trend_label="H1"):
    """Pure Rule-Based Trend: fresh pullback/resumption, without ADX/RSI gates."""
    a, b = add_indicators(entry_df), add_indicators(trend_df)
    if min(len(a), len(b)) < 5: raise ValueError(f"Not enough {entry_label}/{trend_label} candles for EMA200.")
    x, p, trend = a.iloc[-2], a.iloc[-3], b.iloc[-2]
    now=utc_now(); session,_=market_session(now)
    market_open,market_state=gold_market_is_open(now) if asset=="XAU/USD" else (True,"24/7 MARKET")
    recent=a.iloc[-5:-2]
    bull=bool(trend.ema20>trend.ema50>trend.ema200 and trend.close>trend.ema200)
    bear=bool(trend.ema20<trend.ema50<trend.ema200 and trend.close<trend.ema200)
    pb_buy=bool((recent["low"]<=recent["ema20"]+0.25*recent["atr"]).any())
    pb_sell=bool((recent["high"]>=recent["ema20"]-0.25*recent["atr"]).any())
    go_buy=bool(x.close>x.open and x.close>p.high and x.close>x.ema20)
    go_sell=bool(x.close<x.open and x.close<p.low and x.close<x.ema20)
    extension=abs(float(x.close)-float(x.ema20))/float(x.atr) if float(x.atr)>0 else float("inf")
    fresh=extension<=1.0
    long_checks={f"{trend_label} bullish EMA trend structure":bull,f"{entry_label} recent controlled pullback":pb_buy,
        f"{entry_label} bullish resumption above prior candle high":go_buy,f"{entry_label} entry not extended (<= 1 ATR from EMA20)":fresh}
    short_checks={f"{trend_label} bearish EMA trend structure":bear,f"{entry_label} recent controlled pullback":pb_sell,
        f"{entry_label} bearish resumption below prior candle low":go_sell,f"{entry_label} entry not extended (<= 1 ATR from EMA20)":fresh}
    def score_rules(r):
        v=list(r.values()); return int(round(30*bool(v[0])+25*bool(v[1])+35*bool(v[2])+10*bool(v[3])))
    ls,ss=score_rules(long_checks),score_rules(short_checks)
    side="BUY" if ls>ss else "SELL" if ss>ls else "WAIT"
    checks=long_checks if side=="BUY" else short_checks if side=="SELL" else {}
    score=max(ls,ss) if side!="WAIT" else 0
    if not market_open or score<min_score or not checks or not all(bool(v) for v in checks.values()): side,score="WAIT",0
    price,volatility=float(x.close),float(x.atr)
    if not np.isfinite(volatility) or volatility<=0: raise ValueError("ATR could not be calculated.")
    closed=a.iloc[:-1]; lows=pd.to_numeric(closed["low"],errors="coerce").to_numpy(float); highs=pd.to_numeric(closed["high"],errors="coerce").to_numpy(float)
    piv_l=[lows[i] for i in range(2,len(lows)-2) if np.isfinite(lows[i]) and lows[i]<=np.nanmin(lows[i-2:i+3])]
    piv_h=[highs[i] for i in range(2,len(highs)-2) if np.isfinite(highs[i]) and highs[i]>=np.nanmax(highs[i-2:i+3])]
    below=[v for v in piv_l[-30:] if v<price]; above=[v for v in piv_h[-30:] if v>price]
    support=max(below) if below else float(closed["low"].tail(12).min())
    resistance=min(above) if above else float(closed["high"].tail(12).max())
    if side in ("BUY","SELL"):
        direction=1 if side=="BUY" else -1
        try:
            sl=structural_stop(price,direction,volatility,a,PROFILE)
            risk=abs(price-sl); barrier=resistance if direction>0 else support; room=(barrier-price)*direction
            if room>0 and room<2*risk: raise ValueError("Nearby market structure blocks the minimum 2R target.")
        except ValueError as exc:
            side,score,checks,direction,sl="WAIT",0,{},0,np.nan; reason=f"WAIT — NO VALID EARLY ENTRY / STRUCTURAL SL: {exc}"
        entry_low,entry_high=price-0.10*volatility,price+0.10*volatility
    else: sl=entry_low=entry_high=np.nan; direction=0
    if side!="WAIT":
        tps=adaptive_targets(price,sl,direction,volatility,[v for v in piv_l[-30:]+piv_h[-30:] if np.isfinite(v)],PROFILE)
        rr=format_rr(calculate_target_rrs(price,sl,tps)[2]); invalidation=sl
        grade="A+" if score>=95 else "A" if score>=85 else "B" if score>=65 else "C"
        risk_label="RULES ALIGNED" if score>=85 else "SETUP VALID"; reason="Fresh pullback and confirmed trend resumption; entry is not extended"
    else:
        tps=[np.nan]*3; rr="—"; invalidation=np.nan; grade="—"; risk_label="NO TRADE"
        reason=market_state if not market_open else locals().get("reason","WAIT — EARLY RULE-BASED TREND CONDITIONS NOT SATISFIED")
    trend_dir="BULLISH" if bull else "BEARISH" if bear else "NEUTRAL"
    return {"side":side,"score":score,"grade":grade,"risk_label":risk_label,"session":session,"market_open":market_open,"market_state":market_state,
        "price":price,"entry_low":entry_low,"entry_high":entry_high,"sl":sl,"tps":tps,"rr":rr,"invalidation":invalidation,"reason":reason,"checks":checks,
        "rsi":float(trend.rsi),"adx":float(trend.adx),"atr":volatility,"support_level":support,"resistance_level":resistance,
        "target_levels":sorted(set(float(v) for v in piv_l[-30:]+piv_h[-30:] if np.isfinite(v))),"trend_direction":trend_dir,
        "trend_15m":trend_dir if trend_label=="M15" else "—","trend_1h":trend_dir if trend_label=="H1" else "—",
        "trend_4h":trend_dir if trend_label=="H4" else "—","trend_1d":"—","ema20_trend":float(trend.ema20),"ema20_entry":float(x.ema20),
        "entry_label":entry_label,"profile":PROFILE,"trend_label":trend_label,"setup_type":"TREND" if side in ("BUY","SELL") else "WAIT",
        "candle_time":a.index[-2],"signal_number":None}


def apply_live_quote_to_signal(signal, quote, entry_candles):
    """Use the same confirmed swing + 0.3 ATR SL and 2R/3R/4R targets as the site."""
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
                    "last_review_reason": "ENTRY ACTIVATED BY COMPLETED H1 CANDLE TOUCH",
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

    # Do not expire an active trend signal by age. Keep it active until SL, TP3,
    # or a valid opposite-direction Rule-Based Trend setup is confirmed.

    if opened_at:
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
        if not np.isfinite(risk_distance) or risk_distance <= 0:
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
    # Retry only the Supabase acknowledgement. Never resend Telegram because
    # a database PATCH failed after Telegram accepted the message.
    last_error = None
    for attempt in range(3):
        try:
            response = requests.patch(
                f"{SUPABASE_URL}/rest/v1/telegram_outbox",
                params={"signal_key": f"eq.{signal_key}"},
                json=values, headers=supabase_headers("return=minimal"),
                timeout=TIMEOUT,
            )
            response.raise_for_status()
            return
        except requests.exceptions.RequestException as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(attempt + 1)
    raise RuntimeError(f"Outbox acknowledgement failed after 3 attempts: {last_error}")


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
    if not response.ok:
        error = requests.exceptions.HTTPError(
            f"Telegram HTTP {response.status_code}: {response.text[:500]}", response=response
        )
        raise error
    payload = response.json()
    if not payload.get("ok"):
        raise requests.exceptions.HTTPError("Telegram API rejected the message")
    return payload.get("result", {})


def claim_outbox(signal_key, message, row):
    now = utc_now().isoformat()
    response = requests.post(
        f"{SUPABASE_URL}/rest/v1/telegram_outbox",
        params={"on_conflict": "signal_key"},
        json={
            "signal_key": signal_key, "status": "PENDING",
            "message_payload": {"text": message, "signal_number": row.get("signal_number"),
                                "asset": row.get("asset"), "direction": row.get("direction")},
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
    # remain blocked: an earlier process may have delivered the message.
    retry = requests.patch(
        f"{SUPABASE_URL}/rest/v1/telegram_outbox",
        params={"signal_key": f"eq.{signal_key}", "status": "eq.FAILED"},
        json={
            "status": "PENDING", "error_message": None,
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
    if not claim_outbox(key, message, row):
        print(f"Outbox already SENT/PENDING/UNKNOWN; duplicate blocked: {key}")
        return False
    try:
        result = send_telegram(message)
    except requests.exceptions.Timeout as exc:
        try:
            update_outbox(key, {
                "status": "UNKNOWN",
                "error_message": f"Telegram timeout; delivery ambiguous; resend blocked: {exc}"[:1000],
                "updated_at": utc_now().isoformat(),
            })
        except Exception as db_exc:
            print(f"Could not record UNKNOWN outbox state for {key}: {db_exc}")
        print(f"Telegram delivery UNKNOWN; automatic resend blocked: {key}")
        return False
    except requests.exceptions.HTTPError as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        # A 4xx response is a definite rejection. A 5xx response may be
        # ambiguous, so keep it UNKNOWN and never auto-resend.
        if status_code is not None and status_code >= 500:
            state = "UNKNOWN"
            note = "Telegram server error; delivery outcome may be ambiguous; resend blocked."
        else:
            state = "FAILED"
            note = "Telegram definitively rejected the message; retry may be attempted."
        update_outbox(key, {
            "status": state, "error_message": f"{note} {str(exc)}"[:1000],
            "updated_at": utc_now().isoformat(),
        })
        print(f"Telegram delivery {state}: {exc}")
        return False
    except requests.exceptions.RequestException as exc:
        # Network failure may occur after Telegram accepted the request.
        try:
            update_outbox(key, {
                "status": "UNKNOWN",
                "error_message": f"Network outcome uncertain; resend blocked: {exc}"[:1000],
                "updated_at": utc_now().isoformat(),
            })
        except Exception:
            pass
        return False

    # Telegram has accepted the message. Never mark FAILED if only the
    # subsequent database update fails; doing so could permit a duplicate.
    try:
        update_outbox(key, {
            "status": "SENT",
            "error_message": None,
            "telegram_message_id": result.get("message_id"),
            "sent_at": utc_now().isoformat(),
            "updated_at": utc_now().isoformat(),
        })
    except Exception as ack_exc:
        print(f"TELEGRAM ACCEPTED BUT OUTBOX ACK FAILED; DO NOT RESEND: {key} | {ack_exc}")
        return True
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
    active_side = str(active_row.get("direction", "")).upper()
    new_side = str(candidate.get("side", "WAIT")).upper()
    if new_side not in ("BUY", "SELL"):
        return False
    # Same-direction candidates are continuation of the existing trend, not
    # new trades. Keep the active snapshot until SL/TP3 or a valid reversal.
    # A profile-label difference or a newer candle must never replace it.
    return new_side != active_side


def has_meaningful_non_scalping_capacity(signal, frames):
    """Allow lower-TF entries only when TP3 spans at least 1.5 H1 ATR."""
    if signal.get("entry_label") not in ("M1", "M5", "M15", "M30"):
        return True
    if not isinstance(frames, dict) or "H1" not in frames:
        return False
    h1 = add_indicators(frames["H1"])
    if len(h1) < 2:
        return False
    h1_atr = float(h1.iloc[-2].atr)
    tp3 = (signal.get("tps") or [None, None, None])[2]
    price = float(signal.get("price", 0) or 0)
    if tp3 is None or not np.isfinite(h1_atr) or h1_atr <= 0:
        return False
    return abs(float(tp3) - price) >= MIN_SUBHOUR_TP3_H1_ATR * h1_atr


def process_asset(asset, entry_df, trend_df=None, live_quote=None, prebuilt_candidate=None):
    profile = PROFILE
    candidate = prebuilt_candidate or build_signal(entry_df, trend_df, MIN_ADX, MIN_SCORE, asset)
    candidate["profile"] = profile

    # Both assets must be rebased to a fresh spot quote before entry type,
    # SL and RR targets are selected. Never publish a candle-close price as MARKET.
    if candidate["side"] in ("BUY", "SELL"):
        if live_quote is None:
            raise RuntimeError(f"Live {asset} quote unavailable; new signal publication blocked")
        candidate = apply_live_quote_to_signal(candidate, live_quote, entry_df)
        if not has_meaningful_non_scalping_capacity(candidate, candidate.get("_available_frames")):
            candidate["side"] = "WAIT"
            candidate["score"] = 0
            candidate["grade"] = "—"
            candidate["risk_label"] = "NO TRADE"
            candidate["sl"] = np.nan
            candidate["tps"] = [np.nan, np.nan, np.nan]
            candidate["rr"] = "—"
            candidate["setup_type"] = "WAIT"
            candidate["reason"] = "WAIT — live entry no longer has sufficient non-scalping movement capacity"

    # New unified stream: read the latest ACTIVE row for this asset regardless
    # of its legacy profile label, so old profile records cannot spawn parallel streams.
    rows = sb_get("signals", {
        "select": "*", "asset": f"eq.{asset}", "status": "eq.ACTIVE",
        "order": "generated_at.desc", "limit": "1",
    })
    active = rows[0] if rows else None
    if active:
        if should_replace(active, candidate) and candidate["market_open"]:
            close_time = utc_now().isoformat()
            reason = (
                f"REPLACED BY INDEPENDENT SCANNER: NEW VALID {candidate['side']} "
                "RULE-BASED TREND SETUP"
            )
            update_signal_lifecycle(active["signal_key"], "INVALIDATED", reason, close_time)
            print(f"Previous signal closed for replacement: {active['signal_key']}")
            active = None
        else:
            # Keep the existing signal while its direction remains valid; a
            # same-direction candidate on a newer candle is not a new signal.
            # Keep gold snapshots unchanged during market closure, but continue
            # to monitor active BTC and open XAU trades when data is available.
            if asset == "XAU/USD" and not candidate["market_open"]:
                return f"{asset}/{profile}: gold closed; active snapshot left unchanged"
            active_tf = str(active.get("entry_timeframe") or "H1")
            lifecycle_frames = candidate.get("_available_frames") or {}
            lifecycle_candles = lifecycle_frames.get(active_tf, entry_df)
            managed, lifecycle = manage_active_trade(
                active, lifecycle_candles,
                live_quote=live_quote if asset == "XAU/USD" else None,
            )
            if managed is not None:
                return f"{asset}/{profile}: existing ACTIVE signal retained ({lifecycle})"
            print(f"{asset}/{profile}: previous signal closed ({lifecycle})")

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
    # Recovery path: if a run stopped after DB publication but before Telegram,
    # re-check recent ACTIVE rows. Outbox dedupe prevents double delivery.
    # Check all currently ACTIVE signals, regardless of age. Outbox dedupe
    # still blocks PENDING/SENT/UNKNOWN records to prevent duplicate Telegram alerts.
    rows = sb_get("signals", {
        "select": "*",
        "status": "eq.ACTIVE",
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
    """Scan every interval; accept sub-hour entries only with meaningful hourly movement capacity."""
    frames, failures = {}, []
    for interval, label in TIMEFRAME_SPECS:
        try:
            frame = fetch_candles(asset, interval, 300)
            if len(frame) < 205:
                raise RuntimeError(f"Only {len(frame)} {label} candles; 205 required for EMA200")
            frames[label] = frame
        except Exception as exc:
            failures.append(f"{label}: {exc}")
            if isinstance(exc, TwelveDataRateLimit):
                raise
    candidates = []
    h1_atr_reference = None
    if "H1" in frames:
        try:
            h1_atr_reference = float(add_indicators(frames["H1"]).iloc[-2].atr)
        except Exception:
            h1_atr_reference = None
    for entry_label in TRADE_TIMEFRAMES:
        trend_label = HIGHER_CONTEXT[entry_label]
        if entry_label not in frames or trend_label not in frames:
            continue
        try:
            c = build_signal(frames[entry_label], frames[trend_label], MIN_ADX, MIN_SCORE, asset, entry_label, trend_label)
            c["selected_entry_timeframe"], c["selected_trend_timeframe"] = entry_label, trend_label
            c["_entry_data"], c["_trend_data"] = frames[entry_label], frames[trend_label]
            c["_available_frames"] = frames
            atr_value = max(float(c.get("atr", 0) or 0), 1e-12)
            extension = abs(float(c.get("price", 0)) - float(c.get("ema20_entry", 0))) / atr_value
            c["entry_extension_atr"] = extension
            tp3_distance = abs(float((c.get("tps") or [0, 0, 0])[2]) - float(c.get("price", 0)))
            if entry_label in ("M1", "M5", "M15", "M30") and c.get("side") in ("BUY", "SELL"):
                if h1_atr_reference is None or not np.isfinite(h1_atr_reference) or h1_atr_reference <= 0 or tp3_distance < MIN_SUBHOUR_TP3_H1_ATR * h1_atr_reference:
                    c.update({"side":"WAIT", "score":0, "grade":"—", "risk_label":"NO TRADE",
                              "tps":[np.nan,np.nan,np.nan], "rr":"—", "setup_type":"WAIT",
                              "reason":"WAIT — lower-timeframe setup lacks sufficient non-scalping movement capacity"})
            capacity = tp3_distance / atr_value
            capacity_h1 = (tp3_distance / h1_atr_reference) if h1_atr_reference and h1_atr_reference > 0 else 0.0
            c["trade_capacity_atr"] = capacity
            c["trade_capacity_h1_atr"] = capacity_h1
            candle_stamp = pd.Timestamp(c.get("candle_time")).timestamp() if c.get("candle_time") is not None else 0.0
            # Compare opportunity quality and expected movement, not timeframe identity.
            c["opportunity_rank"] = (int(c.get("score", 0)), capacity_h1, -extension, candle_stamp)
            candidates.append(c)
        except Exception as exc:
            failures.append(f"{entry_label}/{trend_label}: {exc}")
    valid = [c for c in candidates if c.get("side") in ("BUY", "SELL")]
    selected = max(valid, key=lambda c: c["opportunity_rank"]) if valid else (candidates[0] if candidates else None)
    if selected is None:
        raise RuntimeError("No usable meaningful non-scalping timeframe setup. " + " | ".join(failures))
    selected["candidate_count"] = len(valid)
    selected["candidate_failures"] = failures
    selected["scanned_timeframes"] = list(frames.keys())
    return selected


def main():
    print(f"AFG independent scanner started: {utc_now().astimezone(KABUL):%Y-%m-%d %H:%M:%S} Kabul")
    market_data = {}
    for asset in ASSETS:
        try:
            market_data[asset] = evaluate_auto_timeframe(asset)
            chosen = market_data[asset]
            if chosen.get("side") in ("BUY", "SELL"):
                print(f"{asset}: all-timeframe scan (M1–Monthly), meaningful-move filter active; valid setup={chosen['candidate_count'] == 1}")
            else:
                print(f"{asset}: no valid early setup on available timeframe pairs")
        except TwelveDataRateLimit as exc:
            print(f"{asset}: Twelve Data account-wide rate limit; remaining API scans paused: {exc}")
            break
        except Exception as exc:
            print(f"{asset}: market scan skipped safely: {exc}")

    for asset, candidate in market_data.items():
        if TWELVE_DATA_RATE_LIMITED:
            break
        shared_quote = None
        if candidate["side"] in ("BUY", "SELL"):
            try:
                shared_quote, quote_time = fetch_live_quote(asset)
                print(f"{asset}: fresh live quote captured at {quote_time.isoformat()} = {shared_quote:,.2f}")
            except TwelveDataRateLimit as quote_exc:
                print(f"{asset}: account-wide rate limit during live quote; publication paused: {quote_exc}")
                break
            except Exception as quote_exc:
                print(f"{asset}: live quote unavailable; new signal publication blocked: {quote_exc}")
                continue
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
