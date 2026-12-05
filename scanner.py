"""AFG GOLD Telegram notifier.

The Streamlit website remains the signal producer and stores immutable signal
snapshots in Supabase. This GitHub Actions scanner only reads those saved rows
and sends the matching Telegram notification. It never calculates or creates
a separate trading signal.
"""
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

TIMEOUT = 20
LOOKBACK_MINUTES = 20
ALLOCATIONS = (50, 30, 20)
ALLOWED_ASSETS = {"XAU/USD", "BTC/USD"}
ALLOWED_PROFILES = {"Scalping", "Intraday", "Swing"}


def required_env(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing GitHub Actions secret: {name}")
    return value


SUPABASE_URL = required_env("SUPABASE_URL").rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = required_env("SUPABASE_SERVICE_ROLE_KEY")
TELEGRAM_BOT_TOKEN = required_env("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = required_env("TELEGRAM_CHAT_ID")


def supabase_headers(prefer=None):
    headers = {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Content-Type": "application/json",
    }
    # Legacy service_role JWT keys need Authorization. New sb_secret_* keys
    # are opaque API keys and must not be sent as Bearer tokens.
    if SUPABASE_SERVICE_ROLE_KEY.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {SUPABASE_SERVICE_ROLE_KEY}"
    if prefer:
        headers["Prefer"] = prefer
    return headers


def supabase_get_recent_active_signals():
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=LOOKBACK_MINUTES)).isoformat()
    response = requests.get(
        f"{SUPABASE_URL}/rest/v1/signals",
        params={
            "select": "*",
            "status": "eq.ACTIVE",
            "generated_at": f"gte.{cutoff}",
            "order": "generated_at.asc",
            "limit": "100",
        },
        headers=supabase_headers(),
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise RuntimeError("Supabase returned an invalid signals response.")
    return rows


def fmt(value):
    if value is None:
        return "—"
    return f"{float(value):,.2f}"


def format_rr(entry, stop, target):
    risk = abs(float(entry) - float(stop))
    if risk <= 0:
        raise ValueError("Stored signal has an invalid entry/stop distance.")
    reward = abs(float(target) - float(entry))
    return f"1:{reward / risk:.2f}"


def local_generated_time(value):
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(ZoneInfo("Asia/Kabul")).strftime("%Y-%m-%d %I:%M %p")


def build_website_style_message(signal):
    """Render the saved Supabase values in the same order as the website card."""
    asset = str(signal.get("asset", "")).upper()
    profile = str(signal.get("profile", ""))
    side = str(signal.get("direction", "")).upper()
    entry_type = str(signal.get("entry_type", "MARKET")).upper()

    if asset not in ALLOWED_ASSETS:
        raise ValueError(f"Unsupported asset in saved signal: {asset}")
    if profile not in ALLOWED_PROFILES:
        raise ValueError(f"Unsupported profile in saved signal: {profile}")
    if side not in ("BUY", "SELL"):
        raise ValueError(f"Signal direction is not BUY/SELL: {side}")
    if entry_type not in ("LIMIT", "MARKET"):
        raise ValueError(f"Unsupported saved entry type: {entry_type}")

    entry = float(signal["entry_price"])
    stop = float(signal["stop_loss"])
    targets = [float(signal["tp1"]), float(signal["tp2"]), float(signal["tp3"])]
    score = int(round(float(signal["score"])))
    grade = str(signal.get("grade") or "—")
    risk_label = str(signal.get("risk_level") or "—")
    session = str(signal.get("session") or "—")
    signal_number = signal.get("signal_number")
    if signal_number is None:
        raise ValueError("Saved signal has no signal_number; Telegram send blocked.")

    if entry_type == "LIMIT":
        low = float(signal["zone_low"])
        high = float(signal["zone_high"])
        if low > high:
            raise ValueError("Saved LIMIT zone is invalid.")
        entry_display = f"{fmt(low)} — {fmt(high)}"
        entry_note = f"LIMIT ENTRY ZONE · midpoint {fmt(entry)}"
        ai_status = "WAIT FOR ENTRY ZONE" if not signal.get("trade_opened_at") else "ACTIVE SIGNAL — NEW SETUP CAN REPLACE NOW"
    else:
        entry_display = fmt(entry)
        entry_note = "Twelve Data live quote captured at publication"
        ai_status = "ACTIVE SIGNAL — NEW SETUP CAN REPLACE NOW" if signal.get("trade_opened_at") else "ACTIVE UNTIL NEXT VALID SETUP"

    rr_values = [format_rr(entry, stop, target) for target in targets]
    rr_display = rr_values[1]
    reason = (
        "Rule-Based Trend conditions aligned"
        if score >= 85
        else "Rule-Based Trend setup confirmed"
    )
    symbol = "XAUUSD" if asset == "XAU/USD" else "BTC/USD"
    profile_label = profile.upper()
    generated = local_generated_time(signal["generated_at"])

    lines = [
        f"🇦🇫 AFG GOLD — {entry_type} ENTRY",
        f"Trading Style: {profile_label}",
        "Setup Type: TREND",
        f"Symbol: {asset}",
        f"Direction: {side}",
        f"Signal Number: #{signal_number}",
        f"{symbol} · {session} · SIGNAL #{signal_number} · R:R {rr_display}",
        f"{grade} — SCORE: {score}/100 — {risk_label}",
        f"📊 TRENDING · ⏱ {reason}",
        f"⏳ AI SAYS: {ai_status}",
        "COUNTDOWN: ACTIVE",
        "UNTIL THE NEXT VALID STRATEGY SETUP",
        f"GENERATED (KABUL): {generated}",
        f"{entry_type} ENTRY PRICE: {entry_display}",
        entry_note,
        f"STOP LOSS: {fmt(stop)}",
        "🎯 3-TARGET PROFIT SYSTEM",
    ]

    for index, (target, allocation, rr) in enumerate(
        zip(targets, ALLOCATIONS, rr_values), start=1
    ):
        lines.append(
            f"TP{index} · {allocation}% · R:R {rr} · {fmt(target)}"
        )

    lines.extend([
        f"INVALIDATION: {fmt(stop)}",
        "One entry plan only · No broker order is placed automatically.",
        "Signal remains active until a new valid strategy setup replaces it.",
        "Not financial advice. Verify price and risk before trading.",
    ])
    return "\n".join(lines)


def claim_outbox_row(signal_key):
    """Atomically claim this signal once; a duplicate claim must never send."""
    response = requests.post(
        f"{SUPABASE_URL}/rest/v1/telegram_outbox",
        params={"on_conflict": "signal_key"},
        json={
            "signal_key": signal_key,
            "status": "PENDING",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
        headers=supabase_headers("resolution=ignore-duplicates,return=representation"),
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    inserted = response.json()
    return isinstance(inserted, list) and bool(inserted)


def update_outbox(signal_key, values):
    response = requests.patch(
        f"{SUPABASE_URL}/rest/v1/telegram_outbox",
        params={"signal_key": f"eq.{signal_key}"},
        json=values,
        headers=supabase_headers("return=minimal"),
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
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram rejected the message: {payload}")
    return payload.get("result", {})


def deliver_signal(signal):
    signal_key = str(signal.get("signal_key") or "").strip()
    if not signal_key:
        raise ValueError("Saved signal has no signal_key; Telegram send blocked.")

    message = build_website_style_message(signal)
    if not claim_outbox_row(signal_key):
        print(
            f"{signal.get('asset')} {signal.get('profile')} "
            f"#{signal.get('signal_number')}: already claimed; duplicate blocked."
        )
        return False

    try:
        result = send_telegram(message)
        update_outbox(signal_key, {
            "status": "SENT",
            "error": None,
            "telegram_message_id": result.get("message_id"),
            "sent_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        print(
            f"Telegram sent: {signal.get('asset')} / {signal.get('profile')} "
            f"/ {signal.get('direction')} / #{signal.get('signal_number')}."
        )
        return True
    except requests.exceptions.Timeout as exc:
        # Delivery is ambiguous after a timeout. Never auto-send again.
        update_outbox(signal_key, {
            "status": "UNKNOWN",
            "error": f"Telegram timeout; delivery ambiguous; resend blocked: {exc}",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        print(f"Telegram delivery UNKNOWN for signal {signal_key}; resend blocked.")
        return False
    except Exception as exc:
        update_outbox(signal_key, {
            "status": "FAILED",
            "error": str(exc)[:1000],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        print(f"Telegram delivery failed for signal {signal_key}: {exc}")
        return False


def main():
    rows = supabase_get_recent_active_signals()
    sent = 0
    for signal in rows:
        try:
            if signal.get("asset") not in ALLOWED_ASSETS:
                continue
            if signal.get("profile") not in ALLOWED_PROFILES:
                continue
            if signal.get("direction") not in ("BUY", "SELL"):
                continue
            if deliver_signal(signal):
                sent += 1
        except Exception as exc:
            print(
                "Signal skipped safely "
                f"({signal.get('asset')} / {signal.get('profile')}): {exc}"
            )
    print(
        f"Notifier finished. Recent active signals checked: {len(rows)}. "
        f"Telegram messages sent: {sent}."
    )


if __name__ == "__main__":
    main()
