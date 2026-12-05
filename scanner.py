
"""AFG GOLD Telegram notifier - detailed signal messages."""
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

TIMEOUT = 20
LOOKBACK_MINUTES = 20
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
    if SUPABASE_SERVICE_ROLE_KEY.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {SUPABASE_SERVICE_ROLE_KEY}"
    if prefer:
        headers["Prefer"] = prefer
    return headers


def supabase_get_recent_active_signals():
    cutoff = (
        datetime.now(timezone.utc) - timedelta(minutes=LOOKBACK_MINUTES)
    ).isoformat()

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
        raise RuntimeError("Invalid Supabase signals response.")

    return rows


def fmt(value):
    return f"{float(value):,.2f}"


def local_generated_time(value):
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)

    return stamp.astimezone(
        ZoneInfo("Asia/Kabul")
    ).strftime("%Y-%m-%d %I:%M %p")


def build_website_style_message(signal):
    asset = str(signal.get("asset", "")).upper()
    profile = str(signal.get("profile", ""))
    side = str(signal.get("direction", "")).upper()
    entry_type = str(signal.get("entry_type", "MARKET")).upper()

    if asset not in ALLOWED_ASSETS:
        raise ValueError(f"Unsupported asset: {asset}")

    if profile not in ALLOWED_PROFILES:
        raise ValueError(f"Unsupported profile: {profile}")

    if side not in ("BUY", "SELL"):
        raise ValueError(f"Invalid direction: {side}")

    if entry_type not in ("LIMIT", "MARKET"):
        raise ValueError(f"Invalid entry type: {entry_type}")

    entry = float(signal["entry_price"])
    stop = float(signal["stop_loss"])
    targets = [
        float(signal["tp1"]),
        float(signal["tp2"]),
        float(signal["tp3"]),
    ]

    score = int(round(float(signal["score"])))
    grade = str(signal.get("grade") or "—")
    session = str(signal.get("session") or "—")
    number = signal.get("signal_number")

    if number is None:
        raise ValueError("Missing signal number.")

    if entry_type == "LIMIT":
        low = float(signal["zone_low"])
        high = float(signal["zone_high"])

        if low > high:
            raise ValueError("Invalid LIMIT entry zone.")

        entry_display = f"{fmt(low)} — {fmt(high)}"
    else:
        entry_display = fmt(entry)

    risk = abs(entry - stop)
    reward = abs(targets[1] - entry)
    rr = f"1:{reward / risk:.2f}" if risk > 0 else "—"

    asset_label = "GOLD" if asset == "XAU/USD" else "BTC"

    lines = [
        f"🇦🇫 AFG GOLD / {asset_label} — {entry_type} ENTRY",
        f"Trading Style: {profile.upper()}",
    ]

    setup_type = signal.get("setup_type")
    if setup_type:
        lines.append(f"Setup Type: {str(setup_type).upper()}")

    lines.extend([
        f"Symbol: {asset}",
        f"Direction: {side}",
        f"Signal Number: #{number}",
        "",
        f"Entry: {entry_display}",
        f"Stop Loss: {fmt(stop)}",
        f"TP1: {fmt(targets[0])}",
        f"TP2: {fmt(targets[1])}",
        f"TP3: {fmt(targets[2])}",
        "",
        f"Score: {score}/100 | Grade: {grade}",
        f"Session: {session} | R:R: {rr}",
    ])

    trend_15m = signal.get("trend_15m") or signal.get("trend_15min")
    if trend_15m:
        lines.append(f"15M trend: {str(trend_15m).upper()}")

    lines.extend([
        "",
        "Signal remains active until a new valid strategy setup replaces it.",
        "",
        "Not financial advice. Verify price and risk before trading.",
        f"Generated (Kabul): {local_generated_time(signal['generated_at'])}",
    ])

    return "\n".join(lines)


def claim_outbox_row(signal_key):
    response = requests.post(
        f"{SUPABASE_URL}/rest/v1/telegram_outbox",
        params={"on_conflict": "signal_key"},
        json={
            "signal_key": signal_key,
            "status": "PENDING",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
        headers=supabase_headers(
            "resolution=ignore-duplicates,return=representation"
        ),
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
        raise RuntimeError("Telegram rejected the message.")

    return payload.get("result", {})


def deliver_signal(signal):
    signal_key = str(signal.get("signal_key") or "").strip()

    if not signal_key:
        raise ValueError("Missing signal key.")

    message = build_website_style_message(signal)

    if not claim_outbox_row(signal_key):
        print(f"Duplicate blocked: {signal_key}")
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

        print(f"Telegram sent: {signal_key}")
        return True

    except requests.exceptions.Timeout as exc:
        update_outbox(signal_key, {
            "status": "UNKNOWN",
            "error": f"Delivery ambiguous; resend blocked: {exc}",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        print(f"Delivery UNKNOWN: {signal_key}")
        return False

    except Exception as exc:
        update_outbox(signal_key, {
            "status": "FAILED",
            "error": str(exc)[:1000],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        print(f"Telegram failed: {exc}")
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
            print(f"Signal skipped safely: {exc}")

    print(
        f"Checked: {len(rows)} | "
        f"Telegram messages sent: {sent}"
    )


if __name__ == "__main__":
    main()
