#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pica AI (Pica_AI) — Central Configuration, Pinouts, Models & Runtime Settings."""
from __future__ import annotations

import json
import os
import re
import shlex
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
SENSOR_LOGS_DIR = LOGS_DIR / "sensor_jsonl"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
CAPTURES_DIR = BASE_DIR / "captures"
EXPORTS_DIR = BASE_DIR / "exports"
ENV_FILE = BASE_DIR / ".env"

for _d in (DATA_DIR, LOGS_DIR, SENSOR_LOGS_DIR, MODELS_DIR, REPORTS_DIR, CAPTURES_DIR, EXPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def load_project_env() -> None:
    if not ENV_FILE.is_file():
        return
    try:
        for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                continue
            if key not in os.environ:
                try:
                    parsed = shlex.split(val, posix=True)
                    os.environ[key] = parsed[0] if parsed else ""
                except ValueError:
                    os.environ[key] = val.strip("\"'")
    except OSError:
        pass


load_project_env()

BRAND_NAME = os.getenv("BRAND_NAME", "Pica AI").strip()
BRAND_BADGE = os.getenv("BRAND_BADGE", "PA").strip()
BRAND_SUBTITLE = os.getenv(
    "BRAND_SUBTITLE",
    "AI Wearable Detection, Vision Verification & Psychological Support System for Pica Disorder",
).strip()

GITHUB_REPO_URL = os.getenv("GITHUB_REPO_URL", "https://github.com/mamdouh2000-2000/Pica_AI").strip()
GITHUB_PAGES_URL = os.getenv("GITHUB_PAGES_URL", "https://mamdouh2000-2000.github.io/Pica_AI/").strip()

MODEL_PATH = MODELS_DIR / "pica_model.joblib"
FAST_FOREST_PY = MODELS_DIR / "fast_forest.py"
CAL_PATH = DATA_DIR / "calibration.json"
META_PATH = DATA_DIR / "states_metadata.json"
DATASET_CSV_PATH = DATA_DIR / "pica_multistate_dataset.csv"
REAL_CSV_PATH = DATA_DIR / "pica_real_dataset.csv"
STATE_JSON_PATH = DATA_DIR / "latest_state.json"
COMMAND_JSON_PATH = DATA_DIR / "command.json"
CONFIG_JSON_PATH = DATA_DIR / "pica_config.json"
LIVE_URL_JSON_PATH = BASE_DIR / "live_url.json"
RUNTIME_LOG_CSV = LOGS_DIR / "runtime_telemetry.csv"
DB_PATH = DATA_DIR / "pica_ai.sqlite3"

# I2C Sensors (MPU6050/6500 + MAX30100/102 + Optional LCD)
I2C_BUS = int(os.getenv("I2C_BUS", "1"), 0)
MPU_ADDR = int(os.getenv("MPU6050_ADDRESS", "0x68"), 0)
MAX_ADDR = int(os.getenv("MAX30102_ADDRESS", "0x57"), 0)
LCD_ADDR = int(os.getenv("LCD_I2C_ADDRESS", "0x27"), 0)
LCD_COLS = int(os.getenv("LCD_COLS", "16"), 0)
LCD_ROWS = int(os.getenv("LCD_ROWS", "2"), 0)

# Ultrasonic HC-SR04 (BCM): ECHO = GPIO 13, TRIG = GPIO 18
ULTRASONIC_ECHO_PIN = int(os.getenv("ULTRASONIC_ECHO_PIN", "27"))
ULTRASONIC_TRIG_PIN = int(os.getenv("ULTRASONIC_TRIG_PIN", "24"))
ULTRASONIC_CLOSE_CM = float(os.getenv("ULTRASONIC_CLOSE_CM", "14.0"))
ULTRASONIC_DEFAULT_CM = float(os.getenv("ULTRASONIC_DEFAULT_CM", "48.0"))

# Inductive Metal Proximity Sensor (OFFLINE by default in live polling; active in AI states & Manual Lab)
INDUCTIVE_METAL_ENABLED = os.getenv("INDUCTIVE_METAL_ENABLED", "0").strip().lower() in ("1", "true", "yes")
INDUCTIVE_METAL_PIN = int(os.getenv("INDUCTIVE_METAL_PIN", "23"))
INDUCTIVE_ACTIVE_LOW = os.getenv("INDUCTIVE_ACTIVE_LOW", "1").strip().lower() in ("1", "true", "yes")

SENSOR_SAMPLE_HZ = 50.0
SENSOR_PERIOD = 1.0 / SENSOR_SAMPLE_HZ
CALIBRATION_SECONDS = float(os.getenv("CALIBRATION_SECONDS", "12.0"))
MAX_CHIP_MODE = os.getenv("MAX_CHIP_MODE", "auto").strip()
MAX30100_IR_THRESH = int(os.getenv("MAX30100_IR_THRESH", "8000"))
MAX30100_RED_THRESH = int(os.getenv("MAX30100_RED_THRESH", "4000"))
MAX30102_IR_THRESH = int(os.getenv("MAX30102_IR_THRESH", "15000"))
MAX30102_RED_THRESH = int(os.getenv("MAX30102_RED_THRESH", "8000"))

CAMERA_TIMEOUT_MS = int(os.getenv("CAMERA_TIMEOUT_MS", "1500"))
MAX_IMAGE_BYTES = 12 * 1024 * 1024

LOOP_INTERVAL_S = 0.5
STATE_DEBOUNCE_TICKS = 2
ALERT_REPEAT_COOLDOWN_S = 35.0
AUTO_VISION_COOLDOWN_S = 22.0

# Audio & Voice
AUDIO_IN_RATE = 16000
AUDIO_OUT_RATE = 24000
MIC_DEVICE = None
SPEAKER_DEVICE = None

WAKE_RMS_THRESHOLD = int(os.getenv("WAKE_RMS_THRESHOLD", "450"))
WAKE_SILENCE_END_S = float(os.getenv("WAKE_SILENCE_END_S", "0.75"))
WAKE_MAX_CLIP_S = float(os.getenv("WAKE_MAX_CLIP_S", "3.6"))

WAKE_WORDS = [
    "pica", "pica ai", "bica", "hey pica", "hi pica", "hello pica",
    "assistant", "my assistant", "hey assistant", "help", "help me",
    "doctor", "hey doctor", "coach", "friend",
    "wake up", "hello", "hey", "hi",
    "بيكا", "يا بيكا", "بيكا اي اي", "بيكا ايه اي",
    "مساعد", "يا مساعد", "ساعدني", "محتاج مساعدة",
    "اسيستنت", "يا اسيستنت", "دكتور", "يا دكتور", "اصحى", "افتح", "ابدأ", "الو", "ألو",
]

STOP_WORDS = [
    "stop", "stop listening", "stop session", "go to sleep", "sleep",
    "standby", "standby mode", "disconnect", "goodbye", "bye pica", "pause voice",
    "ستوب", "توقف", "وقف", "وقف الجلسة", "وقف الصوت", "اقفل الصوت",
    "نام", "وضع السكون", "سكون", "كفاية", "مع السلامة", "افصل",
]

GEMINI_LIVE_MODELS = [
    m
    for m in (
        os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live").strip(),
        "gemini-2.5-flash-native-audio-preview-12-2025",
        "gemini-2.5-flash-native-audio-preview-09-2025",
    )
    if m
]
GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_VOICE_NAME = os.getenv("GEMINI_VOICE", "Aoede").strip()
GOOGLE_GENAI_API_VERSION = os.getenv("GOOGLE_GENAI_API_VERSION", "v1beta").strip()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
DAILY_REPORT_TIME = os.getenv("DAILY_REPORT_TIME", "22:00").strip()

HTTP_PORT = int(os.getenv("HTTP_PORT", "8080"))
WS_PORT = int(os.getenv("WS_PORT", "8765"))


def load_saved_config() -> dict:
    if CONFIG_JSON_PATH.exists():
        try:
            return json.loads(CONFIG_JSON_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def load_api_key() -> str:
    saved = load_saved_config()
    k = str(saved.get("api_key") or "").strip()
    if k:
        return k
    key = os.getenv("GOOGLE_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            kk, vv = line.split("=", 1)
            if kk.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                val = vv.strip().strip('"').strip("'")
                if val:
                    return val
    return ""


def load_telegram_credentials() -> tuple[str, str]:
    saved = load_saved_config()
    tok = str(saved.get("telegram_bot_token") or "").strip() or os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or TELEGRAM_BOT_TOKEN
    cid = str(saved.get("telegram_chat_id") or "").strip() or os.getenv("TELEGRAM_CHAT_ID", "").strip() or TELEGRAM_CHAT_ID
    return tok, cid


def load_inductive_enabled() -> bool:
    saved = load_saved_config()
    if "inductive_enabled" in saved:
        return bool(saved["inductive_enabled"])
    return INDUCTIVE_METAL_ENABLED


def _upsert_env_file(key: str, value: str) -> None:
    try:
        lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.exists() else []
        out, found = [], False
        for ln in lines:
            if ln.strip().startswith(f"{key}=") or ln.strip().startswith(f"export {key}="):
                out.append(f'{key}="{value}"')
                found = True
            else:
                out.append(ln)
        if not found:
            out.append(f'{key}="{value}"')
        ENV_FILE.write_text("\n".join(out) + "\n", encoding="utf-8")
    except OSError:
        pass


def save_runtime_config(patch: dict) -> dict:
    saved = load_saved_config()
    for k, v in patch.items():
        if k == "api_key":
            val = str(v or "").strip()
            if val and val != "********":
                saved["api_key"] = val
                os.environ["GEMINI_API_KEY"] = val
                os.environ["GOOGLE_API_KEY"] = val
                _upsert_env_file("GEMINI_API_KEY", val)
                _upsert_env_file("GOOGLE_API_KEY", val)
        elif k == "telegram_bot_token":
            val = str(v or "").strip()
            if val and val != "********":
                saved["telegram_bot_token"] = val
                os.environ["TELEGRAM_BOT_TOKEN"] = val
                _upsert_env_file("TELEGRAM_BOT_TOKEN", val)
        elif k == "telegram_chat_id":
            val = str(v or "").strip()
            if val:
                saved["telegram_chat_id"] = val
                os.environ["TELEGRAM_CHAT_ID"] = val
                _upsert_env_file("TELEGRAM_CHAT_ID", val)
        elif k == "inductive_enabled":
            saved["inductive_enabled"] = bool(v)
        else:
            saved[k] = v
    CONFIG_JSON_PATH.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
    return saved
