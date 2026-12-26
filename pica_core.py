#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pica AI — MPU6050/6500 + MAX30100/102 + Ultrasonic (ECHO=13, TRIG=18) + Optional Inductive Metal + LCD + Pi Camera + Gemini Vision/Chat + Fast-Forest ML + Telegram + Cloudflare Tunnel."""
from __future__ import annotations

import csv
import json
import math
import mimetypes
import random
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import requests

import pica_config as cfg
import pica_storage as db

try:
    from smbus2 import SMBus
except Exception:
    SMBus = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = types = None


STATE_GUIDANCE = {
    0: {
        "level": "CALM", "is_alert": False, "auto_vision": False, "unmute_voice": False,
        "steps": [
            "Posture, hand-to-mouth distance, and heart rate are all within calm baseline.",
            "Continue routine supportive monitoring with no intervention required.",
        ],
        "tip": "Keep safe sensory alternatives (cold water, stress ball, or crunchy snacks) within easy reach.",
    },
    1: {
        "level": "CHECK", "is_alert": False, "auto_vision": True, "unmute_voice": False,
        "steps": [
            "Close hand-to-mouth proximity with metal signature while heart rate and movement remain calm.",
            "Verify via camera and ask gently: 'Are you eating a normal meal with a spoon?' to avoid false alarms.",
        ],
        "tip": "Always distinguish normal eating with cutlery from stressful Pica behavior.",
    },
    2: {
        "level": "ADVISORY", "is_alert": True, "auto_vision": False, "unmute_voice": True,
        "steps": [
            "Heart rate spike detected while hands remain at a safe distance — possible anxiety or craving onset.",
            "Begin 4-7-8 calm breathing, offer a glass of cold water, and gently talk through what triggered the stress.",
        ],
        "tip": "Early calm emotional support often stops Pica urges before any hand-to-mouth attempt begins.",
    },
    3: {
        "level": "WARNING", "is_alert": True, "auto_vision": True, "unmute_voice": True,
        "steps": [
            "Very close hand-to-mouth distance with elevated pulse (Metal OFF — possible plastic, paper, soil, or non-food object).",
            "Trigger automatic camera capture for Gemini Vision verification.",
            "If clear face only, ask kindly why pulse is high and send a wellness warning to family.",
        ],
        "tip": "Redirect hands immediately to a safe sensory item (fidget cube or chilled carrot/ice).",
    },
    4: {
        "level": "HIGH", "is_alert": True, "auto_vision": True, "unmute_voice": True,
        "steps": [
            "HIGH RISK: Close proximity + Inductive Metal active + elevated stress heart rate.",
            "Auto-capture camera frame, unmute microphone & activate soothing voice intervention immediately.",
            "Send urgent Telegram alert with captured photo and live vitals to family caregiver.",
        ],
        "tip": "Stay warm, calm, and non-judgmental: remind them they are safe, valued, and help is right here.",
    },
    5: {
        "level": "HIGH", "is_alert": True, "auto_vision": False, "unmute_voice": True,
        "steps": [
            "Intense pulling/shaking motion on the wearable paired with high pulse (possible device removal attempt).",
            "Activate speaker gently: 'Please don't remove the device — it is here to protect and support you.'",
            "Notify family caregiver via Telegram so someone can check in warmly.",
        ],
        "tip": "Never scold during agitation; reassure and lower environmental stress.",
    },
    6: {
        "level": "HIGH", "is_alert": True, "auto_vision": True, "unmute_voice": True,
        "steps": [
            "Sustained rapid hand tremor (4-12 Hz) with elevated pulse and dipped optical SpO2 estimate.",
            "Guide slow deep breathing, sit down safely, rest both hands, and notify family via Telegram.",
        ],
        "tip": "Optical SpO2 is an experimental wellness indicator — verify with a clinical oximeter if unwell.",
    },
    7: {
        "level": "CRITICAL", "is_alert": True, "auto_vision": True, "unmute_voice": True,
        "steps": [
            "CRITICAL PICA EMERGENCY: Close metal proximity + severe agitation + critical heart rate & dipped SpO2.",
            "Immediate camera verification, live voice de-escalation, and emergency SOS with photo to family on Telegram!",
            "Ensure someone physically checks on the person right away and removes hazardous objects safely.",
        ],
        "tip": "Pica AI is an assistive support prototype — always seek urgent medical help if any metal or harmful object is swallowed.",
    },
}

PICA_VISION_PROMPT = """
You are Pica AI Vision, an empathetic, safety-focused computer vision specialist supporting individuals with Pica disorder
(the compulsion to put non-food items like metal, nails, coins, wires, screws, plastic, paper, batteries, stones, or dirt into their mouth).

Carefully inspect the image AND consider the live wearable telemetry provided in the prompt.
Return STRICT JSON ONLY with this exact schema:
{
  "verdict": "HAZARDOUS_PICA_OBJECT | SAFE_UTENSIL_OR_FOOD | NORMAL_FACE_NO_OBJECT",
  "detected_object": "Short name of what is visible (e.g., 'Metal coin / nail', 'Plastic cap', 'Spoon with food', 'Normal face / chin only')",
  "material_type": "metal | plastic | paper | dirt_stone | sharp_object | food_utensil | none | unknown",
  "risk_level": "CRITICAL | HIGH | MEDIUM | LOW | SAFE",
  "should_alert_family": true,
  "spoken_message_ar": "رسالة دافئة وإنسانية قصيرة باللهجة المصرية تُقال في السماعة مباشرة للشخص (داعمة ومطمئنة، مش موبّخة)",
  "telegram_message_ar": "رسالة واضحة ومختصرة للأهل على تليجرام توضح اللي الكاميرا شافته مع حالة النبض والمسافة والتصرف المطلوب",
  "report_ar": "تقرير شامل ومنظم بالعربي المصري: (1) ماذا رصدت الكاميرا بالتفصيل، (2) مستوى الخطورة، (3) النصيحة النفسية والبديل الآمن المقترح، (4) حالة تنبيه الأهل."
}

CLASSIFICATION RULES:
1. HAZARDOUS_PICA_OBJECT: Any metal object (coin, nail, screw, key, wire, foil, pin, battery, jewelry), plastic piece, cap, paper, eraser, stone, dirt, or non-food item held near mouth/face/hand. Set should_alert_family=true, risk_level=CRITICAL or HIGH. In spoken_message_ar, speak warmly in Egyptian Arabic reminding them not to hurt themselves ("يا حبيبي مش مستاهل تأذي نفسك أبداً، سيب الحاجة دي من إيدك بهدوء، إحنا جنبك وهنبعت حد يساعدك دلوقتي").
2. SAFE_UTENSIL_OR_FOOD: A normal spoon/fork/cup with real food/drink. Set should_alert_family=false, risk_level=SAFE. In spoken_message_ar, gently ask to confirm they are enjoying a normal meal ("بالهنا والشفا، شايف معلقة وأكل طبيعي — طمّني إنك بتاكل أكل عادي دلوقتي؟").
3. NORMAL_FACE_NO_OBJECT: Only a normal face, chin, hand, or room background with NO non-food object. If the telemetry shows elevated heart rate / agitation / close hand, set should_alert_family=true and risk_level=MEDIUM, and in spoken_message_ar ask warmly ("إنت بتعمل إيه دلوقتي؟ شايف وشك طبيعي الحمد لله بس نبضك عالي شوية، تحب نتكلم أو أبعت حد يكلمك ويساعدك؟"). If calm telemetry too, set risk_level=LOW and should_alert_family=false.
""".strip()

PICA_CHAT_SYSTEM_PROMPT = """
You are Pica AI, a warm, compassionate Egyptian Arabic psychological support and safety companion for someone living with Pica disorder
(craving to eat non-food items like metal, plastic, paper, or soil).
- Always reply in warm, respectful, reassuring Egyptian Arabic (calm peer/supportive counselor tone — never harsh, shaming, or judgmental).
- Use the provided live sensor telemetry (BPM, SpO2, Ultrasonic hand-to-mouth distance, MPU movement, Inductive Metal status, AI state) accurately.
- Offer practical grounding exercises (4-7-8 breathing, cold water, safe crunchy food alternatives, calling a trusted family member).
- If they feel stressed or tempted to eat metal/plastic, gently reassure them that it's not worth hurting themselves, that they are not alone, and that family/help is ready to support them.
- Keep responses concise (3-5 clear sentences) unless they ask for detailed guidance.
""".strip()


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    txt = (raw_text or "").strip()
    s, e = txt.find("{"), txt.rfind("}")
    if s >= 0 and e > s:
        try:
            obj = json.loads(txt[s : e + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


class I2CLCD:
    ROW_OFFSETS = {2: (0x00, 0x40), 4: (0x00, 0x40, 0x14, 0x54)}

    def __init__(self, address: int = cfg.LCD_ADDR, bus_number: int = cfg.I2C_BUS):
        self.address = address; self.bus_number = bus_number
        self.rows = cfg.LCD_ROWS if cfg.LCD_ROWS in self.ROW_OFFSETS else 2
        self.cols = cfg.LCD_COLS if cfg.LCD_COLS in (16, 20) else 16
        self.offsets = self.ROW_OFFSETS[self.rows]
        self.bus = None; self.backlight = 0x08; self.available = False
        self._lock = threading.RLock(); self._override_until = 0.0
        self._connect()

    def _connect(self) -> bool:
        if SMBus is None: return False
        try:
            if self.bus:
                try: self.bus.close()
                except Exception: pass
            self.bus = SMBus(self.bus_number); time.sleep(0.05)
            self._write_nibble(0x30); time.sleep(0.005); self._write_nibble(0x30); time.sleep(0.001)
            self._write_nibble(0x30); self._write_nibble(0x20)
            self.command(0x28 if self.rows > 1 else 0x20); self.command(0x0C); self.command(0x06); self.clear()
            self.available = True; return True
        except Exception:
            self.available = False
            if self.bus:
                try: self.bus.close()
                except Exception: pass
                self.bus = None
            return False

    def _write(self, val: int) -> None:
        if self.bus is None: raise OSError("LCD closed")
        self.bus.write_byte(self.address, val | self.backlight)

    def _pulse(self, val: int) -> None:
        self._write(val | 0x04); time.sleep(0.0005); self._write(val & ~0x04); time.sleep(0.0001)

    def _write_nibble(self, nib: int, rs: int = 0) -> None:
        v = (nib & 0xF0) | rs; self._write(v); self._pulse(v)

    def _send(self, val: int, rs: int = 0) -> None:
        self._write_nibble(val & 0xF0, rs); self._write_nibble((val << 4) & 0xF0, rs)

    def command(self, val: int) -> None: self._send(val, 0); time.sleep(0.002)
    def write_char(self, val: int) -> None: self._send(val, 0x01)
    def clear(self) -> None: self.command(0x01); time.sleep(0.003)

    def show(self, lines: list[str] | tuple[str, ...], priority_seconds: float = 0.0) -> bool:
        with self._lock:
            now = time.monotonic()
            if priority_seconds <= 0.0 and now < self._override_until: return self.available
            if priority_seconds > 0.0: self._override_until = now + priority_seconds
            if not self.available and not self._connect(): return False
            try:
                for row in range(self.rows):
                    txt = str(lines[row] if row < len(lines) else "").encode("ascii", errors="replace").decode("ascii")
                    txt = txt[: self.cols].ljust(self.cols)
                    self.command(0x80 | self.offsets[row])
                    for ch in txt: self.write_char(ord(ch))
                return True
            except Exception:
                self.available = False; return False

    def close(self) -> None:
        with self._lock:
            if self.bus:
                try: self.clear(); self._write(0x00)
                except Exception: pass
                try: self.bus.close()
                except Exception: pass
                self.bus = None
            self.available = False


class UltrasonicHCSR04:
    """HC-SR04 Ultrasonic Driver (ECHO=GPIO 13, TRIG=GPIO 18 BCM) supporting RPi.GPIO, lgpio & gpiozero."""

    def __init__(self, trig_pin: int = cfg.ULTRASONIC_TRIG_PIN, echo_pin: int = cfg.ULTRASONIC_ECHO_PIN):
        self.trig_pin = int(trig_pin)
        self.echo_pin = int(echo_pin)
        self.backend = "none"
        self.online = False
        self._gpio = None
        self._lg_h = None
        self._gz_dev = None
        self._init_hw()

    def _init_hw(self) -> None:
        # 1) Try lgpio (Pi 5 & modern Bookworm/Trixie)
        try:
            import lgpio  # type: ignore
            for chip in (0, 4):
                try:
                    h = lgpio.gpiochip_open(chip)
                    lgpio.gpio_claim_output(h, self.trig_pin, 0)
                    lgpio.gpio_claim_input(h, self.echo_pin)
                    self._lg_h = (lgpio, h)
                    self.backend = f"lgpio(chip{chip})"
                    self.online = True
                    return
                except Exception:
                    continue
        except Exception:
            pass
        # 2) Try RPi.GPIO (Pi 3 / Pi 4 / Pi Zero 2 W)
        try:
            import RPi.GPIO as GPIO  # type: ignore
            GPIO.setwarnings(False)
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.trig_pin, GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(self.echo_pin, GPIO.IN)
            self._gpio = GPIO
            self.backend = "RPi.GPIO"
            self.online = True
            return
        except Exception:
            pass
        # 3) Try gpiozero DistanceSensor
        try:
            from gpiozero import DistanceSensor  # type: ignore
            self._gz_dev = DistanceSensor(echo=self.echo_pin, trigger=self.trig_pin, max_distance=2.0)
            self.backend = "gpiozero"
            self.online = True
        except Exception:
            self.online = False
            self.backend = "offline"

    def read_cm(self) -> float | None:
        if not self.online:
            return None
        try:
            if self._gz_dev is not None:
                d = float(self._gz_dev.distance) * 100.0
                return round(d, 1) if 1.5 <= d <= 195.0 else None

            if self._lg_h is not None:
                lgpio, h = self._lg_h
                lgpio.gpio_write(h, self.trig_pin, 0); time.sleep(0.000004)
                lgpio.gpio_write(h, self.trig_pin, 1); time.sleep(0.000012)
                lgpio.gpio_write(h, self.trig_pin, 0)
                t_lim = time.perf_counter() + 0.025
                t0 = time.perf_counter()
                while lgpio.gpio_read(h, self.echo_pin) == 0:
                    t0 = time.perf_counter()
                    if t0 > t_lim: return None
                t_lim = t0 + 0.025
                t1 = t0
                while lgpio.gpio_read(h, self.echo_pin) == 1:
                    t1 = time.perf_counter()
                    if t1 > t_lim: return None
                dist = (t1 - t0) * 17150.0
                return round(dist, 1) if 1.5 <= dist <= 180.0 else None

            if self._gpio is not None:
                G = self._gpio
                G.output(self.trig_pin, False); time.sleep(0.000004)
                G.output(self.trig_pin, True); time.sleep(0.000012)
                G.output(self.trig_pin, False)
                t_lim = time.perf_counter() + 0.025
                t0 = time.perf_counter()
                while G.input(self.echo_pin) == 0:
                    t0 = time.perf_counter()
                    if t0 > t_lim: return None
                t_lim = t0 + 0.025
                t1 = t0
                while G.input(self.echo_pin) == 1:
                    t1 = time.perf_counter()
                    if t1 > t_lim: return None
                dist = (t1 - t0) * 17150.0
                return round(dist, 1) if 1.5 <= dist <= 180.0 else None
        except Exception:
            return None
        return None

    def close(self) -> None:
        try:
            if self._gz_dev is not None: self._gz_dev.close()
            if self._lg_h is not None:
                lgpio, h = self._lg_h
                lgpio.gpiochip_close(h)
        except Exception:
            pass


class InductiveMetalReader:
    """Optional Inductive Metal Proximity Sensor (OFFLINE by default unless enabled in config)."""

    def __init__(self, pin: int = cfg.INDUCTIVE_METAL_PIN, active_low: bool = cfg.INDUCTIVE_ACTIVE_LOW):
        self.pin = int(pin); self.active_low = bool(active_low)
        self.online = False; self._gpio = None; self._lg_h = None

    def try_init(self) -> bool:
        if not cfg.load_inductive_enabled():
            self.online = False
            return False
        if self.online:
            return True
        try:
            import lgpio  # type: ignore
            for chip in (0, 4):
                try:
                    h = lgpio.gpiochip_open(chip)
                    lgpio.gpio_claim_input(h, self.pin)
                    self._lg_h = (lgpio, h); self.online = True; return True
                except Exception:
                    continue
        except Exception:
            pass
        try:
            import RPi.GPIO as GPIO  # type: ignore
            GPIO.setwarnings(False); GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.pin, GPIO.IN, pull_up_down=GPIO.PUD_UP if self.active_low else GPIO.PUD_DOWN)
            self._gpio = GPIO; self.online = True; return True
        except Exception:
            self.online = False; return False

    def read_detected(self) -> int:
        if not cfg.load_inductive_enabled():
            self.online = False
            return 0
        if not self.online and not self.try_init():
            return 0
        try:
            raw = self._lg_h[0].gpio_read(self._lg_h[1], self.pin) if self._lg_h else self._gpio.input(self.pin)
            return int((raw == 0) if self.active_low else (raw == 1))
        except Exception:
            return 0

    def close(self) -> None:
        try:
            if self._lg_h is not None: self._lg_h[0].gpiochip_close(self._lg_h[1])
        except Exception:
            pass


def check_pi_camera() -> tuple[bool, str]:
    exe = shutil.which("rpicam-still") or shutil.which("libcamera-still")
    if exe:
        try:
            res = subprocess.run([exe, "--list-cameras"], capture_output=True, text=True, timeout=6)
            out = (res.stdout or "") + "\n" + (res.stderr or "")
            for ln in out.splitlines():
                s = ln.strip()
                if s.startswith("0 :"):
                    return True, s[:72]
        except Exception:
            pass
    if Path("/dev/video0").exists() and shutil.which("fswebcam"):
        return True, "USB Webcam (/dev/video0 via fswebcam)"
    return False, "No Pi CSI/USB camera detected (Mobile/Laptop WebRTC camera ready)"


def capture_pi_photo(prefix: str = "pica_pi") -> Path:
    cfg.CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    out = cfg.CAPTURES_DIR / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    exe = shutil.which("rpicam-still") or shutil.which("libcamera-still")
    if exe:
        res = subprocess.run(
            [exe, "--nopreview", "--timeout", str(cfg.CAMERA_TIMEOUT_MS), "--width", "1280", "--height", "720", "--quality", "85", "-o", str(out)],
            capture_output=True, text=True, timeout=30,
        )
        if res.returncode == 0 and out.is_file() and out.stat().st_size >= 1000:
            return out
    fs = shutil.which("fswebcam")
    if fs and Path("/dev/video0").exists():
        res = subprocess.run([fs, "-r", "1280x720", "--no-banner", str(out)], capture_output=True, text=True, timeout=20)
        if res.returncode == 0 and out.is_file() and out.stat().st_size >= 1000:
            return out
    raise RuntimeError("Raspberry Pi camera capture unavailable. Use Mobile/Laptop Live Camera or Upload Image.")


def analyze_pica_image(image_path: Path, snap: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    api_key = cfg.load_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Enter it in the Pica AI dashboard to activate Gemini Vision.")
    if genai is None:
        raise RuntimeError("google-genai package is not installed.")
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    if image_path.stat().st_size > cfg.MAX_IMAGE_BYTES:
        raise RuntimeError("Image exceeds 12 MB limit.")

    mime = mimetypes.guess_type(str(image_path))[0] or "image/jpeg"
    s = snap or {}
    ctx = {
        "ai_state": s.get("state_name", "UNKNOWN"),
        "display_name": s.get("display_name", ""),
        "heart_rate_bpm": s.get("bpm_display") or s.get("bpm"),
        "spo2_pct": s.get("spo2_display") or s.get("spo2_pct"),
        "ultrasonic_distance_cm": s.get("ultrasonic_display") or s.get("ultrasonic_cm"),
        "inductive_metal_detected": bool(s.get("inductive_metal")),
        "mpu_gyro_rms_dps": s.get("gyro_rms_dps"),
        "pica_risk_pct": s.get("pica_risk_pct"),
    }

    client = genai.Client(api_key=api_key)
    try:
        resp = client.models.generate_content(
            model=cfg.GEMINI_VISION_MODEL,
            contents=[
                types.Part.from_bytes(data=image_path.read_bytes(), mime_type=mime),
                (
                    "Inspect this photo captured by Pica AI for non-food/metal/plastic ingestion risk vs safe food/utensil vs normal face.\n\n"
                    f"LIVE SENSOR CONTEXT:\n{json.dumps(ctx, ensure_ascii=False, indent=2)}"
                ),
            ],
            config=types.GenerateContentConfig(
                system_instruction=PICA_VISION_PROMPT,
                response_mime_type="application/json",
                temperature=0.15,
                max_output_tokens=1500,
            ),
        )
        raw = (resp.text or "").strip()
        if not raw:
            raise RuntimeError("Gemini Vision returned an empty response.")
        parsed = _parse_json_object(raw)
        if parsed:
            report_ar = str(parsed.get("report_ar") or "").strip()
            if not report_ar:
                report_ar = "\n".join(filter(None, [
                    f"🔎 التصنيف: {parsed.get('verdict', '')} ({parsed.get('risk_level', '')})",
                    f"👁️ المرصود: {parsed.get('detected_object', '')}",
                    f"💬 رسالة الدعم: {parsed.get('spoken_message_ar', '')}",
                ])) or raw
            return report_ar, parsed
        return raw, {"verdict": "NORMAL_FACE_NO_OBJECT", "risk_level": "MEDIUM", "should_alert_family": False}
    finally:
        try: client.close()
        except Exception: pass


def ask_pica_text_chat(user_message: str, snap: dict[str, Any] | None = None) -> str:
    api_key = cfg.load_api_key()
    if not api_key or genai is None:
        return "⚠️ من فضلك أدخل مفتاح GEMINI_API_KEY في الموقع واضغط Save Key عشان أقدر أرد عليك وأدعمك فوراً."
    s = snap or {}
    ctx = (
        f"Live Pica AI Telemetry -> State: {s.get('display_name', 'Calm')} ({s.get('state_name', 'CALM')}), "
        f"BPM: {s.get('bpm_display') or '--'}, SpO2: {s.get('spo2_display') or '--'}%, "
        f"Ultrasonic Distance: {s.get('ultrasonic_display') or '--'} cm, "
        f"Inductive Metal: {'DETECTED' if s.get('inductive_metal') else 'OFF/None'}, "
        f"Pica Risk: {s.get('pica_risk_pct', 0)}%."
    )
    client = genai.Client(api_key=api_key)
    try:
        resp = client.models.generate_content(
            model=cfg.GEMINI_CHAT_MODEL,
            contents=f"[{ctx}]\nUser says: {user_message}",
            config=types.GenerateContentConfig(
                system_instruction=PICA_CHAT_SYSTEM_PROMPT,
                temperature=0.4,
                max_output_tokens=600,
            ),
        )
        return (resp.text or "").strip() or "أنا هنا معاك، خد نفس عميق وقولي حاسس بإيه دلوقتي."
    except Exception as exc:
        return f"⚠️ تعذر الاتصال بـ Gemini ({cfg.GEMINI_CHAT_MODEL}): {exc}"
    finally:
        try: client.close()
        except Exception: pass


class PicaEngine:
    def __init__(self, enable_sensors: bool = True, lcd: I2CLCD | None = None):
        self.enable_sensors = enable_sensors
        self.lcd = lcd
        self.lock = threading.RLock()
        self.running = False
        self._thread = None; self._sensor_thread = None

        self.model = None; self.fast_fn = None; self.fast_forest = None
        self.model_features = [
            "gyro_rms_dps", "gyro_hp_rms_dps", "dyn_accel_rms_g",
            "dominant_freq_hz", "tremor_band_ratio", "bpm", "spo2_pct",
            "ultrasonic_cm", "inductive_metal",
        ]
        self.last_inference_ms = 0.0
        self.cal: dict[str, Any] = {}; self.meta: dict[str, Any] = {}; self.state_name_to_id: dict[str, int] = {}

        self.mpu_online = False; self.mpu_who = None; self.mpu_temp_c = None
        self.max_online = False; self.max_chip = "AUTO"; self.max_part_id = None; self.finger_present = False
        self.ultrasonic = UltrasonicHCSR04() if enable_sensors else None
        self.ultrasonic_online = bool(self.ultrasonic and self.ultrasonic.online)
        self.ultrasonic_backend = self.ultrasonic.backend if self.ultrasonic else "disabled"
        self.live_ultrasonic_cm: float | None = None
        self.us_buf: deque[float] = deque(maxlen=5)

        self.inductive = InductiveMetalReader() if enable_sensors else None
        self.inductive_online = False
        self.live_inductive_metal = 0

        self.camera_online = False; self.camera_info = "Checking..."
        self.mic_online = False; self.speaker_online = False
        self.mic_name = "Not connected"; self.speaker_name = "Not connected"; self.voice_stream_active = False

        self.mpu_win = deque(maxlen=150)
        self.mpu_cal = {"status": "pending", "valid": False, "gyro_bias_dps": [0.0, 0.0, 0.0]}
        self.calibrating = False; self.cal_remaining = 0
        self.cal_requested = threading.Event(); self.cal_done = threading.Event()

        self.live_ir = 0; self.live_red = 0; self.live_bpm = None; self.live_spo2 = None
        self.ppg_quality = "sensor standby"; self.ppg_wave = deque(maxlen=40)

        self.current_state_id = 0; self.pending_state_id = 0; self.pending_ticks = 0
        self.sim_state_id = None; self.sim_until = 0.0; self.sim_rng = random.Random()
        self.manual_override = None

        self._csv_ready = False; self.latest_snapshot: dict[str, Any] = {}
        self.on_event = None; self.on_state_recorded = None
        self.jsonl_path = cfg.SENSOR_LOGS_DIR / f"pica_sensors_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

    def load_artifacts(self) -> None:
        self.cal = json.loads(cfg.CAL_PATH.read_text(encoding="utf-8")) if cfg.CAL_PATH.exists() else {
            "gyro_rms_base": 0.65, "gyro_hp_base": 0.30, "dyn_accel_base": 0.010,
            "bpm_base": 76.0, "spo2_base": 98.0, "ultrasonic_base_cm": cfg.ULTRASONIC_DEFAULT_CM,
        }
        if not cfg.META_PATH.exists():
            raise FileNotFoundError(f"Missing {cfg.META_PATH}. Run pica_generate_dataset.py first!")
        self.meta = json.loads(cfg.META_PATH.read_text(encoding="utf-8"))
        for sid_s, info in self.meta.items():
            sid = int(sid_s)
            self.state_name_to_id[info["state_name"].upper()] = sid
            self.state_name_to_id[info["display_name"].upper()] = sid

        if cfg.FAST_FOREST_PY.is_file():
            try:
                ns: dict[str, Any] = {}
                exec(compile(cfg.FAST_FOREST_PY.read_text(encoding="utf-8"), str(cfg.FAST_FOREST_PY), "exec"), ns)
                self.fast_fn = ns["fast_predict_proba"]
                print(f"[OK] Loaded Compiled Fast-Forest ({cfg.FAST_FOREST_PY.name}) — sub-0.3ms inference active!", flush=True)
            except Exception as exc:
                print(f"[WARN] Fast-forest load skipped: {exc}", flush=True)

        if cfg.MODEL_PATH.exists():
            try:
                bundle = joblib.load(cfg.MODEL_PATH)
                self.model = bundle["model"]; self.fast_forest = bundle.get("fast_forest")
                self.model_features = bundle.get("features", self.model_features)
                print(f"[OK] Loaded AI model: {cfg.MODEL_PATH.name}", flush=True)
            except Exception as exc:
                if self.fast_fn is None:
                    raise RuntimeError(f"Could not load {cfg.MODEL_PATH}: {exc}") from exc
                print(f"[WARN] Using Compiled Fast-Forest directly ({exc}).", flush=True)
        elif self.fast_fn is None:
            raise FileNotFoundError(f"Missing {cfg.MODEL_PATH}. Run pica_train_model.py first!")

    def _predict_probs(self, x_vals: tuple[float, ...]) -> tuple[list[float], float]:
        t0 = time.perf_counter()
        if self.fast_fn is not None:
            probs = list(self.fast_fn(x_vals))
        elif self.fast_forest is not None:
            totals = [0.0] * len(self.meta)
            for node in self.fast_forest:
                while len(node) == 4 and isinstance(node[0], int):
                    node = node[2] if x_vals[node[0]] <= node[1] else node[3]
                for ci, p in node: totals[ci] += p
            inv = 1.0 / len(self.fast_forest)
            probs = [v * inv for v in totals]
        else:
            probs = [float(p) for p in self.model.predict_proba(np.array([x_vals], dtype=np.float32))[0]]
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        self.last_inference_ms = lat_ms
        return probs, lat_ms

    @staticmethod
    def _s16(hi: int, lo: int) -> int:
        v = (hi << 8) | lo
        return v - 65536 if v >= 32768 else v

    def _sensor_loop(self) -> None:
        if not self.enable_sensors:
            self.cal_done.set(); return
        bus = None; last_probe = 0.0; last_us = 0.0; last_jsonl = 0.0
        bias = np.zeros(3, dtype=np.float64); who_id = 0x68
        ppg_base = None; ppg_sm = 0.0; ppg_env = 0.0; p2 = p1 = 0.0; ppg_idx = 0; last_pk = None
        rr_ms: deque[float] = deque(maxlen=8); ir_buf: deque[int] = deque(maxlen=150); red_buf: deque[int] = deque(maxlen=150)
        initial_cal_done = False

        def probe_mpu() -> bool:
            nonlocal who_id
            if bus is None: return False
            try:
                who = bus.read_byte_data(cfg.MPU_ADDR, 0x75)
                if who not in (0x68, 0x69, 0x70, 0x71, 0x73): return False
                who_id = who; self.mpu_who = f"0x{who:02X}"
                bus.write_byte_data(cfg.MPU_ADDR, 0x6B, 0x01); time.sleep(0.02)
                bus.write_byte_data(cfg.MPU_ADDR, 0x1A, 0x03); bus.write_byte_data(cfg.MPU_ADDR, 0x19, 0x13)
                bus.write_byte_data(cfg.MPU_ADDR, 0x1B, 0x00); bus.write_byte_data(cfg.MPU_ADDR, 0x1C, 0x00)
                return True
            except Exception:
                return False

        def probe_max() -> bool:
            if bus is None: return False
            try:
                pid = bus.read_byte_data(cfg.MAX_ADDR, 0xFF); self.max_part_id = f"0x{pid:02X}"
                if cfg.MAX_CHIP_MODE == "MAX30100" or (cfg.MAX_CHIP_MODE == "auto" and pid == 0x11):
                    bus.write_byte_data(cfg.MAX_ADDR, 0x06, 0x40); time.sleep(0.08)
                    for r in (0x01, 0x02, 0x03, 0x04): bus.write_byte_data(cfg.MAX_ADDR, r, 0)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x07, 0x43); bus.write_byte_data(cfg.MAX_ADDR, 0x09, 0x24); bus.write_byte_data(cfg.MAX_ADDR, 0x06, 0x03)
                    self.max_chip = "MAX30100"; return True
                if cfg.MAX_CHIP_MODE == "MAX30102" or (cfg.MAX_CHIP_MODE == "auto" and pid == 0x15):
                    bus.write_byte_data(cfg.MAX_ADDR, 0x09, 0x40); time.sleep(0.08)
                    for r in (0x04, 0x05, 0x06): bus.write_byte_data(cfg.MAX_ADDR, r, 0)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x08, 0x4F); bus.write_byte_data(cfg.MAX_ADDR, 0x0A, 0x27)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x0C, 0x24); bus.write_byte_data(cfg.MAX_ADDR, 0x0D, 0x24); bus.write_byte_data(cfg.MAX_ADDR, 0x09, 0x03)
                    self.max_chip = "MAX30102"; return True
            except Exception:
                pass
            return False

        def read_mpu(cur_bias):
            raw = bus.read_i2c_block_data(cfg.MPU_ADDR, 0x3B, 14)
            vals = [self._s16(raw[i], raw[i + 1]) for i in (0, 2, 4, 6, 8, 10, 12)]
            a = np.array([v / 16384.0 for v in vals[:3]], dtype=np.float64)
            g = np.array([v / 131.0 for v in vals[4:7]], dtype=np.float64) - cur_bias
            tc = vals[3] / 333.87 + 21.0 if who_id == 0x70 else vals[3] / 340.0 + 36.53
            return a, g, round(float(tc), 2)

        def calibrate_now(duration_s: float):
            nonlocal bias
            if not self.mpu_online: self.cal_done.set(); return
            self.calibrating = True; n_samp = max(50, int(duration_s * cfg.SENSOR_SAMPLE_HZ)); as_, gs_ = [], []
            print(f"[Calibration] Calibrating MPU ({duration_s:.0f}s) — keep wearable steady...", flush=True)
            t_start = time.monotonic()
            for idx in range(n_samp):
                if not self.running: break
                self.cal_remaining = max(0, int(math.ceil(duration_s - idx / cfg.SENSOR_SAMPLE_HZ)))
                try: a, g, _ = read_mpu(np.zeros(3)); as_.append(a); gs_.append(g)
                except OSError: break
                time.sleep(max(0.0, t_start + (idx + 1) * cfg.SENSOR_PERIOD - time.monotonic()))
            self.calibrating = False; self.cal_remaining = 0
            if len(gs_) >= 40:
                ga, aa = np.vstack(gs_), np.vstack(as_); mb = np.mean(ga, axis=0)
                gn = float(np.sqrt(np.mean(np.sum((ga - mb) ** 2, axis=1))))
                an = float(np.sqrt(np.mean(np.sum((aa - np.mean(aa, axis=0)) ** 2, axis=1))))
                bias = mb
                self.mpu_cal = {"status": "calibrated" if gn <= 6.0 and an <= 0.10 else "low_confidence", "valid": bool(gn <= 6.0 and an <= 0.10), "gyro_bias_dps": [round(float(x), 4) for x in mb], "gyro_noise_rms_dps": round(gn, 4), "accel_noise_rms_g": round(an, 4)}
                print(f"[Calibration] Done: {json.dumps(self.mpu_cal)}", flush=True)
            self.cal_done.set()

        with self.jsonl_path.open("a", encoding="utf-8") as jf:
            while self.running:
                try:
                    now = time.monotonic()
                    if SMBus is not None and bus is None:
                        try: bus = SMBus(cfg.I2C_BUS); last_probe = 0.0
                        except OSError: bus = None

                    if self.cal_requested.is_set():
                        self.cal_requested.clear(); calibrate_now(min(8.0, cfg.CALIBRATION_SECONDS))

                    if (now - last_probe) >= 3.0:
                        last_probe = now
                        was_m, was_x = self.mpu_online, self.max_online
                        if bus is not None:
                            if not self.mpu_online: self.mpu_online = probe_mpu()
                            if not self.max_online: self.max_online = probe_max()
                        if (self.mpu_online != was_m) or (self.max_online != was_x):
                            print(f"[Sensors] I2C: MPU={'OK ('+str(self.mpu_who)+')' if self.mpu_online else 'OFFLINE'} | MAX={self.max_chip+' ('+str(self.max_part_id)+')' if self.max_online else 'OFFLINE'} | Ultrasonic={self.ultrasonic_backend} (ECHO={cfg.ULTRASONIC_ECHO_PIN},TRIG={cfg.ULTRASONIC_TRIG_PIN})", flush=True)
                        if not initial_cal_done:
                            initial_cal_done = True
                            if self.mpu_online: calibrate_now(cfg.CALIBRATION_SECONDS)
                            else: self.cal_done.set()

                    # Ultrasonic HC-SR04 (every ~120ms so we don't block 50Hz IMU loop)
                    if self.ultrasonic and self.ultrasonic.online and (now - last_us) >= 0.12:
                        last_us = now
                        dcm = self.ultrasonic.read_cm()
                        if dcm is not None:
                            self.us_buf.append(dcm)
                            self.live_ultrasonic_cm = round(float(np.median(self.us_buf)), 1)
                            self.ultrasonic_online = True

                    # Inductive Metal (OFFLINE by default unless explicitly enabled in settings)
                    if self.inductive:
                        self.live_inductive_metal = self.inductive.read_detected()
                        self.inductive_online = self.inductive.online

                    cur_a = cur_g = None
                    if self.mpu_online and bus is not None:
                        try:
                            a, g, tc = read_mpu(bias); cur_a, cur_g = a, g
                            with self.lock: self.mpu_temp_c = tc; self.mpu_win.append((now, a, g))
                        except OSError: self.mpu_online = False

                    if self.max_online and bus is not None:
                        try:
                            samples = []
                            if self.max_chip == "MAX30100":
                                ovf = bus.read_byte_data(cfg.MAX_ADDR, 0x03) & 0x0F
                                wr = bus.read_byte_data(cfg.MAX_ADDR, 0x02) & 0x0F
                                rd = bus.read_byte_data(cfg.MAX_ADDR, 0x04) & 0x0F
                                n = (wr - rd) & 0x0F
                                if ovf > 0 or n >= 15:
                                    for r in (0x02, 0x03, 0x04): bus.write_byte_data(cfg.MAX_ADDR, r, 0)
                                else:
                                    for _ in range(min(n, 6)):
                                        d = bus.read_i2c_block_data(cfg.MAX_ADDR, 0x05, 4)
                                        samples.append((((d[2] << 8) | d[3]), ((d[0] << 8) | d[1]), 50.0))
                            else:
                                ovf = bus.read_byte_data(cfg.MAX_ADDR, 0x05) & 0x1F
                                wr = bus.read_byte_data(cfg.MAX_ADDR, 0x04) & 0x1F
                                rd = bus.read_byte_data(cfg.MAX_ADDR, 0x06) & 0x1F
                                n = (wr - rd) & 0x1F
                                if ovf >= 31:
                                    for r in (0x04, 0x05, 0x06): bus.write_byte_data(cfg.MAX_ADDR, r, 0)
                                else:
                                    for _ in range(min(n, 8)):
                                        d = bus.read_i2c_block_data(cfg.MAX_ADDR, 0x07, 6)
                                        samples.append(((((d[0] & 0x03) << 16) | (d[1] << 8) | d[2]), (((d[3] & 0x03) << 16) | (d[4] << 8) | d[5]), 100.0))

                            for red, ir, fs_p in samples:
                                self.live_red, self.live_ir = int(red), int(ir)
                                ir_buf.append(ir); red_buf.append(red); ppg_idx += 1
                                if ppg_base is None: ppg_base = float(ir); continue
                                ppg_base += 0.02 * (ir - ppg_base)
                                ppg_sm = 0.25 * (ir - ppg_base) + 0.75 * ppg_sm
                                ppg_env += 0.04 * (abs(ppg_sm) - ppg_env)
                                self.ppg_wave.append(round(ppg_sm, 2))
                                ok = (ir > cfg.MAX30100_IR_THRESH or red > cfg.MAX30100_RED_THRESH) if self.max_chip == "MAX30100" else (ir > cfg.MAX30102_IR_THRESH and red > cfg.MAX30102_RED_THRESH)
                                self.finger_present = bool(ok)
                                if not ok:
                                    self.live_bpm = None; self.live_spo2 = None; rr_ms.clear(); last_pk = None
                                    self.ppg_quality = "no finger on sensor"; p2, p1 = p1, ppg_sm; continue
                                if ppg_idx > int(fs_p * 1.2) and p2 < p1 and p1 >= ppg_sm and p1 > max(6.0, ppg_env * 0.48):
                                    if last_pk is None or (ppg_idx - last_pk) >= int(fs_p * 0.34):
                                        if last_pk is not None:
                                            dt_s = (ppg_idx - last_pk) / fs_p
                                            if 42.0 <= (60.0 / dt_s) <= 185.0: rr_ms.append(dt_s * 1000.0)
                                        last_pk = ppg_idx
                                p2, p1 = p1, ppg_sm
                                if len(rr_ms) >= 3:
                                    bpms = 60000.0 / np.array(rr_ms, dtype=np.float64)
                                    if float(np.std(bpms) / (np.mean(bpms) + 1e-6)) <= 0.28:
                                        self.live_bpm = round(float(np.median(bpms)), 1); self.ppg_quality = "usable optical pulse"
                                    else: self.ppg_quality = "stabilizing pulse..."
                                else: self.ppg_quality = "measuring pulse..."
                                if len(ir_buf) >= 50:
                                    ia = np.array(list(ir_buf)[-100:], dtype=np.float64); ra = np.array(list(red_buf)[-100:], dtype=np.float64)
                                    iac, rac = float(np.std(ia)), float(np.std(ra))
                                    if iac > 1.0 and rac > 0.5:
                                        r_val = (rac / (float(np.mean(ra)) + 1e-6)) / (iac / (float(np.mean(ia)) + 1e-6))
                                        self.live_spo2 = round(float(max(86.0, min(100.0, 108.0 - 18.0 * r_val))), 1)
                        except OSError:
                            self.max_online = False; self.finger_present = False; self.live_bpm = None; self.live_spo2 = None; self.ppg_quality = "MAX disconnected"

                    if (now - last_jsonl) >= 2.0 and (cur_a is not None or self.max_online or self.live_ultrasonic_cm is not None):
                        last_jsonl = now
                        rec: dict[str, Any] = {
                            "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "time": time.time(),
                            "ultrasonic_cm": self.live_ultrasonic_cm,
                            "inductive_metal": self.live_inductive_metal,
                        }
                        if cur_a is not None and cur_g is not None:
                            rec["mpu6050"] = {"accel_g": [round(float(x), 4) for x in cur_a], "gyro_dps": [round(float(x), 3) for x in cur_g], "board_temp_c": self.mpu_temp_c}
                        if self.max_online:
                            rec["max30102"] = {"chip": self.max_chip, "red_raw": self.live_red, "ir_raw": self.live_ir, "pulse_bpm": self.live_bpm, "spo2": self.live_spo2}
                        try: jf.write(json.dumps(rec) + "\n"); jf.flush()
                        except OSError: pass

                    time.sleep(cfg.SENSOR_PERIOD)
                except Exception:
                    time.sleep(0.5)
        if bus is not None:
            try: bus.close()
            except Exception: pass

    def _compute_imu_features(self):
        if len(self.mpu_win) < 25: return None
        t = np.array([r[0] for r in self.mpu_win], dtype=np.float64)
        a = np.vstack([r[1] for r in self.mpu_win]); g = np.vstack([r[2] for r in self.mpu_win])
        fs = max(10.0, len(t) / max(0.2, float(t[-1] - t[0])))
        dyn_a = a - np.mean(a, axis=0, keepdims=True)
        alpha = math.exp(-2.0 * math.pi * 2.0 / fs)
        lp = np.zeros_like(g); lp[0] = g[0]
        for i in range(1, len(g)): lp[i] = alpha * lp[i - 1] + (1.0 - alpha) * g[i]
        hp = g - lp
        gm = np.linalg.norm(g, axis=1); dm = np.linalg.norm(dyn_a, axis=1); hm = np.linalg.norm(hp, axis=1)
        axis = int(np.argmax(np.var(g, axis=0))); sig = g[:, axis] - float(np.mean(g[:, axis]))
        spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)))) ** 2
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
        tp = float(np.sum(spec[1:])) + 1e-9; tm = (freqs >= 3.0) & (freqs <= 12.0)
        t_rat = float(min(1.0, max(0.0, np.sum(spec[tm]) / tp)))
        dom_f = float(freqs[tm][int(np.argmax(spec[tm]))]) if (np.any(tm) and t_rat > 0.25 and float(np.max(spec[tm])) > 1e-6) else (float(freqs[1:][int(np.argmax(spec[1:]))]) if len(freqs) > 1 else 0.0)
        return round(float(np.sqrt(np.mean(gm ** 2))), 3), round(float(np.sqrt(np.mean(hm ** 2))), 3), round(float(np.sqrt(np.mean(dm ** 2))), 4), round(dom_f, 2), round(t_rat, 3)

    def resolve_state_id(self, q) -> int | None:
        if isinstance(q, int) and str(q) in self.meta: return q
        s = str(q).strip().upper().replace("-", "_").replace(" ", "_")
        if s.isdigit() and s in self.meta: return int(s)
        aliases = {
            "CALM": 0, "SAFE": 0, "NORMAL": 0,
            "MEAL": 1, "SPOON": 1, "UTENSIL": 1,
            "STRESS": 2, "ANXIETY": 2, "PULSE": 2,
            "SUSPICION": 3, "PLASTIC": 3, "MOUTH": 3,
            "METAL": 4, "INGESTION": 4, "IRON": 4,
            "REMOVAL": 5, "SHAKE": 5, "AGITATION": 5,
            "TREMOR": 6, "SPO2": 6, "DISTRESS": 6,
            "CRITICAL": 7, "EMERGENCY": 7, "SOS": 7,
        }
        if s in aliases: return aliases[s]
        for k, v in self.state_name_to_id.items():
            if s in k: return v
        return None

    def list_states(self) -> list[dict[str, Any]]:
        return [
            {
                "state_id": int(k), "state_name": v["state_name"], "display_name": v["display_name"],
                "alert_level": v["alert_level"], "advice": v["advice"],
                "level": STATE_GUIDANCE.get(int(k), STATE_GUIDANCE[0])["level"],
            }
            for k, v in sorted(self.meta.items(), key=lambda kv: int(kv[0]))
        ]

    def _draw_simulated(self, sid: int):
        info = self.meta[str(sid)]
        def mid(pair, dec=3): lo, hi = pair; sp = hi - lo; return round(self.sim_rng.uniform(lo + 0.22 * sp, hi - 0.22 * sp), dec)
        g_rms = mid(info["gyro_rms_range"], 3); hp_rms = min(g_rms * 0.92, mid(info["gyro_hp_rms_range"], 3))
        metal_val = 1 if float(info.get("metal_prob", 0.0)) >= 0.5 else 0
        return (
            g_rms, hp_rms, mid(info["dyn_accel_range"], 4), mid(info["dominant_freq_range"], 2),
            mid(info["tremor_ratio_range"], 3), mid(info["bpm_range"], 1), mid(info["spo2_range"], 1),
            mid(info["ultrasonic_cm_range"], 1), metal_val,
        )

    def evaluate_manual_readings(self, params: dict) -> dict:
        x = (
            float(params.get("gyro_rms_dps", 0.65)), float(params.get("gyro_hp_rms_dps", 0.30)),
            float(params.get("dyn_accel_rms_g", 0.010)), float(params.get("dominant_freq_hz", 1.2)),
            float(params.get("tremor_band_ratio", 0.16)), float(params.get("bpm", 76.0)),
            float(params.get("spo2_pct", 98.0)), float(params.get("ultrasonic_cm", 48.0)),
            float(1 if int(params.get("inductive_metal", 0)) else 0),
        )
        probs, lat_ms = self._predict_probs(x); sid = int(np.argmax(probs))
        info = self.meta[str(sid)]; g = STATE_GUIDANCE.get(sid, STATE_GUIDANCE[0])
        return {
            "ok": True, "dry_run": True, "state_id": sid, "state_name": info["state_name"],
            "display_name": info["display_name"], "confidence": round(float(probs[sid]), 4),
            "inference_ms": lat_ms, "level": g["level"], "is_alert": g["is_alert"],
            "safety_steps": g["steps"], "tip": g["tip"], "advice": info["advice"],
            "class_probabilities": {self.meta[str(i)]["state_name"]: round(float(probs[i]) * 100.0, 2) for i in range(len(probs))},
            "readings": dict(zip(self.model_features, x)),
        }

    def inject_manual_readings(self, params: dict, duration_s: int = 60) -> dict:
        with self.lock:
            self.sim_state_id = None; self.sim_until = 0.0
            self.manual_override = {
                "gyro_rms_dps": float(params.get("gyro_rms_dps", 0.65)),
                "gyro_hp_rms_dps": float(params.get("gyro_hp_rms_dps", 0.30)),
                "dyn_accel_rms_g": float(params.get("dyn_accel_rms_g", 0.010)),
                "dominant_freq_hz": float(params.get("dominant_freq_hz", 1.2)),
                "tremor_band_ratio": float(params.get("tremor_band_ratio", 0.16)),
                "bpm": float(params.get("bpm", 76.0)),
                "spo2_pct": float(params.get("spo2_pct", 98.0)),
                "ultrasonic_cm": float(params.get("ultrasonic_cm", 48.0)),
                "inductive_metal": int(1 if int(params.get("inductive_metal", 0)) else 0),
                "until": time.monotonic() + max(10, min(300, int(duration_s))),
            }
        return {"ok": True, "injected": True, "snapshot": self.step_once(force_emit=True)}

    def start_simulation(self, state_query, duration_s: int = 60) -> dict:
        sid = self.resolve_state_id(state_query)
        if sid is None: return {"ok": False, "error": f"Unknown state '{state_query}'"}
        with self.lock:
            self.manual_override = None; self.sim_state_id = sid; self.sim_until = time.monotonic() + max(10, min(300, int(duration_s)))
            self.current_state_id = sid; self.pending_state_id = sid; self.pending_ticks = cfg.STATE_DEBOUNCE_TICKS
        snap = self.step_once(force_emit=True)
        return {"ok": True, "simulation_active": True, "state_id": sid, "state_name": snap["state_name"], "display_name": snap["display_name"], "snapshot": snap}

    def stop_simulation(self) -> dict:
        with self.lock: self.sim_state_id = None; self.sim_until = 0.0; self.manual_override = None; self.pending_ticks = 0
        snap = self.step_once()
        return {"ok": True, "simulation_active": False, "live_state": snap.get("state_name", "CALM_SAFE_BASELINE")}

    def request_calibration(self) -> dict:
        self.cal_done.clear(); self.cal_requested.set()
        return {"ok": True, "message": "MPU calibration triggered — keep wearable still briefly."}

    def get_snapshot(self) -> dict[str, Any]:
        with self.lock: return dict(self.latest_snapshot)

    def snapshot_text_ar(self) -> str:
        s = self.get_snapshot()
        bpm_str = f"{s['bpm_display']} BPM" if s.get("bpm_is_real") else f"غير متاح ({s.get('ppg_quality', 'لا يوجد إصبع')})"
        spo2_str = f"{s['spo2_display']}%" if s.get("spo2_is_real") else "--"
        us_str = f"{s['ultrasonic_display']} سم" if s.get("ultrasonic_is_real") else "غير متصل"
        mtl_str = "⚠️ معدن مرصود (ON)" if s.get("inductive_metal") else ("أوفلاين افتراضياً" if not s.get("inductive_online") else "آمن (OFF)")
        return (
            f"💓 النبض ({s.get('max_chip', 'MAX')}): {bpm_str} | SpO2: {spo2_str}\n"
            f"📏 المسافة للفم (Ultrasonic Pin13(GPIO27)/Pin18(GPIO24)): {us_str}\n"
            f"🧲 حساس المعدن (Inductive Metal): {mtl_str}\n"
            f"🧤 الحركة (MPU): Gyro={s.get('gyro_rms_dps')} dps | ثبات={s.get('hand_steadiness')}%\n"
            f"🧠 حالة Pica AI: {s.get('display_name')} ({round(float(s.get('confidence', 0))*100, 1)}% · {s.get('inference_ms')} ms)\n"
            f"🛡️ مؤشر خطورة Pica: {s.get('pica_risk_pct')}%"
        )

    def step_once(self, force_emit: bool = False) -> dict[str, Any]:
        now = time.monotonic(); event_to_emit = None; record_src = None
        with self.lock:
            if self.sim_state_id is not None and now >= self.sim_until: self.sim_state_id = None; self.sim_until = 0.0; self.pending_ticks = 0
            if self.manual_override is not None and now >= self.manual_override["until"]: self.manual_override = None; self.pending_ticks = 0
            manual_active = self.manual_override is not None; sim_active = self.sim_state_id is not None; override = manual_active or sim_active

            if manual_active:
                mo = self.manual_override
                g_rms, hp_rms, a_rms, freq, t_rat = mo["gyro_rms_dps"], mo["gyro_hp_rms_dps"], mo["dyn_accel_rms_g"], mo["dominant_freq_hz"], mo["tremor_band_ratio"]
                bpm, spo2, us_cm, metal = mo["bpm"], mo["spo2_pct"], mo["ultrasonic_cm"], mo["inductive_metal"]
                imu_real = bpm_real = spo2_real = us_real = True; rem = max(0, int(mo["until"] - now))
            elif sim_active:
                g_rms, hp_rms, a_rms, freq, t_rat, bpm, spo2, us_cm, metal = self._draw_simulated(self.sim_state_id)
                imu_real = bpm_real = spo2_real = us_real = True; rem = max(0, int(self.sim_until - now))
            else:
                feats = self._compute_imu_features() if self.mpu_online else None
                if feats is not None: g_rms, hp_rms, a_rms, freq, t_rat = feats; imu_real = True
                else: g_rms, hp_rms, a_rms, freq, t_rat = float(self.cal.get("gyro_rms_base", 0.65)), float(self.cal.get("gyro_hp_base", 0.30)), float(self.cal.get("dyn_accel_base", 0.010)), 1.0, 0.15; imu_real = False
                bpm_real = bool(self.max_online and self.finger_present and self.live_bpm is not None)
                spo2_real = bool(self.max_online and self.finger_present and self.live_spo2 is not None)
                bpm = float(self.live_bpm) if bpm_real else float(self.cal.get("bpm_base", 76.0))
                spo2 = float(self.live_spo2) if spo2_real else float(self.cal.get("spo2_base", 98.0))
                us_real = bool(self.ultrasonic_online and self.live_ultrasonic_cm is not None)
                us_cm = float(self.live_ultrasonic_cm) if us_real else float(self.cal.get("ultrasonic_base_cm", cfg.ULTRASONIC_DEFAULT_CM))
                metal = int(self.live_inductive_metal) if self.inductive_online else 0
                rem = 0

            probs, inf_ms = self._predict_probs((g_rms, hp_rms, a_rms, freq, t_rat, bpm, spo2, us_cm, float(metal)))
            raw_sid = int(np.argmax(probs)); conf = round(float(probs[raw_sid]), 4); prev_sid = self.current_state_id
            if override:
                self.current_state_id = raw_sid; self.pending_state_id = raw_sid; self.pending_ticks = cfg.STATE_DEBOUNCE_TICKS
            else:
                if raw_sid == self.pending_state_id: self.pending_ticks += 1
                else: self.pending_state_id = raw_sid; self.pending_ticks = 1
                if self.pending_ticks >= cfg.STATE_DEBOUNCE_TICKS: self.current_state_id = raw_sid

            info = self.meta[str(self.current_state_id)]; guid = STATE_GUIDANCE.get(self.current_state_id, STATE_GUIDANCE[0])
            pica_risk = round(min(100.0, (probs[2] * 35.0 + probs[3] * 72.0 + probs[4] * 95.0 + probs[5] * 90.0 + probs[6] * 78.0 + probs[7] * 100.0)), 1)
            tremor_risk = round(min(100.0, probs[5] * 65.0 + probs[6] * 90.0 + probs[7] * 100.0), 1)
            steadiness = round(max(0.0, min(100.0, 100.0 - max(tremor_risk, pica_risk * 0.7) * 0.85)), 1)
            prob_map = {self.meta[str(i)]["state_name"]: round(float(probs[i]) * 100.0, 1) for i in range(len(probs))}
            wave_pt = round(math.sin(now * 2.0 * math.pi * (bpm / 60.0)) * 26.0, 2) if override else (list(self.ppg_wave)[-1] if (self.max_online and self.finger_present and self.ppg_wave) else 0.0)

            snap = {
                "timestamp": datetime.now().isoformat(timespec="seconds"), "simulation_active": sim_active, "manual_active": manual_active, "remaining_s": rem,
                "state_id": self.current_state_id, "state_name": info["state_name"], "display_name": info["display_name"],
                "alert_level": info["alert_level"], "level": guid["level"], "is_alert": guid["is_alert"],
                "auto_vision": guid["auto_vision"], "unmute_voice": guid["unmute_voice"],
                "confidence": conf, "inference_ms": inf_ms, "class_probabilities": prob_map, "advice": info["advice"],
                "safety_steps": guid["steps"], "tip": guid["tip"],
                "gyro_rms_dps": round(g_rms, 2), "gyro_hp_rms_dps": round(hp_rms, 2), "dyn_accel_rms_g": round(a_rms, 4),
                "dominant_freq_hz": round(freq, 2), "tremor_band_ratio": round(t_rat, 3), "board_temp_c": self.mpu_temp_c,
                "bpm": round(bpm, 1), "spo2_pct": round(spo2, 1),
                "bpm_display": round(bpm, 1) if bpm_real else None, "spo2_display": round(spo2, 1) if spo2_real else None,
                "ultrasonic_cm": round(us_cm, 1), "ultrasonic_display": round(us_cm, 1) if us_real else None,
                "ultrasonic_close": bool(us_cm <= cfg.ULTRASONIC_CLOSE_CM),
                "ultrasonic_online": bool(self.ultrasonic_online), "ultrasonic_backend": self.ultrasonic_backend,
                "ultrasonic_pins": f"ECHO=GPIO{cfg.ULTRASONIC_ECHO_PIN} / TRIG=GPIO{cfg.ULTRASONIC_TRIG_PIN}",
                "inductive_metal": int(metal), "inductive_online": bool(self.inductive_online),
                "inductive_enabled_cfg": bool(cfg.load_inductive_enabled()),
                "imu_is_real": bool(imu_real), "bpm_is_real": bool(bpm_real), "spo2_is_real": bool(spo2_real), "ultrasonic_is_real": bool(us_real),
                "ppg_wave": wave_pt, "ppg_quality": self.ppg_quality,
                "hand_steadiness": steadiness, "tremor_risk_pct": tremor_risk, "pica_risk_pct": pica_risk,
                "mpu_online": bool(self.mpu_online), "mpu_addr": f"0x{cfg.MPU_ADDR:02X}", "mpu_who": self.mpu_who, "mpu_cal": self.mpu_cal.get("status", "pending"),
                "calibrating": bool(self.calibrating), "cal_remaining": int(self.cal_remaining),
                "max_online": bool(self.max_online), "max_addr": f"0x{cfg.MAX_ADDR:02X}", "max_chip": self.max_chip, "max_part_id": self.max_part_id,
                "finger_present": bool(self.finger_present), "live_ir": int(self.live_ir) if self.max_online else 0, "live_red": int(self.live_red) if self.max_online else 0,
                "lcd_online": bool(self.lcd.available) if self.lcd else False, "camera_online": bool(self.camera_online), "camera_info": self.camera_info,
                "mic_online": bool(self.mic_online), "speaker_online": bool(self.speaker_online), "mic_name": self.mic_name, "speaker_name": self.speaker_name,
                "voice_stream_active": bool(self.voice_stream_active),
            }
            self.latest_snapshot = snap
            if force_emit and self.current_state_id >= 1:
                event_to_emit = ("SIM_STARTED", dict(snap))
            elif (not override) and self.current_state_id != prev_sid:
                if self.current_state_id >= 1: event_to_emit = ("STATE_ALERT", dict(snap))
                elif prev_sid >= 1: event_to_emit = ("RETURN_CALM", dict(snap))
            record_src = ("MANUAL" if manual_active else "SIMULATION") if force_emit else ("LIVE" if self.current_state_id != prev_sid else None)

        try:
            tmp = cfg.STATE_JSON_PATH.with_suffix(".tmp"); tmp.write_text(json.dumps(snap, indent=2), encoding="utf-8"); tmp.replace(cfg.STATE_JSON_PATH)
        except OSError: pass
        if record_src and callable(self.on_state_recorded):
            try: self.on_state_recorded(dict(snap), record_src)
            except Exception: pass
        if event_to_emit and callable(self.on_event):
            try: self.on_event(event_to_emit[0], event_to_emit[1])
            except Exception: pass
        return snap

    def _poll_command_file(self) -> None:
        if not cfg.COMMAND_JSON_PATH.exists(): return
        try: cmd = json.loads(cfg.COMMAND_JSON_PATH.read_text(encoding="utf-8"))
        except Exception: cmd = {}
        finally: cfg.COMMAND_JSON_PATH.unlink(missing_ok=True)
        act = str(cmd.get("action") or "").lower()
        if act == "simulate": self.start_simulation(cmd.get("state", 0), cmd.get("duration", 60))
        elif act == "stop_simulation": self.stop_simulation()

    def _loop(self) -> None:
        tick = 0
        while self.running:
            t0 = time.monotonic(); self._poll_command_file(); snap = self.step_once(); tick += 1
            if tick % 10 == 0:
                try:
                    fields = ["timestamp", "state_name", "confidence", "inference_ms", "gyro_rms_dps", "gyro_hp_rms_dps", "dyn_accel_rms_g", "dominant_freq_hz", "bpm_display", "spo2_display", "ultrasonic_display", "inductive_metal", "hand_steadiness", "pica_risk_pct"]
                    need_hdr = not self._csv_ready and not cfg.RUNTIME_LOG_CSV.exists()
                    with cfg.RUNTIME_LOG_CSV.open("a", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=fields)
                        if need_hdr: w.writeheader()
                        w.writerow({k: snap.get(k, "") for k in fields})
                    self._csv_ready = True
                except OSError: pass
            time.sleep(max(0.05, cfg.LOOP_INTERVAL_S - (time.monotonic() - t0)))

    def start(self) -> None:
        self.load_artifacts()
        self.camera_online, self.camera_info = check_pi_camera()
        print(f"[Camera] {'READY: ' + self.camera_info if self.camera_online else self.camera_info}", flush=True)
        print(f"[Ultrasonic] {'READY (' + self.ultrasonic_backend + ')' if self.ultrasonic_online else 'OFFLINE'} — ECHO=GPIO{cfg.ULTRASONIC_ECHO_PIN}, TRIG=GPIO{cfg.ULTRASONIC_TRIG_PIN}", flush=True)
        print(f"[Inductive Metal] {'ENABLED (GPIO ' + str(cfg.INDUCTIVE_METAL_PIN) + ')' if cfg.load_inductive_enabled() else 'OFFLINE by default (Active in AI States & Manual Lab)'}", flush=True)
        self.running = True
        if self.enable_sensors:
            self._sensor_thread = threading.Thread(target=self._sensor_loop, name="PicaSensors", daemon=True)
            self._sensor_thread.start()
        else:
            self.cal_done.set()
        self.step_once()
        self._thread = threading.Thread(target=self._loop, name="PicaML", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        for th in (self._thread, self._sensor_thread):
            if th and th.is_alive(): th.join(timeout=2.5)
        if self.ultrasonic: self.ultrasonic.close()
        if self.inductive: self.inductive.close()


class CloudflareTunnelManager:
    """Keeps a public Cloudflare Quick Tunnel alive & updates live_url.json for GitHub Pages auto-connect."""

    def __init__(self, http_port: int = cfg.HTTP_PORT, auto_git_push: bool = True):
        self.http_port = int(http_port)
        self.auto_git_push = bool(auto_git_push)
        self.public_url = ""
        self.proc = None
        self.stop_event = threading.Event()
        self.thread = None

    def _publish_live_url(self, url: str) -> None:
        self.public_url = url
        payload = {
            "brand": cfg.BRAND_NAME,
            "public_url": url,
            "github_pages": cfg.GITHUB_PAGES_URL,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        try:
            cfg.LIVE_URL_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass
        print(f"\n[CLOUD]  Public HTTPS Dashboard : {url}", flush=True)
        print(f"[GITHUB] GitHub Pages URL       : {cfg.GITHUB_PAGES_URL}", flush=True)
        if self.auto_git_push and (cfg.BASE_DIR / ".git").exists() and shutil.which("git"):
            def _push():
                try:
                    subprocess.run(["git", "add", "live_url.json"], cwd=str(cfg.BASE_DIR), capture_output=True, timeout=10)
                    subprocess.run(["git", "commit", "-m", f"Update live Cloudflare URL ({datetime.now().strftime('%H:%M')})"], cwd=str(cfg.BASE_DIR), capture_output=True, timeout=10)
                    subprocess.run(["git", "push"], cwd=str(cfg.BASE_DIR), capture_output=True, timeout=25)
                except Exception:
                    pass
            threading.Thread(target=_push, name="PicaGitPush", daemon=True).start()

    def _run_loop(self) -> None:
        exe = shutil.which("cloudflared")
        if not exe:
            print("[CLOUD] cloudflared not installed (LAN & GitHub Pages still active).", flush=True)
            return
        url_re = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
        while not self.stop_event.is_set():
            try:
                self.proc = subprocess.Popen(
                    [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.http_port}"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                )
                assert self.proc.stdout is not None
                for line in self.proc.stdout:
                    if self.stop_event.is_set(): break
                    m = url_re.search(line)
                    if m and m.group(0) != self.public_url:
                        self._publish_live_url(m.group(0))
            except Exception as exc:
                print(f"[CLOUD warn] {exc}", flush=True)
            if not self.stop_event.is_set():
                self.stop_event.wait(5.0)

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run_loop, name="PicaCloudflare", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.proc:
            try: self.proc.terminate()
            except Exception: pass


class TelegramBotManager:
    def __init__(self, app):
        self.app = app
        self.token, self.chat_id = cfg.load_telegram_credentials()
        self.enabled = bool(self.token and self.chat_id)
        self.stop_event = threading.Event(); self.thread = None; self._offset = 0

    def reload_credentials(self) -> bool:
        self.token, self.chat_id = cfg.load_telegram_credentials()
        self.enabled = bool(self.token and self.chat_id)
        if self.enabled and (self.thread is None or not self.thread.is_alive()):
            self.start()
        return self.enabled

    def _url(self, method: str) -> str:
        return f"https://api.telegram.org/bot{self.token}/{method}"

    def send_message(self, text: str, reply_markup: dict | None = None) -> bool:
        if not self.enabled: return False
        payload: dict[str, Any] = {"chat_id": self.chat_id, "text": text[:4000]}
        if reply_markup: payload["reply_markup"] = reply_markup
        try: r = requests.post(self._url("sendMessage"), json=payload, timeout=12); return bool(r.ok and r.json().get("ok"))
        except Exception as exc: print(f"[Telegram warn] {exc}", flush=True); return False

    def send_photo(self, image_path: Path, caption: str) -> bool:
        if not self.enabled or not image_path.is_file(): return False
        try:
            with image_path.open("rb") as img:
                r = requests.post(self._url("sendPhoto"), data={"chat_id": self.chat_id, "caption": caption[:1024]}, files={"photo": img}, timeout=30)
            return bool(r.ok and r.json().get("ok"))
        except Exception as exc: print(f"[Telegram photo warn] {exc}", flush=True); return False

    def send_document(self, file_path: Path, caption: str = "") -> bool:
        if not self.enabled or not file_path.is_file(): return False
        try:
            with file_path.open("rb") as doc:
                r = requests.post(self._url("sendDocument"), data={"chat_id": self.chat_id, "caption": caption[:1024]}, files={"document": doc}, timeout=30)
            return bool(r.ok and r.json().get("ok"))
        except Exception as exc: print(f"[Telegram doc warn] {exc}", flush=True); return False

    def main_menu(self) -> dict:
        return {"inline_keyboard": [
            [{"text": "📊 الحالة الحيوية الآن", "callback_data": "cmd_status"}, {"text": "🛡️ سجل حوادث اليوم", "callback_data": "cmd_incidents"}],
            [{"text": "📷 تصوير وفحص فوري", "callback_data": "cmd_scan"}, {"text": "📁 تقرير Excel الكامل", "callback_data": "cmd_report"}],
            [{"text": "✅ تم الاطمئنان (Resolve)", "callback_data": "cmd_resolve"}, {"text": "🔄 معايرة الحساسات", "callback_data": "cmd_calibrate"}],
        ]}

    def send_excel_report(self, day_str: str | None = None) -> Path:
        from pica_web import build_excel_bytes
        fname, raw = build_excel_bytes(self.app, day_str)
        out = cfg.EXPORTS_DIR / fname; out.write_bytes(raw)
        caption = f"📊 تقرير {cfg.BRAND_NAME} اليومي ({day_str or date.today().isoformat()})\n{self.app.engine.snapshot_text_ar()}\n\n{db.incidents_summary_text()}"
        if not self.send_document(out, caption=caption): self.send_message(caption)
        return out

    def _handle_command(self, text: str) -> None:
        raw = text.strip(); low = raw.lower()
        if low in ("/start", "/help", "start", "مساعدة", "القائمة"):
            self.send_message(
                f"🛡️ أهلاً بك في منظومة {cfg.BRAND_NAME} لمتابعة ودعم حالات البيكا (Pica Disorder)\n\n"
                "• /status — قراءة الحساسات (النبض، المسافة، المعدن، الحركة) وحالة الذكاء الاصطناعي\n"
                "• /incidents — ملخص الأمان وسجل التنبيهات اليوم\n"
                "• /scan — التقاط صورة فورية وتحليلها بـ Gemini Vision\n"
                "• /resolve — تأكيد الاطمئنان وإغلاق آخر تنبيه\n"
                "• /report — إرسال ملف Excel كامل (8 شيتات)\n"
                "• /calibrate — إعادة معايرة حساس MPU",
                reply_markup=self.main_menu(),
            )
        elif low in ("/status", "حالة", "الحالة"):
            self.send_message(f"📡 حالة {cfg.BRAND_NAME} الآن:\n\n{self.app.engine.snapshot_text_ar()}", reply_markup=self.main_menu())
        elif low in ("/incidents", "حوادث", "التنبيهات"):
            self.send_message(db.incidents_summary_text(), reply_markup=self.main_menu())
        elif low in ("/resolve", "تم", "اطمئنان"):
            ok = db.resolve_incident()
            self.app.broadcast_data_update()
            self.send_message("✅ تم تسجيل الاطمئنان وإغلاق آخر تنبيه بنجاح." if ok else "ℹ️ لا توجد تنبيهات مفتوحة حالياً.", reply_markup=self.main_menu())
        elif low.startswith("/report") or low in ("تقرير", "التقرير"):
            self.send_message("⏳ جاري تجهيز ملف Excel الكامل...")
            try: self.send_excel_report((raw[7:].strip() if low.startswith("/report") else "") or None)
            except Exception as exc: self.send_message(f"❌ تعذر إنشاء التقرير: {exc}")
        elif low in ("/scan", "صور", "تصوير"):
            self.send_message("📷 جاري التقاط صورة من كاميرا Pica AI وتحليلها بـ Gemini Vision...")
            try: self.app.run_pi_vision_scan()
            except Exception as exc: self.send_message(f"❌ تعذر التصوير: {exc}")
        elif low in ("/calibrate", "معايرة"):
            self.app.engine.request_calibration(); self.send_message("🔄 بدأت معايرة حساس MPU — يرجى الثبات لثوانٍ.")
        else:
            self.send_message("اختر أمراً من القائمة:", reply_markup=self.main_menu())

    def _poll_loop(self) -> None:
        try:
            init_r = requests.get(self._url("getUpdates"), params={"timeout": 1}, timeout=8).json()
            for u in init_r.get("result", []): self._offset = max(self._offset, int(u["update_id"]) + 1)
        except Exception: pass
        while not self.stop_event.is_set() and self.enabled:
            try:
                resp = requests.get(self._url("getUpdates"), params={"offset": self._offset, "timeout": 6}, timeout=10).json()
                for upd in resp.get("result", []):
                    self._offset = int(upd["update_id"]) + 1
                    if "callback_query" in upd:
                        cb = upd["callback_query"]
                        if str((cb.get("from") or {}).get("id", "")) != str(self.chat_id): continue
                        try: requests.post(self._url("answerCallbackQuery"), json={"callback_query_id": cb["id"]}, timeout=5)
                        except Exception: pass
                        mp = {"cmd_status": "/status", "cmd_incidents": "/incidents", "cmd_scan": "/scan", "cmd_report": "/report", "cmd_resolve": "/resolve", "cmd_calibrate": "/calibrate"}
                        if cb.get("data") in mp: self._handle_command(mp[cb["data"]])
                    elif "message" in upd:
                        msg = upd["message"]
                        if str((msg.get("chat") or {}).get("id", "")) == str(self.chat_id) and msg.get("text"):
                            self._handle_command(msg["text"])
            except Exception:
                self.stop_event.wait(2.5)

    def start(self) -> None:
        if not self.enabled:
            print("[Telegram] Disabled (enter TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID in Dashboard or .env).", flush=True)
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._poll_loop, name="PicaTelegram", daemon=True); self.thread.start()
        self.send_message(f"🟢 تم تشغيل منظومة {cfg.BRAND_NAME} بنجاح!\nالحساسات (MPU + MAX + Ultrasonic Pin13(GPIO27)/Pin18(GPIO24))، تحليل الكاميرا بـ Gemini Vision، والمساعد الصوتي للدعم النفسي جاهزة الآن.", reply_markup=self.main_menu())

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread and self.thread.is_alive(): self.thread.join(timeout=2.5)
