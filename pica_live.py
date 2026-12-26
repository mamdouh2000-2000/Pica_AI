#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pica AI — Main Live Orchestrator (Sensors + 300k Fast-Forest ML + Auto-Vision + Empathetic Gemini Live Voice + Web + Telegram + Cloudflare/GitHub Pages)."""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import queue
import re
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

import pica_config as cfg
import pica_storage as db
from pica_core import (
    CloudflareTunnelManager,
    I2CLCD,
    PicaEngine,
    TelegramBotManager,
    analyze_pica_image,
    capture_pi_photo,
)
from pica_web import PicaWebPlatform, get_lan_ip

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    import speech_recognition as sr
except Exception:
    sr = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = types = None


PICA_LIVE_PROMPT = f"""
You are {cfg.BRAND_NAME}, a deeply compassionate, calm, supportive Egyptian Arabic psychological companion and safety assistant
designed specifically to help individuals living with Pica disorder (the urge to chew or swallow non-food items like iron, metal, coins, plastic, paper, or dirt).

VOICE & EMOTIONAL STYLE:
- Speak naturally in warm, gentle, respectful Egyptian Arabic (never scold, never judge, never sound robotic).
- When a high-risk Pica attempt or metal/non-food object is detected:
  1) Reassure them warmly: "يا حبيبي مش مستاهل تأذي نفسك أبداً، اللي بتمر بيه صعب وأنا حاسس بيك، سيب الحاجة دي من إيدك بهدوء دلوقتي."
  2) Remind them gently that hurting themselves isn't worth it and that someone who cares is on the way to support them ("إحنا جنبك ومش لوحدك، وهنبعت حد من أهلك يساعدك ويقعد معاك").
  3) Guide them through a quick calming breath or suggest a safe crunchy alternative (cold water, carrot, ice, stress ball).
- When the wearable detects a possible spoon/meal (NORMAL_MEAL_UTENSIL_CHECK): ask politely without alarming them: "هل أنت بتاكل أكل عادي بالمعلقة دلوقتي؟"
- When the wearable detects pulling/shaking to remove the device (DEVICE_REMOVAL_AGITATION): speak softly and reassuringly: "لو سمحت ما تشيلش الجهاز، الجهاز ده هنا عشان يساعدك ويطمن عليك ويحميك."
- When the camera sees only a normal face/chin with high pulse: ask kindly: "إنت بتعمل إيه دلوقتي؟ ليه نبضك عالي شوية؟ تحب نتكلم أو أبعت حد يكلمك ويساعدك؟"

TOOLS:
1. `scan_camera_now`: Capture a photo via Pi Camera & run Gemini Vision to check for metal/non-food items vs food/face.
2. `get_pica_sensor_status`: Read live Heart Rate (BPM), SpO2, Ultrasonic hand-to-mouth distance (cm), MPU agitation, Inductive Metal status, and Pica AI risk state.
3. `alert_family_telegram`: Send an immediate caring alert to family on Telegram when the user asks for help or is in distress.
4. `send_telegram_report`: Generate and send today's 8-sheet Excel report to Telegram.
5. `recalibrate_sensors`: Recalibrate the MPU motion sensor.
6. `simulate_state` / `stop_simulation`: Demo/test states 1..7 on the dashboard.
7. `enter_standby_sleep`: When user says "stop", "ستوب", "وقف", "نام", say a warm goodbye and enter standby.
""".strip()


def _safe_q_put(q: asyncio.Queue, item: Any) -> None:
    try:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        q.put_nowait(item)
    except Exception:
        pass


def pcm_rms(pcm_bytes: bytes) -> float:
    if not pcm_bytes: return 0.0
    arr = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
    return float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0


def resample_pcm16(pcm_bytes: bytes, old_rate: int, new_rate: int) -> bytes:
    src = np.frombuffer(pcm_bytes, dtype="<i2")
    if src.size == 0 or old_rate == new_rate: return pcm_bytes
    n = max(1, round(src.size * new_rate / old_rate))
    out = np.interp(np.linspace(0, src.size - 1, n, dtype=np.float32), np.arange(src.size, dtype=np.float32), src.astype(np.float32))
    np.clip(out, -32768, 32767, out=out)
    return out.astype("<i2").tobytes()


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sample_rate); wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _normalize_text(txt: str) -> str:
    s = (txt or "").lower().strip()
    s = re.sub(r"[إأآا]", "ا", s); s = re.sub(r"ة", "ه", s); s = re.sub(r"ى", "ي", s)
    return s


def matches_phrase_list(text: str, phrases: list[str]) -> str | None:
    norm = _normalize_text(text)
    if not norm: return None
    for w in phrases:
        nw = _normalize_text(w)
        if not nw: continue
        if nw.isascii():
            if re.search(r"\b" + re.escape(nw) + r"\b", norm): return w
        elif nw in norm:
            return w
    return None


def _transcribe_standby_clip(pcm_bytes: bytes) -> str:
    if sr is not None:
        rec = sr.Recognizer(); audio = sr.AudioData(pcm_bytes, cfg.AUDIO_IN_RATE, 2); heard_parts = []
        for lang in ("ar-EG", "en-US"):
            try:
                t = rec.recognize_google(audio, language=lang).strip()
                if t:
                    heard_parts.append(t)
                    if matches_phrase_list(t, cfg.WAKE_WORDS): return t
            except sr.UnknownValueError: continue
            except Exception: break
        return " | ".join(heard_parts)

    api_key = cfg.load_api_key()
    if not api_key or genai is None: return ""
    client = genai.Client(api_key=api_key)
    try:
        resp = client.models.generate_content(
            model=cfg.GEMINI_CHAT_MODEL,
            contents=[types.Part.from_bytes(data=pcm16_to_wav_bytes(pcm_bytes, cfg.AUDIO_IN_RATE), mime_type="audio/wav"),
                      "Transcribe ONLY the exact spoken words in Arabic or English (max 6 words). Return empty string if noise/silence."],
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=30),
        )
        return (resp.text or "").strip()
    except Exception: return ""
    finally:
        try: client.close()
        except Exception: pass


def capture_wake_phrase(input_device_id, input_rate: int, stop_flag: threading.Event) -> str | None:
    if sd is None or input_device_id is None: return None
    block = max(1, round(input_rate * 0.1)); q_in: queue.Queue[bytes] = queue.Queue(maxsize=40)
    def cb(indata, frames, ti, st):
        try: q_in.put_nowait(indata[:, 0].copy().astype("<i2", copy=False).tobytes())
        except queue.Full: pass
    try:
        with sd.InputStream(device=input_device_id, samplerate=input_rate, blocksize=block, channels=1, dtype="int16", callback=cb):
            while not stop_flag.is_set():
                try: raw = q_in.get(timeout=0.25)
                except queue.Empty: continue
                c16 = resample_pcm16(raw, input_rate, cfg.AUDIO_IN_RATE)
                if pcm_rms(c16) < cfg.WAKE_RMS_THRESHOLD: continue
                frames = [c16]; t_start = time.monotonic(); last_loud = t_start
                while not stop_flag.is_set() and (time.monotonic() - t_start) < cfg.WAKE_MAX_CLIP_S:
                    try: raw2 = q_in.get(timeout=0.2)
                    except queue.Empty: break
                    c2 = resample_pcm16(raw2, input_rate, cfg.AUDIO_IN_RATE); frames.append(c2)
                    if pcm_rms(c2) >= cfg.WAKE_RMS_THRESHOLD: last_loud = time.monotonic()
                    elif (time.monotonic() - last_loud) >= cfg.WAKE_SILENCE_END_S: break
                pcm = b"".join(frames)
                if len(pcm) < int(cfg.AUDIO_IN_RATE * 2 * 0.35) or stop_flag.is_set(): continue
                heard = _transcribe_standby_clip(pcm)
                if heard:
                    print(f"[STANDBY HEARD] '{heard}'", flush=True)
                    if matches_phrase_list(heard, cfg.WAKE_WORDS): return heard
    except Exception as exc:
        print(f"[STANDBY AUDIO WARN] {exc}", flush=True); time.sleep(1.5)
    return None


def probe_audio_hardware(req_mic=None, req_spk=None):
    has_mic, mic_name, has_spk, spk_name = False, "Not connected", False, "Not connected"
    if req_mic is not None and sd is not None:
        try:
            info = sd.query_devices(int(req_mic) if str(req_mic).isdigit() else req_mic, kind="input")
            if int(info.get("max_input_channels", 0)) > 0: has_mic, mic_name = True, str(info.get("name", req_mic))
        except Exception: pass
    if req_spk is not None and sd is not None:
        try:
            info = sd.query_devices(int(req_spk) if str(req_spk).isdigit() else req_spk, kind="output")
            if int(info.get("max_output_channels", 0)) > 0: has_spk, spk_name = True, str(info.get("name", req_spk))
        except Exception: pass
    if (not has_mic or not has_spk) and shutil.which("pactl"):
        try:
            if not has_mic:
                src = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True, timeout=2).stdout.strip()
                low = src.lower()
                if src and (".monitor" not in low) and ("loopback" not in low) and ("auto_null" not in low) and ("dummy" not in low):
                    has_mic, mic_name = True, src
            if not has_spk:
                snk = subprocess.run(["pactl", "get-default-sink"], capture_output=True, text=True, timeout=2).stdout.strip()
                low = snk.lower()
                if snk and ("auto_null" not in low) and ("dummy" not in low) and (low != "null"):
                    has_spk, spk_name = True, snk
        except Exception: pass
    if (not has_mic) and shutil.which("arecord"):
        try:
            for ln in subprocess.run(["arecord", "-l"], capture_output=True, text=True, timeout=2).stdout.splitlines():
                if ln.startswith("card ") and "usb" in ln.lower(): has_mic, mic_name = True, ln.strip()[:52]; break
        except Exception: pass
    if (not has_spk) and shutil.which("aplay"):
        try:
            for ln in subprocess.run(["aplay", "-l"], capture_output=True, text=True, timeout=2).stdout.splitlines():
                if ln.startswith("card ") and ("usb" in ln.lower() or "headphone" in ln.lower() or "bluez" in ln.lower()): has_spk, spk_name = True, ln.strip()[:52]; break
        except Exception: pass
    return has_mic, mic_name, has_spk, spk_name


def _refresh_sounddevice():
    if sd is None: return
    try: sd._terminate(); sd._initialize()
    except Exception: pass


def choose_audio_streams(req_mic=None, req_spk=None):
    if sd is None: return None
    _refresh_sounddevice(); devs = sd.query_devices(); in_id = out_id = None
    if req_mic is not None:
        try:
            c = int(req_mic) if str(req_mic).isdigit() else req_mic
            if int(sd.query_devices(c, kind="input")["max_input_channels"]) > 0: in_id = c
        except Exception: pass
    if in_id is None:
        try:
            d0 = sd.default.device[0]
            if d0 is not None and int(d0) >= 0:
                info = sd.query_devices(int(d0)); nm = str(info["name"]).lower()
                if int(info["max_input_channels"]) > 0 and "monitor" not in nm and "loopback" not in nm:
                    in_id = int(d0)
        except Exception: pass
    if in_id is None:
        for idx, d in enumerate(devs):
            nm = str(d["name"]).lower()
            if int(d["max_input_channels"]) > 0 and ("usb" in nm or "pipewire" in nm or "default" in nm) and "monitor" not in nm:
                in_id = idx; break

    if req_spk is not None:
        try:
            c = int(req_spk) if str(req_spk).isdigit() else req_spk
            if int(sd.query_devices(c, kind="output")["max_output_channels"]) > 0: out_id = c
        except Exception: pass
    if out_id is None:
        try:
            d1 = sd.default.device[1]
            if d1 is not None and int(d1) >= 0 and int(sd.query_devices(int(d1))["max_output_channels"]) > 0: out_id = int(d1)
        except Exception: pass
    if out_id is None:
        for idx, d in enumerate(devs):
            nm = str(d["name"]).lower()
            if int(d["max_output_channels"]) > 0 and ("pipewire" in nm or "usb" in nm or "headphone" in nm or "default" in nm):
                out_id = idx; break

    if in_id is None or out_id is None: return None
    in_info, out_info = sd.query_devices(in_id), sd.query_devices(out_id)
    return in_id, int(round(float(in_info["default_samplerate"]))), str(in_info["name"]), out_id, int(round(float(out_info["default_samplerate"]))), str(out_info["name"])


class PicaLiveApp:
    def __init__(self, args):
        self.args = args
        db.init_db()
        self.lcd = None if args.no_sensors else I2CLCD()
        if self.lcd: self.lcd.show(["PICA AI SYSTEM", "BOOTING ML..."])
        self.engine = PicaEngine(enable_sensors=not args.no_sensors, lcd=self.lcd)
        self.tg_bot = TelegramBotManager(self)
        self.tunnel = None if args.no_tunnel else CloudflareTunnelManager(http_port=args.http_port, auto_git_push=not args.no_git_push)
        self.web = None if args.no_web else PicaWebPlatform(self, http_port=args.http_port, ws_port=args.ws_port)

        self.loop = None; self.stop_event = asyncio.Event(); self.thread_stop = threading.Event()
        self.prompt_queue: asyncio.Queue | None = None; self.session_done_evt = None

        self.voice_mode = args.voice_mode  # live (default) | wake | off
        self.sleep_requested = (args.voice_mode == "wake"); self.mic_muted = False
        self.voice_status = "OFF" if args.voice_mode == "off" else ("STANDBY" if args.voice_mode == "wake" else "INITIALIZING")
        self.in_name = "Not connected"; self.out_name = "Not connected"
        self.last_alert_t = 0.0; self.last_auto_vision_t = 0.0

    def get_public_config(self) -> dict:
        tok, cid = cfg.load_telegram_credentials()
        return {
            "brand_name": cfg.BRAND_NAME, "subtitle": cfg.BRAND_SUBTITLE,
            "has_api_key": bool(cfg.load_api_key()),
            "telegram_enabled": self.tg_bot.enabled,
            "telegram_chat_id": cid,
            "has_telegram_token": bool(tok),
            "inductive_enabled": cfg.load_inductive_enabled(),
            "voice_name": cfg.GEMINI_VOICE_NAME,
            "daily_report_time": cfg.DAILY_REPORT_TIME,
        }

    def update_config(self, patch: dict) -> dict:
        cfg.save_runtime_config(patch)
        if "telegram_bot_token" in patch or "telegram_chat_id" in patch:
            self.tg_bot.reload_credentials()
        if "inductive_enabled" in patch and self.engine.inductive:
            self.engine.inductive.try_init()
        return self.get_public_config()

    def get_voice_status(self) -> dict:
        return {
            "mode": self.voice_mode, "status": self.voice_status, "mic_muted": self.mic_muted,
            "mic_online": bool(self.engine.mic_online), "speaker_online": bool(self.engine.speaker_online),
            "mic_name": self.in_name, "speaker_name": self.out_name,
        }

    def broadcast_data_update(self) -> None:
        if self.web: self.web.broadcast_threadsafe({"type": "data_update", "data": db.get_dashboard_data()})

    def _push_proactive_prompt(self, kind: str, text: str, force_unmute: bool = False) -> None:
        if force_unmute and self.mic_muted:
            self.mic_muted = False
            if self.web: self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
        if self.loop and self.prompt_queue:
            self.sleep_requested = False
            self.loop.call_soon_threadsafe(_safe_q_put, self.prompt_queue, (kind, text))

    def send_web_prompt(self, text: str) -> None:
        db.add_voice_log("user", text)
        print(f"[YOU] {text}", flush=True)
        if self.web: self.web.broadcast_threadsafe({"type": "transcript", "role": "user", "text": text, "timestamp": datetime.now().strftime("%H:%M:%S")})
        if self.voice_status == "LIVE":
            self._push_proactive_prompt("USER_TEXT", text)

    def request_voice_wake(self) -> None:
        if self.voice_mode == "off": self.voice_mode = "live"
        self.mic_muted = False
        self._push_proactive_prompt("WAKE_MANUAL", "رحّب بالمستخدم بدفء باللهجة المصرية كـ Pica AI واسأله حاسس بإيه النهارده وإزاي تقدر تساعده.", force_unmute=True)

    def request_voice_sleep(self) -> None:
        self.sleep_requested = True; self.engine.voice_stream_active = False
        if self.loop and self.session_done_evt: self.loop.call_soon_threadsafe(self.session_done_evt.set)
        if self.web: self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})

    def toggle_mic_mute(self) -> bool:
        self.mic_muted = not self.mic_muted
        self.engine.voice_stream_active = (not self.mic_muted) and self.engine.mic_online and (self.voice_status == "LIVE")
        if self.web: self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
        return self.mic_muted

    def run_pi_vision_scan(self) -> dict[str, Any]:
        if self.lcd: self.lcd.show(["PICA AI SCAN...", "CHECKING CAMERA"], priority_seconds=6.0)
        return self._finish_vision_scan(capture_pi_photo("pica_pi"), source="pi_camera")

    def run_uploaded_vision_scan(self, img_bytes: bytes, filename: str, source: str = "mobile_camera") -> dict[str, Any]:
        if len(img_bytes) > cfg.MAX_IMAGE_BYTES: raise ValueError("Image exceeds 12 MB limit.")
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name)[:80] or "pica_cam.jpg"
        if not any(safe.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp")): safe += ".jpg"
        out = cfg.CAPTURES_DIR / f"cam_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe}"; out.write_bytes(img_bytes)
        if self.lcd: self.lcd.show(["PICA VISION AI", "ANALYZING..."], priority_seconds=5.0)
        return self._finish_vision_scan(out, source=source)

    def _finish_vision_scan(self, photo: Path, source: str) -> dict[str, Any]:
        snap = self.engine.get_snapshot()
        report, meta = analyze_pica_image(photo, snap)
        scan = db.add_vision_scan(source=source, image_path=photo, report=report, meta=meta)
        verdict = str(meta.get("verdict") or "NORMAL_FACE_NO_OBJECT").upper()
        det_obj = str(meta.get("detected_object") or "Unknown")
        risk_lvl = str(meta.get("risk_level") or "MEDIUM").upper()
        should_tg = bool(meta.get("should_alert_family", verdict == "HAZARDOUS_PICA_OBJECT"))
        spoken_ar = str(meta.get("spoken_message_ar") or "").strip()
        tg_msg = str(meta.get("telegram_message_ar") or "").strip()

        db.log_event("vision_scan", f"{source} [{verdict}/{risk_lvl}]: {det_obj}")
        tg_sent = False

        if verdict == "HAZARDOUS_PICA_OBJECT":
            if self.lcd: self.lcd.show(["PICA HAZARD!!", det_obj[:16]], priority_seconds=12.0)
            if self.tg_bot.enabled:
                self.tg_bot.send_photo(photo, f"🚨 إنذار عاجل من Pica AI ({source}) — تم رصد جسم خطر: {det_obj}")
                tg_sent = self.tg_bot.send_message(
                    f"🚨 تنبيه طوارئ للأهل ({cfg.BRAND_NAME}):\n"
                    f"⚠️ الكاميرا رصدت: {det_obj} ({meta.get('material_type', '')})\n"
                    f"{tg_msg}\n\n{self.engine.snapshot_text_ar()}",
                    reply_markup=self.tg_bot.main_menu(),
                )
            # Unmute mic + speak empathetically immediately!
            prompt_txt = (
                f"[VISION CONFIRMED HAZARDOUS PICA OBJECT: {det_obj}] "
                f"افتح الصوت فوراً وكلم الشخص بدفء وحنية باللهجة المصرية بدون توبيخ: قول له إن مش مستاهل يؤذي نفسه أبداً، "
                f"وإن اللي في إيده ({det_obj}) خطر على صحته، شجّعه يسيبه بهدوء وطمّنه إن أهله في الطريق يساعدوه. "
                f"رسالة مقترحة: {spoken_ar}"
            )
            self._push_proactive_prompt("VISION_HAZARD", prompt_txt, force_unmute=True)
            db.add_incident(
                snap.get("state_id", 4), snap.get("state_name", "VISION_HAZARD"), risk_lvl,
                detected_object=det_obj, vision_verdict=verdict, bpm=snap.get("bpm_display") or snap.get("bpm"),
                ultrasonic_cm=snap.get("ultrasonic_display") or snap.get("ultrasonic_cm"),
                inductive_metal=snap.get("inductive_metal", 0),
                action_taken="Auto Voice Support (Mic Unmuted) + Urgent Family Telegram Photo Alert",
                telegram_sent=tg_sent,
            )
        elif verdict == "SAFE_UTENSIL_OR_FOOD":
            if self.lcd: self.lcd.show(["MEAL CHECK OK", det_obj[:16]], priority_seconds=6.0)
            prompt_txt = (
                f"[VISION SAW NORMAL FOOD/UTENSIL: {det_obj}] "
                f"اسأل الشخص بلطف شديد باللهجة المصرية: هل إنت بتاكل أكل عادي بالمعلقة دلوقتي؟ وطمّنه إن مفيش إنذار اتبعت."
            )
            self._push_proactive_prompt("VISION_MEAL_CHECK", prompt_txt, force_unmute=False)
        else:
            # NORMAL_FACE_NO_OBJECT — check if pulse/risk is high -> ask gently + send Warning on Telegram!
            elevated = (snap.get("bpm", 76) >= 100) or (snap.get("alert_level", 0) >= 1) or should_tg
            if self.lcd: self.lcd.show(["FACE CLEAR", f"HR:{int(snap.get('bpm', 76))} BPM"], priority_seconds=6.0)
            if elevated:
                if self.tg_bot.enabled:
                    self.tg_bot.send_photo(photo, f"⚠️ تحذير اطمئنان (Warning) من Pica AI — الوجه طبيعي بدون معدن لكن النبض/التوتر مرتفع")
                    tg_sent = self.tg_bot.send_message(
                        f"⚠️ تحذير (Warning — {cfg.BRAND_NAME}):\n"
                        f"الكاميرا التقطت صورة للوجه فقط ولم تجد أجساماً خطرة، ولكن المؤشرات أظهرت توتراً أو ارتفاعاً في النبض.\n"
                        f"{tg_msg}\n\n{self.engine.snapshot_text_ar()}",
                        reply_markup=self.tg_bot.main_menu(),
                    )
                prompt_txt = (
                    f"[VISION NORMAL FACE ONLY — ELEVATED PULSE/STRESS] "
                    f"الكاميرا شافت وشه طبيعي ومفيش أي معدن أو جسم غريب، لكن نبضه عالي ({snap.get('bpm')} BPM). "
                    f"اسأله بحنية باللهجة المصرية: إنت بتعمل إيه دلوقتي؟ ليه نبضك عالي كده؟ تحب نساعدك أو نبعت حد يكلمك ويقعد معاك؟"
                )
                self._push_proactive_prompt("VISION_WELLNESS_CHECK", prompt_txt, force_unmute=True)
                db.add_incident(
                    snap.get("state_id", 2), snap.get("state_name", "WELLNESS_WARNING"), "WARNING",
                    detected_object=det_obj, vision_verdict=verdict, bpm=snap.get("bpm_display") or snap.get("bpm"),
                    ultrasonic_cm=snap.get("ultrasonic_display") or snap.get("ultrasonic_cm"),
                    inductive_metal=snap.get("inductive_metal", 0),
                    action_taken="Gentle Voice Wellness Check + Family Telegram Warning",
                    telegram_sent=tg_sent,
                )

        if self.web:
            self.web.broadcast_threadsafe({"type": "vision_scan", "scan": scan, "data": db.get_dashboard_data()})
        return scan

    def _on_engine_event(self, ev_type: str, snap: dict) -> None:
        now = time.monotonic()
        if ev_type not in ("STATE_ALERT", "SIM_STARTED"):
            return
        sid = int(snap.get("state_id", 0))
        if sid == 0:
            return

        # 1. Trigger automatic camera capture on suspicious/high-risk states (with cooldown)
        if snap.get("auto_vision") and (now - self.last_auto_vision_t) >= cfg.AUTO_VISION_COOLDOWN_S:
            self.last_auto_vision_t = now
            # Tell any connected web browser (mobile/laptop live camera) to auto-snap!
            if self.web:
                self.web.broadcast_threadsafe({
                    "type": "auto_capture_request",
                    "state_id": sid,
                    "state_name": snap["state_name"],
                    "display_name": snap["display_name"],
                })
            # Also auto-capture from Raspberry Pi Camera in background if online
            if self.engine.camera_online and cfg.load_api_key():
                def _pi_auto():
                    try: self.run_pi_vision_scan()
                    except Exception as exc: print(f"[AUTO VISION warn] {exc}", flush=True)
                threading.Thread(target=_pi_auto, name="PicaAutoVision", daemon=True).start()

        if (now - self.last_alert_t) < cfg.ALERT_REPEAT_COOLDOWN_S:
            return
        self.last_alert_t = now
        db.log_event("ai_alert", f"{snap['state_name']} ({round(snap['confidence']*100,1)}%)")
        if self.lcd and snap.get("alert_level", 0) >= 2:
            self.lcd.show(["PICA AI ALERT!", snap["display_name"][:16]], priority_seconds=8.0)

        # 2. Send Telegram alert on high-risk states (Device Removal, Metal High Risk, Tremor Distress, Critical SOS)
        tg_sent = False
        if self.tg_bot.enabled and snap.get("alert_level", 0) >= 2:
            tag = "🚨 إنذار حرج" if snap.get("alert_level", 0) >= 3 else "⚠️ تحذير"
            sim_note = " [محاكاة / Simulation]" if snap.get("simulation_active") else ""
            tg_sent = self.tg_bot.send_message(
                f"{tag} من {cfg.BRAND_NAME}{sim_note}:\n"
                f"الحالة: {snap['display_name']} ({round(snap['confidence']*100,1)}%)\n"
                f"{snap['advice']}\n\n{self.engine.snapshot_text_ar()}",
                reply_markup=self.tg_bot.main_menu(),
            )
            db.add_incident(
                sid, snap["state_name"], snap.get("level", "HIGH"),
                bpm=snap.get("bpm_display") or snap.get("bpm"),
                ultrasonic_cm=snap.get("ultrasonic_display") or snap.get("ultrasonic_cm"),
                inductive_metal=snap.get("inductive_metal", 0),
                action_taken="AI Auto-Alert + Voice Unmute + Telegram Caregiver Notification",
                telegram_sent=tg_sent,
            )
            self.broadcast_data_update()

        # 3. Proactive Empathetic Voice Intervention (auto-unmute mic & activate speaker on high risk!)
        state_prompts = {
            1: "رصدنا تقارب بالمعلقة مع نبض هادي (NORMAL_MEAL_UTENSIL_CHECK). اسأل المستخدم بلطف باللهجة المصرية: هل أنت بتاكل أكل عادي بالمعلقة دلوقتي؟",
            2: f"رصدنا ارتفاع في نبض القلب ({snap.get('bpm')} BPM) مع قلق وتوتر بدون قرب معدن. كلمه بهدوء وحنية باللهجة المصرية، اسأله إيه اللي مضايقه واعمل معاه تمرين تنفس بطيء.",
            3: f"رصدنا اقتراب اليد من الفم ({snap.get('ultrasonic_cm')} سم) مع ارتفاع نبض (احتمال بلاستيك أو جسم غير معدني). اسأله بلطف إيه في إيده وطمّنه إنك هنا تساعده.",
            4: f"إنذار خطر بيكا عالي (معدن قريب {snap.get('ultrasonic_cm')} سم + نبض عالي {snap.get('bpm')} BPM)! افتح الكلام فوراً بحنية ودعم نفسي باللهجة المصرية: قول له مش مستاهل تأذي نفسك أبداً، سيب المعدن من إيدك بهدوء وإحنا جنبك وهنبعت حد يساعدك دلوقتي.",
            5: f"رصدنا اهتزاز قوي في حساس الحركة مع نبض عالي ({snap.get('bpm')} BPM) كمحاولة لخلع الجهاز! كلمه بهدوء ولطف باللهجة المصرية: لو سمحت ما تشيلش الجهاز، المشروع ده هنا عشان يساعدك ويحافظ عليك، خد نفس عميق وقولي إيه اللي مضايقك.",
            6: f"رصدنا رعشة قوية وانخفاض تقديري في الأكسجين ({snap.get('spo2_pct')}%) مع نبض عالي. وجّهه يقعد بهدوء ويريّح إيده وياخد نفس عميق وطمّنه.",
            7: f"حالة طوارئ بيكا قصوى (معدن قريب + اهتزاز شديد + نبض {snap.get('bpm')} BPM)! تدخل صوتي فوري دافئ ومطمئن باللهجة المصرية لتهدئته وإقناعه بترك أي جسم فوراً، مع طمأنته أن الأهل في الطريق لمساعدته.",
        }
        if sid in state_prompts:
            self._push_proactive_prompt(f"STATE_{sid}", state_prompts[sid], force_unmute=bool(snap.get("unmute_voice")))

    def _coordinator_loop(self) -> None:
        last_report_day = ""; screen_idx = 0; last_lcd = 0.0
        while not self.thread_stop.is_set():
            now = datetime.now(); today = now.date().isoformat(); hhmm = now.strftime("%H:%M")
            if hhmm == cfg.DAILY_REPORT_TIME and last_report_day != today:
                last_report_day = today
                try:
                    if self.tg_bot.enabled: self.tg_bot.send_excel_report(today)
                except Exception as exc: print(f"[Auto Report warn] {exc}", flush=True)

            mono = time.monotonic()
            if self.lcd and (mono - last_lcd) >= 3.5:
                last_lcd = mono; snap = self.engine.get_snapshot()
                if snap.get("calibrating"):
                    self.lcd.show(["CALIBRATING MPU", f"WAIT {snap.get('cal_remaining', 0)} SEC..."])
                else:
                    if screen_idx == 0:
                        hr = f"HR:{int(snap['bpm_display'])}" if snap.get("bpm_is_real") else "HR:--"
                        us = f"D:{snap['ultrasonic_display']}cm" if snap.get("ultrasonic_is_real") else "D:--"
                        self.lcd.show([f"{hr} {us}"[:16], f"AI:{str(snap.get('display_name', 'SAFE'))[:13]}"])
                    elif screen_idx == 1:
                        self.lcd.show([f"RISK:{snap.get('pica_risk_pct', 0):.0f}% M:{'ON' if snap.get('inductive_metal') else 'OFF'}", f"VOICE:{self.voice_status[:10]}"])
                    else:
                        self.lcd.show([f"PICA AI {hhmm}", get_lan_ip()[:16]])
                    screen_idx = (screen_idx + 1) % 3
            self.thread_stop.wait(1.5)

    async def _audio_monitor_loop(self):
        last_sig = None
        while not self.stop_event.is_set():
            hm, mn, hs, sn = probe_audio_hardware(self.args.mic, self.args.speaker)
            self.engine.mic_online, self.engine.mic_name = hm, mn; self.engine.speaker_online, self.engine.speaker_name = hs, sn
            if self.voice_status != "LIVE" or self.mic_muted or not hm: self.engine.voice_stream_active = False
            if self.voice_status == "LIVE" and not (hm and hs) and self.session_done_evt:
                print("[AUDIO] Mic/Speaker disconnected — pausing live voice.", flush=True); self.session_done_evt.set()
            if self.voice_status != "LIVE": self.in_name, self.out_name = mn, sn
            if (hm, hs, mn, sn) != last_sig:
                last_sig = (hm, hs, mn, sn)
                print(f"[AUDIO] Mic={'OK' if hm else 'OFF'} ({mn}) | Speaker={'OK' if hs else 'OFF'} ({sn})", flush=True)
                if self.web: self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
            await asyncio.sleep(2.5)

    async def _voice_orchestrator(self):
        if self.voice_mode == "off": self.voice_status = "OFF"; return
        in_standby = (self.voice_mode == "wake")
        while not self.stop_event.is_set():
            api_key = cfg.load_api_key()
            if not api_key or genai is None:
                self.voice_status = "WAITING_API_KEY"
                if self.web: self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
                await asyncio.sleep(3.0); continue
            hm, mn, hs, sn = probe_audio_hardware(self.args.mic, self.args.speaker)
            self.engine.mic_online, self.engine.mic_name = hm, mn; self.engine.speaker_online, self.engine.speaker_name = hs, sn
            if not (hm and hs):
                self.voice_status = "WAITING_USB_AUDIO"; self.engine.voice_stream_active = False
                if self.web: self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
                await asyncio.sleep(2.5); continue

            initial_prompt = None
            if in_standby:
                streams = choose_audio_streams(self.args.mic, self.args.speaker)
                if streams is None: self.voice_status = "WAITING_USB_AUDIO"; await asyncio.sleep(2.5); continue
                in_id, in_rate, in_nm, _, _, out_nm = streams
                self.in_name, self.out_name = in_nm, out_nm; self.voice_status = "STANDBY"; self.engine.voice_stream_active = False
                if self.web: self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
                print("[STANDBY] Say 'Pica', 'بيكا', or 'مساعد' to wake...", flush=True)
                stop_wake = threading.Event()
                wake_task = asyncio.create_task(asyncio.to_thread(capture_wake_phrase, in_id, in_rate, stop_wake))
                prompt_task = asyncio.create_task(self.prompt_queue.get())
                stop_wait = asyncio.create_task(self.stop_event.wait())
                done, pending = await asyncio.wait({wake_task, prompt_task, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
                stop_wake.set()
                for t in pending: t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                if self.stop_event.is_set(): break
                if prompt_task in done:
                    kind, txt = prompt_task.result()
                    print(f">>> [PROACTIVE WAKE: {kind}] Opening Pica AI Live Voice...", flush=True)
                    initial_prompt = txt; in_standby = False; self.sleep_requested = False
                elif wake_task in done:
                    heard = wake_task.result()
                    if heard:
                        print(f">>> [WAKE WORD] '{heard}' — Starting Pica AI Live!", flush=True)
                        initial_prompt = f"المستخدم نادى عليك وقال '{heard}'. رحب به بدفء باللهجة المصرية كـ Pica AI واسأله حاسس بإيه وإزاي تساعده."
                        in_standby = False; self.sleep_requested = False
                    else: await asyncio.sleep(0.5); continue
            else:
                self.sleep_requested = False
                await self._run_live_session(api_key, initial_prompt=None)
                if self.sleep_requested: in_standby = True
                elif not self.stop_event.is_set(): await asyncio.sleep(3.0)
                continue

            if not in_standby and not self.stop_event.is_set():
                await self._run_live_session(api_key, initial_prompt=initial_prompt)
                if self.sleep_requested: in_standby = True
                elif not self.stop_event.is_set(): await asyncio.sleep(2.5)

    async def _run_live_session(self, api_key: str, initial_prompt: str | None = None):
        streams = choose_audio_streams(self.args.mic, self.args.speaker)
        if streams is None:
            self.voice_status = "WAITING_USB_AUDIO"
            if self.web: self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
            return
        in_id, in_rate, in_nm, out_id, out_rate, out_nm = streams; self.in_name, self.out_name = in_nm, out_nm
        client = genai.Client(api_key=api_key, http_options={"api_version": cfg.GOOGLE_GENAI_API_VERSION})
        tools = [types.Tool(function_declarations=[
            types.FunctionDeclaration(name="scan_camera_now", description="Capture a photo with Pica AI camera and verify whether a hazardous metal/plastic/non-food object, safe food utensil, or normal face is present.", parameters=types.Schema(type="OBJECT", properties={})),
            types.FunctionDeclaration(name="get_pica_sensor_status", description="Get live Heart Rate, SpO2, Ultrasonic hand-to-mouth distance (cm), MPU motion, Inductive Metal state, and Pica AI risk level.", parameters=types.Schema(type="OBJECT", properties={})),
            types.FunctionDeclaration(name="alert_family_telegram", description="Send an immediate supportive help request to family caregiver on Telegram.", parameters=types.Schema(type="OBJECT", properties={"reason": types.Schema(type="STRING")})),
            types.FunctionDeclaration(name="send_telegram_report", description="Generate and send today's full Excel report to Telegram.", parameters=types.Schema(type="OBJECT", properties={})),
            types.FunctionDeclaration(name="recalibrate_sensors", description="Calibrate the MPU motion sensor.", parameters=types.Schema(type="OBJECT", properties={})),
            types.FunctionDeclaration(name="simulate_state", description="Simulate Pica state 1..7 on the dashboard.", parameters=types.Schema(type="OBJECT", properties={"state": types.Schema(type="INTEGER")}, required=["state"])),
            types.FunctionDeclaration(name="stop_simulation", description="Return dashboard to live wearable sensors.", parameters=types.Schema(type="OBJECT", properties={})),
            types.FunctionDeclaration(name="enter_standby_sleep", description="Pause live voice and return to standby.", parameters=types.Schema(type="OBJECT", properties={})),
        ])]
        live_cfg = {
            "response_modalities": ["AUDIO"],
            "input_audio_transcription": {},
            "output_audio_transcription": {},
            "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": cfg.GEMINI_VOICE_NAME}}},
            "system_instruction": PICA_LIVE_PROMPT,
            "tools": tools,
        }

        for model_name in cfg.GEMINI_LIVE_MODELS:
            try:
                self.voice_status = "CONNECTING"
                if self.web: self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
                async with client.aio.live.connect(model=model_name, config=live_cfg) as session:
                    self.voice_status = "LIVE"
                    if self.web: self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
                    print(f"[VOICE] Gemini Live connected ({model_name}) | Mic={in_nm} | Speaker={out_nm}", flush=True)
                    done_evt = asyncio.Event(); self.session_done_evt = done_evt
                    mic_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=60); spk_q: queue.Queue = queue.Queue(maxsize=220)
                    flush_spk = threading.Event(); spk_state: dict[str, Any] = {"audio": None, "pos": 0}

                    def mic_cb(indata, frames, ti, st):
                        if self.mic_muted: return
                        self.loop.call_soon_threadsafe(_safe_q_put, mic_q, indata[:, 0].copy().astype("<i2", copy=False).tobytes())

                    def spk_cb(outdata, frames, ti, st):
                        outdata.fill(0); out = outdata[:, 0]; wr = 0
                        if flush_spk.is_set():
                            spk_state["audio"] = None; spk_state["pos"] = 0
                            while not spk_q.empty():
                                try: spk_q.get_nowait()
                                except queue.Empty: break
                            flush_spk.clear()
                        while wr < frames:
                            cur = spk_state["audio"]; pos = spk_state["pos"]
                            if cur is None or pos >= len(cur):
                                try: cur = spk_q.get_nowait()
                                except queue.Empty: break
                                spk_state["audio"] = cur; spk_state["pos"] = 0; pos = 0
                            c = min(frames - wr, len(cur) - pos); out[wr:wr + c] = cur[pos:pos + c]; wr += c; spk_state["pos"] += c

                    # Auto-greeting in Egyptian Arabic as soon as Live Voice starts!
                    greet_txt = initial_prompt or (
                        "رحّب بالمستخدم باختصار ودِفء باللهجة المصرية كـ Pica AI، وقوله إنك دايماً جنبه عشان تساعده وتطمن عليه، "
                        "واسأله عامل إيه النهارده وتحس إنك محتاج أي مساعدة دلوقتي؟"
                    )
                    await session.send_realtime_input(text=greet_txt)

                    async def send_mic():
                        while not done_evt.is_set():
                            try: raw = await asyncio.wait_for(mic_q.get(), timeout=0.25)
                            except asyncio.TimeoutError: continue
                            try: await session.send_realtime_input(audio=types.Blob(data=resample_pcm16(raw, in_rate, cfg.AUDIO_IN_RATE), mime_type="audio/pcm;rate=16000"))
                            except Exception: break

                    async def send_prompts():
                        while not done_evt.is_set():
                            try: _, txt = await asyncio.wait_for(self.prompt_queue.get(), timeout=0.35)
                            except asyncio.TimeoutError: continue
                            try: await session.send_realtime_input(text=txt)
                            except Exception: break

                    async def recv_loop():
                        while not done_evt.is_set():
                            u_buf, a_buf = [], []
                            async for resp in session.receive():
                                sc = getattr(resp, "server_content", None)
                                if sc:
                                    if getattr(sc, "interrupted", False): flush_spk.set()
                                    it = getattr(sc, "input_transcription", None)
                                    if it and getattr(it, "text", None):
                                        t_s = it.text.strip(); u_buf.append(t_s); print(f"[YOU] {t_s}", flush=True)
                                        if self.web: await self.web.broadcast({"type": "transcript", "role": "user", "text": t_s, "timestamp": datetime.now().strftime("%H:%M:%S")})
                                    ot = getattr(sc, "output_transcription", None)
                                    if ot and getattr(ot, "text", None):
                                        t_s = ot.text.strip(); a_buf.append(t_s); print(f"[AI]  {t_s}", flush=True)
                                        if self.web: await self.web.broadcast({"type": "transcript", "role": "assistant", "text": t_s, "timestamp": datetime.now().strftime("%H:%M:%S")})
                                    mt = getattr(sc, "model_turn", None)
                                    if mt:
                                        for pt in mt.parts:
                                            inl = getattr(pt, "inline_data", None)
                                            if inl and getattr(inl, "data", None):
                                                ab = base64.b64decode(inl.data) if isinstance(inl.data, str) else inl.data
                                                ab = ab[: len(ab) - (len(ab) % 2)]
                                                if ab:
                                                    if out_rate != cfg.AUDIO_OUT_RATE: ab = resample_pcm16(ab, cfg.AUDIO_OUT_RATE, out_rate)
                                                    try: spk_q.put_nowait(np.frombuffer(ab, dtype="<i2").copy())
                                                    except queue.Full: pass
                                    if getattr(sc, "turn_complete", False):
                                        full_u = " ".join(u_buf).strip(); full_a = " ".join(a_buf).strip()
                                        if full_u: db.add_voice_log("user", full_u)
                                        if full_a: db.add_voice_log("assistant", full_a)
                                        self.broadcast_data_update()
                                        if full_u and matches_phrase_list(full_u, cfg.STOP_WORDS): self.sleep_requested = True
                                        if self.sleep_requested:
                                            tw = time.monotonic()
                                            while (not spk_q.empty() or spk_state["audio"] is not None) and (time.monotonic() - tw) < 4.5: await asyncio.sleep(0.15)
                                            done_evt.set()
                                        break
                                tc = getattr(resp, "tool_call", None)
                                if tc and getattr(tc, "function_calls", None):
                                    res_list = []
                                    for fc in tc.function_calls:
                                        fa = fc.args or {}
                                        try:
                                            if fc.name == "scan_camera_now":
                                                sc_res = await asyncio.to_thread(self.run_pi_vision_scan)
                                                rd = {"status": "ok", "verdict": (sc_res.get("meta") or {}).get("verdict"), "detected_object": (sc_res.get("meta") or {}).get("detected_object"), "report": sc_res["report"]}
                                            elif fc.name == "get_pica_sensor_status":
                                                rd = {"vitals": self.engine.get_snapshot(), "safety_stats": db.daily_safety_stats()}
                                            elif fc.name == "alert_family_telegram":
                                                reason = str(fa.get("reason") or "طلب مساعدة ودعم نفسي عبر المساعد الصوتي")
                                                ok = self.tg_bot.send_message(f"🆘 نداء دعم من {cfg.BRAND_NAME}:\n{reason}\n\n{self.engine.snapshot_text_ar()}", reply_markup=self.tg_bot.main_menu())
                                                rd = {"status": "sent" if ok else "telegram_not_configured"}
                                            elif fc.name == "send_telegram_report":
                                                rd = {"status": "sent", "file": (await asyncio.to_thread(self.tg_bot.send_excel_report)).name}
                                            elif fc.name == "recalibrate_sensors": rd = self.engine.request_calibration()
                                            elif fc.name == "simulate_state": rd = self.engine.start_simulation(fa.get("state", 1))
                                            elif fc.name == "stop_simulation": rd = self.engine.stop_simulation()
                                            elif fc.name == "enter_standby_sleep": self.sleep_requested = True; rd = {"status": "entering_standby"}
                                            else: rd = {"status": "unknown_tool"}
                                        except Exception as exc: rd = {"status": "error", "message": str(exc)}
                                        res_list.append(types.FunctionResponse(id=fc.id, name=fc.name, response=rd))
                                    await session.send_tool_response(function_responses=res_list)

                    in_s = out_s = None; tasks = [asyncio.create_task(send_prompts()), asyncio.create_task(recv_loop())]
                    try:
                        out_s = sd.OutputStream(device=out_id, samplerate=out_rate, channels=1, dtype="int16", blocksize=1024, callback=spk_cb); out_s.start()
                        in_s = sd.InputStream(device=in_id, samplerate=in_rate, channels=1, dtype="int16", blocksize=max(1, round(in_rate * 0.04)), callback=mic_cb); in_s.start()
                        self.engine.voice_stream_active = (not self.mic_muted); tasks.append(asyncio.create_task(send_mic()))
                        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        done_evt.set()
                        for t in pending: t.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                    finally:
                        self.engine.voice_stream_active = False
                        for s in (in_s, out_s):
                            if s:
                                try: s.stop(); s.close()
                                except Exception: pass
                    self.session_done_evt = None
                    try: client.close()
                    except Exception: pass
                    return
            except Exception as exc:
                print(f"[Pica Live warn] ({model_name}): {exc}", flush=True)
        try: client.close()
        except Exception: pass

    def _start_cli(self) -> None:
        def reader():
            while not self.stop_event.is_set():
                try: r, _, _ = select.select([sys.stdin], [], [], 0.3)
                except Exception: break
                if not r: continue
                line = sys.stdin.readline().strip()
                if not line: continue
                parts = line.split(maxsplit=1); v, arg = parts[0].lower(), (parts[1] if len(parts) > 1 else "")
                if v in ("quit", "exit"): self.loop.call_soon_threadsafe(self.stop_event.set); break
                elif v == "status": print(json.dumps(self.engine.get_snapshot(), indent=2), flush=True)
                elif v == "scan":
                    try: print(self.run_pi_vision_scan()["report"], flush=True)
                    except Exception as exc: print(f"[SCAN ERR] {exc}", flush=True)
                elif v == "report":
                    try: print("Sent:", self.tg_bot.send_excel_report(), flush=True)
                    except Exception as exc: print(f"[REPORT ERR] {exc}", flush=True)
                elif v == "sim": print(self.engine.start_simulation(arg or 4, 60).get("display_name"), flush=True)
                elif v == "stop": print(self.engine.stop_simulation(), flush=True)
                elif v == "cal": print(self.engine.request_calibration(), flush=True)
                elif v == "wake": self.request_voice_wake()
                elif v == "sleep": self.request_voice_sleep()
                elif v == "ask" and arg: self.send_web_prompt(arg)
        threading.Thread(target=reader, name="PicaCLI", daemon=True).start()

    async def run(self) -> None:
        print("=" * 76)
        print(f"  {cfg.BRAND_NAME} — {cfg.BRAND_SUBTITLE}")
        print(f"  Sensors: MPU(0x68) + MAX(0x57) + Ultrasonic(ECHO=13, TRIG=18) + Inductive Metal(AI/Opt)")
        print(f"  Voice Mode: {self.voice_mode.upper()} | Vision/Chat: {cfg.GEMINI_VISION_MODEL} | GitHub: {cfg.GITHUB_PAGES_URL}")
        print("=" * 76)
        self.loop = asyncio.get_running_loop(); self.prompt_queue = asyncio.Queue(maxsize=40)
        self.engine.on_event = self._on_engine_event
        self.engine.start()
        self.tg_bot.start()
        if self.web: self.web.start_http()
        if self.tunnel: self.tunnel.start()
        threading.Thread(target=self._coordinator_loop, name="PicaCoord", daemon=True).start()
        self._start_cli()
        bg = [asyncio.create_task(self._audio_monitor_loop()), asyncio.create_task(self._voice_orchestrator())]
        if self.web: bg.append(asyncio.create_task(self.web.run_ws_and_broadcaster(self.stop_event)))
        try: await self.stop_event.wait()
        finally:
            self.thread_stop.set()
            for t in bg: t.cancel()
            await asyncio.gather(*bg, return_exceptions=True)
            if self.tunnel: self.tunnel.stop()
            if self.web: self.web.stop_http()
            self.tg_bot.stop(); self.engine.stop()
            if self.lcd: self.lcd.close()


def main() -> None:
    p = argparse.ArgumentParser(description=f"{cfg.BRAND_NAME} — {cfg.BRAND_SUBTITLE}")
    p.add_argument("--voice-mode", choices=["live", "wake", "off"], default="live",
                   help="live=Always-on Gemini Live + auto-greeting (default), wake=Wake-word standby, off=Disabled")
    p.add_argument("--mic", default=cfg.MIC_DEVICE); p.add_argument("--speaker", default=cfg.SPEAKER_DEVICE)
    p.add_argument("--no-sensors", action="store_true"); p.add_argument("--no-web", action="store_true")
    p.add_argument("--no-tunnel", action="store_true"); p.add_argument("--no-git-push", action="store_true")
    p.add_argument("--http-port", type=int, default=cfg.HTTP_PORT); p.add_argument("--ws-port", type=int, default=cfg.WS_PORT)
    args = p.parse_args()
    app = PicaLiveApp(args)
    def _sig(s, f):
        if app.loop: app.loop.call_soon_threadsafe(app.stop_event.set)
    signal.signal(signal.SIGINT, _sig); signal.signal(signal.SIGTERM, _sig)
    asyncio.run(app.run())


if __name__ == "__main__":
    main()
