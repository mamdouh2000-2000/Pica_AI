#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pica AI — Unified SQLite Storage (WAL mode, Telemetry, Vision Scans, Pica Interventions, Support Notes & Voice Logs)."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator

import pica_config as cfg

DB_LOCK = threading.RLock()
_DB_INITIALIZED = False


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def today_str() -> str:
    return date.today().isoformat()


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or cfg.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=25, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 25000")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    with DB_LOCK:
        conn = connect(db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()


def init_db(db_path: Path | None = None, force: bool = False) -> None:
    global _DB_INITIALIZED
    if _DB_INITIALIZED and not force and db_path is None:
        return
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS pica_incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                state_id INTEGER NOT NULL DEFAULT 0,
                state_name TEXT NOT NULL,
                severity TEXT NOT NULL DEFAULT 'ADVISORY',
                detected_object TEXT NOT NULL DEFAULT '',
                vision_verdict TEXT NOT NULL DEFAULT '',
                bpm REAL,
                ultrasonic_cm REAL,
                inductive_metal INTEGER NOT NULL DEFAULT 0,
                action_taken TEXT NOT NULL DEFAULT '',
                telegram_sent INTEGER NOT NULL DEFAULT 0,
                resolved INTEGER NOT NULL DEFAULT 0,
                notes TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_pica_inc_created ON pica_incidents(created_at);

            CREATE TABLE IF NOT EXISTS support_strategies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                title TEXT NOT NULL,
                trigger_type TEXT NOT NULL DEFAULT 'General',
                safe_alternative TEXT NOT NULL DEFAULT '',
                calming_script TEXT NOT NULL DEFAULT '',
                caregiver_contact TEXT NOT NULL DEFAULT '',
                active INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS pica_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                state_id INTEGER NOT NULL DEFAULT 0,
                state_name TEXT NOT NULL DEFAULT 'CALM_SAFE_BASELINE',
                confidence REAL NOT NULL DEFAULT 0,
                inference_ms REAL NOT NULL DEFAULT 0,
                gyro_rms_dps REAL NOT NULL DEFAULT 0,
                gyro_hp_rms_dps REAL NOT NULL DEFAULT 0,
                dyn_accel_rms_g REAL NOT NULL DEFAULT 0,
                dominant_freq_hz REAL NOT NULL DEFAULT 0,
                tremor_band_ratio REAL NOT NULL DEFAULT 0,
                board_temp_c REAL,
                bpm REAL,
                spo2_pct REAL,
                ultrasonic_cm REAL,
                inductive_metal INTEGER NOT NULL DEFAULT 0,
                ir_raw INTEGER NOT NULL DEFAULT 0,
                red_raw INTEGER NOT NULL DEFAULT 0,
                hand_steadiness REAL NOT NULL DEFAULT 100,
                pica_risk_pct REAL NOT NULL DEFAULT 0,
                source TEXT NOT NULL DEFAULT 'LIVE'
            );
            CREATE INDEX IF NOT EXISTS idx_pica_tel_created ON pica_telemetry(created_at);

            CREATE TABLE IF NOT EXISTS pica_vision_scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'pi_camera',
                filename TEXT NOT NULL DEFAULT '',
                image_path TEXT NOT NULL DEFAULT '',
                report TEXT NOT NULL DEFAULT '',
                meta_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS pica_voice_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pica_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                event_type TEXT NOT NULL,
                message TEXT NOT NULL
            );
            """
        )
        # Seed default evidence-based coping/support strategies if empty
        cnt = conn.execute("SELECT COUNT(*) FROM support_strategies").fetchone()[0]
        if cnt == 0:
            stamp = now_iso()
            defaults = [
                ("4-7-8 Calming Breathing", "Anxiety / High Heart Rate", "Cold glass of water + stress ball",
                 "خد نفس عميق بهدوء 4 ثواني، احبسه 4 ثواني، وطلّعه ببطء. إحنا معاك والوضع هيعدي بأمان.", "Family Caregiver"),
                ("Safe Crunchy Replacement", "Metal / Hard Object Craving", "Chilled carrot sticks, ice cubes, or sugar-free gum",
                 "جرب تمضغ بديل آمن دلوقتي زي قطعة جزر باردة أو لبان، وسيب أي جسم معدني من إيدك فوراً.", "Family Caregiver"),
                ("5-4-3-2-1 Grounding Exercise", "Hand-to-Mouth Compulsion", "Fidget cube / textured silicone ring",
                 "بص حواليك وعدّ 5 حاجات شايفها و3 أصوات سامعها.. إيدك في أمان ومش محتاج تأذي نفسك أبداً.", "Care Team / Psychologist"),
            ]
            conn.executemany(
                "INSERT INTO support_strategies(created_at, title, trigger_type, safe_alternative, calming_script, caregiver_contact, active) VALUES(?,?,?,?,?,?,1)",
                [(stamp, *d) for d in defaults],
            )
    if db_path is None:
        _DB_INITIALIZED = True


def add_incident(
    state_id: int,
    state_name: str,
    severity: str,
    detected_object: str = "",
    vision_verdict: str = "",
    bpm: float | None = None,
    ultrasonic_cm: float | None = None,
    inductive_metal: int = 0,
    action_taken: str = "",
    telegram_sent: bool = False,
    notes: str = "",
) -> dict[str, Any]:
    stamp = now_iso()
    with db_session() as conn:
        cur = conn.execute(
            """INSERT INTO pica_incidents(
                created_at, state_id, state_name, severity, detected_object, vision_verdict,
                bpm, ultrasonic_cm, inductive_metal, action_taken, telegram_sent, resolved, notes
               ) VALUES(?,?,?,?,?,?,?,?,?,?,?,0,?)""",
            (
                stamp, int(state_id), str(state_name), str(severity), str(detected_object)[:200],
                str(vision_verdict)[:80], bpm, ultrasonic_cm, int(bool(inductive_metal)),
                str(action_taken)[:400], int(bool(telegram_sent)), str(notes)[:800],
            ),
        )
        iid = int(cur.lastrowid)
    return {"id": iid, "created_at": stamp, "state_name": state_name, "severity": severity, "detected_object": detected_object, "vision_verdict": vision_verdict, "resolved": False}


def resolve_incident(inc_id: int | str = "", note: str = "") -> bool:
    with db_session() as conn:
        if str(inc_id).strip().isdigit():
            cur = conn.execute("UPDATE pica_incidents SET resolved=1, notes=CASE WHEN ?!='' THEN ? ELSE notes END WHERE id=?", (note, note, int(inc_id)))
            return cur.rowcount > 0
        row = conn.execute("SELECT id FROM pica_incidents WHERE resolved=0 ORDER BY id DESC LIMIT 1").fetchone()
        if row:
            conn.execute("UPDATE pica_incidents SET resolved=1 WHERE id=?", (row["id"],))
            return True
    return False


def list_incidents(limit: int = 50) -> list[dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute("SELECT * FROM pica_incidents ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    return [dict(r) for r in rows]


def add_strategy(title: str, trigger_type: str = "General", safe_alternative: str = "", calming_script: str = "", caregiver_contact: str = "") -> dict[str, Any]:
    t = str(title or "").strip()
    if not t:
        raise ValueError("Strategy title cannot be empty.")
    stamp = now_iso()
    with db_session() as conn:
        cur = conn.execute(
            "INSERT INTO support_strategies(created_at, title, trigger_type, safe_alternative, calming_script, caregiver_contact, active) VALUES(?,?,?,?,?,?,1)",
            (stamp, t[:160], str(trigger_type or "General")[:120], str(safe_alternative or "")[:300], str(calming_script or "")[:800], str(caregiver_contact or "")[:160]),
        )
        sid = int(cur.lastrowid)
    return {"id": sid, "created_at": stamp, "title": t, "trigger_type": trigger_type, "safe_alternative": safe_alternative, "calming_script": calming_script, "caregiver_contact": caregiver_contact, "active": True}


def remove_strategy(sid: int | str) -> bool:
    if not str(sid).strip().isdigit():
        return False
    with db_session() as conn:
        cur = conn.execute("UPDATE support_strategies SET active=0 WHERE id=?", (int(sid),))
        return cur.rowcount > 0


def list_strategies(active_only: bool = True) -> list[dict[str, Any]]:
    q = "SELECT * FROM support_strategies" + (" WHERE active=1" if active_only else "") + " ORDER BY id ASC"
    with db_session() as conn:
        rows = conn.execute(q).fetchall()
    return [dict(r) for r in rows]


def daily_safety_stats(day_str: str | None = None) -> dict[str, Any]:
    target = day_str or today_str()
    with db_session() as conn:
        incs = [dict(r) for r in conn.execute("SELECT * FROM pica_incidents WHERE created_at LIKE ? ORDER BY id DESC", (f"{target}%",)).fetchall()]
        scans = conn.execute("SELECT COUNT(*) FROM pica_vision_scans WHERE created_at LIKE ?", (f"{target}%",)).fetchone()[0]
    total = len(incs)
    high = sum(1 for x in incs if str(x["severity"]).upper() in ("CRITICAL", "HIGH"))
    resolved = sum(1 for x in incs if x["resolved"])
    safety_score = round(max(0.0, 100.0 - high * 12.0 - max(0, total - high) * 4.0 + resolved * 3.0), 1)
    return {
        "day": target,
        "total_incidents": total,
        "high_risk_incidents": high,
        "resolved_incidents": resolved,
        "open_incidents": max(0, total - resolved),
        "vision_scans_today": int(scans),
        "safety_score_pct": min(100.0, safety_score),
    }


def incidents_summary_text() -> str:
    st = daily_safety_stats()
    incs = list_incidents(8)
    lines = [
        f"🛡️ ملخص الأمان اليومي (Pica AI — {st['day']}):",
        f"• مؤشر الأمان: {st['safety_score_pct']}% | إجمالي التنبيهات: {st['total_incidents']} (حرج: {st['high_risk_incidents']} | تم احتواؤها: {st['resolved_incidents']})",
        f"• فحوصات الكاميرا اليوم: {st['vision_scans_today']}",
    ]
    if incs:
        lines.append("\n📋 آخر الحالات المسجلة:")
        for x in incs[:5]:
            icon = "✅" if x["resolved"] else ("🚨" if x["severity"] in ("CRITICAL", "HIGH") else "⚠️")
            obj = f" [{x['detected_object']}]" if x.get("detected_object") else ""
            lines.append(f"{icon} {str(x['created_at'])[11:16]} — {x['state_name']}{obj} ({x['severity']})")
    else:
        lines.append("\n✅ لا توجد حوادث خطر مسجلة اليوم.")
    return "\n".join(lines)


def log_telemetry(snap: dict[str, Any], source: str = "LIVE") -> None:
    with db_session() as conn:
        conn.execute(
            """INSERT INTO pica_telemetry(
                created_at, state_id, state_name, confidence, inference_ms,
                gyro_rms_dps, gyro_hp_rms_dps, dyn_accel_rms_g, dominant_freq_hz,
                tremor_band_ratio, board_temp_c, bpm, spo2_pct, ultrasonic_cm, inductive_metal,
                ir_raw, red_raw, hand_steadiness, pica_risk_pct, source
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                snap.get("timestamp") or now_iso(), int(snap.get("state_id") or 0),
                str(snap.get("state_name") or "CALM_SAFE_BASELINE"), float(snap.get("confidence") or 0.0),
                float(snap.get("inference_ms") or 0.0), float(snap.get("gyro_rms_dps") or 0.0),
                float(snap.get("gyro_hp_rms_dps") or 0.0), float(snap.get("dyn_accel_rms_g") or 0.0),
                float(snap.get("dominant_freq_hz") or 0.0), float(snap.get("tremor_band_ratio") or 0.0),
                snap.get("board_temp_c"), snap.get("bpm_display"), snap.get("spo2_display"),
                snap.get("ultrasonic_display"), int(bool(snap.get("inductive_metal"))),
                int(snap.get("live_ir") or 0), int(snap.get("live_red") or 0),
                float(snap.get("hand_steadiness") or 100.0), float(snap.get("pica_risk_pct") or 0.0), source,
            ),
        )


def get_telemetry_rows(day_str: str | None = None, limit: int = 3000) -> list[dict[str, Any]]:
    prefix = day_str or today_str()
    with db_session() as conn:
        rows = conn.execute("SELECT * FROM pica_telemetry WHERE created_at LIKE ? ORDER BY id ASC LIMIT ?", (f"{prefix}%", int(limit))).fetchall()
        if not rows:
            rows = conn.execute("SELECT * FROM pica_telemetry ORDER BY id DESC LIMIT ?", (min(int(limit), 1000),)).fetchall()
            return [dict(r) for r in reversed(rows)]
    return [dict(r) for r in rows]


def add_vision_scan(source: str, image_path: Path, report: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    stamp = now_iso()
    fname = image_path.name
    meta_dict = meta or {}
    with db_session() as conn:
        cur = conn.execute(
            "INSERT INTO pica_vision_scans(created_at, source, filename, image_path, report, meta_json) VALUES(?,?,?,?,?,?)",
            (stamp, source, fname, str(image_path), report, json.dumps(meta_dict, ensure_ascii=False)),
        )
        sid = int(cur.lastrowid)
    return {"id": sid, "created_at": stamp, "source": source, "filename": fname, "image_url": f"/captures/{fname}", "report": report, "meta": meta_dict}


def list_vision_scans(limit: int = 25) -> list[dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute("SELECT id, created_at, source, filename, image_path, report, meta_json FROM pica_vision_scans ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    out = []
    for r in rows:
        try: m = json.loads(r["meta_json"] or "{}")
        except Exception: m = {}
        out.append({"id": int(r["id"]), "created_at": str(r["created_at"]), "source": str(r["source"]), "filename": str(r["filename"]), "image_url": f"/captures/{r['filename']}" if r["filename"] else "", "report": str(r["report"]), "meta": m})
    return out


def add_voice_log(role: str, content: str) -> None:
    text = str(content or "").strip()
    if not text:
        return
    with db_session() as conn:
        conn.execute("INSERT INTO pica_voice_logs(created_at, role, content) VALUES(?,?,?)", (now_iso(), role, text[:3000]))


def list_voice_logs(limit: int = 80) -> list[dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute("SELECT id, created_at, role, content FROM pica_voice_logs ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    return [dict(r) for r in reversed(rows)]


def log_event(event_type: str, message: str) -> None:
    with db_session() as conn:
        conn.execute("INSERT INTO pica_events(created_at, event_type, message) VALUES(?,?,?)", (now_iso(), str(event_type)[:60], str(message)[:2000]))


def list_events(limit: int = 80) -> list[dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute("SELECT id, created_at, event_type, message FROM pica_events ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    return [dict(r) for r in rows]


def get_dashboard_data() -> dict[str, Any]:
    init_db()
    return {
        "incidents": list_incidents(40),
        "strategies": list_strategies(active_only=True),
        "safety_stats": daily_safety_stats(),
        "vision_scans": list_vision_scans(20),
        "voice_logs": list_voice_logs(60),
        "events": list_events(50),
    }
