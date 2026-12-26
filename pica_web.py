#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pica AI — HTTP Dashboard, Real-Time WebSocket, Mobile/Pi Vision Verification, Text Chatbot & 8-Sheet Styled Excel Export."""
from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import mimetypes
import socket
import threading
from collections import deque
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pica_config as cfg
import pica_storage as db
from pica_core import ask_pica_text_chat

try:
    import websockets
except ImportError:
    websockets = None

try:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
except ImportError:
    openpyxl = None


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("8.8.8.8", 80)); ip = s.getsockname()[0]; s.close(); return ip
    except Exception:
        return "raspberrypi.local"


def _read_csv_matrix(path: Path) -> dict[str, Any]:
    if not path.exists(): return {"headers": [], "rows": []}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    return {"headers": rows[0], "rows": rows[1:]} if rows else {"headers": [], "rows": []}


def load_ai_reports_payload() -> dict[str, Any]:
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sp = cfg.REPORTS_DIR / "metrics_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    images, files = [], []
    for p in sorted(cfg.REPORTS_DIR.iterdir()):
        if not p.is_file() or p.suffix == ".zip": continue
        info = {"name": p.name, "size_kb": round(p.stat().st_size / 1024.0, 1), "url": f"/reports/{p.name}", "download_url": f"/reports/{p.name}?download=1", "ext": p.suffix.lower()}
        files.append(info)
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            images.append({**info, "title": p.stem.split("_", 1)[-1].replace("_", " ").title()})
    return {
        "summary": summary,
        "cm_8class": _read_csv_matrix(cfg.REPORTS_DIR / "confusion_matrix_8class.csv"),
        "cm_binary": _read_csv_matrix(cfg.REPORTS_DIR / "confusion_matrix_binary.csv"),
        "classification_report": _read_csv_matrix(cfg.REPORTS_DIR / "classification_report.csv"),
        "images": images, "files": files,
    }


def build_excel_bytes(app, day_str: str | None = None) -> tuple[str, bytes]:
    target_day = day_str or date.today().isoformat()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dash = db.get_dashboard_data()
    tel = db.get_telemetry_rows(target_day, limit=3000)
    reports = load_ai_reports_payload()
    snap = app.engine.get_snapshot()

    if openpyxl is None:
        buf = io.StringIO(); w = csv.writer(buf)
        w.writerow(["Timestamp", "State", "Confidence", "Latency_ms", "GyroRMS", "HPGyro", "DynAccel", "FreqHz", "BPM", "SpO2", "Ultrasonic_cm", "InductiveMetal", "PicaRiskPct"])
        for r in tel:
            w.writerow([r["created_at"], r["state_name"], r["confidence"], r["inference_ms"], r["gyro_rms_dps"], r["gyro_hp_rms_dps"], r["dyn_accel_rms_g"], r["dominant_freq_hz"], r["bpm"], r["spo2_pct"], r["ultrasonic_cm"], r["inductive_metal"], r["pica_risk_pct"]])
        return f"PicaAI_Report_{stamp}.csv", buf.getvalue().encode("utf-8-sig")

    wb = openpyxl.Workbook()
    hdr_fill = PatternFill(start_color="0B192C", end_color="0B192C", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True, size=11); title_font = Font(color="0B192C", bold=True, size=14)
    ok_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    warn_fill = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
    err_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    thin = Border(left=Side(style="thin", color="CBD5E1"), right=Side(style="thin", color="CBD5E1"), top=Side(style="thin", color="CBD5E1"), bottom=Side(style="thin", color="CBD5E1"))

    def style_hdr(ws, ri, cols):
        for ci, h in enumerate(cols, 1):
            c = ws.cell(row=ri, column=ci, value=h); c.fill = hdr_fill; c.font = hdr_font; c.border = thin; c.alignment = Alignment(horizontal="center", vertical="center")

    def auto_fit(ws):
        for col in ws.columns:
            ml = max((len(str(c.value or "")) for c in col), default=10)
            ws.column_dimensions[col[0].column_letter].width = min(max(ml + 4, 13), 52)

    ws1 = wb.active; ws1.title = "Executive_Summary"
    ws1["A1"] = f"{cfg.BRAND_NAME} — {cfg.BRAND_SUBTITLE}"; ws1["A1"].font = title_font
    ws1["A2"] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Report Day: {target_day} | Current State: {snap.get('state_name', 'CALM_SAFE_BASELINE')}"
    style_hdr(ws1, 4, ["Metric", "Value", "Notes"])
    rep_s = reports.get("summary") or {}; m8 = rep_s.get("metrics_8class") or {}; mb = rep_s.get("metrics_binary") or {}; st = dash["safety_stats"]
    for ri, row in enumerate([
        ("Dataset Size", f"{rep_s.get('total_dataset_rows', 300000):,} rows", f"Train: {rep_s.get('synthetic_train_rows', 240000):,} | Test: {rep_s.get('synthetic_test_rows', 60000):,}"),
        ("8-Class Model Accuracy", f"{float(m8.get('accuracy', 0))*100:.2f}%" if m8 else "N/A", f"Macro F1: {m8.get('macro_f1', 'N/A')} | ROC-AUC: {m8.get('macro_roc_auc', 'N/A')}"),
        ("Binary Accuracy (Safe vs Pica Alert)", f"{float(mb.get('accuracy', 0))*100:.2f}%" if mb else "N/A", f"Brier={mb.get('brier_score', 'N/A')}"),
        ("Edge Response Time (Fast-Forest)", f"{rep_s.get('fast_inference_ms', 'N/A')} ms/sample", f"Compiled Python bytecode (sklearn: {rep_s.get('sklearn_inference_ms', 'N/A')} ms)"),
        ("Today's Safety Score", f"{st['safety_score_pct']}%", f"Total Alerts: {st['total_incidents']} | High Risk: {st['high_risk_incidents']} | Resolved: {st['resolved_incidents']}"),
        ("Gemini Vision Pica Scans", len(dash["vision_scans"]), "Auto-triggered + Mobile/Laptop/Pi Camera scans"),
        ("Telemetry Samples Logged", len(tel), "MPU6050 + MAX30100/102 + Ultrasonic Pin13(GPIO27)/Pin18(GPIO24) + Inductive Metal"),
    ], 5):
        for ci, v in enumerate(row, 1): ws1.cell(row=ri, column=ci, value=v).border = thin
    auto_fit(ws1)

    ws2 = wb.create_sheet("Pica_Incidents_Log")
    style_hdr(ws2, 1, ["ID", "Timestamp", "AI State", "Severity", "Detected Object", "Vision Verdict", "BPM", "Ultrasonic cm", "Metal", "Action Taken", "Telegram", "Status"])
    for ri, inc in enumerate(dash["incidents"], 2):
        fill = ok_fill if inc["resolved"] else (err_fill if inc["severity"] in ("CRITICAL", "HIGH") else warn_fill)
        for ci, v in enumerate([inc["id"], inc["created_at"], inc["state_name"], inc["severity"], inc["detected_object"], inc["vision_verdict"], inc["bpm"], inc["ultrasonic_cm"], "ON" if inc["inductive_metal"] else "OFF", inc["action_taken"], "Sent" if inc["telegram_sent"] else "No", "Resolved" if inc["resolved"] else "Open"], 1):
            c = ws2.cell(row=ri, column=ci, value=v); c.border = thin; c.fill = fill
    auto_fit(ws2)

    ws3 = wb.create_sheet("Support_Strategies")
    style_hdr(ws3, 1, ["ID", "Title", "Trigger", "Safe Alternative", "Calming Script", "Caregiver Contact"])
    for ri, s in enumerate(dash["strategies"], 2):
        for ci, v in enumerate([s["id"], s["title"], s["trigger_type"], s["safe_alternative"], s["calming_script"], s["caregiver_contact"]], 1):
            ws3.cell(row=ri, column=ci, value=v).border = thin
    auto_fit(ws3)

    ws4 = wb.create_sheet("Live_Vitals_Telemetry")
    style_hdr(ws4, 1, ["Timestamp", "AI State", "Conf", "Latency ms", "Gyro RMS", "HP Gyro", "Dyn Accel g", "Freq Hz", "BPM", "SpO2 %", "Ultrasonic cm", "Inductive Metal", "Steadiness %", "Pica Risk %", "Source"])
    for ri, r in enumerate(tel, 2):
        for ci, v in enumerate([r["created_at"], r["state_name"], r["confidence"], r["inference_ms"], r["gyro_rms_dps"], r["gyro_hp_rms_dps"], r["dyn_accel_rms_g"], r["dominant_freq_hz"], r["bpm"], r["spo2_pct"], r["ultrasonic_cm"], r["inductive_metal"], r["hand_steadiness"], r["pica_risk_pct"], r["source"]], 1):
            ws4.cell(row=ri, column=ci, value=v).border = thin
    auto_fit(ws4)

    ws5 = wb.create_sheet("Vision_AI_Scans")
    style_hdr(ws5, 1, ["Scan ID", "Timestamp", "Source", "Verdict", "Detected Object", "Risk Level", "Image File", "Gemini Vision Report"])
    for ri, sc in enumerate(dash["vision_scans"], 2):
        mt = sc.get("meta") or {}
        for ci, v in enumerate([sc["id"], sc["created_at"], sc["source"], mt.get("verdict", ""), mt.get("detected_object", ""), mt.get("risk_level", ""), sc["filename"], sc["report"]], 1):
            ws5.cell(row=ri, column=ci, value=v).border = thin
    auto_fit(ws5)

    ws6 = wb.create_sheet("AI_Classification_Report")
    cr = reports.get("classification_report") or {}
    if cr.get("headers"):
        style_hdr(ws6, 1, cr["headers"])
        for ri, row in enumerate(cr["rows"], 2):
            for ci, v in enumerate(row, 1): ws6.cell(row=ri, column=ci, value=v).border = thin
    auto_fit(ws6)

    ws7 = wb.create_sheet("Confusion_Matrix_8Class")
    cm8 = reports.get("cm_8class") or {}
    if cm8.get("headers"):
        style_hdr(ws7, 1, cm8["headers"])
        for ri, row in enumerate(cm8["rows"], 2):
            for ci, v in enumerate(row, 1):
                val = int(v) if ci > 1 and str(v).isdigit() else v
                c = ws7.cell(row=ri, column=ci, value=val); c.border = thin
                if ci > 1 and (ci - 1) == (ri - 1): c.fill = ok_fill
    auto_fit(ws7)

    ws8 = wb.create_sheet("Voice_Support_Transcripts")
    style_hdr(ws8, 1, ["Timestamp", "Role", "Transcript"])
    for ri, m in enumerate(dash["voice_logs"], 2):
        for ci, v in enumerate([m["created_at"], m["role"], m["content"]], 1): ws8.cell(row=ri, column=ci, value=v).border = thin
    auto_fit(ws8)

    buf = io.BytesIO(); wb.save(buf)
    return f"PicaAI_Full_Report_{stamp}.xlsx", buf.getvalue()


class PicaWebPlatform:
    def __init__(self, app, http_port: int = cfg.HTTP_PORT, ws_port: int = cfg.WS_PORT):
        self.app = app; self.http_port = int(http_port); self.ws_port = int(ws_port)
        self.httpd = None; self.ws_clients: set[Any] = set(); self.telemetry_ring: deque[dict[str, Any]] = deque(maxlen=120)

    def broadcast_threadsafe(self, payload: dict[str, Any]) -> None:
        if self.app.loop and self.ws_clients:
            asyncio.run_coroutine_threadsafe(self.broadcast(payload), self.app.loop)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self.ws_clients: return
        raw = json.dumps(payload, ensure_ascii=False)
        await asyncio.gather(*(c.send(raw) for c in list(self.ws_clients)), return_exceptions=True)

    def get_full_state(self) -> dict[str, Any]:
        return {
            "brand": {"name": cfg.BRAND_NAME, "badge": cfg.BRAND_BADGE, "subtitle": cfg.BRAND_SUBTITLE},
            "telemetry": self.app.engine.get_snapshot(),
            "states": self.app.engine.list_states(),
            "voice": self.app.get_voice_status(),
            "data": db.get_dashboard_data(),
            "reports": load_ai_reports_payload(),
            "config": self.app.get_public_config(),
            "network": {
                "ip": get_lan_ip(), "http_port": self.http_port, "ws_port": self.ws_port,
                "public_url": self.app.tunnel.public_url if self.app.tunnel else "",
                "github_pages": cfg.GITHUB_PAGES_URL,
                "github_repo": cfg.GITHUB_REPO_URL,
            },
        }

    def execute_command(self, body: dict[str, Any]) -> dict[str, Any]:
        act = str(body.get("action") or "").lower(); eng = self.app.engine
        if act == "simulate":
            res = eng.start_simulation(body.get("state", 1), body.get("duration", 60))
            if res.get("ok"): self.broadcast_threadsafe({"type": "toast", "message": f"Simulation: {res['display_name']}"})
            return res
        if act == "stop_simulation":
            res = eng.stop_simulation(); self.broadcast_threadsafe({"type": "toast", "message": "Returned to live wearable sensors."}); return res
        if act == "calibrate": return eng.request_calibration()
        if act == "manual_eval": return eng.evaluate_manual_readings(body)
        if act == "manual_inject":
            res = eng.inject_manual_readings(body, body.get("duration", 60))
            self.broadcast_threadsafe({"type": "toast", "message": f"Injected live: {res['snapshot']['display_name']}"}); return res
        if act == "ask_voice":
            txt = str(body.get("text") or "").strip()
            if not txt: return {"ok": False, "error": "Empty message"}
            self.app.send_web_prompt(txt)
            # Also answer immediately via Gemini 3.5 Flash Lite text chat if live voice is not active
            if self.app.voice_status != "LIVE":
                if body.get("sync_reply"):
                    ans = ask_pica_text_chat(txt, self.app.engine.get_snapshot())
                    ts = datetime.now().strftime("%H:%M:%S")
                    db.add_voice_log("assistant", ans)
                    print(f"[AI]  {ans}", flush=True)
                    self.broadcast_threadsafe({"type": "transcript", "role": "assistant", "text": ans, "timestamp": ts})
                    self.app.broadcast_data_update()
                    return {"ok": True, "reply": ans, "timestamp": ts}
                def _reply():
                    ans = ask_pica_text_chat(txt, self.app.engine.get_snapshot())
                    ts = datetime.now().strftime("%H:%M:%S")
                    db.add_voice_log("assistant", ans)
                    print(f"[AI]  {ans}", flush=True)
                    self.broadcast_threadsafe({"type": "transcript", "role": "assistant", "text": ans, "timestamp": ts})
                    self.app.broadcast_data_update()
                threading.Thread(target=_reply, name="PicaChatReply", daemon=True).start()
            return {"ok": True, "message": "Sent to Pica AI."}
        if act == "wake_voice": self.app.request_voice_wake(); return {"ok": True, "message": "Connecting Pica AI Live Voice..."}
        if act == "sleep_voice": self.app.request_voice_sleep(); return {"ok": True, "message": "Pica AI Voice entered standby."}
        if act == "toggle_mute": muted = self.app.toggle_mic_mute(); return {"ok": True, "mic_muted": muted, "message": "Mic Muted" if muted else "Mic Active"}
        if act == "send_telegram_report":
            try: p = self.app.tg_bot.send_excel_report(); return {"ok": True, "message": f"Excel report sent to Telegram ({p.name})"}
            except Exception as exc: return {"ok": False, "error": str(exc)}
        if act == "test_telegram":
            if not self.app.tg_bot.enabled: return {"ok": False, "error": "Save Telegram Bot Token & Chat ID first."}
            ok = self.app.tg_bot.send_message(f"🧪 رسالة اختبار من {cfg.BRAND_NAME}:\nالاتصال شغال 100%!\n\n{self.app.engine.snapshot_text_ar()}", reply_markup=self.app.tg_bot.main_menu())
            return {"ok": ok, "message": "Test alert sent to Telegram!" if ok else "Failed to reach Telegram API."}
        if act == "resolve_incident":
            ok = db.resolve_incident(body.get("id", "")); self.app.broadcast_data_update()
            return {"ok": ok, "message": "Incident marked resolved." if ok else "No open incident found."}
        return {"ok": False, "error": f"Unknown action '{act}'"}

    def start_http(self) -> None:
        platform = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args): pass
            def _cors(self):
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
            def _send_json(self, obj: Any, code: int = 200):
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code); self._cors(); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            def do_OPTIONS(self): self.send_response(204); self._cors(); self.end_headers()
            def do_GET(self):
                parsed = urlparse(self.path); path = parsed.path; qs = parse_qs(parsed.query)
                if path in ("/", "/index.html", "/pica_index.html"):
                    idx = cfg.BASE_DIR / "pica_index.html"
                    if not idx.exists(): idx = cfg.BASE_DIR / "index.html"
                    if idx.exists():
                        data = idx.read_bytes(); self.send_response(200); self._cors(); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
                    else: self._send_json({"error": "pica_index.html not found"}, 404)
                    return
                if path == "/live_url.json":
                    if cfg.LIVE_URL_JSON_PATH.exists():
                        data = cfg.LIVE_URL_JSON_PATH.read_bytes(); self.send_response(200); self._cors(); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
                    else: self._send_json({"public_url": platform.app.tunnel.public_url if platform.app.tunnel else ""})
                    return
                if path == "/api/state": self._send_json(platform.get_full_state()); return
                if path == "/api/reports": self._send_json(load_ai_reports_payload()); return
                if path == "/api/pica": self._send_json(db.get_dashboard_data()); return
                if path == "/api/export/excel":
                    fname, data = build_excel_bytes(platform.app)
                    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" if fname.endswith(".xlsx") else "text/csv"
                    self.send_response(200); self._cors(); self.send_header("Content-Type", mime); self.send_header("Content-Disposition", f'attachment; filename="{fname}"'); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data); return
                if path.startswith("/reports/"):
                    fp = (cfg.REPORTS_DIR / Path(path.split("/reports/", 1)[1]).name).resolve()
                    if not fp.exists() or not fp.is_file() or fp.parent != cfg.REPORTS_DIR.resolve(): self._send_json({"error": "Report not found"}, 404); return
                    data = fp.read_bytes(); self.send_response(200); self._cors(); self.send_header("Content-Type", mimetypes.guess_type(fp.name)[0] or "application/octet-stream")
                    if qs.get("download") == ["1"]: self.send_header("Content-Disposition", f'attachment; filename="{fp.name}"')
                    self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data); return
                if path.startswith("/captures/"):
                    fp = (cfg.CAPTURES_DIR / Path(path.split("/captures/", 1)[1]).name).resolve()
                    if not fp.exists() or not fp.is_file() or fp.parent != cfg.CAPTURES_DIR.resolve(): self._send_json({"error": "Capture not found"}, 404); return
                    data = fp.read_bytes(); self.send_response(200); self._cors(); self.send_header("Content-Type", mimetypes.guess_type(fp.name)[0] or "image/jpeg"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data); return
                self._send_json({"error": "Not found"}, 404)

            def do_POST(self):
                parsed = urlparse(self.path); ln = int(self.headers.get("Content-Length", "0") or 0)
                try: body = json.loads((self.rfile.read(min(ln, 20 * 1024 * 1024)) if ln > 0 else b"{}").decode("utf-8"))
                except Exception as exc: self._send_json({"ok": False, "error": str(exc)}, 400); return
                if parsed.path == "/api/command": self._send_json(platform.execute_command(body)); return
                if parsed.path == "/api/config":
                    updated = platform.app.update_config(body)
                    platform.broadcast_threadsafe({"type": "config_updated", "config": updated})
                    self._send_json({"ok": True, "config": updated}); return
                if parsed.path == "/api/strategies":
                    op = str(body.get("op") or "add").lower()
                    try:
                        if op == "add":
                            added = db.add_strategy(body.get("title", ""), body.get("trigger_type", "General"), body.get("safe_alternative", ""), body.get("calming_script", ""), body.get("caregiver_contact", ""))
                            platform.app.broadcast_data_update(); self._send_json({"ok": True, "strategy": added}); return
                        if op == "delete":
                            ok = db.remove_strategy(body.get("id", "")); platform.app.broadcast_data_update(); self._send_json({"ok": ok}); return
                    except Exception as exc: self._send_json({"ok": False, "error": str(exc)}, 400); return
                if parsed.path == "/api/vision/pi-capture":
                    try: self._send_json({"ok": True, "scan": platform.app.run_pi_vision_scan()}); return
                    except Exception as exc: self._send_json({"ok": False, "error": str(exc)}, 500); return
                if parsed.path == "/api/vision/upload":
                    try:
                        b64 = str(body.get("data_base64") or "")
                        if "," in b64 and b64.startswith("data:"): b64 = b64.split(",", 1)[1]
                        self._send_json({"ok": True, "scan": platform.app.run_uploaded_vision_scan(base64.b64decode(b64), str(body.get("filename") or "pica_cam.jpg"), source=str(body.get("source") or "mobile_camera"))}); return
                    except Exception as exc: self._send_json({"ok": False, "error": str(exc)}, 500); return
                self._send_json({"error": "Not found"}, 404)

        self.httpd = ThreadingHTTPServer(("0.0.0.0", self.http_port), Handler)
        threading.Thread(target=self.httpd.serve_forever, name="PicaHTTP", daemon=True).start()
        print(f"[WEB]    Local Dashboard ready  : http://{get_lan_ip()}:{self.http_port}/ (and http://localhost:{self.http_port}/)", flush=True)

    async def _ws_handler(self, websocket) -> None:
        self.ws_clients.add(websocket)
        try:
            await websocket.send(json.dumps({"type": "init", "payload": self.get_full_state()}, ensure_ascii=False))
            async for raw in websocket:
                try: cmd = json.loads(raw)
                except Exception: continue
                await websocket.send(json.dumps({"type": "command_result", "result": self.execute_command(cmd)}, ensure_ascii=False))
        except Exception: pass
        finally: self.ws_clients.discard(websocket)

    async def run_ws_and_broadcaster(self, stop_event: asyncio.Event) -> None:
        async def broadcaster():
            tick = 0
            while not stop_event.is_set():
                await asyncio.sleep(0.5); tick += 1
                snap = self.app.engine.get_snapshot()
                if not snap: continue
                self.telemetry_ring.append(snap)
                if tick % 10 == 0:
                    try: db.log_telemetry(snap, source="MANUAL" if snap.get("manual_active") else ("SIMULATION" if snap.get("simulation_active") else "LIVE"))
                    except Exception: pass
                if self.ws_clients:
                    await self.broadcast({"type": "telemetry", "data": snap, "voice": self.app.get_voice_status()})

        bc_task = asyncio.create_task(broadcaster())
        try:
            if websockets is not None:
                print(f"[WS]     Live WebSocket active  : ws://0.0.0.0:{self.ws_port}", flush=True)
                async with websockets.serve(self._ws_handler, "0.0.0.0", self.ws_port, ping_interval=20, ping_timeout=20):
                    await stop_event.wait()
            else: await stop_event.wait()
        finally:
            bc_task.cancel(); await asyncio.gather(bc_task, return_exceptions=True)

    def stop_http(self) -> None:
        if self.httpd is not None:
            try: self.httpd.shutdown(); self.httpd.server_close()
            except Exception: pass
