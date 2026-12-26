#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pica AI — 8-State Multimodal Dataset Generator (300,000 Rows Default).

Features (9):
  gyro_rms_dps, gyro_hp_rms_dps, dyn_accel_rms_g, dominant_freq_hz,
  tremor_band_ratio, bpm, spo2_pct, ultrasonic_cm, inductive_metal

Default: 37,500 rows x 8 states = 300,000 synthetic rows covering:
  0: CALM_SAFE_BASELINE         (Normal safe state)
  1: NORMAL_MEAL_UTENSIL_CHECK  (Close metal utensil + calm pulse/motion -> confirm eating meal)
  2: STRESS_ANXIETY_SPIKE       (High BPM / psychological stress without close object -> calm support)
  3: HAND_TO_MOUTH_SUSPICION    (Close distance + Metal OFF + elevated BPM -> plastic/non-food camera check)
  4: METAL_INGESTION_HIGH_RISK  (Close distance + Metal ON + high BPM + agitation -> urgent Pica alert)
  5: DEVICE_REMOVAL_AGITATION   (Violent MPU shake/pull + high BPM -> prevent device removal)
  6: COMPULSIVE_TREMOR_DISTRESS (4-12 Hz tremor + elevated BPM + low SpO2 -> distress support)
  7: CRITICAL_PICA_EMERGENCY    (Close metal + severe agitation + critical BPM + low SpO2 -> full SOS)
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import pica_config as cfg

HEADERS = [
    "timestamp", "data_source", "state_id", "state_name", "label",
    "alert_level", "tone",
    "gyro_rms_dps", "gyro_hp_rms_dps", "dyn_accel_rms_g",
    "dominant_freq_hz", "tremor_band_ratio", "bpm", "spo2_pct",
    "ultrasonic_cm", "inductive_metal",
]

# Tuple: (id, state_name, binary_label, alert_lvl, tone,
#         gyro_rms, hp_rms, dyn_acc, dom_freq, tremor_ratio,
#         bpm, spo2, ultrasonic_cm, metal_prob, display_name, advice)
STATES = [
    (
        0, "CALM_SAFE_BASELINE", 0, 0, "calm",
        (0.10, 4.50), (0.05, 1.80), (0.002, 0.040), (0.20, 3.60), (0.05, 0.34),
        (60.0, 92.0), (96.0, 99.8), (28.0, 95.0), 0.02,
        "Calm & Safe Baseline",
        "Steady posture, safe hand-to-mouth distance, no metal detected, and balanced resting heart rate.",
    ),
    (
        1, "NORMAL_MEAL_UTENSIL_CHECK", 0, 1, "check",
        (4.0, 22.0), (0.8, 3.8), (0.035, 0.16), (0.40, 2.20), (0.05, 0.28),
        (64.0, 94.0), (95.8, 99.8), (4.5, 16.5), 0.96,
        "Meal / Spoon Verification",
        "Close proximity and metal signature with calm pulse and smooth motion. Verify via camera & ask gently if eating a normal meal.",
    ),
    (
        2, "STRESS_ANXIETY_SPIKE", 1, 1, "advisory",
        (1.0, 14.0), (0.4, 4.5), (0.010, 0.095), (0.40, 3.50), (0.10, 0.38),
        (106.0, 142.0), (94.8, 99.4), (24.0, 88.0), 0.03,
        "Stress & Anxiety Pulse Spike",
        "Heart rate is elevated while hands remain at a safe distance. Start gentle psychological check-in and breathing guidance.",
    ),
    (
        3, "HAND_TO_MOUTH_SUSPICION", 1, 2, "warning",
        (8.0, 34.0), (2.2, 10.5), (0.06, 0.26), (1.20, 5.20), (0.20, 0.52),
        (98.0, 134.0), (94.2, 99.2), (2.0, 11.5), 0.02,
        "Non-Metal Hand-to-Mouth Suspicion",
        "Very close hand-to-mouth proximity with elevated pulse (Metal OFF — possible plastic, paper, or non-food object). Capture photo immediately for Gemini Vision.",
    ),
    (
        4, "METAL_INGESTION_HIGH_RISK", 1, 3, "urgent",
        (12.0, 44.0), (5.0, 19.0), (0.09, 0.34), (2.20, 7.60), (0.34, 0.72),
        (112.0, 156.0), (93.5, 98.8), (1.8, 10.5), 0.97,
        "High-Risk Metal Ingestion Alert",
        "CRITICAL PICA RISK: Close ultrasonic proximity + Inductive Metal active + elevated stress heart rate! Capture camera photo, unmute voice support, and alert family on Telegram.",
    ),
    (
        5, "DEVICE_REMOVAL_AGITATION", 1, 3, "urgent",
        (46.0, 115.0), (16.0, 46.0), (0.32, 0.85), (1.40, 5.40), (0.18, 0.48),
        (114.0, 160.0), (93.8, 99.0), (16.0, 65.0), 0.08,
        "Device Removal / Agitation Attempt",
        "Intense pulling/shaking motion on MPU paired with high pulse suggesting an attempt to remove the wearable. Reassure calmly by voice and notify caregiver on Telegram.",
    ),
    (
        6, "COMPULSIVE_TREMOR_DISTRESS", 1, 2, "urgent",
        (15.0, 52.0), (10.5, 34.0), (0.10, 0.36), (4.20, 11.80), (0.58, 0.95),
        (98.0, 138.0), (86.5, 92.6), (14.0, 55.0), 0.06,
        "Compulsive Tremor & Low SpO2 Distress",
        "Sustained rapid 4-12 Hz tremor with elevated pulse and dipped optical SpO2 estimate. Guide slow breathing, keep hands relaxed, and alert family.",
    ),
    (
        7, "CRITICAL_PICA_EMERGENCY", 1, 3, "critical",
        (42.0, 118.0), (26.0, 72.0), (0.30, 0.88), (4.40, 12.40), (0.62, 0.98),
        (134.0, 178.0), (85.8, 92.4), (1.5, 9.5), 0.95,
        "Critical Pica Emergency SOS",
        "MAXIMUM RISK: Close metal proximity + violent agitation + critical pulse & low SpO2. Immediate camera capture, live voice intervention, and emergency Telegram SOS!",
    ),
]


def draw_vec(rng: np.random.Generator, lo: float, hi: float, abs_lo: float, abs_hi: float, n: int) -> np.ndarray:
    u = rng.uniform(lo, hi, size=n)
    g = rng.normal(0.5 * (lo + hi), max(0.005, 0.30 * (hi - lo)), size=n)
    mask = rng.random(size=n) < 0.87
    val = np.where(mask, u, g)
    return np.clip(val, abs_lo, abs_hi)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pica AI 8-State 300,000-Row Dataset Builder")
    ap.add_argument("--per-class", type=int, default=37500, help="Synthetic rows per state (37,500 x 8 = 300,000 rows)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    meta = {
        str(s[0]): {
            "state_id": s[0],
            "state_name": s[1],
            "binary_label": s[2],
            "alert_level": s[3],
            "tone": s[4],
            "gyro_rms_range": list(s[5]),
            "gyro_hp_rms_range": list(s[6]),
            "dyn_accel_range": list(s[7]),
            "dominant_freq_range": list(s[8]),
            "tremor_ratio_range": list(s[9]),
            "bpm_range": list(s[10]),
            "spo2_range": list(s[11]),
            "ultrasonic_cm_range": list(s[12]),
            "metal_prob": s[13],
            "display_name": s[14],
            "advice": s[15],
        }
        for s in STATES
    }
    cfg.META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    cal = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "normal_windows": 0,
        "gyro_rms_base": 0.65,
        "gyro_hp_base": 0.30,
        "dyn_accel_base": 0.010,
        "bpm_base": 76.0,
        "spo2_base": 98.0,
        "ultrasonic_base_cm": cfg.ULTRASONIC_DEFAULT_CM,
        "inductive_metal_default": 0,
    }
    cfg.CAL_PATH.write_text(json.dumps(cal, indent=2), encoding="utf-8")

    n = int(args.per_class)
    counts: dict[str, int] = {}
    t0 = datetime(2026, 12, 26, 0, 0, 0)
    tick = 0

    with cfg.DATASET_CSV_PATH.open("w", encoding="utf-8", newline="", buffering=2 * 1024 * 1024) as f:
        w = csv.writer(f)
        w.writerow(HEADERS)

        # Include any explicitly collected real rows first
        if cfg.REAL_CSV_PATH.exists():
            n_col = 0
            with cfg.REAL_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as rf:
                for r in csv.DictReader(rf):
                    try:
                        sid = int(r["state_id"])
                        info = meta[str(sid)]
                        w.writerow([
                            r.get("timestamp", ""), "real", sid, info["state_name"],
                            info["binary_label"], info["alert_level"], info["tone"],
                            r["gyro_rms_dps"], r["gyro_hp_rms_dps"], r["dyn_accel_rms_g"],
                            r["dominant_freq_hz"], r["tremor_band_ratio"],
                            r.get("bpm") or 76.0, r.get("spo2_pct") or 98.0,
                            r.get("ultrasonic_cm") or 48.0, r.get("inductive_metal") or 0,
                        ])
                        n_col += 1
                    except Exception:
                        continue
            if n_col:
                counts["REAL_COLLECTED"] = n_col

        for s in STATES:
            sid, sname, lbl, alvl, tone, g_r, hp_r, a_r, f_r, tr_r, b_r, sp_r, us_r, m_p, _, _ = s
            g_rms = np.round(draw_vec(rng, g_r[0], g_r[1], 0.05, 130.0, n), 3)
            hp_rms = np.round(draw_vec(rng, hp_r[0], hp_r[1], 0.03, 95.0, n), 3)
            hp_rms = np.where(hp_rms > g_rms, np.round(g_rms * rng.uniform(0.55, 0.92, size=n), 3), hp_rms)
            a_rms = np.round(draw_vec(rng, a_r[0], a_r[1], 0.001, 0.95, n), 4)
            freq = np.round(draw_vec(rng, f_r[0], f_r[1], 0.15, 15.0, n), 2)
            t_rat = np.round(draw_vec(rng, tr_r[0], tr_r[1], 0.01, 0.99, n), 3)
            bpm = np.round(draw_vec(rng, b_r[0], b_r[1], 45.0, 185.0, n), 1)
            spo2 = np.round(draw_vec(rng, sp_r[0], sp_r[1], 84.0, 100.0, n), 1)
            us_cm = np.round(draw_vec(rng, us_r[0], us_r[1], 1.0, 120.0, n), 2)
            metal = (rng.random(size=n) < m_p).astype(int)

            # Write fast in chunks
            rows = [
                [
                    (t0 + timedelta(milliseconds=(tick + i) * 200)).isoformat(timespec="milliseconds"),
                    "synthetic", sid, sname, lbl, alvl, tone,
                    float(g_rms[i]), float(hp_rms[i]), float(a_rms[i]),
                    float(freq[i]), float(t_rat[i]), float(bpm[i]), float(spo2[i]),
                    float(us_cm[i]), int(metal[i]),
                ]
                for i in range(n)
            ]
            w.writerows(rows)
            tick += n
            counts[sname] = n

    size_mb = cfg.DATASET_CSV_PATH.stat().st_size / (1024 * 1024)
    print(f"[OK] Saved dataset : {cfg.DATASET_CSV_PATH} ({size_mb:.1f} MB)")
    print(f"[OK] Saved metadata: {cfg.META_PATH}")
    print(f"[OK] Saved calib   : {cfg.CAL_PATH}")
    print(f"Total rows: {sum(counts.values()):,} | Breakdown: {counts}")


if __name__ == "__main__":
    main()
