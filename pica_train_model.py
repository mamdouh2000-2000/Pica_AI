#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pica AI — 8-State 300,000-Row RandomForest Trainer, Fast-Forest Compiler & 11-Chart Evaluation Suite.

Outputs:
- models/pica_model.joblib
- models/fast_forest.py (compiled exact Python bytecode for <0.3 ms edge inference)
- reports/01..11_*.png (11 high-DPI publication evaluation charts covering MPU, MAX, Ultrasonic & Inductive Metal)
- reports/confusion_matrix_8class.csv & confusion_matrix_binary.csv
- reports/classification_report.csv & classification_report.txt
- reports/metrics_summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, auc, brier_score_loss, classification_report,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

import pica_config as cfg

CLASSES = list(range(8))
SHORT = [
    "CALM_SAFE", "MEAL_CHK", "STRESS_HR", "NON_MTL_PICA",
    "METAL_PICA", "DEV_REMOVE", "TREMOR_LO", "CRIT_SOS",
]
MODEL_FEATS = [
    "gyro_rms_dps", "gyro_hp_rms_dps", "dyn_accel_rms_g",
    "dominant_freq_hz", "tremor_band_ratio", "bpm", "spo2_pct",
    "ultrasonic_cm", "inductive_metal",
]
COLORS = ["#10b981", "#38bdf8", "#a78bfa", "#f59e0b", "#ef4444", "#fb7185", "#06b6d4", "#111827"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "#fafafa",
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 9,
})


def export_fast_forest(clf: RandomForestClassifier):
    trees = []
    for est in clf.estimators_:
        t = est.tree_
        left, right, feat, thr = t.children_left, t.children_right, t.feature, t.threshold
        raw_v = t.value[:, 0, :]

        def _pack(node_idx: int):
            l_id = int(left[node_idx])
            if l_id == -1:
                row = raw_v[node_idx]
                s = float(np.sum(row))
                if s <= 0.0:
                    return ()
                return tuple((int(ci), float(v / s)) for ci, v in enumerate(row) if v > 0.0)
            return (int(feat[node_idx]), float(thr[node_idx]), _pack(l_id), _pack(int(right[node_idx])))

        trees.append(_pack(0))
    return tuple(trees)


def compile_fast_forest_source(clf: RandomForestClassifier, n_classes: int = 8) -> str:
    inv = 1.0 / len(clf.estimators_)
    acc_vars = ",".join(f"t{i}" for i in range(n_classes))
    lines = ["def fast_predict_proba(x):", f"    {acc_vars}=" + "0.0," * (n_classes - 1) + "0.0"]
    for est in clf.estimators_:
        tr = est.tree_
        left, right, feat, thr = tr.children_left, tr.children_right, tr.feature, tr.threshold
        raw_v = tr.value[:, 0, :]

        def emit(node: int, indent: int):
            sp = "    " * indent
            l_id = int(left[node])
            if l_id == -1:
                row = raw_v[node]
                s = float(np.sum(row))
                if s <= 0.0:
                    lines.append(f"{sp}pass")
                    return
                assigns = [f"t{ci}+={float(v / s):.6f}" for ci, v in enumerate(row) if v > 0.0]
                lines.append(f"{sp}" + "; ".join(assigns))
                return
            lines.append(f"{sp}if x[{int(feat[node])}] <= {float(thr[node]):.7g}:")
            emit(l_id, indent + 1)
            lines.append(f"{sp}else:")
            emit(int(right[node]), indent + 1)

        emit(0, 1)
    ret_expr = ", ".join(f"t{i}*{inv:.8f}" for i in range(n_classes))
    lines.append(f"    return ({ret_expr})")
    return "\n".join(lines) + "\n"


def load_data():
    syn_x, syn_y = [], []
    real_x, real_y, real_src = [], [], []
    with cfg.DATASET_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        c = {k: i for i, k in enumerate(hdr)}
        i_src, i_sid = c["data_source"], c["state_id"]
        i_mod = [c[k] for k in MODEL_FEATS]
        for r in rd:
            try:
                src = r[i_src]
                sid = int(r[i_sid])
                xm = [float(r[i]) for i in i_mod]
            except (ValueError, IndexError):
                continue
            if src == "synthetic":
                syn_x.append(xm); syn_y.append(sid)
            else:
                real_x.append(xm); real_y.append(sid); real_src.append(src)
    return (
        np.asarray(syn_x, dtype=np.float32),
        np.asarray(syn_y, dtype=np.int8),
        np.asarray(real_x, dtype=np.float32) if real_x else np.zeros((0, len(MODEL_FEATS)), dtype=np.float32),
        np.asarray(real_y, dtype=np.int8),
        np.asarray(real_src),
    )


def plot_cm_pair(cm, labels, title, out_path):
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5), dpi=180)
    for ax, mat, fmt, sub, vmax in [
        (axes[0], cm, "{:,.0f}", "Counts", max(1, cm.max())),
        (axes[1], cm_norm * 100.0, "{:.1f}%", "Normalized Recall (%)", 100.0),
    ]:
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=32, ha="right")
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted Class"); ax.set_ylabel("Actual Class"); ax.set_title(sub, fontweight="bold")
        ax.grid(False)
        thresh = vmax * 0.55
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                ax.text(j, i, fmt.format(val), ha="center", va="center",
                        color="white" if val > thresh else "#111111", fontsize=7.8 if len(labels) > 2 else 11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path); plt.close(fig)


def plot_01_sensor_calibration(syn_x, syn_y, cal):
    idx = {k: i for i, k in enumerate(MODEL_FEATS)}
    calm = syn_x[syn_y == 0]
    pica_risk = syn_x[(syn_y == 4) | (syn_y == 7)]
    removal = syn_x[syn_y == 5]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), dpi=180)
    ax = axes[0, 0]
    ax.hist(calm[:, idx["gyro_rms_dps"]], bins=30, color="#10b981", alpha=0.80, label="Calm Safe Baseline")
    ax.hist(removal[:, idx["gyro_rms_dps"]], bins=30, color="#ef4444", alpha=0.55, label="Device Removal Agitation")
    ax.axvline(float(cal.get("gyro_rms_base", 0.65)), color="#0f172a", linestyle="--", lw=1.6, label="Resting Base")
    ax.set_title("MPU6050/6500 Gyro RMS: Calm vs Removal Agitation", fontweight="bold")
    ax.set_xlabel("Gyro RMS (dps)"); ax.set_ylabel("Samples"); ax.legend()

    ax = axes[0, 1]
    ax.hist(calm[:, idx["bpm"]], bins=28, color="#38bdf8", alpha=0.80, label="Calm Resting BPM")
    ax.hist(pica_risk[:, idx["bpm"]], bins=28, color="#ef4444", alpha=0.65, label="High-Risk Pica / SOS BPM")
    ax.axvline(float(cal.get("bpm_base", 76.0)), color="#0f172a", linestyle="--", lw=1.6, label="Base BPM")
    ax.set_title("MAX30100/102 Optical Heart Rate Distribution", fontweight="bold")
    ax.set_xlabel("Heart Rate (BPM)"); ax.set_ylabel("Samples"); ax.legend()

    ax = axes[1, 0]
    ax.hist(calm[:, idx["ultrasonic_cm"]], bins=30, color="#10b981", alpha=0.80, label="Safe Distance (Calm)")
    ax.hist(pica_risk[:, idx["ultrasonic_cm"]], bins=26, color="#f59e0b", alpha=0.82, label="Hand-to-Mouth Risk")
    ax.axvline(cfg.ULTRASONIC_CLOSE_CM, color="red", linestyle="--", lw=1.8, label=f"Close Threshold ({cfg.ULTRASONIC_CLOSE_CM} cm)")
    ax.set_title("HC-SR04 Ultrasonic Distance (ECHO=GPIO13, TRIG=GPIO18)", fontweight="bold")
    ax.set_xlabel("Distance to Mouth (cm)"); ax.set_ylabel("Samples"); ax.legend()

    ax = axes[1, 1]
    ax.hist(calm[:, idx["gyro_hp_rms_dps"]], bins=28, color="#a78bfa", alpha=0.80, label="Calm HP Gyro")
    ax.hist(syn_x[syn_y == 6, idx["gyro_hp_rms_dps"]], bins=28, color="#fb7185", alpha=0.72, label="Compulsive Tremor")
    ax.set_title("High-Pass Gyro (>2 Hz): Resting vs Compulsive Tremor", fontweight="bold")
    ax.set_xlabel("HP Gyro RMS (dps)"); ax.set_ylabel("Samples"); ax.legend()

    fig.suptitle(f"{cfg.BRAND_NAME} Multimodal Sensor Distributions (300,000-Row Benchmark)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(cfg.REPORTS_DIR / "01_sensor_calibration_distributions.png"); plt.close(fig)


def plot_02_imu_ppg_ranges(syn_x, syn_y):
    rng = np.random.default_rng(42)
    idx = {k: i for i, k in enumerate(MODEL_FEATS)}
    sampled = {s: syn_x[rng.choice(np.where(syn_y == s)[0], size=min(2500, int(np.sum(syn_y == s))), replace=False)] for s in CLASSES}
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=180)
    panels = [
        (axes[0, 0], "gyro_rms_dps", "MPU Gyroscope RMS (dps) by Pica State"),
        (axes[0, 1], "gyro_hp_rms_dps", "High-Pass Tremor Gyro (>2 Hz) by State"),
        (axes[1, 0], "bpm", "MAX30100/102 Heart Rate (BPM) by State"),
        (axes[1, 1], "spo2_pct", "MAX30100/102 Optical SpO2 (%) by State"),
    ]
    for ax, col, ttl in panels:
        data = [sampled[s][:, idx[col]] for s in CLASSES]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False)
        for patch, colr in zip(bp["boxes"], COLORS):
            patch.set_facecolor(colr); patch.set_alpha(0.68)
        ax.set_xticks(range(1, 9)); ax.set_xticklabels(SHORT, rotation=28, ha="right")
        ax.set_title(ttl, fontweight="bold")
    fig.suptitle(f"{cfg.BRAND_NAME} 8-State IMU & Biometric Operating Regimes", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(cfg.REPORTS_DIR / "02_imu_and_ppg_state_ranges.png"); plt.close(fig)


def plot_03_ultrasonic_and_metal(syn_x, syn_y):
    rng = np.random.default_rng(42)
    idx = {k: i for i, k in enumerate(MODEL_FEATS)}
    sampled = {s: syn_x[rng.choice(np.where(syn_y == s)[0], size=min(2500, int(np.sum(syn_y == s))), replace=False)] for s in CLASSES}
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.4), dpi=180)

    data_us = [sampled[s][:, idx["ultrasonic_cm"]] for s in CLASSES]
    bp = axes[0].boxplot(data_us, patch_artist=True, showfliers=False)
    for patch, colr in zip(bp["boxes"], COLORS):
        patch.set_facecolor(colr); patch.set_alpha(0.70)
    axes[0].axhline(cfg.ULTRASONIC_CLOSE_CM, color="red", linestyle="--", lw=1.6, label=f"Proximity Alert ({cfg.ULTRASONIC_CLOSE_CM} cm)")
    axes[0].set_xticks(range(1, 9)); axes[0].set_xticklabels(SHORT, rotation=28, ha="right")
    axes[0].set_ylabel("Ultrasonic Distance (cm)")
    axes[0].set_title("HC-SR04 Ultrasonic Distance Profile Across All 8 States", fontweight="bold")
    axes[0].legend()

    metal_rates = [float(np.mean(syn_x[syn_y == s, idx["inductive_metal"]])) * 100.0 for s in CLASSES]
    bars = axes[1].bar(range(8), metal_rates, color=COLORS, alpha=0.82)
    for b, val in zip(bars, metal_rates):
        axes[1].text(b.get_x() + b.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(range(8)); axes[1].set_xticklabels(SHORT, rotation=28, ha="right")
    axes[1].set_ylim(0, 112); axes[1].set_ylabel("Inductive Metal Trigger Rate (%)")
    axes[1].set_title("Inductive Metal Sensor Activation Rate by State (ON vs OFF)", fontweight="bold")

    fig.suptitle(f"{cfg.BRAND_NAME} Proximity & Metal Detection Discrimination", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cfg.REPORTS_DIR / "03_ultrasonic_and_inductive_metal_profiles.png"); plt.close(fig)


def plot_10_metal_on_vs_off(X_test, y_test, y_pred):
    idx_m = MODEL_FEATS.index("inductive_metal")
    m_off = X_test[:, idx_m] < 0.5
    m_on = ~m_off
    acc_off = float(accuracy_score(y_test[m_off], y_pred[m_off])) * 100.0
    acc_on = float(accuracy_score(y_test[m_on], y_pred[m_on])) * 100.0
    f1_off = float(f1_score(y_test[m_off], y_pred[m_off], average="macro")) * 100.0
    f1_on = float(f1_score(y_test[m_on], y_pred[m_on], average="macro")) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.1), dpi=180)
    cats = ["Inductive Metal = OFF\n(Default Live Mode)", "Inductive Metal = ON\n(Utensil / Metal Pica)"]
    x = np.arange(2); bw = 0.30
    b1 = axes[0].bar(x - bw / 2, [acc_off, acc_on], bw, label="Accuracy (%)", color="#10b981")
    b2 = axes[0].bar(x + bw / 2, [f1_off, f1_on], bw, label="Macro F1 (%)", color="#38bdf8")
    for b in list(b1) + list(b2):
        axes[0].text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.5, f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(cats)
    axes[0].set_ylim(0, 108); axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Model Performance: Inductive Metal OFF vs ON", fontweight="bold")
    axes[0].legend(loc="lower right")

    # Per-class recall split by metal ON / OFF
    rec_off, rec_on = [], []
    for c in CLASSES:
        mo = m_off & (y_test == c)
        mn = m_on & (y_test == c)
        rec_off.append(float(np.mean(y_pred[mo] == c)) * 100.0 if np.sum(mo) >= 10 else np.nan)
        rec_on.append(float(np.mean(y_pred[mn] == c)) * 100.0 if np.sum(mn) >= 10 else np.nan)
    xc = np.arange(8)
    axes[1].bar(xc - 0.18, np.nan_to_num(rec_off, nan=0.0), 0.35, label="Metal OFF Recall %", color="#6366f1")
    axes[1].bar(xc + 0.18, np.nan_to_num(rec_on, nan=0.0), 0.35, label="Metal ON Recall %", color="#f59e0b")
    axes[1].set_xticks(xc); axes[1].set_xticklabels(SHORT, rotation=28, ha="right")
    axes[1].set_ylim(0, 110); axes[1].set_ylabel("Class Recall (%)")
    axes[1].set_title("Per-State Recall Under Metal OFF vs Metal ON Regimes", fontweight="bold")
    axes[1].legend(loc="lower right")

    fig.suptitle(f"{cfg.BRAND_NAME} Robustness Analysis (Inductive Metal Offline vs Active)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cfg.REPORTS_DIR / "10_inductive_metal_on_vs_off_analysis.png"); plt.close(fig)
    return {"metal_off_accuracy": round(acc_off / 100.0, 5), "metal_on_accuracy": round(acc_on / 100.0, 5), "metal_off_samples": int(np.sum(m_off)), "metal_on_samples": int(np.sum(m_on))}


def plot_11_risk_decision_map(clf):
    # 2D map: Ultrasonic Distance (2..60 cm) vs Heart Rate (60..170 BPM) with Metal=OFF and Metal=ON
    us_vals = np.linspace(2.0, 60.0, 90)
    hr_vals = np.linspace(60.0, 170.0, 90)
    UU, HH = np.meshgrid(us_vals, hr_vals)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    for ax, metal_val, ttl in [
        (axes[0], 0.0, "Inductive Metal = OFF (Plastic / Non-Food / Stress)"),
        (axes[1], 1.0, "Inductive Metal = ON (Utensil Check vs Metal Pica Risk)"),
    ]:
        grid_n = UU.size
        X_grid = np.zeros((grid_n, len(MODEL_FEATS)), dtype=np.float32)
        X_grid[:, 0] = 14.0   # moderate gyro_rms
        X_grid[:, 1] = 5.5    # moderate hp_gyro
        X_grid[:, 2] = 0.11   # moderate dyn_accel
        X_grid[:, 3] = 2.6    # dom_freq
        X_grid[:, 4] = 0.30   # tremor_ratio
        X_grid[:, 5] = HH.ravel()
        X_grid[:, 6] = 97.5   # normal SpO2
        X_grid[:, 7] = UU.ravel()
        X_grid[:, 8] = metal_val
        pr = clf.predict_proba(X_grid)
        # Pica intervention probability = 1 - (P(calm) + P(meal_check))
        risk = (1.0 - (pr[:, 0] + pr[:, 1])).reshape(UU.shape) * 100.0
        cf = ax.contourf(UU, HH, risk, levels=np.linspace(0, 100, 21), cmap="RdYlGn_r")
        ax.axvline(cfg.ULTRASONIC_CLOSE_CM, color="white", linestyle="--", lw=1.5, label=f"Close ({cfg.ULTRASONIC_CLOSE_CM} cm)")
        ax.axhline(105.0, color="cyan", linestyle=":", lw=1.5, label="Stress BPM (105)")
        ax.set_xlabel("Ultrasonic Hand-to-Mouth Distance (cm)")
        ax.set_ylabel("Optical Heart Rate (BPM)")
        ax.set_title(ttl, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8)
        fig.colorbar(cf, ax=ax, label="Pica Intervention Risk (%)")

    fig.suptitle(f"{cfg.BRAND_NAME} 2D Risk Decision Surface (Ultrasonic Distance × Heart Rate)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cfg.REPORTS_DIR / "11_pica_risk_decision_surface.png"); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pica AI 8-State 300k-Row RandomForest Trainer")
    ap.add_argument("--jobs", type=int, default=-1, help="Parallel threads (-1 uses all cores; use 1 on 512MB Pi Zero 2 W)")
    args = ap.parse_args()

    t0 = time.time()
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cal = json.loads(cfg.CAL_PATH.read_text(encoding="utf-8")) if cfg.CAL_PATH.exists() else {}
    meta = json.loads(cfg.META_PATH.read_text(encoding="utf-8")) if cfg.META_PATH.exists() else {}
    class_names = [meta[str(i)]["state_name"] for i in CLASSES] if meta else SHORT

    print("[1/4] Loading Pica AI 8-state 300,000-row dataset...", flush=True)
    syn_x, syn_y, real_x, real_y, real_src = load_data()
    print(f"      Synthetic rows: {len(syn_y):,} | Real holdout rows: {len(real_y):,}", flush=True)

    X_train, X_test, y_train, y_test = train_test_split(
        syn_x, syn_y, test_size=0.20, stratify=syn_y, random_state=42
    )
    sub_n = min(24000, max(80, len(y_train) // 4))
    sub_idx, _ = train_test_split(np.arange(len(y_train)), train_size=sub_n, stratify=y_train, random_state=42)
    X_tr_sub, y_tr_sub = X_train[sub_idx], y_train[sub_idx]

    print(f"[2/4] Training RandomForestClassifier (warm-start 10->80 trees, n_jobs={args.jobs})...", flush=True)
    tree_steps = [10, 20, 40, 60, 80]
    clf = RandomForestClassifier(
        n_estimators=tree_steps[0], max_depth=11, min_samples_leaf=20,
        max_samples=0.6, max_features="sqrt", n_jobs=args.jobs, warm_start=True, random_state=42,
    )
    tr_f1s, va_f1s, tr_losses, va_losses = [], [], [], []
    proba_test = None
    for n_t in tree_steps:
        clf.n_estimators = n_t
        clf.fit(X_train, y_train)
        p_tr = clf.predict_proba(X_tr_sub)
        p_te = clf.predict_proba(X_test)
        tr_f1s.append(float(f1_score(y_tr_sub, np.argmax(p_tr, axis=1), average="macro")))
        va_f1s.append(float(f1_score(y_test, np.argmax(p_te, axis=1), average="macro")))
        tr_losses.append(float(log_loss(y_tr_sub, p_tr, labels=CLASSES)))
        va_losses.append(float(log_loss(y_test, p_te, labels=CLASSES)))
        proba_test = p_te
        print(f"      Trees={n_t:>2} | Train Macro-F1={tr_f1s[-1]:.4f} | Val Macro-F1={va_f1s[-1]:.4f} | Val LogLoss={va_losses[-1]:.4f}", flush=True)

    # Compile exact trained RandomForest trees to native Python bytecode (< 0.3 ms/sample)
    ff_src = compile_fast_forest_source(clf, len(CLASSES))
    cfg.FAST_FOREST_PY.write_text(ff_src, encoding="utf-8")
    ff_ns = {}
    exec(compile(ff_src, str(cfg.FAST_FOREST_PY), "exec"), ff_ns)
    ff_fn = ff_ns["fast_predict_proba"]
    fast_forest = export_fast_forest(clf)

    sample_tup = tuple(float(v) for v in X_test[0])
    sk_p0 = clf.predict_proba(X_test[:1])[0]
    ff_p0 = ff_fn(sample_tup)
    max_diff = float(np.max(np.abs(sk_p0 - np.array(ff_p0))))
    assert max_diff < 1e-4, f"Fast forest mismatch: max_diff={max_diff}"

    for _ in range(300):
        ff_fn(sample_tup)
    t_ff = time.perf_counter()
    for _ in range(6000):
        ff_fn(sample_tup)
    fast_latency_ms = round(((time.perf_counter() - t_ff) / 6000.0) * 1000.0, 4)

    t_sk = time.perf_counter()
    for _ in range(120):
        clf.predict_proba(X_test[:1])
    sk_latency_ms = round(((time.perf_counter() - t_sk) / 120.0) * 1000.0, 3)
    print(f"      [LATENCY] Compiled Fast-Forest: {fast_latency_ms:.4f} ms/sample ({len(ff_src)/1024:.0f} KB) vs sklearn {sk_latency_ms:.3f} ms", flush=True)

    print("[3/4] Computing 8-class, binary, calibration & metal-mode metrics...", flush=True)
    y_pred = np.argmax(proba_test, axis=1)
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    macro_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    macro_auc = float(roc_auc_score(y_test, proba_test, multi_class="ovr", average="macro"))
    val_ll = float(va_losses[-1])

    cm8 = confusion_matrix(y_test, y_pred, labels=CLASSES)
    rep_txt = classification_report(y_test, y_pred, labels=CLASSES, target_names=class_names, digits=4, zero_division=0)
    rep_dict = classification_report(y_test, y_pred, labels=CLASSES, target_names=class_names, output_dict=True, zero_division=0)

    # Binary: 0 = SAFE_OR_MEAL (states 0 & 1), 1 = PICA_INTERVENTION (states 2..7)
    bin_test = (y_test >= 2).astype(int)
    bin_pred = (y_pred >= 2).astype(int)
    p_alert = np.clip(1.0 - (proba_test[:, 0] + proba_test[:, 1]), 0.0, 1.0)
    cm2 = confusion_matrix(bin_test, bin_pred, labels=[0, 1])
    b_acc = float(accuracy_score(bin_test, bin_pred))
    b_prec = float(precision_score(bin_test, bin_pred, zero_division=0))
    b_rec = float(recall_score(bin_test, bin_pred, zero_division=0))
    b_f1 = float(f1_score(bin_test, bin_pred, zero_division=0))
    b_macro_f1 = float(f1_score(bin_test, bin_pred, average="macro"))
    brier = float(brier_score_loss(bin_test, p_alert))
    prob_true, prob_pred = calibration_curve(bin_test, p_alert, n_bins=10, strategy="uniform")
    bin_rep_txt = classification_report(bin_test, bin_pred, target_names=["SAFE_OR_MEAL", "PICA_INTERVENTION"], digits=4, zero_division=0)

    print("[4/4] Generating 11 high-DPI charts, CSV confusion matrices & model...", flush=True)
    plot_01_sensor_calibration(syn_x, syn_y, cal)
    plot_02_imu_ppg_ranges(syn_x, syn_y)
    plot_03_ultrasonic_and_metal(syn_x, syn_y)
    plot_cm_pair(
        cm8, SHORT,
        f"{cfg.BRAND_NAME} 8-Class Confusion Matrix (Test n={len(y_test):,} / 300k | Acc={acc*100:.2f}% | Macro F1={macro_f1:.4f})",
        cfg.REPORTS_DIR / "04_confusion_matrix_8class.png",
    )
    plot_cm_pair(
        cm2, ["SAFE_OR_MEAL", "PICA_INTERVENTION"],
        f"{cfg.BRAND_NAME} Binary Confusion Matrix: Safe vs Pica Alert (Acc={b_acc*100:.2f}% | F1={b_f1:.4f})",
        cfg.REPORTS_DIR / "05_confusion_matrix_binary.png",
    )

    x = np.arange(len(CLASSES)); bw = 0.26
    precs = [rep_dict[n]["precision"] for n in class_names]
    recs = [rep_dict[n]["recall"] for n in class_names]
    f1s = [rep_dict[n]["f1-score"] for n in class_names]
    fig, ax = plt.subplots(figsize=(12.4, 5.2), dpi=180)
    ax.bar(x - bw, precs, bw, label="Precision", color="#1f77b4")
    ax.bar(x, recs, bw, label="Recall", color="#10b981")
    ax.bar(x + bw, f1s, bw, label="F1-Score", color="#f59e0b")
    ax.axhline(macro_f1, color="#ef4444", linestyle="--", lw=1.6, label=f"Macro F1 = {macro_f1:.4f}")
    ax.set_xticks(x); ax.set_xticklabels(SHORT, rotation=26, ha="right")
    ax.set_ylim(0, 1.08); ax.set_ylabel("Score")
    ax.set_title("Per-Class Precision, Recall & F1-Score (60,000 Held-Out Test Rows)", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(cfg.REPORTS_DIR / "06_per_class_precision_recall_f1.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180)
    axes[0].plot(tree_steps, tr_f1s, marker="o", lw=2, label=f"Train Macro F1 ({len(y_tr_sub):,} sub)")
    axes[0].plot(tree_steps, va_f1s, marker="s", lw=2, label=f"Validation Macro F1 ({len(y_test):,})")
    axes[0].set_title("Macro F1 Convergence", fontweight="bold")
    axes[0].set_xlabel("Number of Trees (Warm-Start)"); axes[0].set_ylabel("Macro F1"); axes[0].legend()
    axes[1].plot(tree_steps, tr_losses, marker="o", lw=2, label="Train Log-Loss")
    axes[1].plot(tree_steps, va_losses, marker="s", lw=2, label="Validation Log-Loss")
    axes[1].set_title("Multi-Class Log-Loss Convergence", fontweight="bold")
    axes[1].set_xlabel("Number of Trees (Warm-Start)"); axes[1].set_ylabel("Log-Loss"); axes[1].legend()
    fig.suptitle(f"{cfg.BRAND_NAME} Random Forest Training Curves (300,000 Rows)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cfg.REPORTS_DIR / "07_training_curves_f1_loss.png"); plt.close(fig)

    y_bin = label_binarize(y_test, classes=CLASSES)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=180)
    grid = np.linspace(0, 1, 200)
    tprs = []
    for i in CLASSES:
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba_test[:, i])
        tprs.append(np.interp(grid, fpr, tpr)); tprs[-1][0] = 0.0
        axes[0].plot(fpr, tpr, lw=1.4, color=COLORS[i], label=f"{SHORT[i]} (AUC={auc(fpr, tpr):.4f})")
    mean_tpr = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
    axes[0].plot(grid, mean_tpr, "k--", lw=2.0, label=f"Macro Avg (AUC={macro_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="#999999", linestyle=":", lw=1)
    axes[0].set_title("Multi-Class ROC Curves (One-vs-Rest)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=7.4, loc="lower right")

    axes[1].plot([0, 1], [0, 1], "k--", lw=1.3, label="Perfect Calibration")
    axes[1].plot(prob_pred, prob_true, marker="o", lw=2, color="#ef4444", label=f"Model (Brier={brier:.5f})")
    axes[1].set_title("Probability Calibration Curve (Pica Intervention)", fontweight="bold")
    axes[1].set_xlabel("Mean Predicted Probability (Pica Risk)"); axes[1].set_ylabel("Fraction of Positives")
    axes[1].legend(loc="upper left")
    fig.suptitle("Discrimination (ROC-AUC) & Probability Calibration", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cfg.REPORTS_DIR / "08_roc_and_probability_calibration.png"); plt.close(fig)

    rng = np.random.default_rng(42)
    c_idx = rng.choice(len(syn_x), size=min(40000, len(syn_x)), replace=False)
    corr = np.corrcoef(syn_x[c_idx], rowvar=False)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=180)
    imps = clf.feature_importances_
    order = np.argsort(imps)
    axes[0].barh([MODEL_FEATS[i] for i in order], imps[order], color="#0ea5e9")
    for k, i in enumerate(order):
        axes[0].text(imps[i] + 0.004, k, f"{imps[i]:.3f}", va="center", fontsize=8.5)
    axes[0].set_xlim(0, max(imps) * 1.20)
    axes[0].set_title("Random Forest Feature Importance (All 9 Sensors)", fontweight="bold")
    axes[0].set_xlabel("Importance")

    im = axes[1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(MODEL_FEATS))); axes[1].set_xticklabels(MODEL_FEATS, rotation=34, ha="right", fontsize=7.8)
    axes[1].set_yticks(range(len(MODEL_FEATS))); axes[1].set_yticklabels(MODEL_FEATS, fontsize=7.8)
    axes[1].set_title("9-Feature Sensor Correlation Matrix", fontweight="bold")
    axes[1].grid(False)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            axes[1].text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                         color="white" if abs(corr[i, j]) > 0.55 else "#111111", fontsize=7.0)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(cfg.REPORTS_DIR / "09_feature_importance_and_correlation.png"); plt.close(fig)

    metal_split = plot_10_metal_on_vs_off(X_test, y_test, y_pred)
    plot_11_risk_decision_map(clf)

    with (cfg.REPORTS_DIR / "confusion_matrix_8class.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["actual\\pred"] + class_names)
        for i, name in enumerate(class_names):
            w.writerow([name] + [int(v) for v in cm8[i]])

    with (cfg.REPORTS_DIR / "confusion_matrix_binary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["actual\\pred", "SAFE_OR_MEAL", "PICA_INTERVENTION"])
        w.writerow(["SAFE_OR_MEAL", int(cm2[0, 0]), int(cm2[0, 1])])
        w.writerow(["PICA_INTERVENTION", int(cm2[1, 0]), int(cm2[1, 1])])

    with (cfg.REPORTS_DIR / "classification_report.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["class", "precision", "recall", "f1_score", "support"])
        for k, v in rep_dict.items():
            if isinstance(v, dict):
                w.writerow([k, round(v["precision"], 5), round(v["recall"], 5), round(v["f1-score"], 5), v["support"]])

    full_txt = (
        f"=== {cfg.BRAND_NAME.upper()} — 8-STATE 300,000-ROW PICA DETECTION ML REPORT ===\n"
        f"{cfg.BRAND_SUBTITLE}\n"
        f"Dataset: {len(syn_y):,} rows | Train: {len(y_train):,} | Held-out Test: {len(y_test):,}\n"
        f"Sensors: MPU6050/6500 (0x68), MAX30100/102 (0x57), HC-SR04 Ultrasonic (ECHO=13, TRIG=18), Inductive Metal\n\n"
        f"Accuracy             : {acc:.4f} ({acc*100:.2f}%)\n"
        f"Macro F1             : {macro_f1:.4f}\n"
        f"Weighted F1          : {weighted_f1:.4f}\n"
        f"Macro Precision      : {macro_prec:.4f}\n"
        f"Macro Recall         : {macro_rec:.4f}\n"
        f"Macro ROC-AUC        : {macro_auc:.4f}\n"
        f"Test Log-Loss        : {val_ll:.5f}\n"
        f"Binary Accuracy      : {b_acc*100:.2f}% | Brier: {brier:.5f}\n"
        f"Metal OFF / ON Acc   : {metal_split['metal_off_accuracy']*100:.2f}% / {metal_split['metal_on_accuracy']*100:.2f}%\n"
        f"Fast-Forest Latency  : {fast_latency_ms:.4f} ms/sample (sklearn: {sk_latency_ms:.3f} ms)\n\n"
        "--- 8-Class Classification Report ---\n" + rep_txt +
        "\n--- Binary Report (SAFE_OR_MEAL vs PICA_INTERVENTION) ---\n" + bin_rep_txt
    )
    (cfg.REPORTS_DIR / "classification_report.txt").write_text(full_txt, encoding="utf-8")

    summary = {
        "brand": cfg.BRAND_NAME,
        "subtitle": cfg.BRAND_SUBTITLE,
        "model_type": "RandomForestClassifier (80 trees, max_depth=11, min_samples_leaf=20) + Compiled Fast-Forest",
        "features": MODEL_FEATS,
        "total_dataset_rows": int(len(syn_y)),
        "synthetic_train_rows": int(len(y_train)),
        "synthetic_test_rows": int(len(y_test)),
        "real_holdout_rows": int(len(real_y)),
        "fast_inference_ms": fast_latency_ms,
        "sklearn_inference_ms": sk_latency_ms,
        "metrics_8class": {
            "accuracy": round(acc, 5), "macro_f1": round(macro_f1, 5), "weighted_f1": round(weighted_f1, 5),
            "macro_precision": round(macro_prec, 5), "macro_recall": round(macro_rec, 5),
            "macro_roc_auc": round(macro_auc, 5), "log_loss": round(val_ll, 5),
        },
        "metrics_binary": {
            "accuracy": round(b_acc, 5), "precision": round(b_prec, 5), "recall": round(b_rec, 5),
            "f1": round(b_f1, 5), "macro_f1": round(b_macro_f1, 5), "brier_score": round(brier, 5),
        },
        "metal_regime_split": metal_split,
        "feature_importances": {f: round(float(v), 5) for f, v in zip(MODEL_FEATS, clf.feature_importances_)},
        "calibration_baseline": cal,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (cfg.REPORTS_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    joblib.dump({
        "model": clf,
        "fast_forest": fast_forest,
        "fast_forest_py": str(cfg.FAST_FOREST_PY),
        "features": MODEL_FEATS,
        "classes": CLASSES,
        "class_names": class_names,
        "short_names": SHORT,
        "calibration": cal,
        "metadata": meta,
        "summary": summary,
    }, cfg.MODEL_PATH, compress=3)

    saved_files = sorted(p.name for p in cfg.REPORTS_DIR.iterdir() if p.is_file() and p.suffix != ".zip")
    print("\n================ PICA AI TRAINING COMPLETE ================")
    print(f"Runtime             : {summary['runtime_seconds']}s")
    print(f"Dataset Rows        : {len(syn_y):,} (Train: {len(y_train):,} | Test: {len(y_test):,})")
    print(f"8-Class Acc         : {acc*100:.2f}% | Macro F1: {macro_f1:.4f} | ROC-AUC: {macro_auc:.4f}")
    print(f"Binary Acc          : {b_acc*100:.2f}% | Macro F1: {b_macro_f1:.4f} | Brier: {brier:.5f}")
    print(f"Metal OFF / ON Acc  : {metal_split['metal_off_accuracy']*100:.2f}% / {metal_split['metal_on_accuracy']*100:.2f}%")
    print(f"Fast-Forest Latency : {fast_latency_ms:.4f} ms / sample (sklearn: {sk_latency_ms:.3f} ms)")
    print(f"Model saved         : {cfg.MODEL_PATH} ({cfg.MODEL_PATH.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Reports dir         : {cfg.REPORTS_DIR} ({len(saved_files)} files)")
    for fn in saved_files:
        print(f"  - {fn}")
    print("===========================================================\n")


if __name__ == "__main__":
    main()
