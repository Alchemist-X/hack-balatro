#!/usr/bin/env python3
"""Generate interactive paper-grade HTML dashboards directly from verified JSON/JSONL outputs:
  1. balatro_rl_dashboard.html (full multi-panel interactive dashboard)
  2. survival_curve_inline.html (compact survival & cross-stake summary card)
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "results" / "rl_runs"
BRAIN = Path("/Users/Aincrad/.gemini/antigravity/brain/7649deb1-034f-4770-9c6c-0ce6c531f4d5")
G_ROOT = RUNS / "stake_gauntlet"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for ln in path.read_text(errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    return out


def extract_series(path: Path, step_offset: int = 0, label: str = "", every_ppo: int = 2) -> dict:
    rows = load_jsonl(path)
    ppo, ev = [], []
    p_idx = 0
    max_s = 0
    for r in rows:
        ph = r.get("phase", "")
        if ph == "ppo":
            gs = int(r.get("global_step", 0))
            max_s = max(max_s, gs)
            if p_idx % every_ppo == 0:
                ppo.append({
                    "s": round((step_offset + gs) / 1e6, 3),
                    "ls": round(gs / 1e6, 3),
                    "wr": round(float(r.get("train_wr", 0.0)) * 100, 2),
                    "ante": round(float(r.get("train_ante", 0.0)), 2),
                    "ent": round(float(r.get("entropy", 0.0)), 3),
                    "kl": round(float(r.get("kl", 0.0)), 4),
                    "vf": round(float(r.get("vf_loss", 0.0)), 2),
                    "sps": round(float(r.get("sps", 0.0)), 0),
                    "st": label,
                })
            p_idx += 1
        elif ph in ("dev_eval", "bc_eval", "eval") or "win_rate" in r:
            gs = int(r.get("global_step", 0))
            ci = r.get("ci95", [r.get("win_rate", 0), r.get("win_rate", 0)])
            ev.append({
                "s": round((step_offset + gs) / 1e6, 3),
                "ls": round(gs / 1e6, 3),
                "wr": round(float(r.get("win_rate", 0.0)) * 100, 2),
                "lo": round(float(ci[0]) * 100, 2),
                "hi": round(float(ci[1]) * 100, 2),
                "ante": round(float(r.get("mean_ante", 0.0)), 2),
                "wins": int(r.get("wins", round(float(r.get("win_rate", 0)) * 256))),
                "st": label,
            })
    return {"label": label, "offset_m": round(step_offset / 1e6, 3), "max_step": max_s, "ppo": ppo, "eval": ev}


def surv_from_loss(loss_by_ante: dict, total: int = 1024) -> list[float]:
    alive = total
    pts = [100.0]
    for a in range(1, 9):
        alive -= int(loss_by_ante.get(f"A{a}", 0))
        pts.append(round(alive / total * 100.0, 2))
    return pts


def main() -> None:
    v1_s1 = extract_series(RUNS / "a100_v1" / "metrics.jsonl", 0, "v1 S1 (A100)", every_ppo=3)
    off = v1_s1["max_step"]
    v1_s2 = extract_series(RUNS / "a100_v1" / "metrics_s2.jsonl", off, "v1 S2 (A100)", every_ppo=3)
    off += v1_s2["max_step"]
    v2_t4 = extract_series(RUNS / "t4_v2_trackA" / "metrics_s1.jsonl", off, "v2 S1 T4 (White)", every_ppo=1)
    off += 1_638_400  # resumed from 1.64M best (62.89%)
    v2_l4 = extract_series(RUNS / "l4_v2_trackA" / "metrics_s1.jsonl", off, "v2 S1 L4 (White)", every_ppo=1)
    off += 409_600  # resumed from 410k best (63.28%)

    s2_r1 = extract_series(G_ROOT / "stake2_red" / "round1" / "metrics.jsonl", off, "Stake 2 Red R1", every_ppo=2)
    off_s2r1 = off
    off += s2_r1["max_step"]
    s2_r2 = extract_series(G_ROOT / "stake2_red" / "round2" / "metrics.jsonl", off, "Stake 2 Red R2", every_ppo=1)
    off += s2_r2["max_step"]

    off_s3 = off
    s3_r1 = extract_series(G_ROOT / "stake3_green" / "round1" / "metrics.jsonl", off, "Stake 3 Green R1", every_ppo=2)
    off += s3_r1["max_step"]
    s3_r2 = extract_series(G_ROOT / "stake3_green" / "round2" / "metrics.jsonl", off, "Stake 3 Green R2", every_ppo=2)
    off += s3_r2["max_step"]
    s3_r3 = extract_series(G_ROOT / "stake3_green" / "round3" / "metrics.jsonl", off, "Stake 3 Green R3", every_ppo=2)
    off += s3_r3["max_step"]
    s3_r4 = extract_series(G_ROOT / "stake3_green" / "round4" / "metrics.jsonl", off, "Stake 3 Green R4", every_ppo=2)
    off += s3_r4["max_step"]

    track_b = extract_series(RUNS / "a100_v2" / "stage1_local" / "metrics.jsonl", 0, "Track B Scratch (MPS)", every_ppo=1)

    v1_on_v1_loss = {"A1": 36, "A2": 23, "A3": 11, "A4": 16, "A5": 28, "A6": 33, "A7": 65, "A8": 103}
    heur_v2_drag_loss = {"A1": 55, "A2": 53, "A3": 56, "A4": 128, "A5": 157, "A6": 110, "A7": 86, "A8": 69}
    v1_test_p = RUNS / "a100_v1" / "test_report_s2.json"
    if v1_test_p.exists():
        vt = json.loads(v1_test_p.read_text())
        if "greedy" in vt and "loss_by_ante" in vt["greedy"]:
            v1_on_v1_loss = vt["greedy"]["loss_by_ante"]

    v1_on_v2 = json.loads((RUNS / "a100_v1" / "v1_on_v2_comparison.json").read_text())
    s1_cert = json.loads((G_ROOT / "stake1_white_test1024.json").read_text())
    s2_cert = json.loads((G_ROOT / "stake2_red_test1024.json").read_text())
    s3_cert = json.loads((G_ROOT / "stake3_green_test1024.json").read_text())
    csm_p = G_ROOT / "cross_stake_matrix.json"
    csm = json.loads(csm_p.read_text()) if csm_p.exists() else {"dev256_matrix": {}, "backward_transfer_test1024": {}}

    # Determine best overall White Stake test-1024 (including any backward transfer champion!)
    best_white_wr = s1_cert["test_greedy_drag"]["win_rate"]
    best_white_wins = s1_cert["test_greedy_drag"]["wins"]
    best_white_ci = s1_cert["test_greedy_drag"]["ci95"]
    best_white_ante = s1_cert["test_greedy_drag"]["mean_ante"]
    best_white_src = "Stake 1 Champ (White)"
    best_white_loss = s1_cert["test_greedy_drag"]["loss_by_ante"]
    best_white_boss = s1_cert["test_greedy_drag"]["top_loss_bosses"]
    best_white_drag_gain = round((s1_cert["test_greedy_drag"]["win_rate"] - s1_cert["test_greedy_no_drag"]["win_rate"]) * 100, 2)
    extra_bt_curves = []
    for k, v in csm.get("backward_transfer_test1024", {}).items():
        if v.get("stake") == 1:
            g = v["test_greedy_drag"]
            extra_bt_curves.append({
                "id": k,
                "name": f"{v['ckpt']} → White ({g['win_rate']*100:.1f}%)",
                "color": "#22d3ee",
                "w": 3.0,
                "dash": "",
                "pts": surv_from_loss(g["loss_by_ante"], g["num_seeds"]),
            })
            if g["win_rate"] > best_white_wr:
                best_white_wr = g["win_rate"]
                best_white_wins = g["wins"]
                best_white_ci = g["ci95"]
                best_white_ante = g["mean_ante"]
                best_white_src = f"{v['ckpt']} (反向迁移!)"
                best_white_loss = g["loss_by_ante"]
                best_white_boss = g["top_loss_bosses"]
                best_white_drag_gain = round((g["win_rate"] - v["test_greedy_no_drag"]["win_rate"]) * 100, 2)

    surv_curves = [
        {"id": "heur_v2", "name": "Heuristic v2 (drag=1, 30.3%)", "color": "#94a3b8", "w": 1.8, "dash": "4,3", "pts": surv_from_loss(heur_v2_drag_loss, 1024)},
        {"id": "v1_v1", "name": "RL v1 @ 旧 v1 引擎 (69.2%)", "color": "#a78bfa", "w": 1.8, "dash": "6,3", "pts": surv_from_loss(v1_on_v1_loss, 1024)},
        {"id": "v1_v2", "name": "RL v1 @ 严格 v2 零样本 (60.4%)", "color": "#f59e0b", "w": 2.0, "dash": "2,2", "pts": surv_from_loss(v1_on_v2["v1_on_v2_greedy_drag"]["loss_by_ante"], 1024)},
        {"id": "s1_w", "name": f"v2 Stake 1 White ({s1_cert['test_greedy_drag']['win_rate']*100:.1f}%)", "color": "#38bdf8", "w": 2.8, "dash": "", "pts": surv_from_loss(s1_cert["test_greedy_drag"]["loss_by_ante"], 1024)},
        {"id": "s2_r", "name": f"v2 Stake 2 Red ({s2_cert['test_greedy_drag']['win_rate']*100:.1f}%)", "color": "#f43f5e", "w": 2.6, "dash": "", "pts": surv_from_loss(s2_cert["test_greedy_drag"]["loss_by_ante"], 1024)},
        {"id": "s3_g", "name": f"v2 Stake 3 Green 2× ({s3_cert['test_greedy_drag']['win_rate']*100:.1f}%)", "color": "#10b981", "w": 2.6, "dash": "", "pts": surv_from_loss(s3_cert["test_greedy_drag"]["loss_by_ante"], 1024)},
    ] + extra_bt_curves

    boss_datasets = {
        "v1_v2": {"label": "RL v1 零样本 @ 严格 v2 (60.35% · 406 败)", "total_loss": 1024 - v1_on_v2["v1_on_v2_greedy_drag"]["wins"], "items": v1_on_v2["v1_on_v2_greedy_drag"]["top_loss_bosses"][:8]},
        "s1_w": {"label": f"v2 Stake 1 White ({s1_cert['test_greedy_drag']['win_rate']*100:.2f}% · {1024-s1_cert['test_greedy_drag']['wins']} 败)", "total_loss": 1024 - s1_cert["test_greedy_drag"]["wins"], "items": s1_cert["test_greedy_drag"]["top_loss_bosses"][:8]},
        "s2_r": {"label": f"v2 Stake 2 Red ({s2_cert['test_greedy_drag']['win_rate']*100:.2f}% · {1024-s2_cert['test_greedy_drag']['wins']} 败)", "total_loss": 1024 - s2_cert["test_greedy_drag"]["wins"], "items": s2_cert["test_greedy_drag"]["top_loss_bosses"][:8]},
        "s3_g": {"label": f"v2 Stake 3 Green 2× ({s3_cert['test_greedy_drag']['win_rate']*100:.2f}% · {1024-s3_cert['test_greedy_drag']['wins']} 败)", "total_loss": 1024 - s3_cert["test_greedy_drag"]["wins"], "items": s3_cert["test_greedy_drag"]["top_loss_bosses"][:8]},
    }
    for k, v in csm.get("backward_transfer_test1024", {}).items():
        g = v["test_greedy_drag"]
        boss_datasets[k] = {
            "label": f"{v['ckpt']} → Stake {v['stake']} {v['name']} ({g['win_rate']*100:.2f}% · {1024-g['wins']} 败)",
            "total_loss": 1024 - g["wins"],
            "items": g["top_loss_bosses"][:8],
        }

    # Build table rows for test-1024 certificates
    cert_rows = [
        {"name": "Random", "engine": "v2", "stake": "1 White", "gd1": 0.0, "ci": "[0.0%, 1.5%]", "sd1": None, "gd0": 0.0, "dg": 0.0, "ante": 1.09, "note": "256 seeds, 76.8k sps"},
        {"name": "Heuristic v1", "engine": "v1", "stake": "1 White", "gd1": None, "ci": "—", "sd1": None, "gd0": 24.61, "dg": None, "ante": None, "note": "17.4k sps"},
        {"name": "Heuristic v2", "engine": "v2", "stake": "1 White", "gd1": 30.27, "ci": "[27.5%, 33.2%]", "sd1": None, "gd0": 28.52, "dg": 1.75, "ante": 5.78, "note": "+18 wins from drag=1 (27.1k sps)"},
        {"name": "RL v1 (4.98M)", "engine": "v1", "stake": "1 White", "gd1": None, "ci": "[66.3%, 72.0%]", "sd1": 67.48, "gd0": 69.24, "dg": None, "ante": 7.29, "note": "旧引擎基线 (709/1024)"},
        {"name": "RL v1 零样本", "engine": "v2", "stake": "1 White", "gd1": 60.35, "ci": "[57.3%, 63.3%]", "sd1": 57.91, "gd0": 59.96, "dg": 0.39, "ante": 7.05, "note": "暴露 -9.28 pt Sim2Real 偏差"},
        {"name": "v2.1 Stake 1 Champ", "engine": "v2", "stake": "1 White", "gd1": round(s1_cert["test_greedy_drag"]["win_rate"]*100, 2), "ci": f"[{s1_cert['test_greedy_drag']['ci95'][0]*100:.1f}%, {s1_cert['test_greedy_drag']['ci95'][1]*100:.1f}%]", "sd1": round(s1_cert["test_sampled_drag"]["win_rate"]*100, 2), "gd0": round(s1_cert["test_greedy_no_drag"]["win_rate"]*100, 2), "dg": round((s1_cert["test_greedy_drag"]["win_rate"]-s1_cert["test_greedy_no_drag"]["win_rate"])*100, 2), "ante": round(s1_cert["test_greedy_drag"]["mean_ante"], 2), "note": "667/1024 · CLEARED (0 rounds)"},
        {"name": "v2.1 Stake 2 Champ", "engine": "v2", "stake": "2 Red", "gd1": round(s2_cert["test_greedy_drag"]["win_rate"]*100, 2), "ci": f"[{s2_cert['test_greedy_drag']['ci95'][0]*100:.1f}%, {s2_cert['test_greedy_drag']['ci95'][1]*100:.1f}%]", "sd1": round(s2_cert["test_sampled_drag"]["win_rate"]*100, 2), "gd0": round(s2_cert["test_greedy_no_drag"]["win_rate"]*100, 2), "dg": round((s2_cert["test_greedy_drag"]["win_rate"]-s2_cert["test_greedy_no_drag"]["win_rate"])*100, 2), "ante": round(s2_cert["test_greedy_drag"]["mean_ante"], 2), "note": "624/1024 · CLEARED (2 rounds, 7.86M)"},
        {"name": "v2.1 Stake 3 Best", "engine": "v2", "stake": "3 Green (2×)", "gd1": round(s3_cert["test_greedy_drag"]["win_rate"]*100, 2), "ci": f"[{s3_cert['test_greedy_drag']['ci95'][0]*100:.1f}%, {s3_cert['test_greedy_drag']['ci95'][1]*100:.1f}%]", "sd1": round(s3_cert["test_sampled_drag"]["win_rate"]*100, 2), "gd0": round(s3_cert["test_greedy_no_drag"]["win_rate"]*100, 2), "dg": round((s3_cert["test_greedy_drag"]["win_rate"]-s3_cert["test_greedy_no_drag"]["win_rate"])*100, 2), "ante": round(s3_cert["test_greedy_drag"]["mean_ante"], 2), "note": "339/1024 · +11.3 pt val-512 (4 rounds, 24.58M)"},
    ]
    for k, v in csm.get("backward_transfer_test1024", {}).items():
        g = v["test_greedy_drag"]
        s = v["test_sampled_drag"]
        g0 = v["test_greedy_no_drag"]
        cert_rows.append({
            "name": f"v2.1 {v['ckpt']} (反向迁移)",
            "engine": "v2",
            "stake": f"{v['stake']} {v['name']}",
            "gd1": round(g["win_rate"]*100, 2),
            "ci": f"[{g['ci95'][0]*100:.1f}%, {g['ci95'][1]*100:.1f}%]",
            "sd1": round(s["win_rate"]*100, 2),
            "gd0": round(g0["win_rate"]*100, 2),
            "dg": round((g["win_rate"]-g0["win_rate"])*100, 2),
            "ante": round(g["mean_ante"], 2),
            "note": f"{g['wins']}/1024 · 高难度训练反向提升!",
        })

    hw_data = [
        {"name": "Colab T4-hm (软模拟 bf16 陷阱)", "roll": 7.38, "opt": 30.32, "sps": 435, "cu": "2.17/hr"},
        {"name": "M5 Pro 14t (MPS fp32)", "roll": 3.12, "opt": 31.28, "sps": 473, "cu": "0.00/hr"},
        {"name": "Colab T4-hm (原生 fp16, 3.2×)", "roll": 5.31, "opt": 9.42, "sps": 1115, "cu": "2.17/hr"},
        {"name": "M5 Pro 14t (MPS bf16, 2.7×)", "roll": 1.84, "opt": 11.18, "sps": 1255, "cu": "0.00/hr"},
        {"name": "Colab L4 12vCPU (原生 bf16 ★)", "roll": 3.35, "opt": 6.59, "sps": 1648, "cu": "2.73/hr"},
        {"name": "Colab A100 12vCPU (v1 旧 Rust)", "roll": 5.20, "opt": 1.10, "sps": 2500, "cu": "9.59/hr"},
    ]
    norms_data = [
        {"ckpt": "Step 0 (扩容初值)", "ca": 0.0, "a2p": 0.0, "a2f": 0.0, "stk": 0.0},
        {"ckpt": "Stake 1 Champ", "ca": 2.343, "a2p": 0.366, "a2f": 0.497, "stk": 0.0},
        {"ckpt": "Stake 2 Champ", "ca": 3.675, "a2p": 0.692, "a2f": 0.990, "stk": 0.076},
        {"ckpt": "Stake 3 Best", "ca": 6.482, "a2p": 1.576, "a2f": 2.184, "stk": 0.142},
    ]

    payload = {
        "series": {
            "v1_s1": v1_s1, "v1_s2": v1_s2, "v2_t4": v2_t4, "v2_l4": v2_l4,
            "s2_r1": s2_r1, "s2_r2": s2_r2,
            "s3_r1": s3_r1, "s3_r2": s3_r2, "s3_r3": s3_r3, "s3_r4": s3_r4,
            "track_b": track_b,
        },
        "stage_markers": [
            {"x": round(v1_s1["max_step"]/1e6, 2), "label": "v1 S2"},
            {"x": round((v1_s1["max_step"]+v1_s2["max_step"])/1e6, 2), "label": "切严格 v2"},
            {"x": round(off_s2r1/1e6, 2), "label": "Stake 2 Red"},
            {"x": round(off_s3/1e6, 2), "label": "Stake 3 Green (2×)"},
        ],
        "surv": surv_curves,
        "boss": boss_datasets,
        "matrix": csm.get("dev256_matrix", {}),
        "hw": hw_data,
        "norms": norms_data,
        "cert_rows": cert_rows,
    }
    data_json = json.dumps(payload, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Hack-Balatro · Sim2Real v2 & Stake 1→8 闯关实验看板</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    :root {{
      --bg-fb: var(--background, #0b1120);
      --fg-fb: var(--foreground, #e2e8f0);
      --card-fb: var(--card, #111827);
      --border-fb: var(--border, #243045);
      --muted-fb: var(--muted-foreground, #94a3b8);
      --primary-fb: var(--primary, #38bdf8);
      --primary-fg-fb: var(--primary-foreground, #082f49);
      --ok-fb: var(--success, #10b981);
      --warn-fb: var(--warning, #f59e0b);
    }}
    body {{ background: var(--bg-fb); color: var(--fg-fb); font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif; }}
    .card {{ background: var(--card-fb); border: 1px solid var(--border-fb); border-radius: 12px; }}
    .btn-seg {{ padding: 3px 9px; font-size: 11px; cursor: pointer; color: var(--muted-fb); background: transparent; border: none; transition: all .15s; }}
    .btn-seg.active {{ background: var(--primary-fb); color: var(--primary-fg-fb); font-weight: 600; }}
    .btn-seg + .btn-seg {{ border-left: 1px solid var(--border-fb); }}
    table th {{ font-weight: 600; font-size: 11px; color: var(--muted-fb); text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border-fb); white-space: nowrap; }}
    table td {{ font-size: 12px; padding: 7px 8px; border-bottom: 1px solid color-mix(in srgb, var(--border-fb) 55%, transparent); font-variant-numeric: tabular-nums; }}
    .num {{ text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  </style>
</head>
<body class="antialiased m-0 p-4 sm:p-6">
  <div class="max-w-7xl mx-auto space-y-5 min-w-0">
    <!-- Header -->
    <header class="flex flex-wrap items-start justify-between gap-3 pb-4" style="border-bottom:1px solid var(--border-fb)">
      <div>
        <div class="flex flex-wrap items-center gap-2">
          <h1 class="text-xl font-bold tracking-tight">Hack-Balatro · Sim2Real v2 & Stake 1→8 闯关看板</h1>
          <span class="px-2.5 py-0.5 text-xs font-semibold rounded-full" style="border:1px solid var(--ok-fb);color:var(--ok-fb);background:color-mix(in srgb,var(--ok-fb) 12%,transparent)">
            过夜 6h 已完成 · Colab 已停卡 (0.00 CU/hr)
          </span>
        </div>
        <p class="text-xs mt-1.5" style="color:var(--muted-fb)">
          Balatro 1.0.1o-FULL 精确 LuaJIT 2.1 RNG · 19 项 P0+P1 对齐 · 零暗牌/Amber Acorn 泄露 · 合法零循环手牌重排 (drag=1) · 6.79M Cross-Attn (252/48 贴纸特征)
        </p>
      </div>
      <div class="text-xs font-mono tabular-nums text-right space-y-0.5" style="color:var(--muted-fb)">
        <div>分支: <span style="color:var(--fg-fb)">feat/macro-rl-white-stake</span> · 守护: <span style="color:var(--ok-fb)">raven (0 重启)</span></div>
        <div>Colab 余额: <span style="color:var(--fg-fb)">226.64 CU</span> (本轮仅耗 <span style="color:var(--ok-fb)">16.57 CU</span> · 353.6 min)</div>
        <div>更新: 2026-12-08 08:15 EST · 累计过夜步数: <span style="color:var(--fg-fb)">32,440,320</span></div>
      </div>
    </header>

    <!-- KPI Cards -->
    <section class="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3">
      <div class="card p-3.5">
        <div class="text-xs" style="color:var(--muted-fb)">White 最优 test-1024</div>
        <div class="text-2xl font-bold tabular-nums mt-1" style="color:#38bdf8">{best_white_wr*100:.2f}%</div>
        <div class="text-[11px] mt-1" style="color:var(--ok-fb)">{best_white_wins}/1024 · CI [{best_white_ci[0]*100:.1f}%, {best_white_ci[1]*100:.1f}%]</div>
        <div class="text-[10px] truncate" style="color:var(--muted-fb)">{best_white_src}</div>
      </div>
      <div class="card p-3.5">
        <div class="text-xs" style="color:var(--muted-fb)">Stake 2 Red (CLEARED)</div>
        <div class="text-2xl font-bold tabular-nums mt-1" style="color:#f43f5e">{s2_cert['test_greedy_drag']['win_rate']*100:.2f}%</div>
        <div class="text-[11px] mt-1" style="color:var(--ok-fb)">采样 {s2_cert['test_sampled_drag']['win_rate']*100:.2f}% · val-512 61.13%</div>
        <div class="text-[10px]" style="color:var(--muted-fb)">零样本 50.98% → +10.15 pt (2 轮)</div>
      </div>
      <div class="card p-3.5">
        <div class="text-xs" style="color:var(--muted-fb)">Stake 3 Green (2×)</div>
        <div class="text-2xl font-bold tabular-nums mt-1" style="color:#10b981">{s3_cert['test_greedy_drag']['win_rate']*100:.2f}%</div>
        <div class="text-[11px] mt-1" style="color:#10b981">val-512 35.55% · dev 峰值 38.28%</div>
        <div class="text-[10px]" style="color:var(--muted-fb)">零样本 24.22% → +11.33 pt (4 轮)</div>
      </div>
      <div class="card p-3.5">
        <div class="text-xs" style="color:var(--muted-fb)">Sim2Real v1→v2 实测差</div>
        <div class="text-2xl font-bold tabular-nums mt-1" style="color:#f59e0b">-9.28 pt</div>
        <div class="text-[11px] mt-1" style="color:var(--muted-fb)">69.24% → 59.96% (drag=0)</div>
        <div class="text-[10px]" style="color:var(--muted-fb)">19 P0+P1 修复 + 1000/1000 fuzz</div>
      </div>
      <div class="card p-3.5">
        <div class="text-xs" style="color:var(--muted-fb)">合法手牌重排增益 (S1)</div>
        <div class="text-2xl font-bold tabular-nums mt-1" style="color:#a78bfa">+1.08 pt</div>
        <div class="text-[11px] mt-1" style="color:var(--muted-fb)">Heuristic +1.75 pt (+18 wins)</div>
        <div class="text-[10px]" style="color:var(--muted-fb)">v1 零样本仅 +0.39 pt (2.8× 放大)</div>
      </div>
      <div class="card p-3.5">
        <div class="text-xs" style="color:var(--muted-fb)">L4 过夜算力效率</div>
        <div class="text-2xl font-bold tabular-nums mt-1">1.96M</div>
        <div class="text-[11px] mt-1" style="color:var(--ok-fb)">steps / CU (32.44M ÷ 16.57 CU)</div>
        <div class="text-[10px]" style="color:var(--muted-fb)">~1,648 sps · 2.73 CU/hr · trunc=0</div>
      </div>
    </section>

    <!-- Row 1: Learning Curve + Survival Curve -->
    <section class="grid grid-cols-1 xl:grid-cols-2 gap-4">
      <div class="card p-4 space-y-2.5 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold">① 全程学习曲线（v1 A100 → 严格 v2 → Stake 2 Red → Stake 3 Green）</h2>
            <p class="text-xs" style="color:var(--muted-fb)">实线+圆点为 dev-256 贪心胜率与 95% Wilson CI，细虚线为训练期采样胜率</p>
          </div>
          <div class="inline-flex rounded overflow-hidden" style="border:1px solid var(--border-fb)">
            <button class="btn-seg active" data-lc="all">全景</button>
            <button class="btn-seg" data-lc="s1">Stake 1</button>
            <button class="btn-seg" data-lc="s2">Stake 2</button>
            <button class="btn-seg" data-lc="s3">Stake 3</button>
          </div>
        </div>
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div id="tip-lc" class="text-xs font-mono tabular-nums h-4" style="color:var(--muted-fb)">悬停圆点查看步数、胜率与 95% CI</div>
          <label class="text-[11px] inline-flex items-center gap-1 cursor-pointer" style="color:var(--muted-fb)">
            <input id="chk-samp" type="checkbox" checked /> 采样曲线
          </label>
        </div>
        <svg id="svg-lc" viewBox="0 0 620 275" class="w-full h-auto block"></svg>
        <div class="flex flex-wrap gap-x-3 gap-y-1 text-[11px]" style="color:var(--muted-fb)">
          <span class="inline-flex items-center gap-1"><i style="width:12px;border-top:2px solid #a78bfa;display:inline-block"></i>v1 (A100)</span>
          <span class="inline-flex items-center gap-1"><i style="width:12px;border-top:2.5px solid #38bdf8;display:inline-block"></i>v2 White (T4/L4)</span>
          <span class="inline-flex items-center gap-1"><i style="width:12px;border-top:2.5px solid #f43f5e;display:inline-block"></i>Stake 2 Red</span>
          <span class="inline-flex items-center gap-1"><i style="width:12px;border-top:2.5px solid #10b981;display:inline-block"></i>Stake 3 Green (2×)</span>
          <span class="inline-flex items-center gap-1"><i style="width:12px;border-top:1.5px dashed #f59e0b;display:inline-block"></i>Track B 零起步 (MPS)</span>
          <span class="inline-flex items-center gap-1"><i style="width:12px;border-top:1.5px dashed #10b981;display:inline-block"></i>60% 晋级线</span>
        </div>
      </div>

      <div class="card p-4 space-y-2.5 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold">② Ante 1 → WIN 存活曲线 & 单层淘汰率（test-1024）</h2>
            <p class="text-xs" style="color:var(--muted-fb)">在完全隔离的 1,024 局测试种子 (900,000..901,023) 上对比各代与各难度</p>
          </div>
          <div class="inline-flex rounded overflow-hidden" style="border:1px solid var(--border-fb)">
            <button id="surv-cum" class="btn-seg active">累计存活率</button>
            <button id="surv-haz" class="btn-seg">单层淘汰率</button>
          </div>
        </div>
        <div id="tip-surv" class="text-xs font-mono tabular-nums h-4" style="color:var(--muted-fb)">悬停 Ante 列查看各模型对比</div>
        <svg id="svg-surv" viewBox="0 0 620 275" class="w-full h-auto block"></svg>
        <div id="surv-legend" class="flex flex-wrap gap-x-3 gap-y-1 text-[11px]" style="color:var(--muted-fb)"></div>
      </div>
    </section>

    <!-- Row 2: Cross-Stake Transfer Matrix + Entropy/KL/VF Diagnostics -->
    <section class="grid grid-cols-1 xl:grid-cols-2 gap-4">
      <div class="card p-4 space-y-2.5 min-w-0">
        <div>
          <h2 class="text-sm font-semibold">③ 跨 Stake 迁移 / 遗忘热力图（dev-256 · greedy drag=1）</h2>
          <p class="text-xs" style="color:var(--muted-fb)">行 = 检查点，列 = 测试难度；检验高难度训练是否产生反向正向迁移或灾难性遗忘</p>
        </div>
        <div id="matrix-wrap" class="overflow-x-auto"></div>
        <p class="text-[11px]" style="color:var(--muted-fb)">单元格显示 <b>胜率 %</b>（下方为均 Ante 与胜场数 / 256，全部在严格 v2 引擎、<code>trunc=0</code> 下实测）。</p>
      </div>

      <div class="card p-4 space-y-2.5 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold">④ 训练稳定性诊断：指数熵帽 (--ent-cap) vs v1 熵漂移</h2>
            <p class="text-xs" style="color:var(--muted-fb)">对比 v1 S1 熵失控飙到 1.075 与 v2.1 稳锁 0.47–0.69 的平滑收敛</p>
          </div>
          <div class="inline-flex rounded overflow-hidden" style="border:1px solid var(--border-fb)">
            <button class="btn-seg active" data-dg="ent">Entropy</button>
            <button class="btn-seg" data-dg="kl">KL</button>
            <button class="btn-seg" data-dg="vf">VF Loss</button>
            <button class="btn-seg" data-dg="ante">Mean Ante</button>
          </div>
        </div>
        <div id="tip-diag" class="text-xs font-mono tabular-nums h-4" style="color:var(--muted-fb)">悬停查看各阶段 PPO 诊断指标</div>
        <svg id="svg-diag" viewBox="0 0 620 245" class="w-full h-auto block"></svg>
      </div>
    </section>

    <!-- Row 3: Boss Failure Breakdown + Systems Profiling / Weight Awakening -->
    <section class="grid grid-cols-1 xl:grid-cols-2 gap-4">
      <div class="card p-4 space-y-2.5 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold">⑤ Boss Blind 败因分布（test-1024）</h2>
            <p id="boss-sub" class="text-xs" style="color:var(--muted-fb)"></p>
          </div>
          <select id="boss-sel" class="text-xs rounded px-2 py-1" style="background:var(--bg-fb);color:var(--fg-fb);border:1px solid var(--border-fb)"></select>
        </div>
        <svg id="svg-boss" viewBox="0 0 620 245" class="w-full h-auto block"></svg>
      </div>

      <div class="card p-4 space-y-2.5 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold">⑥ 系统吞吐 Profiling & 零初始化新层唤醒</h2>
            <p id="sys-sub" class="text-xs" style="color:var(--muted-fb)">单批 16,384 步耗时拆解（蓝=CPU Rollout，紫=GPU 反传）</p>
          </div>
          <div class="inline-flex rounded overflow-hidden" style="border:1px solid var(--border-fb)">
            <button id="sys-hw" class="btn-seg active">AMP 吞吐对比</button>
            <button id="sys-norm" class="btn-seg">新层 L2 范数</button>
          </div>
        </div>
        <svg id="svg-sys" viewBox="0 0 620 245" class="w-full h-auto block"></svg>
      </div>
    </section>

    <!-- Table: Full test-1024 Certificates -->
    <section class="card p-4 space-y-3 overflow-x-auto">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h2 class="text-sm font-semibold">⑦ 完整无偏 test-1024 成绩单与消融汇总（种子 900,000..901,023 · Red Deck）</h2>
        <span class="text-xs font-mono" style="color:var(--muted-fb)">所有 v2 评测均为 trunc = 0 · 严格信息对称</span>
      </div>
      <table class="w-full border-collapse">
        <thead>
          <tr>
            <th>模型 / 阶段</th><th>引擎</th><th>难度</th>
            <th class="num">Greedy (drag=1)</th><th>95% Wilson CI</th>
            <th class="num">Sampled (T=1)</th><th class="num">Greedy (drag=0)</th>
            <th class="num">Drag 增益</th><th class="num">均 Ante</th><th>备注</th>
          </tr>
        </thead>
        <tbody id="cert-tbody"></tbody>
      </table>
    </section>

    <!-- Table: Colab CU Cost Audit -->
    <section class="card p-4 space-y-2 overflow-x-auto">
      <h2 class="text-sm font-semibold">⑧ Colab 计算单元（CU）全周期账单</h2>
      <table class="w-full border-collapse">
        <thead>
          <tr><th>阶段</th><th>机型</th><th class="num">起始余额</th><th class="num">结束余额</th><th class="num">消耗 CU</th><th>结果 / 工程备注</th></tr>
        </thead>
        <tbody>
          <tr><td>v1 S1+S2 (2.5h)</td><td>A100 40GB (9.59/hr)</td><td class="num">269.14</td><td class="num">248.37</td><td class="num">20.77</td><td>旧 v1 引擎 test-1024 = 69.24% (709/1024)</td></tr>
          <tr><td>v2 Track A T4-hm</td><td>T4-hm 8vCPU (2.17/hr)</td><td class="num">248.37</td><td class="num">245.70</td><td class="num">2.67</td><td>Mac 休眠前备份 s1_best.pt (dev-256 = 62.89%)</td></tr>
          <tr><td>v2 T4 std (漏设心跳)</td><td>T4 2vCPU (1.32/hr)</td><td class="num">245.70</td><td class="num">245.33</td><td class="num">0.37</td><td>空闲超时回收</td></tr>
          <tr><td>v2 Track A L4 Run 1</td><td>L4 12vCPU (2.73/hr)</td><td class="num">245.33</td><td class="num">243.21</td><td class="num">2.12</td><td>备份 s1_best.pt (63.28%)；实证 Pro 无后台执行</td></tr>
          <tr style="background:color-mix(in srgb,#10b981 10%,transparent)"><td><b>v2.1 Stake 1→8 闯关 (6h) ★</b></td><td><b>L4 12vCPU (2.73/hr)</b></td><td class="num">243.21</td><td class="num"><b>226.64</b></td><td class="num"><b>16.57</b></td><td><b>raven 守护 0 重启 · 32.44M 步 · 过关 S1/S2 · S3 33.11% · 已自动停卡</b></td></tr>
          <tr><td><b>合计</b></td><td>—</td><td class="num">269.14</td><td class="num"><b>226.64</b></td><td class="num"><b>42.50</b></td><td>剩余 <b>226.64 CU</b>（约还可跑 <b>83 小时 L4</b>！）</td></tr>
        </tbody>
      </table>
    </section>
  </div>

<script>
const D = {data_json};
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs={{}}, text=null) {{
  const n = document.createElementNS(NS, tag);
  for (const [k,v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== null) n.textContent = text;
  return n;
}}

// 1. Learning Curve
let lcMode = "all";
function drawLC() {{
  const svg = document.getElementById("svg-lc");
  svg.innerHTML = "";
  const showSamp = document.getElementById("chk-samp").checked;
  const W=620, H=275, L=44, R=14, T=16, B=34, pw=W-L-R, ph=H-T-B;

  const groups = [];
  if (lcMode === "all") {{
    groups.push(
      {{s: D.series.v1_s1, c:"#a78bfa", useLocal:false}},
      {{s: D.series.v1_s2, c:"#a78bfa", useLocal:false}},
      {{s: D.series.v2_t4, c:"#38bdf8", useLocal:false}},
      {{s: D.series.v2_l4, c:"#38bdf8", useLocal:false}},
      {{s: D.series.s2_r1, c:"#f43f5e", useLocal:false}},
      {{s: D.series.s2_r2, c:"#f43f5e", useLocal:false}},
      {{s: D.series.s3_r1, c:"#10b981", useLocal:false}},
      {{s: D.series.s3_r2, c:"#10b981", useLocal:false}},
      {{s: D.series.s3_r3, c:"#10b981", useLocal:false}},
      {{s: D.series.s3_r4, c:"#10b981", useLocal:false}},
      {{s: D.series.track_b, c:"#f59e0b", useLocal:true, dash:"4,3"}}
    );
  }} else if (lcMode === "s1") {{
    groups.push(
      {{s: D.series.v1_s1, c:"#a78bfa", useLocal:false}},
      {{s: D.series.v1_s2, c:"#a78bfa", useLocal:false}},
      {{s: D.series.v2_t4, c:"#38bdf8", useLocal:false}},
      {{s: D.series.v2_l4, c:"#38bdf8", useLocal:false}},
      {{s: D.series.track_b, c:"#f59e0b", useLocal:true, dash:"4,3"}}
    );
  }} else if (lcMode === "s2") {{
    const base = D.series.s2_r1.offset_m;
    groups.push(
      {{s: D.series.s2_r1, c:"#f43f5e", xShift:-base}},
      {{s: D.series.s2_r2, c:"#fb7185", xShift:-base}}
    );
  }} else {{
    const base = D.series.s3_r1.offset_m;
    groups.push(
      {{s: D.series.s3_r1, c:"#10b981", xShift:-base}},
      {{s: D.series.s3_r2, c:"#34d399", xShift:-base}},
      {{s: D.series.s3_r3, c:"#059669", xShift:-base}},
      {{s: D.series.s3_r4, c:"#6ee7b7", xShift:-base}}
    );
  }}

  const getX = (pt, g) => (g.useLocal ? pt.ls : pt.s) + (g.xShift || 0);
  let maxX = 1;
  for (const g of groups) {{
    for (const p of g.s.ppo) maxX = Math.max(maxX, getX(p, g));
    for (const p of g.s.eval) maxX = Math.max(maxX, getX(p, g));
  }}
  const maxY = lcMode === "s3" ? 50 : 80;
  const sx = x => L + (x / maxX) * pw;
  const sy = y => T + ph - (Math.min(maxY, Math.max(0, y)) / maxY) * ph;

  // Grid
  const yStep = lcMode === "s3" ? 10 : 20;
  for (let y=0; y<=maxY; y+=yStep) {{
    svg.appendChild(el("line", {{x1:L, x2:W-R, y1:sy(y), y2:sy(y), stroke:"#334155", "stroke-opacity":"0.45", "stroke-width":"1"}}));
    svg.appendChild(el("text", {{x:L-6, y:sy(y)+3.5, "text-anchor":"end", fill:"#94a3b8", "font-size":"10"}}, y+"%"));
  }}
  const xTicks = 5;
  for (let i=0; i<=xTicks; i++) {{
    const xv = (maxX * i / xTicks);
    svg.appendChild(el("text", {{x:sx(xv), y:H-10, "text-anchor":"middle", fill:"#94a3b8", "font-size":"10"}}, xv.toFixed(1)+"M"));
  }}

  // Gate lines
  if (maxY >= 60) {{
    svg.appendChild(el("line", {{x1:L, x2:W-R, y1:sy(60), y2:sy(60), stroke:"#10b981", "stroke-dasharray":"5,4", "stroke-width":"1.2"}}));
    svg.appendChild(el("text", {{x:W-R-2, y:sy(60)-4, "text-anchor":"end", fill:"#10b981", "font-size":"9.5"}}, "60% 晋级门槛"));
  }}
  if (lcMode === "all") {{
    for (const mk of D.stage_markers) {{
      if (mk.x <= maxX) {{
        svg.appendChild(el("line", {{x1:sx(mk.x), x2:sx(mk.x), y1:T, y2:T+ph, stroke:"#64748b", "stroke-dasharray":"2,3", "stroke-width":"1"}}));
        svg.appendChild(el("text", {{x:sx(mk.x)+3, y:T+10, fill:"#cbd5e1", "font-size":"9"}}, mk.label));
      }}
    }}
  }}

  // Zero-shot dashed entry lines for s2/s3
  if (lcMode === "s2") {{
    svg.appendChild(el("line", {{x1:L, x2:W-R, y1:sy(50.98), y2:sy(50.98), stroke:"#94a3b8", "stroke-dasharray":"3,3"}}));
    svg.appendChild(el("text", {{x:L+4, y:sy(50.98)-4, fill:"#94a3b8", "font-size":"9.5"}}, "零样本起点 50.98%"));
  }} else if (lcMode === "s3") {{
    svg.appendChild(el("line", {{x1:L, x2:W-R, y1:sy(24.22), y2:sy(24.22), stroke:"#94a3b8", "stroke-dasharray":"3,3"}}));
    svg.appendChild(el("text", {{x:L+4, y:sy(24.22)-4, fill:"#94a3b8", "font-size":"9.5"}}, "零样本起点 24.22%"));
  }}

  // Sampled lines
  if (showSamp) {{
    for (const g of groups) {{
      if (g.s.ppo.length < 2) continue;
      const d = g.s.ppo.map((p,i)=> (i?"L":"M")+sx(getX(p,g)).toFixed(1)+","+sy(p.wr).toFixed(1)).join(" ");
      svg.appendChild(el("path", {{d, fill:"none", stroke:g.c, "stroke-width":"1.1", "stroke-opacity":"0.38", "stroke-dasharray":"2,2"}}));
    }}
  }}

  // CI ribbons + Eval lines + hover dots
  const tip = document.getElementById("tip-lc");
  for (const g of groups) {{
    const ev = g.s.eval;
    if (ev.length >= 2) {{
      const d = ev.map((p,i)=> (i?"L":"M")+sx(getX(p,g)).toFixed(1)+","+sy(p.wr).toFixed(1)).join(" ");
      svg.appendChild(el("path", {{d, fill:"none", stroke:g.c, "stroke-width":"2.2", "stroke-dasharray":g.dash||""}}));
    }}
    for (const p of ev) {{
      const cx = sx(getX(p,g)), cy = sy(p.wr);
      svg.appendChild(el("line", {{x1:cx, x2:cx, y1:sy(p.lo), y2:sy(p.hi), stroke:g.c, "stroke-opacity":"0.25", "stroke-width":"1"}}));
      const c = el("circle", {{cx, cy, r: lcMode==="all"?2.6:3.5, fill:g.c, stroke:"#0b1120", "stroke-width":"0.8", style:"cursor:pointer"}});
      c.addEventListener("mouseenter", () => {{
        tip.textContent = `${{p.st}} @ ${{getX(p,g).toFixed(2)}}M 步 | dev-256: ${{p.wr.toFixed(2)}}% (${{p.wins}}/256, CI [${{p.lo.toFixed(1)}}%, ${{p.hi.toFixed(1)}}%]) | 均 Ante ${{p.ante}}`;
      }});
      svg.appendChild(c);
    }}
  }}
}}

// 2. Survival Curve
let survMode = "cum";
function drawSurv() {{
  const svg = document.getElementById("svg-surv");
  const leg = document.getElementById("surv-legend");
  svg.innerHTML = ""; leg.innerHTML = "";
  const W=620, H=275, L=44, R=18, T=16, B=34, pw=W-L-R, ph=H-T-B;
  const labels = survMode === "cum"
    ? ["A1","A2","A3","A4","A5","A6","A7","A8","WIN"]
    : ["A1","A2","A3","A4","A5","A6","A7","A8"];
  const n = labels.length;
  const maxY = survMode === "cum" ? 100 : 40;
  const sx = i => L + (i / (n - 1)) * pw;
  const sy = y => T + ph - (Math.min(maxY, Math.max(0, y)) / maxY) * ph;

  for (let y=0; y<=maxY; y+=(survMode==="cum"?20:10)) {{
    svg.appendChild(el("line", {{x1:L, x2:W-R, y1:sy(y), y2:sy(y), stroke:"#334155", "stroke-opacity":"0.45"}}));
    svg.appendChild(el("text", {{x:L-6, y:sy(y)+3.5, "text-anchor":"end", fill:"#94a3b8", "font-size":"10"}}, y+"%"));
  }}
  labels.forEach((lb, i) => {{
    svg.appendChild(el("line", {{x1:sx(i), x2:sx(i), y1:T, y2:T+ph, stroke:"#334155", "stroke-opacity":"0.22"}}));
    svg.appendChild(el("text", {{x:sx(i), y:H-10, "text-anchor":"middle", fill:"#cbd5e1", "font-size":"10.5", "font-weight":lb==="WIN"?"700":"400"}}, lb));
  }});

  const valsOf = c => survMode === "cum"
    ? c.pts
    : c.pts.slice(0,8).map((v,i)=> v>0 ? +(((v - c.pts[i+1]) / v) * 100).toFixed(1) : 0);

  for (const c of D.surv) {{
    const vs = valsOf(c);
    const d = vs.map((v,i)=> (i?"L":"M")+sx(i).toFixed(1)+","+sy(v).toFixed(1)).join(" ");
    svg.appendChild(el("path", {{d, fill:"none", stroke:c.color, "stroke-width":c.w, "stroke-dasharray":c.dash}}));
    vs.forEach((v,i)=> svg.appendChild(el("circle", {{cx:sx(i), cy:sy(v), r:2.5, fill:c.color}})));
    const sp = document.createElement("span");
    sp.className = "inline-flex items-center gap-1";
    sp.innerHTML = `<i style="width:12px;border-top:${{c.w}}px ${{c.dash?'dashed':'solid'}} ${{c.color}};display:inline-block"></i>${{c.name}}`;
    leg.appendChild(sp);
  }}

  const tip = document.getElementById("tip-surv");
  labels.forEach((lb, i) => {{
    const rx = sx(i) - pw/(2*(n-1));
    const rect = el("rect", {{x:Math.max(L,rx), y:T, width:pw/(n-1), height:ph, fill:"transparent", style:"cursor:crosshair"}});
    rect.addEventListener("mouseenter", () => {{
      const parts = D.surv.map(c => `${{c.name.split(" (")[0].replace("v2 ","")}}: ${{valsOf(c)[i].toFixed(1)}}%`);
      tip.textContent = `[${{lb}} ${{survMode==='cum'?'存活':'淘汰'}}] ` + parts.slice(-4).join(" | ");
    }});
    svg.appendChild(rect);
  }});
}}

// 3. Cross-Stake Heatmap
function drawMatrix() {{
  const wrap = document.getElementById("matrix-wrap");
  const m = D.matrix;
  const rows = [
    ["v1_s2_final", "RL v1 (旧引擎 69.2%)"],
    ["stake1_white", "v2.1 Stake 1 Champ"],
    ["stake2_red", "v2.1 Stake 2 Champ"],
    ["stake3_green", "v2.1 Stake 3 Best (2×)"],
  ].filter(([k]) => m[k]);
  const cols = [["1","S1 White"],["2","S2 Red"],["3","S3 Green"],["6","S6 Purple"],["8","S8 Gold"]];
  if (!rows.length) {{
    wrap.innerHTML = '<div class="text-xs p-4" style="color:var(--muted-fb)">暂无跨难度矩阵数据</div>';
    return;
  }}
  let html = '<table class="w-full border-collapse"><thead><tr><th>检查点 \\\\ 测试难度</th>';
  for (const [,cn] of cols) html += `<th style="text-align:center">${{cn}}</th>`;
  html += '</tr></thead><tbody>';
  for (const [rk, rname] of rows) {{
    html += `<tr><td style="font-weight:600;white-space:nowrap">${{rname}}</td>`;
    for (const [ck] of cols) {{
      const cell = m[rk][ck];
      if (!cell) {{ html += '<td style="text-align:center">—</td>'; continue; }}
      const pct = cell.wr * 100;
      const alpha = Math.min(0.72, 0.06 + (pct / 80) * 0.66);
      const bg = pct >= 60 ? `rgba(16,185,129,${{alpha.toFixed(2)}})`
               : pct >= 30 ? `rgba(56,189,248,${{alpha.toFixed(2)}})`
               : pct > 0   ? `rgba(245,158,11,${{alpha.toFixed(2)}})`
               : `rgba(100,116,139,0.12)`;
      html += `<td style="text-align:center;background:${{bg}};border:1px solid var(--border-fb);border-radius:4px">
        <div style="font-weight:700;font-size:13px">${{pct.toFixed(1)}}%</div>
        <div style="font-size:10px;opacity:0.82">A${{cell.ante}} · ${{cell.wins}}/256</div>
      </td>`;
    }}
    html += '</tr>';
  }}
  html += '</tbody></table>';
  wrap.innerHTML = html;
}}

// 4. Diagnostics
let dgKey = "ent";
function drawDiag() {{
  const svg = document.getElementById("svg-diag");
  svg.innerHTML = "";
  const W=620, H=245, L=44, R=14, T=16, B=32, pw=W-L-R, ph=H-T-B;
  const segs = [
    {{s:D.series.v1_s1, c:"#a78bfa"}}, {{s:D.series.v1_s2, c:"#c084fc"}},
    {{s:D.series.v2_t4, c:"#38bdf8"}}, {{s:D.series.v2_l4, c:"#38bdf8"}},
    {{s:D.series.s2_r1, c:"#f43f5e"}}, {{s:D.series.s2_r2, c:"#fb7185"}},
    {{s:D.series.s3_r1, c:"#10b981"}}, {{s:D.series.s3_r2, c:"#34d399"}},
    {{s:D.series.s3_r3, c:"#059669"}}, {{s:D.series.s3_r4, c:"#6ee7b7"}},
  ];
  let maxX=1, minY=0, maxY=1.2;
  const vals = [];
  for (const g of segs) for (const p of g.s.ppo) {{ maxX = Math.max(maxX, p.s); vals.push(p[dgKey]); }}
  if (dgKey === "ent") {{ minY=0; maxY=1.2; }}
  else if (dgKey === "kl") {{ minY=0; maxY=0.04; }}
  else if (dgKey === "vf") {{ minY=0; maxY=Math.min(12, Math.max(6, Math.ceil(Math.max(...vals)))); }}
  else {{ minY=3; maxY=8; }}
  const sx = x => L + (x/maxX)*pw;
  const sy = y => T + ph - ((Math.min(maxY, Math.max(minY, y))-minY)/(maxY-minY))*ph;

  for (let i=0; i<=4; i++) {{
    const yv = minY + (maxY-minY)*i/4;
    svg.appendChild(el("line", {{x1:L, x2:W-R, y1:sy(yv), y2:sy(yv), stroke:"#334155", "stroke-opacity":"0.45"}}));
    svg.appendChild(el("text", {{x:L-6, y:sy(yv)+3.5, "text-anchor":"end", fill:"#94a3b8", "font-size":"10"}}, dgKey==="kl"?yv.toFixed(3):yv.toFixed(1)));
  }}
  for (const mk of D.stage_markers) {{
    if (mk.x <= maxX) {{
      svg.appendChild(el("line", {{x1:sx(mk.x), x2:sx(mk.x), y1:T, y2:T+ph, stroke:"#64748b", "stroke-dasharray":"2,3"}}));
      svg.appendChild(el("text", {{x:sx(mk.x)+2, y:T+10, fill:"#94a3b8", "font-size":"8.5"}}, mk.label));
    }}
  }}
  if (dgKey === "ent") {{
    svg.appendChild(el("line", {{x1:L, x2:W-R, y1:sy(0.70), y2:sy(0.70), stroke:"#f59e0b", "stroke-dasharray":"4,3"}}));
    svg.appendChild(el("text", {{x:W-R-2, y:sy(0.70)-3, "text-anchor":"end", fill:"#f59e0b", "font-size":"9"}}, "ent-cap 0.70 (v1 曾飘至 1.075)"));
  }}
  const tip = document.getElementById("tip-diag");
  for (const g of segs) {{
    if (g.s.ppo.length < 2) continue;
    const d = g.s.ppo.map((p,i)=> (i?"L":"M")+sx(p.s).toFixed(1)+","+sy(p[dgKey]).toFixed(1)).join(" ");
    svg.appendChild(el("path", {{d, fill:"none", stroke:g.c, "stroke-width":"1.8"}}));
    for (const p of g.s.ppo.filter((_,idx)=>idx%4===0)) {{
      const c = el("circle", {{cx:sx(p.s), cy:sy(p[dgKey]), r:3.5, fill:"transparent", style:"cursor:pointer"}});
      c.addEventListener("mouseenter", ()=> tip.textContent = `${{p.st}} @ ${{p.s.toFixed(2)}}M | ent=${{p.ent}} kl=${{p.kl}} vf=${{p.vf}} ante=${{p.ante}} sps=${{p.sps}}`);
      svg.appendChild(c);
    }}
  }}
  for (let i=0; i<=5; i++) {{
    const xv = maxX*i/5;
    svg.appendChild(el("text", {{x:sx(xv), y:H-10, "text-anchor":"middle", fill:"#94a3b8", "font-size":"10"}}, xv.toFixed(0)+"M"));
  }}
}}

// 5. Boss Breakdown
function initBoss() {{
  const sel = document.getElementById("boss-sel");
  for (const [k,v] of Object.entries(D.boss)) {{
    const opt = document.createElement("option");
    opt.value = k; opt.textContent = v.label;
    sel.appendChild(opt);
  }}
  sel.value = D.boss["stake3_green_on_stake1"] ? "stake3_green_on_stake1" : "s1_w";
  sel.addEventListener("change", drawBoss);
  drawBoss();
}}
function drawBoss() {{
  const key = document.getElementById("boss-sel").value;
  const ds = D.boss[key];
  document.getElementById("boss-sub").textContent = ds.label;
  const svg = document.getElementById("svg-boss");
  svg.innerHTML = "";
  const W=620, H=245, L=118, R=64, T=12, B=14, pw=W-L-R;
  const items = ds.items;
  const maxV = Math.max(1, ...items.map(x=>x[1]));
  const rowH = (H - T - B) / items.length;
  items.forEach(([name, cnt], i) => {{
    const y = T + i * rowH + 4;
    const bh = Math.max(12, rowH - 8);
    const bw = (cnt / maxV) * pw;
    const col = name==="Violet Vessel" ? "#f43f5e" : name==="Amber Acorn" ? "#f59e0b" : name==="The Wall" ? "#a78bfa" : "#38bdf8";
    svg.appendChild(el("text", {{x:L-8, y:y+bh/2+3.5, "text-anchor":"end", fill:"#e2e8f0", "font-size":"11"}}, name));
    svg.appendChild(el("rect", {{x:L, y, width:bw, height:bh, rx:4, fill:col, "fill-opacity":"0.85"}}));
    svg.appendChild(el("text", {{x:L+bw+6, y:y+bh/2+3.5, fill:"#cbd5e1", "font-size":"10.5", "font-family":"monospace"}}, `${{cnt}} (${{(cnt/ds.total_loss*100).toFixed(1)}}%)`));
  }});
}}

// 6. Systems Profiling vs Weight Norms
let sysMode = "hw";
function drawSys() {{
  const svg = document.getElementById("svg-sys");
  svg.innerHTML = "";
  const W=620, H=245;
  if (sysMode === "hw") {{
    document.getElementById("sys-sub").textContent = "单批 16,384 步耗时拆解（青=CPU Rollout，紫=GPU 反传；越短越快）";
    const L=195, R=85, T=14, B=24, pw=W-L-R;
    const maxT = 40;
    const rowH = (H-T-B)/D.hw.length;
    D.hw.forEach((h, i) => {{
      const y = T + i*rowH + 5, bh = Math.max(14, rowH-10);
      const rw = (h.roll/maxT)*pw, ow = (h.opt/maxT)*pw;
      svg.appendChild(el("text", {{x:L-8, y:y+bh/2+3.5, "text-anchor":"end", fill:"#e2e8f0", "font-size":"10.5"}}, h.name));
      svg.appendChild(el("rect", {{x:L, y, width:rw, height:bh, rx:3, fill:"#38bdf8"}}));
      svg.appendChild(el("rect", {{x:L+rw, y, width:ow, height:bh, rx:3, fill:"#a78bfa"}}));
      svg.appendChild(el("text", {{x:L+rw+ow+6, y:y+bh/2+3.5, fill:"#10b981", "font-size":"10", "font-family":"monospace"}}, `${{h.sps}} sps`));
    }});
    svg.appendChild(el("text", {{x:L, y:H-6, fill:"#38bdf8", "font-size":"9.5"}}, "■ CPU Rollout (s)"));
    svg.appendChild(el("text", {{x:L+115, y:H-6, fill:"#a78bfa", "font-size":"9.5"}}, "■ GPU Opt (s)"));
  }} else {{
    document.getElementById("sys-sub").textContent = "零误差 (0.00e+00) 扩容模块从 0 唤醒后的权重 L2 范数变化";
    const L=44, R=18, T=16, B=34, pw=W-L-R, ph=H-T-B;
    const sx = i => L + (i/(D.norms.length-1))*pw;
    const sy = v => T + ph - (v/7.0)*ph;
    for (let y=0; y<=7; y+=1.4) {{
      svg.appendChild(el("line", {{x1:L, x2:W-R, y1:sy(y), y2:sy(y), stroke:"#334155", "stroke-opacity":"0.45"}}));
      svg.appendChild(el("text", {{x:L-6, y:sy(y)+3.5, "text-anchor":"end", fill:"#94a3b8", "font-size":"10"}}, y.toFixed(1)));
    }}
    const keys = [
      ["ca","#38bdf8","Cross-Attn out_proj"],
      ["a2f","#10b981","Self-Attn#3 ff2"],
      ["a2p","#a78bfa","Self-Attn#3 proj"],
      ["stk","#f59e0b","Stake/Sticker state_in (×10)"],
    ];
    keys.forEach(([k, col, lb], ki) => {{
      const scale = k==="stk" ? 10 : 1;
      const d = D.norms.map((r,i)=> (i?"L":"M")+sx(i)+","+sy(r[k]*scale)).join(" ");
      svg.appendChild(el("path", {{d, fill:"none", stroke:col, "stroke-width":"2.4"}}));
      D.norms.forEach((r,i)=> {{
        svg.appendChild(el("circle", {{cx:sx(i), cy:sy(r[k]*scale), r:3.5, fill:col}}));
        svg.appendChild(el("text", {{x:sx(i), y:sy(r[k]*scale)-7, "text-anchor":"middle", fill:col, "font-size":"9", "font-family":"monospace"}}, r[k].toFixed(2)));
      }});
      svg.appendChild(el("text", {{x:L+ki*140, y:T+10, fill:col, "font-size":"9.5"}}, "● "+lb));
    }});
    D.norms.forEach((r,i)=> svg.appendChild(el("text", {{x:sx(i), y:H-10, "text-anchor":"middle", fill:"#cbd5e1", "font-size":"10"}}, r.ckpt)));
  }}
}}

// 7. Cert table
function drawCerts() {{
  const tb = document.getElementById("cert-tbody");
  const f = v => v===null || v===undefined ? "—" : v.toFixed(2)+"%";
  for (const r of D.cert_rows) {{
    const tr = document.createElement("tr");
    if (r.name.includes("Champ") || r.name.includes("反向迁移")) tr.style.background = "rgba(56,189,248,0.06)";
    const dgStr = r.dg===null || r.dg===undefined ? "—" : (r.dg>=0?`+${{r.dg.toFixed(2)}} pt`:`${{r.dg.toFixed(2)}} pt`);
    tr.innerHTML = `<td style="font-weight:600">${{r.name}}</td><td>${{r.engine}}</td><td>${{r.stake}}</td>
      <td class="num" style="font-weight:700;color:${{(r.gd1||0)>=60?'#10b981':'inherit'}}">${{f(r.gd1)}}</td>
      <td style="font-family:monospace;font-size:11px">${{r.ci}}</td>
      <td class="num">${{f(r.sd1)}}</td><td class="num">${{f(r.gd0)}}</td>
      <td class="num" style="color:${{(r.dg||0)>0?'#10b981':'#94a3b8'}}">${{dgStr}}</td>
      <td class="num">${{r.ante?r.ante.toFixed(2):'—'}}</td>
      <td style="font-size:11px;color:var(--muted-fb)">${{r.note}}</td>`;
    tb.appendChild(tr);
  }}
}}

// Wire buttons
document.querySelectorAll("[data-lc]").forEach(b => b.addEventListener("click", () => {{
  document.querySelectorAll("[data-lc]").forEach(x=>x.classList.remove("active"));
  b.classList.add("active"); lcMode = b.dataset.lc; drawLC();
}}));
document.getElementById("chk-samp").addEventListener("change", drawLC);
document.getElementById("surv-cum").addEventListener("click", () => {{
  survMode="cum"; document.getElementById("surv-cum").classList.add("active"); document.getElementById("surv-haz").classList.remove("active"); drawSurv();
}});
document.getElementById("surv-haz").addEventListener("click", () => {{
  survMode="haz"; document.getElementById("surv-haz").classList.add("active"); document.getElementById("surv-cum").classList.remove("active"); drawSurv();
}});
document.querySelectorAll("[data-dg]").forEach(b => b.addEventListener("click", () => {{
  document.querySelectorAll("[data-dg]").forEach(x=>x.classList.remove("active"));
  b.classList.add("active"); dgKey = b.dataset.dg; drawDiag();
}}));
document.getElementById("sys-hw").addEventListener("click", () => {{
  sysMode="hw"; document.getElementById("sys-hw").classList.add("active"); document.getElementById("sys-norm").classList.remove("active"); drawSys();
}});
document.getElementById("sys-norm").addEventListener("click", () => {{
  sysMode="norm"; document.getElementById("sys-norm").classList.add("active"); document.getElementById("sys-hw").classList.remove("active"); drawSys();
}});

drawLC(); drawSurv(); drawMatrix(); drawDiag(); initBoss(); drawSys(); drawCerts();
</script>
</body>
</html>
"""
    (BRAIN / "balatro_rl_dashboard.html").write_text(html, encoding="utf-8")

    # Compact inline survival curve artifact
    inline_data = json.dumps({"surv": surv_curves}, ensure_ascii=False)
    inline_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Balatro Sim2Real v2 存活曲线 (Stake 1→3)</title>
  <style>
    :root {{ --bg: var(--background,#0b1120); --fg: var(--foreground,#e2e8f0); --card: var(--card,#111827); --bd: var(--border,#243045); --mt: var(--muted-foreground,#94a3b8); }}
    body {{ margin:0; padding:14px; background:var(--bg); color:var(--fg); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
    .box {{ background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:14px; max-width:760px; margin:auto; }}
    .top {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px; }}
    h3 {{ margin:0; font-size:14px; }}
    .sub {{ font-size:11px; color:var(--mt); margin:2px 0 8px; }}
    .leg {{ display:flex; flex-wrap:wrap; gap:10px; font-size:11px; color:var(--mt); margin-top:6px; }}
    button {{ font-size:11px; padding:3px 8px; cursor:pointer; background:transparent; color:var(--mt); border:1px solid var(--bd); border-radius:4px; }}
    button.on {{ background:#38bdf8; color:#082f49; border-color:#38bdf8; font-weight:600; }}
  </style>
</head>
<body>
  <div class="box">
    <div class="top">
      <div>
        <h3>Ante 1 → WIN 存活曲线对比（严格 Sim2Real v2 · test-1024）</h3>
        <div class="sub" id="itip">White {best_white_wr*100:.2f}% · Red {s2_cert['test_greedy_drag']['win_rate']*100:.2f}% · Green (2×) {s3_cert['test_greedy_drag']['win_rate']*100:.2f}% · Heuristic 30.27%</div>
      </div>
      <div>
        <button id="bc" class="on">累计存活率</button>
        <button id="bh">单层淘汰率</button>
      </div>
    </div>
    <svg id="isvg" viewBox="0 0 680 260" style="width:100%;height:auto;display:block"></svg>
    <div class="leg" id="ileg"></div>
  </div>
<script>
const S = {inline_data}.surv;
const NS = "http://www.w3.org/2000/svg";
const el=(t,a={{}},tx=null)=>{{const n=document.createElementNS(NS,t);for(const[k,v]of Object.entries(a))n.setAttribute(k,v);if(tx!==null)n.textContent=tx;return n;}};
let mode="c";
function draw(){{
  const svg=document.getElementById("isvg"), leg=document.getElementById("ileg");
  svg.innerHTML=""; leg.innerHTML="";
  const W=680,H=260,L=42,R=16,T=14,B=30,pw=W-L-R,ph=H-T-B;
  const lbs=mode==="c"?["A1","A2","A3","A4","A5","A6","A7","A8","WIN"]:["A1","A2","A3","A4","A5","A6","A7","A8"];
  const maxY=mode==="c"?100:40, sx=i=>L+i/(lbs.length-1)*pw, sy=y=>T+ph-Math.min(maxY,Math.max(0,y))/maxY*ph;
  for(let y=0;y<=maxY;y+=(mode==="c"?20:10)){{
    svg.appendChild(el("line",{{x1:L,x2:W-R,y1:sy(y),y2:sy(y),stroke:"#334155","stroke-opacity":"0.45"}}));
    svg.appendChild(el("text",{{x:L-6,y:sy(y)+3.5,"text-anchor":"end",fill:"#94a3b8","font-size":"10"}},y+"%"));
  }}
  lbs.forEach((lb,i)=>svg.appendChild(el("text",{{x:sx(i),y:H-8,"text-anchor":"middle",fill:"#cbd5e1","font-size":"10.5"}},lb)));
  const vo=c=>mode==="c"?c.pts:c.pts.slice(0,8).map((v,i)=>v>0?+((v-c.pts[i+1])/v*100).toFixed(1):0);
  S.forEach(c=>{{
    const vs=vo(c);
    svg.appendChild(el("path",{{d:vs.map((v,i)=>(i?"L":"M")+sx(i).toFixed(1)+","+sy(v).toFixed(1)).join(" "),fill:"none",stroke:c.color,"stroke-width":c.w,"stroke-dasharray":c.dash}}));
    vs.forEach((v,i)=>svg.appendChild(el("circle",{{cx:sx(i),cy:sy(v),r:2.6,fill:c.color}})));
    const sp=document.createElement("span");
    sp.innerHTML=`<i style="width:12px;border-top:${{c.w}}px ${{c.dash?'dashed':'solid'}} ${{c.color}};display:inline-block;margin-right:4px;vertical-align:middle"></i>${{c.name}}`;
    leg.appendChild(sp);
  }});
  const tip=document.getElementById("itip");
  lbs.forEach((lb,i)=>{{
    const r=el("rect",{{x:Math.max(L,sx(i)-pw/(2*(lbs.length-1))),y:T,width:pw/(lbs.length-1),height:ph,fill:"transparent",style:"cursor:crosshair"}});
    r.addEventListener("mouseenter",()=>tip.textContent=`[${{lb}}] `+S.map(c=>`${{c.name.split(" (")[0].replace("v2 ","")}}: ${{vo(c)[i].toFixed(1)}}%`).join(" | "));
    svg.appendChild(r);
  }});
}}
document.getElementById("bc").onclick=()=>{{mode="c";bc.className="on";bh.className="";draw();}};
document.getElementById("bh").onclick=()=>{{mode="h";bh.className="on";bc.className="";draw();}};
draw();
</script>
</body>
</html>
"""
    (BRAIN / "survival_curve_inline.html").write_text(inline_html, encoding="utf-8")
    print(f"Wrote {BRAIN / 'balatro_rl_dashboard.html'} ({len(html)/1024:.1f} KB) and survival_curve_inline.html ({len(inline_html)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
