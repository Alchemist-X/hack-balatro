#!/usr/bin/env python3
"""24/7 always-on Colab Stake 1->8 Gauntlet supervisor for Huginn/Raven server.

Runs inside `tmux` on Raven (`/data/raven/hack-balatro-gauntlet/`):
  - Every `--interval` sec (default 480s = 8m): refreshes Colab status, sends a tiny
    keepalive exec if kernel is IDLE, checks CU spend cap & disk free space,
    downloads train log, gauntlet_summary.json, per-round metrics.jsonl, active
    round best.pt (on >= +1.5% dev jump), stake*_best.pt (on val-512 improvement),
    cleared stake*_test1024.json, and stake*_champion.pt.
  - Enforces Huginn shared permission rule (`chmod a+rX,g+rwX`) on /data/raven outputs.
    NEVER touches or exposes credentials (which live privately in ~/.config/ with 0600).
  - Auto-stops Colab session immediately upon clean completion (`/content/train_v2.done`,
    `highest_cleared_stake >= --max-stake`, `--max-wall-hours`, or `--max-cu-spend`).
  - If `--auto-resume` is enabled and Colab preempts/drops the VM (or `--session auto`
    for initial launch), automatically probes G4 -> A100 -> A100-hm -> L4 (rate <= max-rate),
    uploads repo bundle + best current checkpoint, rebuilds Rust, and resumes from the
    exact interrupted Stake with a fresh disjoint `--seed-epoch`!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

STAKE_NAMES = {
    1: "white", 2: "red", 3: "green", 4: "black",
    5: "blue", 6: "purple", 7: "orange", 8: "gold",
}

REM_ROOT = "/content/hack-balatro/results/rl_runs/stake_gauntlet"
REPROVISION_CANDIDATES = [
    ("H100", False, "balatro-h100-v4",   11000),
    ("G4",   False, "balatro-g4-v4",     10500),
    ("A100", False, "balatro-a100-v4",    3050),
    ("A100", True,  "balatro-a100hm-v4",  3050),
    ("L4",   False, "balatro-l4-v4",      1950),
]
GPU_TIER_RANK = {
    "H100": 0,
    "G4": 1,
    "A100": 2,
    "A100-hm": 3,
    "L4": 4,
    "T4": 5,
}


def gpu_rank(label: str | None) -> int:
    if not label:
        return 5
    s = label.strip().upper()
    if "H100" in s:
        return 0
    if "G4" in s or "RTX" in s:
        return 1
    if "A100" in s:
        return 3 if "HM" in s else 2
    if "L4" in s:
        return 4
    return 5


def parse_hardware_label(status_line: str) -> str | None:
    m = re.search(r"Hardware:\s*([A-Za-z0-9_-]+)", status_line)
    if not m:
        return None
    hw = m.group(1).strip()
    if "High-RAM" in status_line and hw.upper() == "A100":
        return "A100-hm"
    return hw


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def run(cmd: list[str], timeout: int = 45, env: dict | None = None) -> tuple[int, str, str]:
    e = os.environ.copy()
    e["PATH"] = f"{Path.home() / '.local' / 'bin'}:{e.get('PATH', '')}"
    if env:
        e.update(env)
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"TIMEOUT({timeout}s)"
    except Exception as ex:
        return -2, "", repr(ex)


def clean_lines(s: str) -> list[str]:
    return [
        ln for ln in s.splitlines()
        if not ln.startswith("[colab] A new version")
        and not ln.startswith("[colab] Run 'colab")
        and not ln.startswith("[colab] To silence")
        and ln.strip()
    ]


def parse_usage_cu(uout: str) -> tuple[float | None, float | None]:
    balance: float | None = None
    rate: float | None = None
    for ln in clean_lines(uout):
        low = ln.lower()
        if "balance" in low:
            m = re.search(r"(\d+(?:\.\d+)?)", ln.split(":", 1)[-1])
            if m:
                balance = float(m.group(1))
        if "usage rate:" in low:
            m = re.search(r"(\d+(?:\.\d+)?)", ln.split(":", 1)[-1])
            if m:
                rate = float(m.group(1))
    return balance, rate


def ensure_shared_perms(work_dir: Path) -> None:
    subprocess.run(["chmod", "-R", "a+rX,g+rwX", str(work_dir)], check=False, stderr=subprocess.DEVNULL)


def prune_old_round_ckpts(work_dir: Path, min_free_gb: float, max_round_ckpts: int) -> None:
    ckpt_dir = work_dir / "checkpoints"
    if not ckpt_dir.exists():
        return
    free_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
    round_pts = sorted(ckpt_dir.glob("*_round*_best.pt"), key=lambda p: p.stat().st_mtime)
    if not round_pts:
        return
    removed = 0
    while round_pts and (len(round_pts) > max_round_ckpts or (free_gb < min_free_gb and len(round_pts) > 2)):
        victim = round_pts.pop(0)
        # Safety invariant: NEVER touch champion or top-level stake*_best.pt
        if "_round" not in victim.name or "champion" in victim.name:
            continue
        sz_mb = victim.stat().st_size / 1e6
        try:
            victim.unlink()
            removed += 1
            free_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
            log(f"  [DISK-GUARD] Pruned old intermediate {victim.name} ({sz_mb:.1f} MB); free={free_gb:.1f} GB")
        except Exception as ex:
            log(f"  [DISK-GUARD] warn deleting {victim.name}: {ex}")
            break
    if free_gb < min_free_gb and removed == 0:
        log(f"  [DISK-GUARD] WARN free={free_gb:.1f} GB < {min_free_gb:.1f} GB (no prunable round ckpts)")


def dl(session: str, rem: str, loc: Path, timeout: int = 90) -> tuple[bool, int | str]:
    loc.parent.mkdir(parents=True, exist_ok=True)
    tmp = loc.with_name(loc.name + ".part")
    rc, _, err = run(["colab", "--auth=adc", "download", "-s", session, rem, str(tmp)], timeout=timeout)
    if rc == 0 and tmp.exists() and tmp.stat().st_size > 0:
        os.replace(tmp, loc)
        os.chmod(loc, 0o664)
        return True, loc.stat().st_size
    if tmp.exists():
        tmp.unlink()
    return False, err[-140:]


def stop_session(session: str) -> None:
    if not session or session == "auto":
        return
    log(f"STOPPING Colab session '{session}'...")
    rc, out, err = run(["colab", "--auth=adc", "stop", "-s", session], timeout=60)
    log(f"stop rc={rc} out={' | '.join(clean_lines(out))[-160:]} err={err[-120:]}")
    _, sout, _ = run(["colab", "--auth=adc", "sessions"], timeout=30)
    _, uout, _ = run(["colab", "--auth=adc", "usage"], timeout=30)
    log(f"VERIFY sessions: {' | '.join(clean_lines(sout))}")
    for ln in clean_lines(uout):
        if any(k in ln.lower() for k in ("balance", "rate", "active")):
            log(f"VERIFY usage: {ln}")


def run_tag(state: dict, args: argparse.Namespace) -> str:
    prefix = f"{args.wave_tag}_" if args.wave_tag else ""
    idx = max(0, int(state.get("launch_count", 1)) - 1)
    return f"{prefix}run{idx}"


def pick_resume_checkpoint(work_dir: Path, state: dict, args: argparse.Namespace) -> tuple[int, Path]:
    ckpt_dir = work_dir / "checkpoints"
    started_epoch = float(state.get("started_epoch", 0.0))
    cur_stake = max(args.start_stake, int(state.get("current_stake", args.start_stake)))
    highest_cleared = int(state.get("highest_cleared", args.start_stake - 1))
    launch_count = int(state.get("launch_count", 0))
    init_bundle = work_dir / "bundle" / args.init_ckpt_name

    # On initial launch of this wave, ALWAYS start from the explicit init checkpoint!
    if launch_count == 0 and init_bundle.exists() and init_bundle.stat().st_size > 10_000_000:
        return args.start_stake, init_bundle

    sn = STAKE_NAMES.get(cur_stake, "white")
    # 1. Prefer compact weights-only (*_best_w.pt, ~41 MB) saved DURING THIS wave for fast reliable Colab upload
    st_best_w = ckpt_dir / f"stake{cur_stake}_{sn}_best_w.pt"
    st_best = ckpt_dir / f"stake{cur_stake}_{sn}_best.pt"
    if (
        st_best_w.exists()
        and st_best_w.stat().st_size > 10_000_000
        and st_best_w.stat().st_mtime >= started_epoch
        and (not st_best.exists() or st_best_w.stat().st_mtime + 120 >= st_best.stat().st_mtime)
    ):
        return cur_stake, st_best_w
    if st_best.exists() and st_best.stat().st_size > 10_000_000 and st_best.stat().st_mtime >= started_epoch:
        return cur_stake, st_best

    # 2. Else latest active round best saved DURING THIS wave for cur_stake
    wave_prefix = f"{args.wave_tag}_" if args.wave_tag else ""
    round_pts = sorted(
        [
            p for p in ckpt_dir.glob(f"{wave_prefix}stake{cur_stake}_{sn}_round*_best.pt")
            if p.stat().st_size > 10_000_000 and p.stat().st_mtime >= started_epoch
        ],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if round_pts:
        return cur_stake, round_pts[0]

    # 3. Else highest cleared champion at or above start_stake
    for st in range(max(highest_cleared, cur_stake), args.start_stake - 1, -1):
        sn_i = STAKE_NAMES[st]
        cp = ckpt_dir / f"stake{st}_{sn_i}_champion.pt"
        if cp.exists() and cp.stat().st_size > 10_000_000 and cp.stat().st_mtime >= started_epoch:
            next_st = min(args.max_stake, st + 1) if st <= highest_cleared else st
            return next_st, cp

    # 4. Fallback to wave init bundle (e.g. if interrupted before completing round 1)
    if init_bundle.exists() and init_bundle.stat().st_size > 10_000_000:
        return cur_stake, init_bundle

    # 5. Last-resort fallback to any existing champion / best
    for st in range(max(highest_cleared, cur_stake), 0, -1):
        sn_i = STAKE_NAMES[st]
        for suf in ("champion", "best"):
            cp = ckpt_dir / f"stake{st}_{sn_i}_{suf}.pt"
            if cp.exists() and cp.stat().st_size > 10_000_000:
                next_st = min(args.max_stake, st + 1) if (suf == "champion" and st <= highest_cleared) else st
                return next_st, cp
    return max(1, cur_stake), init_bundle


def _launch_on_assigned_session(
    sess: str,
    label: str,
    est_sps: int,
    rate: float | None,
    bal: float | None,
    work_dir: Path,
    state: dict,
    rem_min: float,
    args: argparse.Namespace,
) -> bool:
    """Upload bundle + best resume checkpoint to an already-assigned Colab session and start detached gauntlet."""
    start_stake, ckpt_path = pick_resume_checkpoint(work_dir, state, args)
    bundle_tar = work_dir / "bundle" / "hack-balatro-v2.tar.gz"
    if not bundle_tar.exists() or not ckpt_path.exists():
        log(f"ERROR: missing bundle ({bundle_tar.exists()}) or ckpt ({ckpt_path.exists()}: {ckpt_path})")
        return False

    launch_idx = int(state.get("launch_count", 0))
    seed_epoch_eff = args.seed_epoch + launch_idx
    dev_stop_wr = max(0.635, args.target_wr + 0.035) if args.v3 else (max(0.61, args.target_wr + 0.01) if args.dev_seeds >= 512 else max(0.625, args.target_wr + 0.025))

    # v4.5/v4.6/v5.0/v5.1: Fast large-VRAM GPUs (G4 96GB / H100 80GB >= 8k sps):
    #   - --continuous: single uninterrupted PPO session per Stake (zero restarts, zero buffer/compile wipes!)
    #   - --macro-mc (v5.1): full-episode waited G=8 same-seed counterfactual GRPO on PreBlind/Shop/Pack + Dual-Clip 2.0
    #   - T=256 rollout + minibatch=8192 + aux-buf-every=1 + audit-seeds=512
    is_fast_big_gpu = est_sps >= 8000
    aux_every = 1 if is_fast_big_gpu else 2
    r_len = 256 if is_fast_big_gpu else 128
    mb_sz = 8192 if is_fast_big_gpu else 4096
    aud_seeds = 512 if is_fast_big_gpu else 256
    # v6.0: Zero-diff deep plastic expansion (~14.8M: 4 ResBlocks, 6 Cand attn, 2-hop Joker attn, Shop-ID Critic)
    #       + two-speed plasticity LR (4.0x on new layers, ~6e-6 on pretrained trunk) + Window-Peak SWA/Soup
    #       + debiased Macro-MC GRPO (uniform at >=25% WR, lr_scale=0.10, every=2) + sil_coef=0.007 @ aux_buf_every=1!
    grpo_c = 0.08 if is_fast_big_gpu else 0.15
    sil_c = 0.007 if is_fast_big_gpu else 0.014
    sil_cap = 49152 if is_fast_big_gpu else 36864
    cont_flags = (
        "--continuous --confirm-steps 24000000 --kl-target 0.0080 "
        "--upgrade-v6 --new-layer-lr-mult 4.0 "
        "--macro-mc --macro-mc-grpo-weight 0.65 --macro-mc-lr-scale 0.10 "
        "--macro-mc-max-steps 1 --macro-mc-every 2 --dual-clip 2.0 "
        "--forced-branch-prob 0.35 --macro-ei --macro-ei-every 12 --macro-ei-coef 0.035 "
        if is_fast_big_gpu
        else ""
    )
    v3_flags = (
        f"  --v3 {cont_flags}--rollout-len {r_len} --reward-scale 0.025 --early-loss-scale 1.25 "
        f"--interest-scale 0.0 --hoard-death-penalty 0.20 "
        f"--seed-group-size 8 --grpo-coef {grpo_c} --sil-coef {sil_c} --sil-cap {sil_cap} --replay-frac 0.08 "
        f"--phase-ent --new-col-lr-mult 4.0 --rare-macro-eps 0.08 "
        f"--aux-buf-every {aux_every} --sil-late-boost 1.8 --ema-decay 0.992 --min-early-stop-frac 0.50 "
        f"--hard-seed-frac 0.20 --audit-seeds {aud_seeds} --max-round-steps 34000000 --compile \\\\\n"
        if args.v3
        else ""
    )

    eff_rem_min = rem_min
    if args.max_cu_spend > 0 and rate and rate > 0 and "start_balance_cu" in state and bal is not None:
        rem_cu = max(0.0, args.max_cu_spend - (state["start_balance_cu"] - bal))
        cu_min = (rem_cu / rate) * 60.0
        eff_rem_min = min(eff_rem_min, cu_min)
    if eff_rem_min < 15.0:
        log(f"  Remaining effective budget {eff_rem_min:.1f}m < 15m (rate={rate}/hr); aborting launch.")
        return False

    log(
        f"  ASSIGNED {label} ({sess}, rate={rate}/hr, bal={bal} CU)! "
        f"Launching Stake {start_stake}->{args.max_stake} ckpt={ckpt_path.name} "
        f"rem={eff_rem_min:.0f}m round={args.round_minutes:.0f}m seed_epoch={seed_epoch_eff}"
    )
    run(["colab", "--auth=adc", "status", "-s", sess], timeout=30)
    for loc, rem in [
        (bundle_tar, "/content/hack-balatro-v2.tar.gz"),
        (ckpt_path, "/content/resume_init.pt"),
    ]:
        urc, uerr = 1, ""
        for attempt in range(1, 4):
            urc, uout_u, uerr = run(["colab", "--auth=adc", "upload", "-s", sess, str(loc), rem], timeout=240)
            if urc == 0:
                break
            log(f"  upload {rem} attempt {attempt}/3 failed (rc={urc}): {(uerr or uout_u)[-140:]}")
            time.sleep(5)
        if urc != 0:
            log(f"  upload {rem} failed after 3 attempts.")
            return False

    launch_py = Path("/tmp/raven_relaunch.py")
    launch_py.write_text(f"""import os, subprocess
os.makedirs("/content/hack-balatro", exist_ok=True)
subprocess.check_call(["tar", "-xzf", "/content/hack-balatro-v2.tar.gz", "-C", "/content/hack-balatro"])
ncpu = int(subprocess.check_output("nproc", shell=True, text=True).strip())
spec = subprocess.check_output("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && echo CPUS=$(nproc) && free -h | head -n 2", shell=True, text=True)
print(spec.strip())
sh = f'''#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1
echo "=== [Raven Launch {args.wave_tag or 'w'} {label} ncpu={{ncpu}} stake={start_stake}->{args.max_stake} seed_epoch={seed_epoch_eff}] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi
cd /content/hack-balatro
cargo build --release -p balatro-vec
python3 scripts/colab/run_stake_gauntlet.py \\\\
  --init-ckpt /content/resume_init.pt \\\\
  --out-dir results/rl_runs/stake_gauntlet \\\\
  --deck red --start-stake {start_stake} --max-stake {args.max_stake} \\\\
  --target-wr {args.target_wr:.4f} --dev-stop-wr {dev_stop_wr:.4f} \\\\
  --dev-seeds {args.dev_seeds} --eval-every 30 --save-every 30 \\\\
  --val-seeds 1024 --val-seed-offset 820000 --test-seeds 1024 \\\\
  --total-minutes {max(15.0, eff_rem_min - 5.0):.1f} --round-minutes {args.round_minutes:.1f} \\\\
  --seed-epoch {seed_epoch_eff} --rollback-tol 0.045 --win-reward-s3 40.0 \\\\
{v3_flags}  --threads {{ncpu}} --num-envs 256 --minibatch-size {mb_sz} \\\\
  --amp auto --est-sps {est_sps}
touch /content/train_v2.done
'''
open("/content/run_gauntlet.sh", "w").write(sh)
os.chmod("/content/run_gauntlet.sh", 0o755)
if os.path.exists("/content/train_v2.done"): os.remove("/content/train_v2.done")
with open("/content/train_v2.log", "wb") as lf:
    p = subprocess.Popen(["bash", "/content/run_gauntlet.sh"], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, close_fds=True, start_new_session=True)
open("/content/train_v2.pid", "w").write(str(p.pid))
print("RELAUNCHED pid=", p.pid)
""")
    run(["colab", "--auth=adc", "status", "-s", sess], timeout=30)
    erc, eout, eerr = run(["colab", "--auth=adc", "exec", "-s", sess, "--timeout", "120", "-f", str(launch_py)], timeout=140)
    if erc != 0:
        log(f"  exec relaunch failed rc={erc}: {eerr[-180:]}")
        return False
    log(f"  LAUNCH OK: {' | '.join(clean_lines(eout))[-220:]}")
    state["launch_count"] = launch_idx + 1
    if launch_idx > 0:
        state["reprovisions"] = int(state.get("reprovisions", 0)) + 1
    state["session"] = sess
    state["gpu_label"] = label
    state["gpu_rate_cu_hr"] = rate
    state["active_seed_epoch"] = seed_epoch_eff
    return True


def filter_candidates(gpu_whitelist: str) -> list[tuple[str, bool, str, int]]:
    """Restrict reprovision/upgrade candidates to an explicit comma-separated GPU whitelist (e.g. 'G4')."""
    if not gpu_whitelist or not gpu_whitelist.strip():
        return list(REPROVISION_CANDIDATES)
    allowed = {x.strip().upper() for x in gpu_whitelist.split(",") if x.strip()}
    out = []
    for gpu, hm, sess, est_sps in REPROVISION_CANDIDATES:
        lbl = f"{gpu}{'-HM' if hm else ''}".upper()
        if gpu.upper() in allowed or lbl in allowed:
            out.append((gpu, hm, sess, est_sps))
    return out


def reprovision_and_launch(
    work_dir: Path, state: dict, rem_min: float, args: argparse.Namespace
) -> str | None:
    _, uout_pre, _ = run(["colab", "--auth=adc", "usage"], timeout=30)
    _, pre_rate = parse_usage_cu(uout_pre)
    base_other_rate = float(pre_rate or 0.0)
    candidates = filter_candidates(getattr(args, "gpu_whitelist", ""))
    for gpu, hm, sess, est_sps in candidates:
        cmd = ["colab", "--auth=adc", "new", "--gpu", gpu, "-s", sess]
        if hm:
            cmd.append("--high-mem")
        label = f"{gpu}{'-hm' if hm else ''}"
        log(f"[provision] Trying {label} ({sess})...")
        rc, out_p, err = run(cmd, timeout=70, env={"COLAB_CLI_ASSIGN_RETRIES": "0"})
        if rc != 0:
            log(f"  {label} unavailable (rc={rc}): {(err or out_p)[-140:]}")
            continue
        _, uout, _ = run(["colab", "--auth=adc", "usage"], timeout=30)
        bal, total_rate = parse_usage_cu(uout)
        marginal_rate = max(0.0, (total_rate or 0.0) - base_other_rate) if total_rate is not None else None
        if bal is not None:
            state.setdefault("start_balance_cu", bal)
            state["last_balance_cu"] = bal
        if marginal_rate is not None and marginal_rate > args.max_rate:
            log(f"  {label} marginal_rate={marginal_rate:.2f}/hr (total={total_rate:.2f}) > {args.max_rate:.2f} cap; stopping.")
            stop_session(sess)
            continue
        if _launch_on_assigned_session(sess, label, est_sps, marginal_rate, bal, work_dir, state, rem_min, args):
            return sess
        stop_session(sess)
        return None
    return None


def try_upgrade_gpu(
    old_sess: str, work_dir: Path, state: dict, rem_min: float, args: argparse.Namespace
) -> str | None:
    """Off-peak automatic GPU upgrade (e.g., L4 -> H100/G4/A100) with zero interruption on miss
    and guaranteed stop of the slower VM immediately upon clean handoff (Active assignments: 1)."""
    cur_label = str(state.get("gpu_label") or "")
    cur_rank = gpu_rank(cur_label)
    if cur_rank < int(args.upgrade_below_rank):
        return None
    candidates = filter_candidates(getattr(args, "gpu_whitelist", ""))
    faster = [c for c in candidates if gpu_rank(f"{c[0]}{'-hm' if c[1] else ''}") < cur_rank and c[2] != old_sess]
    if not faster:
        return None

    old_total_rate = float(state.get("total_account_rate_cu_hr") or state.get("gpu_rate_cu_hr") or 0.0)
    state["last_upgrade_probe_epoch"] = time.time()
    log(f"[GPU-UPGRADE] Probing faster GPUs than {cur_label or old_sess} (rank={cur_rank}, acct_rate={old_total_rate:.2f}/hr)...")

    for gpu, hm, new_sess, est_sps in faster:
        cmd = ["colab", "--auth=adc", "new", "--gpu", gpu, "-s", new_sess]
        if hm:
            cmd.append("--high-mem")
        label = f"{gpu}{'-hm' if hm else ''}"
        rc, out_p, err = run(cmd, timeout=70, env={"COLAB_CLI_ASSIGN_RETRIES": "0"})
        if rc != 0:
            log(f"  [GPU-UPGRADE] {label} unavailable (rc={rc}): {(err or out_p)[-120:]}")
            continue

        _, uout, _ = run(["colab", "--auth=adc", "usage"], timeout=30)
        bal, total_rate = parse_usage_cu(uout)
        est_new_rate = max(0.0, (total_rate or 0.0) - old_total_rate) if total_rate is not None else None
        if est_new_rate is not None and est_new_rate > args.max_rate:
            log(f"  [GPU-UPGRADE] {label} est_rate={est_new_rate:.2f}/hr > {args.max_rate:.2f} cap; stopping {new_sess}.")
            stop_session(new_sess)
            continue

        log(f"*** [GPU-UPGRADE] SNATCHED {label} ({new_sess}, est_rate={est_new_rate}/hr)! Syncing latest weights from {old_sess} before handoff... ***")
        sync_all(old_sess, work_dir, state, args, force_final=True)
        ok = _launch_on_assigned_session(new_sess, label, est_sps, est_new_rate, bal, work_dir, state, rem_min, args)
        if not ok:
            log(f"  [GPU-UPGRADE] Handoff launch on {new_sess} failed; stopping {new_sess} and keeping {old_sess} alive!")
            stop_session(new_sess)
            return None

        # Immediately terminate slower VM so Active assignments returns strictly to 1!
        stop_session(old_sess)
        state["gpu_upgrades"] = int(state.get("gpu_upgrades", 0)) + 1
        log(f"*** [GPU-UPGRADE SUCCESS] Migrated {old_sess} ({cur_label}) -> {new_sess} ({label}); slower VM stopped! ***")
        return new_sess

    log(f"[GPU-UPGRADE] No faster GPU available yet; continuing smoothly on {old_sess} ({cur_label}).")
    return None


def sync_all(
    session: str, work_dir: Path, state: dict, args: argparse.Namespace, force_final: bool = False
) -> tuple[bool, bool, bool]:
    """Returns (session_alive, training_done, cu_cap_hit)."""
    if not session or session == "auto":
        return False, False, False

    rc_s, out_s, err_s = run(["colab", "--auth=adc", "status", "-s", session], timeout=35)
    lines_s = clean_lines(out_s)
    if "unauthorized" in (err_s + "\n" + out_s).lower():
        state["auth_err_streak"] = int(state.get("auth_err_streak", 0)) + 1
        log(f"AUTH ERROR (streak={state['auth_err_streak']}): Colab returned Unauthorized (refresh ADC with colaboratory scope!): {err_s[-160:]}")
        return False, False, False
    state["auth_err_streak"] = 0
    if rc_s != 0 or any("not found" in ln.lower() for ln in lines_s):
        _, ls_out, _ = run(["colab", "--auth=adc", "sessions"], timeout=30)
        log(f"STATUS LOST rc={rc_s} lines={lines_s} sessions={' | '.join(clean_lines(ls_out))} err={err_s[-120:]}")
        return False, False, False

    log("STATUS: " + lines_s[0])
    hw_lbl = parse_hardware_label(lines_s[0])
    if hw_lbl:
        state["gpu_label"] = hw_lbl
    is_idle = any("Status: IDLE" in ln for ln in lines_s)
    pid_alive = True
    done_flag = False
    if is_idle:
        ka = Path("/tmp/raven_ka.py")
        ka.write_text(
            "import os; p=open('/content/train_v2.pid').read().strip() if os.path.exists('/content/train_v2.pid') else ''; "
            "print('KA', 'pid='+p, 'alive='+str(p.isdigit() and os.path.exists(f'/proc/{p}')), "
            "'done='+str(os.path.exists('/content/train_v2.done')))\n"
        )
        rk, kout, kerr = run(["colab", "--auth=adc", "exec", "-s", session, "-f", str(ka)], timeout=35)
        klines = clean_lines(kout)
        if rk == 0 and klines:
            log("KEEPALIVE: " + klines[-1])
            if "alive=False" in klines[-1]:
                pid_alive = False
            if "done=True" in klines[-1]:
                done_flag = True
        else:
            log(f"KEEPALIVE warn rc={rk}: {kerr[-120:]}")

    cu_cap_hit = False
    _, uout, _ = run(["colab", "--auth=adc", "usage"], timeout=25)
    bal, rate = parse_usage_cu(uout)
    if bal is not None:
        state.setdefault("start_balance_cu", bal)
        state["last_balance_cu"] = bal
        spent = round(float(state["start_balance_cu"]) - bal, 3)
        state["cu_spent"] = spent
        if args.max_cu_spend > 0 and spent >= args.max_cu_spend:
            cu_cap_hit = True
    if rate is not None:
        state["total_account_rate_cu_hr"] = rate
        state.setdefault("gpu_rate_cu_hr", rate)
    for ln in clean_lines(uout):
        if any(k in ln.lower() for k in ("balance", "rate", "active")):
            log("USAGE: " + ln)
    if "cu_spent" in state:
        log(f"CU-GUARD: spent={state['cu_spent']:.2f} / {args.max_cu_spend:.2f} CU (start={state['start_balance_cu']:.2f})")

    # Disk space check & prune old intermediate round checkpoints if needed
    prune_old_round_ckpts(work_dir, args.min_free_gb, args.max_round_ckpts)

    tag = run_tag(state, args)
    wave_prefix = f"{args.wave_tag}_" if args.wave_tag else ""
    ok_log, _ = dl(session, "/content/train_v2.log", work_dir / "logs" / f"gauntlet_{tag}.log", 60)
    if ok_log:
        src_l = work_dir / "logs" / f"gauntlet_{tag}.log"
        dst_l = work_dir / "logs" / "gauntlet_latest.log"
        dst_l.write_bytes(src_l.read_bytes())
        os.chmod(dst_l, 0o664)

    sum_loc = work_dir / "gauntlet_summary.json"
    ok_sum, _ = dl(session, f"{REM_ROOT}/gauntlet_summary.json", sum_loc, 35)
    if ok_sum and args.wave_tag:
        wave_sum = work_dir / f"gauntlet_summary_{args.wave_tag}.json"
        wave_sum.write_bytes(sum_loc.read_bytes())
        os.chmod(wave_sum, 0o664)
    if not done_flag:
        ok_d, _ = dl(session, "/content/train_v2.done", work_dir / "logs" / ".train_v2.done", 15)
        if ok_d:
            done_flag = True

    if ok_sum:
        sm = json.loads(sum_loc.read_text())
        cur_st = int(sm.get("current_stake", state.get("current_stake", args.start_stake)))
        hi = max(int(state.get("highest_cleared", args.start_stake - 1)), int(sm.get("highest_cleared_stake", 0)))
        state["current_stake"] = cur_st
        state["highest_cleared"] = hi
        hist = state.setdefault("stake_history", {})
        backed_best = state.setdefault("stake_best_val_backed", {})
        for sk, sr in sorted(sm.get("stakes", {}).items(), key=lambda x: int(x[0])):
            st_i = int(sk)
            sn_low = STAKE_NAMES.get(st_i, sr.get("name", "").lower())
            n_done_r = len(sr.get("rounds", []))
            zs = sr.get("zero_shot_val", {}).get("win_rate")
            bv = sr.get("best_val_wr", zs)
            tc = sr.get("test_certificate", {})
            log(f"  Stake {st_i} ({sr.get('name','')}): cleared={sr.get('cleared')} init_val={zs} best_val={bv} rounds={n_done_r} test={tc.get('greedy_drag_wr','-')}")

            prev_h = hist.get(sk, {})
            prev_bv = prev_h.get("best_val_wr")
            new_bv = bv if (prev_bv is None or (bv is not None and float(bv) >= float(prev_bv))) else prev_bv
            hist[sk] = {
                "name": sr.get("name", prev_h.get("name")),
                "cleared": bool(sr.get("cleared") or prev_h.get("cleared")),
                "best_val_wr": new_bv,
                "rounds_this_wave": n_done_r,
                "test_certificate": tc if tc else prev_h.get("test_certificate", {}),
            }

            # Pull raw metrics.jsonl (v5.0 continuous mode writes all metrics into round1/)
            is_cont_v5 = bool(sr.get("rounds") and sr["rounds"][-1].get("continuous_v5"))
            max_r = n_done_r + (1 if st_i == cur_st and not sr.get("cleared") else 0)
            r_indices = [1] if is_cont_v5 else list(range(1, max_r + 1))
            for ri in r_indices:
                m_rem = f"{REM_ROOT}/stake{st_i}_{sn_low}/round{ri}/metrics.jsonl"
                m_loc = work_dir / "metrics" / f"{tag}_stake{st_i}_{sn_low}_round{ri}_metrics.jsonl"
                ok_m, _ = dl(session, m_rem, m_loc, 35)
                if ok_m and (force_final or (st_i == cur_st and (is_cont_v5 or ri == max_r))):
                    best_r_wr = -1.0
                    for line in m_loc.read_text(errors="replace").splitlines():
                        if not line.strip():
                            continue
                        try:
                            rec = json.loads(line)
                        except Exception:
                            continue
                        if rec.get("phase") == "dev_eval" or "win_rate" in rec:
                            best_r_wr = max(best_r_wr, float(rec.get("win_rate", -1.0)))
                    rkey = f"{tag}_s{st_i}_r{ri}"
                    prev = float(state.setdefault("round_best_wr", {}).get(rkey, -1.0))
                    if best_r_wr > 0 and (force_final or prev < 0 or best_r_wr >= prev + 0.015):
                        bp_rem = f"{REM_ROOT}/stake{st_i}_{sn_low}/round{ri}/best.pt"
                        bp_loc = work_dir / "checkpoints" / f"{wave_prefix}stake{st_i}_{sn_low}_round{ri}_best.pt"
                        ok_b, bsz = dl(session, bp_rem, bp_loc, 240)
                        if ok_b and isinstance(bsz, int) and bsz > 10_000_000:
                            state["round_best_wr"][rkey] = best_r_wr
                            log(f"  [BACKUP] {bp_loc.name} (dev={best_r_wr:.4f}, {bsz/1e6:.1f} MB)")

            # Immediately back up top-level stake*_best.pt (+ compact ~41 MB *_best_w.pt) whenever val improves!
            if bv is not None and n_done_r > 0 and float(bv) > float(backed_best.get(sk, -1.0)):
                bwname = f"stake{st_i}_{sn_low}_best_w.pt"
                bwloc = work_dir / "checkpoints" / bwname
                ok_bw, bwsz = dl(session, f"{REM_ROOT}/{bwname}", bwloc, 180)
                if ok_bw and isinstance(bwsz, int) and bwsz > 10_000_000:
                    log(f"  [BEST-VAL-W] Saved {bwname} (val={float(bv):.4f}, {bwsz/1e6:.1f} MB)")
                bname = f"stake{st_i}_{sn_low}_best.pt"
                bloc = work_dir / "checkpoints" / bname
                ok_sb, sbsz = dl(session, f"{REM_ROOT}/{bname}", bloc, 300)
                if ok_sb and isinstance(sbsz, int) and sbsz > 10_000_000:
                    backed_best[sk] = float(bv)
                    log(f"  [BEST-VAL] Saved {bname} (val={float(bv):.4f}, {sbsz/1e6:.1f} MB)")

            # Pull cleared champion + unbiased test-1024 certificate (or final stake*_best.pt)
            if sr.get("cleared") or force_final:
                tname = f"stake{st_i}_{sn_low}_test1024.json"
                tloc = work_dir / "reports" / tname
                if not tloc.exists() or force_final or sr.get("cleared"):
                    ok_t, _ = dl(session, f"{REM_ROOT}/{tname}", tloc, 35)
                    if ok_t:
                        log(f"  [REPORT] Saved {tname}")
                suffix = "champion" if sr.get("cleared") else "best"
                cname = f"stake{st_i}_{sn_low}_{suffix}.pt"
                backed = state.setdefault("backed_champs", [])
                if cname not in backed or (force_final and not sr.get("cleared")):
                    cloc = work_dir / "checkpoints" / cname
                    ok_c, csz = dl(session, f"{REM_ROOT}/{cname}", cloc, 300)
                    if ok_c and isinstance(csz, int) and csz > 10_000_000:
                        if cname not in backed:
                            backed.append(cname)
                        log(f"  [CHAMPION] Saved {cname} ({csz/1e6:.1f} MB)")

    if ok_log:
        tail = (work_dir / "logs" / f"gauntlet_{tag}.log").read_text(errors="replace").splitlines()[-4:]
        for ln in tail:
            log(f"  | {ln[:170]}")

    ensure_shared_perms(work_dir)
    if done_flag or (not pid_alive):
        log(f"Detected training completion (done={done_flag}, pid_alive={pid_alive}).")
        return True, True, cu_cap_hit
    return True, False, cu_cap_hit


def main() -> None:
    ap = argparse.ArgumentParser(description="Raven 24/7 Colab Stake Gauntlet Keeper")
    ap.add_argument("--work-dir", type=Path, default=Path("/data/raven/hack-balatro-gauntlet"))
    ap.add_argument("--session", type=str, default="auto", help="Existing Colab session name or 'auto' to provision")
    ap.add_argument("--wave-tag", type=str, default="", help="Prefix for logs/metrics/round ckpts (e.g. w2)")
    ap.add_argument("--start-stake", type=int, default=1)
    ap.add_argument("--max-stake", type=int, default=8)
    ap.add_argument("--round-minutes", type=float, default=120.0)
    ap.add_argument("--dev-seeds", type=int, default=512)
    ap.add_argument("--seed-epoch", type=int, default=0)
    ap.add_argument("--v3", action="store_true", help="Launch run_stake_gauntlet.py with full P0-P2 v3.0 stack")
    ap.add_argument("--init-ckpt-name", type=str, default="s1_best_6328_252_w.pt")
    ap.add_argument("--interval", type=int, default=480, help="Keepalive & sync interval in seconds (default 8m)")
    ap.add_argument("--max-wall-hours", type=float, default=12.0, help="Hard wall-clock budget in hours")
    ap.add_argument("--max-cu-spend", type=float, default=50.0, help="Hard Colab CU spend cap for this wave (<=0 disables)")
    ap.add_argument("--min-free-gb", type=float, default=25.0, help="Prune old intermediate round ckpts below this free GB")
    ap.add_argument("--max-round-ckpts", type=int, default=8, help="Max intermediate *_round*_best.pt files retained")
    ap.add_argument("--target-wr", type=float, default=0.60)
    ap.add_argument("--max-rate", type=float, default=13.0, help="Max Colab CU/hr on auto-resume")
    ap.add_argument("--auto-resume", action="store_true", default=True)
    ap.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")
    ap.add_argument("--upgrade-gpu", action="store_true", default=True, help="v4.3: auto-probe faster GPUs (H100/G4/A100) off-peak when stuck on slower GPU (L4)")
    ap.add_argument("--no-upgrade-gpu", dest="upgrade_gpu", action="store_false")
    ap.add_argument("--upgrade-interval", type=int, default=3600, help="Seconds between off-peak faster-GPU upgrade probes (default 3600s)")
    ap.add_argument("--upgrade-below-rank", type=int, default=4, help="Probe upgrade when current GPU rank >= this (4=L4/T4)")
    ap.add_argument("--gpu-whitelist", type=str, default="", help="Comma-separated allowed GPU types (e.g. 'G4' to strictly request ONLY G4 and never fall back to L4)")
    ap.add_argument("--retry-interval", type=int, default=180, help="Seconds to wait before retrying GPU provision when unavailable (default 180s)")
    args = ap.parse_args()

    work_dir = args.work_dir.resolve()
    for sub in ("checkpoints", "logs", "metrics", "reports", "paper_archive", "bundle", "scripts"):
        (work_dir / sub).mkdir(parents=True, exist_ok=True)
    state_path = work_dir / "keeper_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        state = {
            "wave_tag": args.wave_tag,
            "session": args.session,
            "started_epoch": time.time(),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "start_stake": args.start_stake,
            "max_stake": args.max_stake,
            "current_stake": args.start_stake,
            "highest_cleared": max(0, args.start_stake - 1),
            "launch_count": 0 if args.session == "auto" else 1,
            "reprovisions": 0,
            "seed_epoch_base": args.seed_epoch,
            "max_wall_hours": args.max_wall_hours,
            "max_cu_spend": args.max_cu_spend,
            "backed_champs": [],
            "round_best_wr": {},
            "stake_best_val_backed": {},
            "status": "running",
        }
    if args.session and args.session != "auto":
        state["session"] = args.session
    t0 = float(state.get("started_epoch", time.time()))
    state_path.write_text(json.dumps(state, indent=2))
    ensure_shared_perms(work_dir)

    log(
        f"=== RAVEN KEEPER START wave={args.wave_tag or 'default'} session={state['session']} "
        f"stakes={args.start_stake}->{args.max_stake} round={args.round_minutes:.0f}m dev={args.dev_seeds} "
        f"seed_epoch={args.seed_epoch} max_wall={args.max_wall_hours}h max_cu={args.max_cu_spend} "
        f"interval={args.interval}s auto_resume={args.auto_resume} ==="
    )

    while True:
        elapsed_h = (time.time() - t0) / 3600.0
        rem_min = max(0.0, (args.max_wall_hours - elapsed_h) * 60.0)
        sess = state["session"]
        log(f"--- TICK elapsed={elapsed_h*60:.1f}m rem={rem_min:.1f}m session={sess} ---")

        if rem_min <= 3.0:
            log("Reached hard wall-clock budget cap! Doing final sync and stopping Colab...")
            sync_all(sess, work_dir, state, args, force_final=True)
            stop_session(sess)
            state["status"] = "completed_budget_cap"
            state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            state_path.write_text(json.dumps(state, indent=2))
            ensure_shared_perms(work_dir)
            break

        alive, done, cu_hit = sync_all(sess, work_dir, state, args, force_final=False)
        state_path.write_text(json.dumps(state, indent=2))

        if alive and cu_hit:
            log(f"Reached hard CU spend cap ({state.get('cu_spent')} >= {args.max_cu_spend} CU)! Sweeping & stopping Colab...")
            sync_all(sess, work_dir, state, args, force_final=True)
            stop_session(sess)
            state["status"] = "completed_cu_cap"
            state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            state_path.write_text(json.dumps(state, indent=2))
            ensure_shared_perms(work_dir)
            break

        if alive and done:
            log("Training completed cleanly! Running final artifact sweep & stopping Colab...")
            sync_all(sess, work_dir, state, args, force_final=True)
            stop_session(sess)
            state["status"] = "completed_clean"
            state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            state_path.write_text(json.dumps(state, indent=2))
            ensure_shared_perms(work_dir)
            break

        if not alive:
            auth_streak = int(state.get("auth_err_streak", 0))
            if auth_streak > 0:
                if auth_streak >= 3:
                    log("Stopping keeper after 3 consecutive Unauthorized errors (do NOT reprovision; re-auth ADC with colaboratory scope and restart!).")
                    state["status"] = "stopped_auth_error"
                    state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    state_path.write_text(json.dumps(state, indent=2))
                    ensure_shared_perms(work_dir)
                    break
                log(f"Auth error streak {auth_streak}/3; waiting 600s before re-checking (skipping reprovision)...")
                state_path.write_text(json.dumps(state, indent=2))
                ensure_shared_perms(work_dir)
                time.sleep(600)
                continue
            cu_exhausted = (
                args.max_cu_spend > 0
                and float(state.get("cu_spent", 0.0)) >= max(0.0, args.max_cu_spend - 0.5)
            )
            if (
                not args.auto_resume
                or rem_min < 20.0
                or cu_exhausted
                or int(state.get("highest_cleared", 0)) >= args.max_stake
            ):
                log("Session gone and stop condition reached. Exiting keeper cleanly.")
                state["status"] = "completed_target" if int(state.get("highest_cleared", 0)) >= args.max_stake else "stopped_session_lost"
                state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                state_path.write_text(json.dumps(state, indent=2))
                ensure_shared_perms(work_dir)
                break
            new_sess = reprovision_and_launch(work_dir, state, rem_min, args)
            state_path.write_text(json.dumps(state, indent=2))
            ensure_shared_perms(work_dir)
            if new_sess is None:
                wait_s = max(30, int(getattr(args, "retry_interval", 180)))
                log(f"All requested GPUs ({args.gpu_whitelist or 'all'}) unavailable (503). Retrying in {wait_s}s...")
                time.sleep(wait_s)
                continue
            time.sleep(90)
            continue

        # v4.3: off-peak automatic GPU upgrade (L4 -> H100/G4/A100/A100-hm) without disrupting running L4 on miss!
        if alive and args.upgrade_gpu and args.auto_resume and rem_min >= 45.0:
            cur_r = gpu_rank(str(state.get("gpu_label") or sess))
            if cur_r >= int(args.upgrade_below_rank):
                now_ep = time.time()
                last_probe = float(state.get("last_upgrade_probe_epoch", t0))
                total_done_rds = sum(
                    int(v.get("rounds_this_wave", 0)) for v in state.get("stake_history", {}).values()
                )
                prev_checked_rds = int(state.get("last_upgrade_checked_rounds", -1))
                round_just_ended = total_done_rds > prev_checked_rds and prev_checked_rds >= 0
                should_probe = (now_ep - last_probe >= float(args.upgrade_interval)) or (
                    round_just_ended and (now_ep - last_probe >= min(1800.0, float(args.upgrade_interval) * 0.5))
                )
                state["last_upgrade_checked_rounds"] = total_done_rds
                if should_probe:
                    upgraded_sess = try_upgrade_gpu(sess, work_dir, state, rem_min, args)
                    state_path.write_text(json.dumps(state, indent=2))
                    ensure_shared_perms(work_dir)
                    if upgraded_sess is not None:
                        time.sleep(90)
                        continue

        time.sleep(args.interval)

    log("=== RAVEN KEEPER EXITED CLEANLY ===")


if __name__ == "__main__":
    main()
