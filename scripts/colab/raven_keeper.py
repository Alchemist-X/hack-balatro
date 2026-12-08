#!/usr/bin/env python3
"""24/7 always-on Colab Stake 1->8 Gauntlet supervisor for Huginn/Raven server.

Runs inside `tmux` on Raven (`/data/raven/hack-balatro-gauntlet/`):
  - Every `--interval` sec (default 480s = 8m): refreshes Colab status, sends a tiny
    keepalive exec if kernel is IDLE, downloads train log, gauntlet_summary.json,
    per-round metrics.jsonl, active round best.pt (on >= +1.5% dev-256 jump),
    cleared stake*_test1024.json, and stake*_champion.pt.
  - Enforces Huginn shared permission rule (`chmod a+rX,g+rwX`) on /data/raven outputs.
    NEVER touches or exposes credentials (which live privately in ~/.config/ with 0600).
  - Auto-stops Colab session immediately upon clean completion (`/content/train_v2.done`
    or `highest_cleared_stake == 8` or `--max-wall-hours` safety cap).
  - If `--auto-resume` is enabled and Colab preempts/drops the VM before budget ends,
    automatically probes G4 -> A100 -> A100-hm -> L4 (rate <= 13 CU/hr), uploads the
    repo bundle + latest backed-up checkpoint, rebuilds Rust, and resumes from the
    exact interrupted Stake for the remaining budget!
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

STAKE_NAMES = {
    1: "white", 2: "red", 3: "green", 4: "black",
    5: "blue", 6: "purple", 7: "orange", 8: "gold",
}

REM_ROOT = "/content/hack-balatro/results/rl_runs/stake_gauntlet"
REPROVISION_CANDIDATES = [
    ("G4",   False, "balatro-g4-v2",     2800),
    ("A100", False, "balatro-a100-v2",   3200),
    ("A100", True,  "balatro-a100hm-v2", 3200),
    ("L4",   False, "balatro-l4-v2",     1620),
]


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


def ensure_shared_perms(work_dir: Path) -> None:
    subprocess.run(["chmod", "-R", "a+rX,g+rwX", str(work_dir)], check=False, stderr=subprocess.DEVNULL)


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
    log(f"STOPPING Colab session '{session}'...")
    rc, out, err = run(["colab", "--auth=adc", "stop", "-s", session], timeout=60)
    log(f"stop rc={rc} out={' | '.join(clean_lines(out))[-160:]} err={err[-120:]}")
    _, sout, _ = run(["colab", "--auth=adc", "sessions"], timeout=30)
    _, uout, _ = run(["colab", "--auth=adc", "usage"], timeout=30)
    log(f"VERIFY sessions: {' | '.join(clean_lines(sout))}")
    for ln in clean_lines(uout):
        if any(k in ln.lower() for k in ("balance", "rate", "active")):
            log(f"VERIFY usage: {ln}")


def pick_resume_checkpoint(work_dir: Path, state: dict) -> tuple[int, Path]:
    ckpt_dir = work_dir / "checkpoints"
    cur_stake = int(state.get("current_stake", 1))
    highest_cleared = int(state.get("highest_cleared", 0))
    # Prefer latest active round best for cur_stake, else highest cleared champion, else init
    sn = STAKE_NAMES.get(cur_stake, "white")
    round_pts = sorted(ckpt_dir.glob(f"stake{cur_stake}_{sn}_round*_best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if round_pts and round_pts[0].stat().st_size > 10_000_000:
        return cur_stake, round_pts[0]
    for st in range(max(highest_cleared, cur_stake), 0, -1):
        sn_i = STAKE_NAMES[st]
        cp = ckpt_dir / f"stake{st}_{sn_i}_champion.pt"
        if cp.exists() and cp.stat().st_size > 10_000_000:
            next_st = min(8, st + 1) if st <= highest_cleared else st
            return next_st, cp
    fallback = work_dir / "bundle" / "s1_best_6328_252_w.pt"
    return max(1, cur_stake), fallback


def reprovision_and_launch(work_dir: Path, state: dict, rem_min: float, target_wr: float, max_rate: float) -> str | None:
    start_stake, ckpt_path = pick_resume_checkpoint(work_dir, state)
    bundle_tar = work_dir / "bundle" / "hack-balatro-v2.tar.gz"
    if not bundle_tar.exists() or not ckpt_path.exists():
        log(f"ERROR: missing bundle ({bundle_tar.exists()}) or ckpt ({ckpt_path.exists()})")
        return None

    for gpu, hm, sess, est_sps in REPROVISION_CANDIDATES:
        cmd = ["colab", "--auth=adc", "new", "--gpu", gpu, "-s", sess]
        if hm:
            cmd.append("--high-mem")
        label = f"{gpu}{'-hm' if hm else ''}"
        log(f"[reprovision] Trying {label} ({sess})...")
        rc, _, err = run(cmd, timeout=70, env={"COLAB_CLI_ASSIGN_RETRIES": "0"})
        if rc != 0:
            log(f"  {label} unavailable (rc={rc})")
            continue
        _, uout, _ = run(["colab", "--auth=adc", "usage"], timeout=30)
        rate = None
        for ln in clean_lines(uout):
            if "Usage rate:" in ln:
                try:
                    rate = float(ln.split("Usage rate:")[1].split("/")[0].strip())
                except Exception:
                    pass
        if rate is not None and rate > max_rate:
            log(f"  {label} rate {rate:.2f}/hr > {max_rate:.2f} cap; stopping.")
            stop_session(sess)
            continue

        log(f"  ASSIGNED {label} ({sess}, rate={rate}/hr)! Resuming from Stake {start_stake} ckpt={ckpt_path.name} rem={rem_min:.0f}m")
        run(["colab", "--auth=adc", "status", "-s", sess], timeout=30)
        for loc, rem in [
            (bundle_tar, "/content/hack-balatro-v2.tar.gz"),
            (ckpt_path, "/content/resume_init.pt"),
        ]:
            urc, _, uerr = run(["colab", "--auth=adc", "upload", "-s", sess, str(loc), rem], timeout=300)
            if urc != 0:
                log(f"  upload {rem} failed: {uerr[-160:]}")
                stop_session(sess)
                return None

        launch_py = Path("/tmp/raven_relaunch.py")
        launch_py.write_text(f"""import os, subprocess, time
os.makedirs("/content/hack-balatro", exist_ok=True)
subprocess.check_call(["tar", "-xzf", "/content/hack-balatro-v2.tar.gz", "-C", "/content/hack-balatro"])
ncpu = int(subprocess.check_output("nproc", shell=True, text=True).strip())
spec = subprocess.check_output("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && echo CPUS=$(nproc) && free -h | head -n 2", shell=True, text=True)
print(spec.strip())
sh = f'''#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1
echo "=== [Raven Auto-Resume {label} ncpu={{ncpu}} start_stake={start_stake}] $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi
cd /content/hack-balatro
cargo build --release -p balatro-vec
python3 scripts/colab/run_stake_gauntlet.py \\
  --init-ckpt /content/resume_init.pt \\
  --out-dir results/rl_runs/stake_gauntlet \\
  --deck red --start-stake {start_stake} --max-stake 8 \\
  --target-wr {target_wr:.4f} --dev-stop-wr {max(0.625, target_wr + 0.025):.4f} \\
  --val-seeds 512 --test-seeds 1024 \\
  --total-minutes {max(15.0, rem_min - 5.0):.1f} --round-minutes 70 \\
  --threads {{ncpu}} --num-envs 256 --minibatch-size 2048 \\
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
            stop_session(sess)
            return None
        log(f"  RELAUNCH OK: {' | '.join(clean_lines(eout))[-200:]}")
        state["reprovisions"] = int(state.get("reprovisions", 0)) + 1
        state["session"] = sess
        return sess
    return None


def sync_all(session: str, work_dir: Path, state: dict, force_final: bool = False) -> tuple[bool, bool]:
    """Returns (session_alive, training_done)."""
    rc_s, out_s, err_s = run(["colab", "--auth=adc", "status", "-s", session], timeout=35)
    lines_s = clean_lines(out_s)
    if rc_s != 0 or any("not found" in ln.lower() for ln in lines_s):
        # Double-check server sessions list before declaring lost
        _, ls_out, _ = run(["colab", "--auth=adc", "sessions"], timeout=30)
        log(f"STATUS LOST rc={rc_s} lines={lines_s} sessions={' | '.join(clean_lines(ls_out))} err={err_s[-120:]}")
        return False, False

    log("STATUS: " + lines_s[0])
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

    _, uout, _ = run(["colab", "--auth=adc", "usage"], timeout=25)
    for ln in clean_lines(uout):
        if any(k in ln.lower() for k in ("balance", "rate", "active")):
            log("USAGE: " + ln)

    # Download train log + summary
    tag = f"run{state.get('reprovisions', 0)}"
    ok_log, lsz = dl(session, "/content/train_v2.log", work_dir / "logs" / f"gauntlet_{tag}.log", 60)
    if ok_log:
        # Also keep latest pointer file
        src_l = work_dir / "logs" / f"gauntlet_{tag}.log"
        dst_l = work_dir / "logs" / "gauntlet_latest.log"
        dst_l.write_bytes(src_l.read_bytes())
        os.chmod(dst_l, 0o664)

    sum_loc = work_dir / "gauntlet_summary.json"
    ok_sum, _ = dl(session, f"{REM_ROOT}/gauntlet_summary.json", sum_loc, 35)
    if not done_flag:
        ok_d, _ = dl(session, "/content/train_v2.done", work_dir / "logs" / ".train_v2.done", 15)
        if ok_d:
            done_flag = True

    if ok_sum:
        sm = json.loads(sum_loc.read_text())
        cur_st = int(sm.get("current_stake", state.get("current_stake", 1)))
        hi = max(int(state.get("highest_cleared", 0)), int(sm.get("highest_cleared_stake", 0)))
        state["current_stake"] = cur_st
        state["highest_cleared"] = hi
        # Merge stake snapshots into cumulative history file
        hist = state.setdefault("stake_history", {})
        for sk, sr in sorted(sm.get("stakes", {}).items(), key=lambda x: int(x[0])):
            st_i = int(sk)
            sn_low = STAKE_NAMES.get(st_i, sr.get("name", "").lower())
            n_done_r = len(sr.get("rounds", []))
            zs = sr.get("zero_shot_val", {}).get("win_rate")
            bv = sr.get("best_val_wr", zs)
            tc = sr.get("test_certificate", {})
            log(f"  Stake {st_i} ({sr.get('name','')}): cleared={sr.get('cleared')} init_val={zs} best_val={bv} rounds={n_done_r} test={tc.get('greedy_drag_wr','-')}")
            if sr.get("cleared") or sk not in hist:
                hist[sk] = {"name": sr.get("name"), "cleared": sr.get("cleared"), "best_val_wr": bv, "test_certificate": tc}

            # Pull every round's raw metrics.jsonl
            max_r = n_done_r + (1 if st_i == cur_st and not sr.get("cleared") else 0)
            for ri in range(1, max_r + 1):
                m_rem = f"{REM_ROOT}/stake{st_i}_{sn_low}/round{ri}/metrics.jsonl"
                m_loc = work_dir / "metrics" / f"{tag}_stake{st_i}_{sn_low}_round{ri}_metrics.jsonl"
                ok_m, _ = dl(session, m_rem, m_loc, 35)
                if ok_m and (force_final or (st_i == cur_st and ri == max_r)):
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
                        bp_loc = work_dir / "checkpoints" / f"stake{st_i}_{sn_low}_round{ri}_best.pt"
                        ok_b, bsz = dl(session, bp_rem, bp_loc, 240)
                        if ok_b and isinstance(bsz, int) and bsz > 10_000_000:
                            state["round_best_wr"][rkey] = best_r_wr
                            log(f"  [BACKUP] {bp_loc.name} (dev-256={best_r_wr:.4f}, {bsz/1e6:.1f} MB)")

            # Pull cleared champion + unbiased test-1024 certificate (or final stake*_best.pt)
            if sr.get("cleared") or force_final:
                tname = f"stake{st_i}_{sn_low}_test1024.json"
                tloc = work_dir / "reports" / tname
                if not tloc.exists() or force_final:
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
            log(f"  | {ln[:160]}")

    ensure_shared_perms(work_dir)
    if done_flag or (not pid_alive):
        log(f"Detected training completion (done={done_flag}, pid_alive={pid_alive}).")
        return True, True
    return True, False


def main() -> None:
    ap = argparse.ArgumentParser(description="Raven 24/7 Colab Stake Gauntlet Keeper")
    ap.add_argument("--work-dir", type=Path, default=Path("/data/raven/hack-balatro-gauntlet"))
    ap.add_argument("--session", type=str, default="balatro-l4-v2")
    ap.add_argument("--interval", type=int, default=480, help="Keepalive & sync interval in seconds (default 8m)")
    ap.add_argument("--max-wall-hours", type=float, default=6.5, help="Hard wall-clock budget in hours")
    ap.add_argument("--target-wr", type=float, default=0.60)
    ap.add_argument("--max-rate", type=float, default=13.0, help="Max Colab CU/hr on auto-resume")
    ap.add_argument("--auto-resume", action="store_true", default=True)
    ap.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")
    args = ap.parse_args()

    work_dir = args.work_dir.resolve()
    for sub in ("checkpoints", "logs", "metrics", "reports", "paper_archive", "bundle", "scripts"):
        (work_dir / sub).mkdir(parents=True, exist_ok=True)
    state_path = work_dir / "keeper_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "session": args.session,
        "started_epoch": time.time(),
        "current_stake": 1,
        "highest_cleared": 0,
        "reprovisions": 0,
        "backed_champs": [],
        "round_best_wr": {},
    }
    state["session"] = args.session or state.get("session", "balatro-l4-v2")
    t0 = float(state.get("started_epoch", time.time()))
    state_path.write_text(json.dumps(state, indent=2))
    ensure_shared_perms(work_dir)

    log(f"=== RAVEN KEEPER START session={state['session']} interval={args.interval}s max_wall={args.max_wall_hours}h auto_resume={args.auto_resume} ===")

    while True:
        elapsed_h = (time.time() - t0) / 3600.0
        rem_min = max(0.0, (args.max_wall_hours - elapsed_h) * 60.0)
        sess = state["session"]
        log(f"--- TICK elapsed={elapsed_h*60:.1f}m rem={rem_min:.1f}m session={sess} ---")

        if rem_min <= 3.0:
            log("Reached hard wall-clock budget cap! Doing final sync and stopping Colab...")
            sync_all(sess, work_dir, state, force_final=True)
            stop_session(sess)
            state["status"] = "completed_budget_cap"
            state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            state_path.write_text(json.dumps(state, indent=2))
            ensure_shared_perms(work_dir)
            break

        alive, done = sync_all(sess, work_dir, state, force_final=False)
        state_path.write_text(json.dumps(state, indent=2))

        if alive and done:
            log("Training completed cleanly! Running final artifact sweep & stopping Colab...")
            sync_all(sess, work_dir, state, force_final=True)
            stop_session(sess)
            state["status"] = "completed_clean"
            state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            state_path.write_text(json.dumps(state, indent=2))
            ensure_shared_perms(work_dir)
            break

        if not alive:
            if not args.auto_resume or rem_min < 20.0 or int(state.get("highest_cleared", 0)) >= 8:
                log("Session gone and not auto-resuming. Exiting keeper cleanly.")
                state["status"] = "stopped_session_lost"
                state_path.write_text(json.dumps(state, indent=2))
                ensure_shared_perms(work_dir)
                break
            new_sess = reprovision_and_launch(work_dir, state, rem_min, args.target_wr, args.max_rate)
            state_path.write_text(json.dumps(state, indent=2))
            ensure_shared_perms(work_dir)
            if new_sess is None:
                log("All preferred GPUs unavailable (503). Retrying in 300s...")
                time.sleep(300)
                continue
            time.sleep(90)
            continue

        time.sleep(args.interval)

    log("=== RAVEN KEEPER EXITED CLEANLY ===")


if __name__ == "__main__":
    main()
