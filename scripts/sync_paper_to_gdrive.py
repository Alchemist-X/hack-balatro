#!/usr/bin/env python3
"""Idempotent sync of results/paper_archive + key Stake checkpoints to Google Drive via `gdrive` CLI.

Uses `gdrive mutate upload` for new files and `gdrive mutate update` in-place for modified files
(preserving file IDs, URLs, and preventing duplicates). State stored in `.gdrive_manifest.json`.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ARCHIVE = REPO / "results" / "paper_archive"
RUNS = REPO / "results" / "rl_runs"
BRAIN = Path("/Users/Aincrad/.gemini/antigravity/brain/7649deb1-034f-4770-9c6c-0ce6c531f4d5")
MANIFEST = ARCHIVE / ".gdrive_manifest.json"
DEFAULT_ROOT_ID = "1NvaPP7kssxVQiGsswApZ-t5dC-YdQIDf"

ID_RE = re.compile(r"\(ID:\s*([A-Za-z0-9_-]+)\)")


def run_gdrive(args: list[str], timeout: int = 180) -> tuple[int, str, str]:
    try:
        r = subprocess.run(
            ["gdrive", *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"TIMEOUT({timeout}s)"
    except Exception as e:
        return -2, "", repr(e)


def parse_id(out: str) -> str | None:
    m = ID_RE.search(out)
    if m:
        return m.group(1)
    try:
        d = json.loads(out)
        if isinstance(d, dict) and "id" in d:
            return str(d["id"])
    except Exception:
        pass
    return None


def ensure_folder(name: str, parent_id: str, manifest: dict) -> str:
    key = f"folder:{parent_id}/{name}"
    if key in manifest["folders"]:
        return manifest["folders"][key]
    rc, out, err = run_gdrive(
        ["readonly", "search", "--parent-id", parent_id, "--name-exact", name, "--type", "folder", "--json"],
        timeout=30,
    )
    if rc == 0 and out:
        try:
            items = json.loads(out)
            if isinstance(items, list) and items and "id" in items[0]:
                fid = str(items[0]["id"])
                manifest["folders"][key] = fid
                return fid
        except Exception:
            pass
    rc2, out2, err2 = run_gdrive(["mutate", "mkdir", name, "--parent", parent_id], timeout=30)
    fid = parse_id(out2)
    if rc2 != 0 or not fid:
        raise RuntimeError(f"mkdir {name} failed: rc={rc2} out={out2} err={err2}")
    manifest["folders"][key] = fid
    print(f"[gdrive] mkdir {name} -> {fid}", flush=True)
    return fid


def sync_file(local_path: Path, remote_name: str, parent_id: str, manifest: dict, timeout: int = 240, pace_s: float = 2.5) -> bool:
    if not local_path.exists() or local_path.stat().st_size == 0:
        return False
    st = local_path.stat()
    sig = f"{int(st.st_mtime)}:{st.st_size}"
    key = f"{parent_id}/{remote_name}"
    entry = manifest["files"].get(key)
    if entry and entry.get("sig") == sig:
        return False

    upload_path = local_path
    tmp_dir = None
    if local_path.name != remote_name:
        tmp_dir = ARCHIVE / ".upload_stage"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        upload_path = tmp_dir / remote_name
        if upload_path.exists():
            upload_path.unlink()
        try:
            os.link(local_path, upload_path)
        except OSError:
            import shutil
            shutil.copy2(local_path, upload_path)

    backoffs = [0.0, 10.0, 25.0, 50.0]
    try:
        for attempt, wait_s in enumerate(backoffs):
            if wait_s > 0:
                print(f"[gdrive] rate-limited on {remote_name}, retrying in {wait_s:.0f}s...", flush=True)
                time.sleep(wait_s)
            if entry and entry.get("id"):
                rc, out, err = run_gdrive(["mutate", "update", entry["id"], str(upload_path)], timeout=timeout)
                if rc == 0:
                    entry["sig"] = sig
                    entry["size"] = st.st_size
                    entry["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    MANIFEST.write_text(json.dumps(manifest, indent=2))
                    print(f"[gdrive] updated {remote_name} ({st.st_size/1024:.1f} KB)", flush=True)
                    time.sleep(pace_s)
                    return True
            else:
                rc, out, err = run_gdrive(["mutate", "upload", str(upload_path), "--parent", parent_id], timeout=timeout)
                fid = parse_id(out)
                if rc == 0 and fid:
                    manifest["files"][key] = {
                        "id": fid,
                        "name": remote_name,
                        "sig": sig,
                        "size": st.st_size,
                        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    MANIFEST.write_text(json.dumps(manifest, indent=2))
                    print(f"[gdrive] uploaded {remote_name} ({st.st_size/1024:.1f} KB) -> {fid}", flush=True)
                    time.sleep(pace_s)
                    return True
            if "rateLimitExceeded" not in (out + err) and "userRateLimitExceeded" not in (out + err):
                print(f"[gdrive] warn {remote_name} rc={rc}: {(out + ' ' + err)[-180:]}", flush=True)
                return False
        print(f"[gdrive] warn {remote_name}: still rate-limited after retries (will retry next tick)", flush=True)
        return False
    finally:
        if tmp_dir is not None and upload_path.exists():
            try:
                upload_path.unlink()
            except Exception:
                pass


def main() -> None:
    include_ckpts = "--no-ckpts" not in sys.argv
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    # Refresh local archive first (only skip if --no-export)
    if "--no-export" not in sys.argv:
        subprocess.run([sys.executable, str(REPO / "scripts" / "export_paper_archive.py")], check=True, timeout=30)

    # Refresh compact tarball of all raw metrics for 1-click download
    tar_path = ARCHIVE / "raw_metrics_bundle.tar.gz"
    raw_dir = ARCHIVE / "raw_metrics"
    if raw_dir.exists():
        # Only rewrite tarball if any raw file is newer than tar_path
        newest_raw = max((p.stat().st_mtime for p in raw_dir.rglob("*") if p.is_file()), default=0.0)
        if not tar_path.exists() or newest_raw > tar_path.stat().st_mtime:
            with tarfile.open(tar_path, "w:gz") as tf:
                tf.add(raw_dir, arcname="raw_metrics")

    manifest = {"root_id": DEFAULT_ROOT_ID, "folders": {}, "files": {}}
    if MANIFEST.exists():
        try:
            manifest.update(json.load(open(MANIFEST)))
        except Exception:
            pass
    root_id = manifest["root_id"]

    f_reports = ensure_folder("reports", root_id, manifest)
    f_metrics = ensure_folder("raw_metrics", root_id, manifest)
    f_visuals = ensure_folder("visualizations", root_id, manifest)
    f_ckpts = ensure_folder("checkpoints", root_id, manifest)

    changed = 0
    # 1. Top-level paper files
    for loc, rname in [
        (ARCHIVE / "research_journal.md", "research_journal.md"),
        (ARCHIVE / "experiment_ledger.json", "experiment_ledger.json"),
        (REPO / "results" / "sim2real-v2-audit.md", "sim2real-v2-audit.md"),
        (tar_path, "raw_metrics_bundle.tar.gz"),
    ]:
        if sync_file(loc, rname, root_id, manifest, timeout=120):
            changed += 1

    # 2. Reports
    g_root = RUNS / "stake_gauntlet"
    report_items = [
        (RUNS / "a100_v1" / "test_report_s2.json", "v1_a100_test1024_report.json"),
        (RUNS / "a100_v1" / "v1_on_v2_comparison.json", "v1_on_v2_sim2real_gap_test1024.json"),
        (RUNS / "t4_v2_trackA" / "init_dev256.json", "v2_trackA_init_dev256.json"),
        (RUNS / "l4_v2_trackA" / "heuristic_v2_baseline.txt", "heuristic_v2_baseline_test1024.txt"),
        (g_root / "gauntlet_summary.json", "gauntlet_summary.json"),
        (g_root / "cross_stake_matrix.json", "cross_stake_matrix.json"),
        (g_root / "train_v2.log", "gauntlet_live_train.log"),
    ]
    if g_root.exists():
        for p in sorted(g_root.glob("stake*_test1024.json")):
            report_items.append((p, p.name))
    for loc, rname in report_items:
        if sync_file(loc, rname, f_reports, manifest, timeout=90):
            changed += 1

    # 3. Individual JSONL curves for direct plotting
    metric_items = [
        (RUNS / "a100_v1" / "metrics.jsonl", "v1_a100_s1_metrics.jsonl"),
        (RUNS / "a100_v1" / "metrics_s2.jsonl", "v1_a100_s2_metrics.jsonl"),
        (RUNS / "a100_v2" / "stage1_local" / "metrics.jsonl", "v2_trackB_local_mps_metrics.jsonl"),
        (RUNS / "t4_v2_trackA" / "metrics_s1.jsonl", "v2_trackA_t4_hm_metrics.jsonl"),
        (RUNS / "l4_v2_trackA" / "metrics_s1.jsonl", "v2_trackA_l4_run1_metrics.jsonl"),
    ]
    if g_root.exists():
        for p in sorted(g_root.glob("stake*/round*/metrics.jsonl")):
            stake_dir = p.parent.parent.name
            round_dir = p.parent.name
            metric_items.append((p, f"{stake_dir}_{round_dir}_metrics.jsonl"))
    for loc, rname in metric_items:
        if sync_file(loc, rname, f_metrics, manifest, timeout=90):
            changed += 1

    # 4. Interactive HTML visualizations
    for html_name in ("balatro_rl_dashboard.html", "survival_curve_inline.html"):
        hp = BRAIN / html_name
        if sync_file(hp, html_name, f_visuals, manifest, timeout=90):
            changed += 1

    # 5. Key checkpoints (champions + v1 baseline + active round best)
    if include_ckpts:
        ckpt_items = [
            (RUNS / "a100_v1" / "s2_final_best.pt", "v1_a100_s2_final_best_6924.pt"),
        ]
        if g_root.exists():
            for p in sorted(g_root.glob("stake*_champion.pt")):
                ckpt_items.append((p, p.name))
            for p in sorted(g_root.glob("stake*_best.pt")):
                ckpt_items.append((p, p.name))
            for p in sorted(g_root.glob("stake*/round*_best.pt")):
                ckpt_items.append((p, f"{p.parent.name}_{p.name}"))
        for loc, rname in ckpt_items:
            if sync_file(loc, rname, f_ckpts, manifest, timeout=360):
                changed += 1

    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"[gdrive] Sync done: {changed} file(s) uploaded/updated | total tracked={len(manifest['files'])} | folder=https://drive.google.com/drive/folders/{root_id}", flush=True)


if __name__ == "__main__":
    main()
