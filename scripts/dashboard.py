#!/usr/bin/env python3
"""Perturb miner live dashboard.

Writes a clean STATUS.md with miner health, challenge throughput, estimated
per-challenge score, and on-chain standing for UID 51 on netuid 26.

Run once:   python scripts/dashboard.py --once
Run loop:   python scripts/dashboard.py            (refresh every DASHBOARD_INTERVAL s)
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "STATUS.md")
LOG_GLOB = "/root/.pm2/logs/perturb-miner-*.log"
HOTKEY = "5CJPX1Ghs5TvH8fhys4SaKbSHFwTfVcimBpSgLH7W9Q8nQKA"
COLDKEY_SS58 = "5FZ2aGfLpCnUdFecspvv2EriR16utfTpmrUsYvXh2U7kHZnJ"
NETUID = 26
NETWORK = "finney"
INTERVAL = int(os.getenv("DASHBOARD_INTERVAL", "120"))

# Validator scoring constants (kept in sync via perturbnet.constants).
try:
    from perturbnet import constants as C
    MIN_D, MAX_D = float(C.MIN_LINF_DELTA), float(C.MAX_LINF_DELTA)
    MIN_SSIM, MIN_PSNR = float(C.MIN_SSIM), float(C.MIN_PSNR_DB)
    LW, RW = float(C.LINF_COMPONENT_WEIGHT), float(C.RMSE_COMPONENT_WEIGHT)
    HISTORY_SIZE, MIN_PROCESSED = int(C.HISTORY_SIZE), int(C.MIN_PROCESSED_COUNT)
except Exception:
    MIN_D, MAX_D, MIN_SSIM, MIN_PSNR, LW, RW, HISTORY_SIZE, MIN_PROCESSED = (
        0.003, 0.03, 0.98, 38.0, 0.7, 0.3, 50, 50)


def est_score(norm: float) -> float:
    # Validator perturbation score; rmse ~= norm for our projected perturbations.
    lr = min(max((norm - MIN_D) / max(1e-12, MAX_D - MIN_D), 0.0), 1.0)
    rr = min(max(norm / max(1e-12, MAX_D), 0.0), 1.0)
    return (LW * (1 - lr) ** 2 + RW * (1 - rr) ** 2) / max(1e-12, LW + RW)


def pm2_info(name: str) -> dict:
    try:
        out = subprocess.run(["pm2", "jlist"], capture_output=True, text=True, timeout=20).stdout
        for p in json.loads(out):
            if p.get("name") == name:
                e = p.get("pm2_env", {})
                return {
                    "status": e.get("status", "?"),
                    "restarts": e.get("restart_time", "?"),
                    "uptime_ms": (time.time() * 1000 - e.get("pm_uptime", time.time() * 1000)),
                    "cpu": p.get("monit", {}).get("cpu", "?"),
                    "mem_mb": round(p.get("monit", {}).get("memory", 0) / 1e6, 1),
                    "autorestart": e.get("autorestart", "?"),
                }
    except Exception as exc:
        return {"status": f"unknown ({exc})"}
    return {"status": "not found"}


def port_listening(port: int) -> bool:
    try:
        out = subprocess.run(["ss", "-ltn"], capture_output=True, text=True, timeout=10).stdout
        return f":{port} " in out
    except Exception:
        return False


def parse_logs() -> dict:
    total = accepted = besteffort = 0
    norms: list[float] = []
    levels: dict[int, int] = {}
    last_ts = ""
    last_lines: list[str] = []
    for f in glob.glob(LOG_GLOB):
        try:
            data = open(f, errors="ignore").read().splitlines()
        except Exception:
            continue
        for l in data:
            if "Finished task=" in l:
                total += 1
            m = re.search(r"accepted=(\d).*?norm=([\d.]+)", l)
            if not m:
                continue
            ts = l.split(" | ")[0].strip() if " | " in l else ""
            if ts:
                last_ts = ts
            if m.group(1) == "1":
                accepted += 1
                n = float(m.group(2))
                norms.append(n)
                levels[round(n * 255)] = levels.get(round(n * 255), 0) + 1
            else:
                besteffort += 1
    post = accepted + besteffort
    for f in glob.glob(LOG_GLOB):
        try:
            tail = open(f, errors="ignore").read().splitlines()[-1:]
            last_lines += [t for t in tail if "Finished task=" in t]
        except Exception:
            pass
    scores = [est_score(n) for n in norms]
    return {
        "total": total, "post": post, "accepted": accepted, "besteffort": besteffort,
        "acc_rate": (100.0 * accepted / post) if post else 0.0,
        "avg_norm": (sum(norms) / len(norms)) if norms else 0.0,
        "avg_score": (sum(scores) / len(scores)) if scores else 0.0,
        "levels": dict(sorted(levels.items())),
        "last_ts": last_ts,
        "last_line": last_lines[-1] if last_lines else "",
    }


_SUB = None


def chain_info() -> dict:
    global _SUB
    import bittensor as bt
    Sub = getattr(bt, "Subtensor", None) or getattr(bt, "subtensor")
    if _SUB is None:
        _SUB = Sub(network=NETWORK)
    block = _SUB.get_current_block()
    mg = _SUB.metagraph(netuid=NETUID)
    try:
        tempo = _SUB.get_subnet_hyperparameters(NETUID).tempo
    except Exception:
        tempo = 360
    i = mg.hotkeys.index(HOTKEY)
    incs = [float(x) for x in mg.I]
    order = sorted(range(len(incs)), key=lambda k: incs[k], reverse=True)
    rank = order.index(i) + 1
    top = []
    for r, uid in enumerate(order[:5], start=1):
        top.append({"rank": r, "uid": uid, "inc": incs[uid], "emis": float(mg.E[uid]),
                    "is_me": uid == i})
    ax = mg.axons[i]
    return {
        "block": block, "tempo": tempo, "uid": i,
        "incentive": incs[i], "emission": float(mg.E[i]),
        "rank": rank, "n": len(incs),
        "fifth_bar": sorted(incs, reverse=True)[4] if len(incs) >= 5 else 0.0,
        "zeros": sum(1 for x in incs if x == 0),
        "axon": f"{ax.ip}:{ax.port}", "serving": getattr(ax, "is_serving", "?"),
        "top": top,
    }


def fmt_uptime(ms: float) -> str:
    s = int(ms / 1000)
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, _ = divmod(s, 60)
    return (f"{d}d " if d else "") + f"{h}h {m}m"


def render(pm: dict, port: bool, lg: dict, ch: dict | None) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    miner_ok = pm.get("status") == "online" and port
    miner_badge = "🟢 ONLINE" if miner_ok else "🔴 DOWN"
    L = []
    L.append("# 🛡️  Perturb Miner — Live Status")
    L.append("")
    L.append(f"_Last updated: **{now}**  ·  auto-refresh every {INTERVAL}s_")
    L.append("")
    L.append("## Miner")
    L.append("")
    L.append("| Field | Value |")
    L.append("|---|---|")
    L.append(f"| Status | {miner_badge} |")
    L.append(f"| pm2 state | `{pm.get('status')}` (autorestart={pm.get('autorestart')}, restarts={pm.get('restarts')}) |")
    L.append(f"| Uptime | {fmt_uptime(pm.get('uptime_ms', 0))} |")
    L.append(f"| CPU / Mem | {pm.get('cpu','?')}% / {pm.get('mem_mb','?')} MB |")
    L.append(f"| Axon port 9000 | {'listening ✅' if port else 'NOT listening ❌'} |")
    L.append("")
    L.append("## Challenge throughput")
    L.append("")
    L.append("| Field | Value |")
    L.append("|---|---|")
    L.append(f"| Total answered (all-time) | **{lg['total']}** |")
    L.append(f"| Since current attack deploy | **{lg['post']}** |")
    L.append(f"| Accepted (flip within budget) | **{lg['accepted']}** ({lg['acc_rate']:.1f}%) |")
    L.append(f"| Best-effort (no flip) | {lg['besteffort']} |")
    L.append(f"| Avg perturbation norm | {lg['avg_norm']:.5f} (~{lg['avg_norm']*255:.2f}/255) |")
    L.append(f"| **Est. per-challenge score** | **{lg['avg_score']:.4f}** / 1.0 |")
    if lg["levels"]:
        dist = "  ".join(f"{k}/255:{v}" for k, v in lg["levels"].items())
        L.append(f"| Norm levels (k/255 → count) | {dist} |")
    L.append(f"| Last challenge at | {lg['last_ts'] or 'n/a'} |")
    L.append("")
    L.append("## On-chain standing (UID 51, netuid 26)")
    L.append("")
    if ch is None:
        L.append("_chain query unavailable this cycle (transient) — showing last known on next refresh_")
    else:
        earning = ch["incentive"] > 0
        pos_badge = "🟢 EARNING" if earning else "⚪ not yet earning"
        L.append("| Field | Value |")
        L.append("|---|---|")
        L.append(f"| Standing | {pos_badge} |")
        L.append(f"| Rank by incentive | **#{ch['rank']} of {ch['n']}** (top-5 earn) |")
        L.append(f"| Incentive | {ch['incentive']:.6f} |")
        L.append(f"| Emission | {ch['emission']:.6f} |")
        L.append(f"| 5th-place bar to beat | {ch['fifth_bar']:.6f} |")
        L.append(f"| Axon advertised | {ch['axon']} (serving={ch['serving']}) |")
        L.append(f"| Block / tempo | {ch['block']} / {ch['tempo']} blocks (~{ch['tempo']*12/60:.0f} min) |")
        L.append(f"| Miners earning 0 | {ch['zeros']} of {ch['n']} |")
        L.append("")
        L.append("### Top-5 emission holders")
        L.append("")
        L.append("| Pos | UID | Incentive | Emission |")
        L.append("|---|---|---|---|")
        for t in ch["top"]:
            me = " 👈 **YOU**" if t["is_me"] else ""
            L.append(f"| {t['rank']} | {t['uid']}{me} | {t['inc']:.5f} | {t['emis']:.5f} |")
    L.append("")
    montage = os.path.join(REPO, "samples", "latest_montage.png")
    meta = os.path.join(REPO, "samples", "latest_meta.txt")
    if os.path.exists(montage):
        L.append("## Latest challenge (visual)")
        L.append("")
        L.append("_clean | perturbed | amplified diff_")
        L.append("")
        L.append("![latest challenge](samples/latest_montage.png)")
        L.append("")
        if os.path.exists(meta):
            try:
                info = open(meta, errors="ignore").read().strip().replace("\n", " · ")
                L.append(f"`{info}`")
                L.append("")
            except Exception:
                pass
    L.append("## Validator rules in effect")
    L.append("")
    L.append(f"`Linf ∈ [{MIN_D}, {MAX_D}]` · `SSIM ≥ {MIN_SSIM}` · `PSNR ≥ {MIN_PSNR} dB` · "
             f"score = {LW}·linf + {RW}·rmse · eligibility: ≥{MIN_PROCESSED} processed + {HISTORY_SIZE}-score history")
    L.append("")
    L.append("---")
    L.append("_Generated by scripts/dashboard.py — `pm2 logs perturb-dashboard` for the generator's own logs._")
    return "\n".join(L) + "\n"


def write_once() -> None:
    pm = pm2_info("perturb-miner")
    port = port_listening(9000)
    lg = parse_logs()
    try:
        ch = chain_info()
    except Exception as exc:
        ch = None
        sys.stderr.write(f"chain_info failed: {exc}\n")
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(render(pm, port, lg, ch))
    os.replace(tmp, OUT)


def main() -> None:
    once = "--once" in sys.argv
    if once:
        write_once()
        print(f"wrote {OUT}")
        return
    while True:
        try:
            write_once()
        except Exception as exc:
            sys.stderr.write(f"dashboard cycle error: {exc}\n")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
