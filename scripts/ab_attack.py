"""A/B test: current forward() vs PGD-Imp (DSS+AES) on real captured images,
scored by the validator's own verify_and_score. No deployed code is changed."""
from __future__ import annotations
import glob, types, asyncio, time
import torch, torch.nn.functional as F

import neurons.miner as M
import neurons.validator as V
from perturbnet import constants as C
from perturbnet.model import load_efficientnet_v2_l, predict_label, predict_index, logits_for_images
from perturbnet.image_io import encode_image_b64, decode_image_b64
from perturbnet.protocol import AttackChallenge

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = load_efficientnet_v2_l(DEV)
MAXN, MIND, MINS, MINP = C.MAX_LINF_DELTA, C.MIN_LINF_DELTA, C.MIN_SSIM, C.MIN_PSNR_DB

# ---- validator scorer ----
fv = types.SimpleNamespace(model=model, device=DEV)
fv.config = types.SimpleNamespace(perturb=types.SimpleNamespace(
    min_linf_delta=MIND, max_linf_delta=MAXN, min_ssim=MINS, min_psnr_db=MINP,
    linf_component_weight=C.LINF_COMPONENT_WEIGHT, rmse_component_weight=C.RMSE_COMPONENT_WEIGHT))
verify = types.MethodType(V.PerturbValidator.verify_and_score, fv)

# ---- current method (as deployed) ----
fm = types.SimpleNamespace(model=model, device=DEV, _log_step_start=lambda *a, **k: None)
fm._quantize_roundtrip = types.MethodType(M.PerturbMiner._quantize_roundtrip, fm)
fm._pgd_untargeted = types.MethodType(M.PerturbMiner._pgd_untargeted, fm)
fm._maybe_dump_sample = lambda *a, **k: None
cur_forward = types.MethodType(M.PerturbMiner.forward, fm)
loop = asyncio.new_event_loop()

# ---- NEW: PGD-Imp (DSS + AES) ----
def pgd_imp(clean, true_index, steps=40):
    etas = [(t + 1) / steps for t in range(steps)]
    beta = MAXN / sum(etas)                       # budget normalized over steps
    target = torch.tensor([true_index], device=DEV)
    adv = clean.clone().detach()
    def q_eval(a):
        b64 = encode_image_b64(a)
        seen = decode_image_b64(b64).to(DEV)
        norm = float((seen - clean).abs().max().item())
        if norm < MIND or norm > MAXN + 1e-9: return None
        if predict_index(model=model, image_chw=seen) == true_index: return None
        s = M._compute_ssim(clean, seen)
        if s < MINS: return None
        p = M._compute_psnr_db(clean, seen)
        if MINP > 0 and p < MINP: return None
        return {"b64": b64, "norm": norm, "ssim": s, "psnr": p}
    for t in range(steps):
        adv.requires_grad_(True)
        logits = logits_for_images(model=model, image_bchw=adv.unsqueeze(0))
        loss = F.cross_entropy(logits, target)
        grad = torch.autograd.grad(loss, adv)[0]
        adv = adv.detach() + etas[t] * beta * grad.sign()
        adv = torch.max(torch.min(adv, clean + MAXN), clean - MAXN).clamp(0.0, 1.0)
        res = q_eval(adv)                          # AES: stop at first accepted quantized flip
        if res is not None:
            return res, t + 1
    b64 = encode_image_b64(adv)
    return {"b64": b64, "norm": 0.0, "ssim": 0.0, "psnr": 0.0}, steps

def score_b64(clean_b64, true_label, b64):
    ch = types.SimpleNamespace(clean_image_b64=clean_b64, true_label=true_label,
                               epsilon=0.12, norm_type="Linf", timeout_seconds=20)
    return verify(challenge=ch, perturbed_image_b64=b64, response_time_ms=500)

rows = []
for f in sorted(glob.glob('samples/*_clean.png')):
    clean_b64 = encode_image_b64(decode_image_b64(open_b64 := __import__('base64').b64encode(open(f, 'rb').read()).decode()))
    clean = decode_image_b64(clean_b64).to(DEV)
    true_label = predict_label(model, clean)
    ti = predict_index(model=model, image_chw=clean)

    syn = AttackChallenge(task_id="ab", model_name=C.MODEL_NAME, clean_image_b64=clean_b64,
                          true_label=true_label, epsilon=0.12, norm_type="Linf",
                          min_delta=MIND, timeout_seconds=20)
    t0 = time.time(); outc = loop.run_until_complete(cur_forward(syn)); tc = time.time() - t0
    rc = score_b64(clean_b64, true_label, outc.perturbed_image_b64)

    t0 = time.time(); new, used = pgd_imp(clean, ti); tn = time.time() - t0
    rn = score_b64(clean_b64, true_label, new["b64"])
    rows.append((f.split('/')[-1], true_label, rc, rn, tc, tn, used))
    print(f"{f.split('/')[-1]:22s} [{true_label[:14]:14s}] "
          f"CUR score={rc.score:.4f} n={rc.norm*255:4.1f}/255 rmse={rc.rmse*255:4.2f} | "
          f"PGD-Imp score={rn.score:.4f} n={rn.norm*255:4.1f}/255 rmse={rn.rmse*255:4.2f} (it={used}) "
          f"| t {tc:.2f}s/{tn:.2f}s")

import statistics as st
cs = [r[2].score for r in rows]; ns = [r[3].score for r in rows]
print(f"\n=== AVG  CUR={st.mean(cs):.4f}   PGD-Imp={st.mean(ns):.4f}   delta={st.mean(ns)-st.mean(cs):+.4f}")
print(f"wins PGD-Imp: {sum(1 for r in rows if r[3].score>r[2].score+1e-6)}/{len(rows)}  "
      f"ties: {sum(1 for r in rows if abs(r[3].score-r[2].score)<=1e-6)}  "
      f"avg time CUR={st.mean(r[4] for r in rows):.2f}s PGD-Imp={st.mean(r[5] for r in rows):.2f}s")
