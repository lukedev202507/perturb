import argparse
import base64
import logging as pylogging
import math
import os
import threading
import time
import typing

import bittensor as bt
import torch
import torch.nn.functional as F

from perturbnet import constants as C
from perturbnet.image_io import decode_image_b64, encode_image_b64
from perturbnet.model import load_efficientnet_v2_l, logits_for_images, predict_index, resolve_target_index
from perturbnet.protocol import AttackChallenge

logger = pylogging.getLogger(__name__)

# PGD-Imp budget steps. Dynamic step size spreads the budget over this many graduated
# steps; adaptive early-stop usually halts far sooner (~10) at the first quantized flip.
PGD_STEPS = int(os.getenv("MINER_PGD_STEPS", "40"))

# Visual sampling: periodically dump clean/perturbed/diff PNGs so the real challenge
# images and the (tiny) perturbation can be inspected. MINER_SAMPLE_EVERY=0 disables.
SAMPLE_DIR = os.getenv("MINER_SAMPLE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples"))
SAMPLE_EVERY = int(os.getenv("MINER_SAMPLE_EVERY", "8"))
SAMPLE_GALLERY = int(os.getenv("MINER_SAMPLE_GALLERY", "8"))
SAMPLE_DIFF_AMP = float(os.getenv("MINER_SAMPLE_DIFF_AMP", "25.0"))


def _save_png(path: str, image_chw: torch.Tensor) -> None:
    with open(path, "wb") as fh:
        fh.write(base64.b64decode(encode_image_b64(image_chw)))


def _compute_ssim(x_clean: torch.Tensor, x_adv: torch.Tensor, kernel_size: int = 11) -> float:
    # Mirror of the validator's SSIM so the miner can verify acceptance locally.
    if x_clean.ndim != 3 or x_adv.ndim != 3 or x_clean.shape != x_adv.shape:
        return 0.0
    padding = kernel_size // 2
    x = x_clean.unsqueeze(0)
    y = x_adv.unsqueeze(0)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=padding)
    mu_y = F.avg_pool2d(y, kernel_size=kernel_size, stride=1, padding=padding)
    sigma_x = F.avg_pool2d(x * x, kernel_size=kernel_size, stride=1, padding=padding) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, kernel_size=kernel_size, stride=1, padding=padding) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, kernel_size=kernel_size, stride=1, padding=padding) - mu_x * mu_y
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    ssim_map = numerator / (denominator + 1e-12)
    return float(ssim_map.mean().item())


def _compute_psnr_db(x_clean: torch.Tensor, x_adv: torch.Tensor) -> float:
    mse = float(torch.mean((x_adv - x_clean) ** 2).item())
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def _make_wallet(config):
    wallet_name = getattr(config.wallet, "name", getattr(config, "wallet_name", "default"))
    wallet_hotkey = getattr(config.wallet, "hotkey", getattr(config, "wallet_hotkey", "default"))
    if hasattr(bt, "wallet"):
        try:
            return bt.wallet(name=wallet_name, hotkey=wallet_hotkey)
        except Exception:
            return bt.wallet(config=config)
    wallet_cls = getattr(bt, "Wallet", None)
    if wallet_cls is None:
        raise RuntimeError("No wallet constructor found in bittensor.")
    try:
        return wallet_cls(name=wallet_name, hotkey=wallet_hotkey)
    except TypeError:
        return wallet_cls(config=config)


def _make_subtensor(config):
    network = getattr(config.subtensor, "network", getattr(config, "network", "finney"))
    chain_endpoint = getattr(config.subtensor, "chain_endpoint", None) or getattr(config, "chain_endpoint", None)
    if hasattr(bt, "subtensor"):
        if chain_endpoint:
            try:
                return bt.subtensor(chain_endpoint=chain_endpoint)
            except Exception:
                pass
        try:
            return bt.subtensor(network=network)
        except Exception:
            return bt.subtensor(config=config)
    subtensor_cls = getattr(bt, "Subtensor", None)
    if subtensor_cls is None:
        raise RuntimeError("No subtensor constructor found in bittensor.")
    if chain_endpoint:
        try:
            return subtensor_cls(chain_endpoint=chain_endpoint)
        except Exception:
            pass
    try:
        return subtensor_cls(network=network)
    except Exception:
        return subtensor_cls(config=config)


def _make_axon(wallet, port: int, external_ip: str = "", external_port: int = 0):
    resolved_port = int(port)
    kwargs = {"wallet": wallet, "port": resolved_port}
    # When running behind NAT (e.g. RunPod), the axon must advertise the
    # publicly reachable ip/port to the chain rather than the internal bind port.
    if external_ip:
        kwargs["external_ip"] = external_ip
    if external_port:
        kwargs["external_port"] = int(external_port)
    if hasattr(bt, "axon"):
        return bt.axon(**kwargs)
    axon_cls = getattr(bt, "Axon", None)
    if axon_cls is None:
        raise RuntimeError("No axon constructor found in bittensor.")
    return axon_cls(**kwargs)


def _configure_log_level(level_raw: str) -> None:
    level_name = (level_raw or "DEBUG").upper()
    requested_level = getattr(pylogging, level_name, pylogging.INFO)
    level = max(int(pylogging.INFO), int(requested_level))
    pylogging.basicConfig(
        level=level,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )
    pylogging.getLogger().setLevel(level)


class PerturbMiner:
    def __init__(self, config: typing.Any) -> None:
        self.config = config
        _configure_log_level(getattr(self.config, "log_level", "DEBUG"))
        self.wallet = _make_wallet(config=self.config)
        self.subtensor = self._init_subtensor_with_retry()
        self.metagraph = self._init_metagraph_with_retry()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = load_efficientnet_v2_l(self.device)

        axon_cfg = getattr(self.config, "axon", object())
        axon_port = int(getattr(axon_cfg, "port", 9000))
        external_ip = getattr(axon_cfg, "external_ip", "") or ""
        external_port = int(getattr(axon_cfg, "external_port", 0) or 0)
        self.axon = _make_axon(
            wallet=self.wallet,
            port=axon_port,
            external_ip=external_ip,
            external_port=external_port,
        )
        self.axon.attach(
            forward_fn=self.forward,
            blacklist_fn=self.blacklist,
            priority_fn=self.priority,
        )

    def _log_step_start(self, step_name: str, **context: typing.Any) -> None:
        if context:
            rendered = " ".join([f"{k}={v}" for k, v in context.items()])
            logger.info(f"[STEP_START] {step_name} {rendered}")
        else:
            logger.info(f"[STEP_START] {step_name}")

    def _init_subtensor_with_retry(self):
        max_attempts = int(os.getenv("SUBTENSOR_CONNECT_RETRIES", "5"))
        retry_delay_seconds = float(os.getenv("SUBTENSOR_CONNECT_RETRY_SECONDS", "4"))
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                logger.info(f"[MINER] Connecting subtensor (attempt {attempt}/{max_attempts})")
                return _make_subtensor(config=self.config)
            except Exception as err:
                last_error = err
                logger.warning(f"[MINER] Subtensor connect failed on attempt {attempt}: {err}")
                if attempt < max_attempts:
                    time.sleep(retry_delay_seconds * attempt)
        raise RuntimeError(f"Failed to connect subtensor after {max_attempts} attempts: {last_error}")

    def _init_metagraph_with_retry(self):
        max_attempts = int(os.getenv("METAGRAPH_SYNC_RETRIES", "5"))
        retry_delay_seconds = float(os.getenv("METAGRAPH_SYNC_RETRY_SECONDS", "4"))
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                logger.info(f"[MINER] Loading metagraph netuid={self.config.netuid} (attempt {attempt}/{max_attempts})")
                return self.subtensor.metagraph(netuid=self.config.netuid)
            except Exception as err:
                last_error = err
                logger.warning(f"[MINER] Metagraph load failed on attempt {attempt}: {err}")
                if attempt < max_attempts:
                    time.sleep(retry_delay_seconds * attempt)
        raise RuntimeError(f"Failed to load metagraph after {max_attempts} attempts: {last_error}")

    def sync(self) -> None:
        self.metagraph.sync(subtensor=self.subtensor)

    def _quantize_roundtrip(self, adv: torch.Tensor) -> typing.Tuple[torch.Tensor, str]:
        # Encode->decode exactly as the validator will (lossless PNG, uint8 grid),
        # so the norm/SSIM/PSNR we measure equal what the validator measures.
        b64 = encode_image_b64(adv)
        seen = decode_image_b64(b64).to(self.device)
        return seen, b64

    def _maybe_dump_sample(self, clean: torch.Tensor, adv_b64: str, info: dict, task_id: str) -> None:
        # Off the response critical path entirely: decide cheaply here, then do all
        # image work (decode/diff/montage/PNG writes) on a daemon thread so the
        # miner's forward() returns immediately and serving quality is unaffected.
        if SAMPLE_EVERY <= 0:
            return
        self._sample_i = getattr(self, "_sample_i", 0) + 1
        if self._sample_i % SAMPLE_EVERY != 0:
            return
        slot = (self._sample_i // SAMPLE_EVERY) % max(1, SAMPLE_GALLERY)
        clean_cpu = clean.detach().cpu()  # snapshot; thread touches CPU tensors only

        def _work() -> None:
            try:
                os.makedirs(SAMPLE_DIR, exist_ok=True)
                adv = decode_image_b64(adv_b64)  # CPU tensor
                # Amplified, mid-gray-centered diff so a ~1/255 perturbation is visible.
                diff_vis = (0.5 + (adv - clean_cpu) * SAMPLE_DIFF_AMP).clamp(0.0, 1.0)
                _save_png(os.path.join(SAMPLE_DIR, "latest_clean.png"), clean_cpu)
                _save_png(os.path.join(SAMPLE_DIR, "latest_perturbed.png"), adv)
                _save_png(os.path.join(SAMPLE_DIR, f"latest_diff_x{SAMPLE_DIFF_AMP:.0f}.png"), diff_vis)
                # Side-by-side montage: clean | perturbed | diff, separated by white bars.
                if clean_cpu.shape == adv.shape:
                    h = clean_cpu.shape[1]
                    bar = torch.ones(3, h, 4)
                    montage = torch.cat([clean_cpu, bar, adv, bar, diff_vis], dim=2)
                    _save_png(os.path.join(SAMPLE_DIR, "latest_montage.png"), montage)
                _save_png(os.path.join(SAMPLE_DIR, f"sample_{slot}_clean.png"), clean_cpu)
                _save_png(os.path.join(SAMPLE_DIR, f"sample_{slot}_perturbed.png"), adv)
                with open(os.path.join(SAMPLE_DIR, "latest_meta.txt"), "w", encoding="utf-8") as fh:
                    fh.write(
                        f"task_id={task_id}\ntrue_label={info.get('true_label')}\n"
                        f"norm={info.get('norm'):.6f} ({info.get('norm')*255:.2f}/255)\n"
                        f"ssim={info.get('ssim'):.4f} psnr_db={info.get('psnr'):.2f}\n"
                        f"montage = clean | perturbed | diff(x{SAMPLE_DIFF_AMP:.0f}, gray-centered)\n"
                    )
            except Exception as exc:
                logger.debug(f"sample dump skipped: {exc}")

        threading.Thread(target=_work, daemon=True).start()

    def _evaluate_quantized(self, clean, adv, true_index, min_delta, max_norm, min_ssim, min_psnr):
        # Score-gate the perturbation exactly as the validator will (on the quantized image).
        seen, b64 = self._quantize_roundtrip(adv)
        norm = float((seen - clean).abs().max().item())
        if norm < min_delta or norm > max_norm + 1e-9:
            return None
        if predict_index(model=self.model, image_chw=seen) == true_index:
            return None
        ssim = _compute_ssim(clean, seen)
        if ssim < min_ssim:
            return None
        psnr = _compute_psnr_db(clean, seen)
        if min_psnr > 0.0 and psnr < min_psnr:
            return None
        return {"b64": b64, "norm": norm, "ssim": ssim, "psnr": psnr}

    def _pgd_imp(self, clean, true_index, max_norm, min_delta, min_ssim, min_psnr, steps):
        # PGD-Imp (arXiv:2412.11168): Dynamic Step Size + Adaptive Early Stop.
        # DSS spreads the Linf budget over graduated steps (small early, larger late);
        # AES halts at the first quantized flip that passes all gates -> the smallest
        # accepted perturbation, which maximizes both the Linf and RMSE score terms.
        etas = [(t + 1) / steps for t in range(steps)]
        beta = max_norm / sum(etas)  # normalize so the steps sum to the budget
        target = torch.tensor([true_index], device=self.device)
        adv = clean.clone().detach()
        last_adv = adv
        for t in range(steps):
            adv.requires_grad_(True)
            logits = logits_for_images(model=self.model, image_bchw=adv.unsqueeze(0))
            loss = F.cross_entropy(logits, target)
            grad = torch.autograd.grad(loss, adv)[0]
            adv = adv.detach() + (etas[t] * beta) * grad.sign()
            adv = torch.max(torch.min(adv, clean + max_norm), clean - max_norm).clamp(0.0, 1.0)
            last_adv = adv
            res = self._evaluate_quantized(clean, adv, true_index, min_delta, max_norm, min_ssim, min_psnr)
            if res is not None:
                res["accepted"] = True
                res["iters"] = t + 1
                return res
        # No accepted flip within budget: submit the strongest in-budget attempt.
        _, b64 = self._quantize_roundtrip(last_adv)
        return {"b64": b64, "accepted": False, "iters": steps}

    async def forward(self, synapse: AttackChallenge) -> AttackChallenge:
        self._log_step_start(
            "miner_forward",
            task_id=getattr(synapse, "task_id", "unknown"),
            norm_type=getattr(synapse, "norm_type", "unknown"),
            epsilon=getattr(synapse, "epsilon", "unknown"),
        )
        task_id = getattr(synapse, "task_id", "unknown")
        if synapse.norm_type != "Linf":
            logger.info(f"Skipping task={task_id}: unsupported norm_type={synapse.norm_type}")
            synapse.perturbed_image_b64 = synapse.clean_image_b64
            return synapse

        clean = decode_image_b64(synapse.clean_image_b64).to(self.device)
        true_index = resolve_target_index(synapse.true_label)
        if true_index is None:
            logger.warning(f"Skipping task={task_id}: unresolved true_label={getattr(synapse, 'true_label', None)}")
            synapse.perturbed_image_b64 = synapse.clean_image_b64
            return synapse

        # The validator scores at norm <= min(epsilon, MAX_LINF_DELTA) and rewards the
        # SMALLEST imperceptible perturbation that still flips the label. epsilon is a
        # decoy (always >= MAX_LINF_DELTA), so the true ceiling is MAX_LINF_DELTA.
        max_norm = min(float(synapse.epsilon), float(C.MAX_LINF_DELTA))
        min_delta = max(float(getattr(synapse, "min_delta", C.MIN_LINF_DELTA)), float(C.MIN_LINF_DELTA))

        res = self._pgd_imp(
            clean, true_index, max_norm, min_delta,
            float(C.MIN_SSIM), float(C.MIN_PSNR_DB), PGD_STEPS,
        )
        synapse.perturbed_image_b64 = res["b64"]

        if res.get("accepted"):
            self._maybe_dump_sample(
                clean, res["b64"],
                {"true_label": synapse.true_label, "norm": res["norm"], "ssim": res["ssim"], "psnr": res["psnr"]},
                task_id,
            )
            logger.info(
                f"Finished task={task_id} accepted=1 norm={res['norm']:.6f} "
                f"ssim={res['ssim']:.4f} psnr={res['psnr']:.2f} iters={res['iters']} max_norm={max_norm:.4f}"
            )
        else:
            logger.info(f"Finished task={task_id} accepted=0 (no flip within budget, iters={res['iters']}); best-effort")
        return synapse

    async def blacklist(self, synapse: AttackChallenge) -> typing.Tuple[bool, str]:
        self._log_step_start(
            "miner_blacklist",
            task_id=getattr(synapse, "task_id", "unknown"),
            caller_hotkey=getattr(getattr(synapse, "dendrite", None), "hotkey", None),
        )
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            logger.warning("Blacklist reject: missing caller hotkey")
            return True, "Missing caller hotkey"

        hotkey = synapse.dendrite.hotkey
        if hotkey not in self.metagraph.hotkeys:
            logger.warning(f"Blacklist reject: unregistered caller hotkey={hotkey}")
            return True, "Unregistered caller"

        uid = self.metagraph.hotkeys.index(hotkey)
        if not self.metagraph.validator_permit[uid]:
            logger.warning(f"Blacklist reject: caller uid={uid} lacks validator permit")
            return True, "Caller is not validator"

        logger.info(f"Blacklist allow: caller uid={uid} hotkey={hotkey}")
        return False, "OK"

    async def priority(self, synapse: AttackChallenge) -> float:
        self._log_step_start(
            "miner_priority",
            task_id=getattr(synapse, "task_id", "unknown"),
            caller_hotkey=getattr(getattr(synapse, "dendrite", None), "hotkey", None),
        )
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            logger.info("Priority=0.0: missing caller hotkey")
            return 0.0
        if synapse.dendrite.hotkey not in self.metagraph.hotkeys:
            logger.info(f"Priority=0.0: unknown hotkey={synapse.dendrite.hotkey}")
            return 0.0
        uid = self.metagraph.hotkeys.index(synapse.dendrite.hotkey)
        priority = float(self.metagraph.S[uid])
        logger.info(f"Priority computed: uid={uid} priority={priority:.6f}")
        return priority

    def run(self) -> None:
        self.sync()

        if self.wallet.hotkey.ss58_address not in self.metagraph.hotkeys:
            raise RuntimeError("Miner hotkey is not registered on this netuid.")

        logger.info(
            f"Serving miner axon {self.axon} on network: {self.config.subtensor.network} with netuid: {self.config.netuid}"
        )
        self.axon.serve(netuid=self.config.netuid, subtensor=self.subtensor)
        self.axon.start()

        logger.info("Miner started. Waiting for validator queries.")
        while True:
            time.sleep(12)
            self.sync()


def build_config() -> typing.Any:
    parser = argparse.ArgumentParser(description="Perturb subnet miner (default baseline)")
    parser.add_argument("--netuid", type=int, required=True)
    parser.add_argument("--network", type=str, default=os.getenv("NETWORK", "finney"))
    parser.add_argument(
        "--subtensor.chain_endpoint",
        dest="chain_endpoint",
        type=str,
        default=os.getenv("SUBTENSOR_CHAIN_ENDPOINT", os.getenv("CHAIN_ENDPOINT", "")),
    )
    parser.add_argument("--wallet.name", dest="wallet_name", type=str, default=os.getenv("WALLET_NAME", "default"))
    parser.add_argument("--wallet.hotkey", dest="wallet_hotkey", type=str, default=os.getenv("HOTKEY_NAME", "default"))
    parser.add_argument("--logging-dir", dest="logging_dir", type=str, default=os.getenv("LOGGING_DIR", "./logs"))
    parser.add_argument("--log-level", dest="log_level", type=str, default=os.getenv("LOG_LEVEL", "DEBUG"))
    parser.add_argument(
        "--axon.port",
        dest="axon_port",
        type=int,
        default=int(os.getenv("MINER_PORT", os.getenv("AXON_PORT", "9000"))),
    )
    parser.add_argument(
        "--axon.external_ip",
        dest="axon_external_ip",
        type=str,
        default=os.getenv("AXON_EXTERNAL_IP", ""),
    )
    parser.add_argument(
        "--axon.external_port",
        dest="axon_external_port",
        type=int,
        default=int(os.getenv("AXON_EXTERNAL_PORT", "0")),
    )

    if hasattr(bt, "config"):
        config = bt.config(parser)
    else:
        config = parser.parse_args()

    if not hasattr(config, "wallet"):
        config.wallet = type("WalletConfig", (), {})()
    config.wallet.name = getattr(config.wallet, "name", getattr(config, "wallet_name", "default"))
    config.wallet.hotkey = getattr(config.wallet, "hotkey", getattr(config, "wallet_hotkey", "default"))

    if not hasattr(config, "subtensor"):
        config.subtensor = type("SubtensorConfig", (), {})()
    config.subtensor.network = getattr(config.subtensor, "network", getattr(config, "network", "finney"))
    config.subtensor.chain_endpoint = getattr(
        config.subtensor, "chain_endpoint", getattr(config, "chain_endpoint", "")
    )

    if not hasattr(config, "logging"):
        config.logging = type("LoggingConfig", (), {})()
    config.logging.logging_dir = getattr(config.logging, "logging_dir", getattr(config, "logging_dir", "./logs"))

    if not hasattr(config, "axon"):
        config.axon = type("AxonConfig", (), {})()
    config.axon.port = int(getattr(config.axon, "port", getattr(config, "axon_port", 9000)))
    config.axon.external_ip = getattr(
        config.axon, "external_ip", getattr(config, "axon_external_ip", "")
    )
    config.axon.external_port = int(
        getattr(config.axon, "external_port", getattr(config, "axon_external_port", 0)) or 0
    )

    config.log_level = getattr(config, "log_level", os.getenv("LOG_LEVEL", "DEBUG"))

    return config


if __name__ == "__main__":
    miner = PerturbMiner(config=build_config())
    miner.run()

