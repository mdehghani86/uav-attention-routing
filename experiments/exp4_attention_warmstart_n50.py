"""Experiment 4 — N=50 scaling with warm start from the N=25 attention policy.

Loads a trained N=25 attention checkpoint (models/ppo_attn_N25_pad25_s{seed}.pt)
and fine-tunes it at N=50 with pad_N=50. The cross-attention architecture is
permutation-invariant, so the weights transfer directly — only the padded
sequence length changes.

Warm-start lets us use a ~5x smaller training budget (200 iters vs 250+)
because the policy already knows how to score nodes, choose chargers, and
plan routes. The fine-tune budget is enough to adapt to the larger
instance size without forgetting.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from experiments.exp_common import env_factory, save_summary, eval_heuristic
from src.heuristic import evaluate_policy
from src.ppo_attn import PPOAttnTrainer
from src.run_logger import RunLogger

N_TARGET = 50
PAD_N = 50
PAD_M = 2
ITERS = 200   # fine-tune budget (cold-start N=25 used 250)
SEEDS = [0, 1]
EPISODES_EVAL = 50


def run_cell(seed: int):
    out_dir = Path(__file__).resolve().parents[1] / "results" / "exp4_attention_warmstart_n50"
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = Path(__file__).resolve().parents[1] / "models"

    # Locate N=25 source checkpoint (same seed preferred, fallback to s0)
    src_ckpt = registry / f"ppo_attn_N25_pad25_s{seed}.pt"
    if not src_ckpt.exists():
        fallback = registry / "ppo_attn_N25_pad25_s0.pt"
        if fallback.exists():
            print(f"[warn] {src_ckpt.name} missing; falling back to {fallback.name}", flush=True)
            src_ckpt = fallback
        else:
            raise FileNotFoundError(
                f"No N=25 checkpoint found at {registry}. "
                "Run exp_attn_scaling first to produce one."
            )

    env_fn = env_factory(N=N_TARGET, pad_num_customers=PAD_N, pad_num_chargers=PAD_M,
                         use_relative_frame=True, include_time_features=True,
                         potential_mode="tight")
    tag = f"ppo_attn_N50_warmstart__s{seed}"
    print(f"=== exp_attn_N50 {tag} iters={ITERS} src={src_ckpt.name} ===", flush=True)
    logger = RunLogger(str(out_dir / f"run_{tag}"),
                       {"exp": "attn_N50_warmstart", "policy": "PPO-Attn",
                        "N": N_TARGET, "pad_N": PAD_N, "seed": seed, "iters": ITERS,
                        "warmstart_source": src_ckpt.name})
    trainer = PPOAttnTrainer(
        env_fn, d_model=128, n_heads=4,
        lr=1e-4,                     # lower lr for fine-tune, not cold-start
        ent_coef=0.05, ent_coef_end=0.005, ent_schedule="cosine",
        steps_per_iter=4096, iters=ITERS,
        minibatch_size=512, epochs=6,
        normalise_rewards=True, seed=seed, logger=logger,
    )
    meta = trainer.load_checkpoint(str(src_ckpt), strict=False)
    print(f"[ckpt] loaded {src_ckpt.name} meta={meta}", flush=True)

    trainer.train(eval_every_iters=max(ITERS // 5, 1), eval_episodes=10)

    # Persist fine-tuned weights
    ckpt_local = out_dir / f"run_{tag}" / "policy.pt"
    trainer.save_checkpoint(str(ckpt_local))
    trainer.save_checkpoint(str(registry / f"ppo_attn_N50_pad50_s{seed}.pt"))
    print(f"[ckpt] saved -> {ckpt_local} and models/ppo_attn_N50_pad50_s{seed}.pt", flush=True)

    # Full 50-episode eval
    s, _ = evaluate_policy(env_fn, lambda e, o, i: trainer.act(o, i),
                            episodes=EPISODES_EVAL, seed=seed + 777)
    save_summary(out_dir, tag,
                 {"exp": "attn_N50_warmstart", "policy": "PPO-Attn",
                  "N": N_TARGET, "pad_N": PAD_N, "seed": seed, "iters": ITERS,
                  "warmstart_source": src_ckpt.name, **s})

    # Heuristic baselines on the same N=50 env (seed=0 only)
    if seed == 0:
        for h in ["greedy_db", "nearest_deadline", "nearest_neighbour",
                  "battery_aware_nn"]:
            heur_path = out_dir / f"{h}__N{N_TARGET}.json"
            if heur_path.exists():
                continue
            hs = eval_heuristic(h, env_fn, episodes=EPISODES_EVAL, seed=999)
            save_summary(out_dir, f"{h}__N{N_TARGET}",
                         {"exp": "attn_N50_warmstart", "N": N_TARGET,
                          "policy": h, "seed": 0, **hs})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    if args.seed is None:
        for s in SEEDS:
            run_cell(s)
    else:
        run_cell(args.seed)


if __name__ == "__main__":
    main()
