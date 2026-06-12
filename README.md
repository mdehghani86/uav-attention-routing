# Attention-Based Deep Reinforcement Learning for UAV Routing under Deadline and Battery Constraints

Companion code for the paper

> **Attention-Based Deep Reinforcement Learning for UAV Routing under Deadline and Battery Constraints**
> Mohammad Dehghani, Akshat Jain
> Department of Mechanical & Industrial Engineering, Northeastern University, Boston, MA
> Under review at *IISE Transactions*, 2026.

A single battery constrained UAV must visit a set of customers with individual service deadlines, decide at every stop which customer to serve next, when to divert to a charger, and when to return to the depot. The problem is formulated as a finite horizon Markov Decision Process with a hard feasibility mask. A permutation invariant, attention based policy trained end to end with PPO matches a strong tour construction heuristic on the routing objective while eliminating the battery exhaustion crashes the heuristic exhibits as the instance grows.

## Highlights

- **Permutation invariant policy.** A drone context query cross attends over per node embeddings to score every candidate action, so the policy is invariant to relabeling of the customer set. A flat MLP policy with twelve times the training budget never gets past a 14% success rate at N = 25; the attention policy solves the same instances reliably.
- **Potential based reward shaping.** A tight potential built on the invariance theorem of Ng et al. (1999) encodes deadline feasibility and nearest neighbor work pressure without changing the optimal policy.
- **Safety for free.** Across 350 verified evaluation episodes (N in {10, 15, 20, 25, 50}), the learned policy records zero battery exhaustion crashes, learned only from the feasibility mask and the shaped reward, with no explicit crash constraint.
- **Warm start transfer.** Because the architecture is permutation invariant, an N = 25 checkpoint fine tunes at N = 50 with roughly one fifth of the from scratch budget.
- **Deployable inference cost.** About 11.6 ms per decision on a single CPU thread at N = 25, well under the control cycle of a typical quadrotor flight controller.

## Repository layout

| Path | Contents |
|------|----------|
| `src/env.py` | Single UAV routing environment: customers with deadlines, chargers, battery and time budgets, feasibility action mask, all reward modes including the shaped potential |
| `src/attn.py` | Attention actor and critic: per node tokens, context query, single layer cross attention |
| `src/ppo_attn.py` | PPO trainer for the attention policy (PPO-Attention in the paper) |
| `src/ppo.py` | PPO trainer for the fully connected policy (MLP-PPO baseline) |
| `src/heuristic.py` | All heuristic baselines and the shared evaluation protocol |
| `src/obs.py` | Observation flattening with the action mask appended to the policy input |
| `src/train_utils.py` | Return normalization, GAE, masked logits, MLP factory |
| `src/run_logger.py` | Per run JSONL metric logging |
| `experiments/` | The experiment scripts behind the tables and figures in the paper |
| `slurm/` | SLURM sweep generators used on the Northeastern Explorer cluster |

## Algorithms in the paper, mapped to code

| Paper | Code |
|-------|------|
| Algorithm 1, PPO-Attention | `src/ppo_attn.py` + `src/attn.py` |
| MLP-PPO (learning baseline) | `src/ppo.py` |
| Algorithm 2, Nearest Neighbour (NN) | `NearestNeighbourHeuristic` in `src/heuristic.py` |
| Algorithm 3, Battery Aware NN (BA-NN) | `BatteryAwareNearestNeighbour` in `src/heuristic.py` |
| Algorithm 4, Greedy-DB | `GreedyDeadlineBatteryHeuristic` in `src/heuristic.py` |
| Algorithm 5, Nearest Deadline First | `NearestDeadlineFirstHeuristic` in `src/heuristic.py` |

## Quick start

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Train the attention agent and evaluate it against the heuristics at one instance size:

```bash
python -m experiments.exp_attn_scaling --N 20 --seed 0
```

Results land in `results/exp_attn_scaling/` as JSON summaries (mean return, success rate, crash rate, distance, tardiness) plus a JSONL training log per run, and the trained checkpoint is saved under `models/`.

Fine tune an N = 25 checkpoint at N = 50 (warm start transfer):

```bash
python -m experiments.exp_attn_N50_warmstart --seed 0
```

## Reproducing the paper experiments

| Script | Produces |
|--------|----------|
| `experiments.exp_attn_scaling` | PPO-Attention and heuristic results across N in {5, 10, 15, 20, 25} (return boxplots, crash rates, timing) |
| `experiments.exp_attn_N50_warmstart` | N = 50 results via warm start from the N = 25 checkpoint |
| `experiments.exp2_representation_1M` | MLP-PPO observation and shaping ablation at the 1M step budget |
| `experiments.exp3_scaling_1M` | MLP-PPO scaling sweep at the 1M step budget (the table showing the MLP baseline does not learn the task) |
| `experiments.exp5_curriculum` | Two stage curriculum ablation at N = 25 |
| `experiments.build_paper_figures` | Aggregates all result JSONs into `results/paper_figures/all_results.csv` and draft figures |

Each learning run uses about 1M environment steps and fits comfortably in a few hours on one GPU. The `slurm/` scripts generate one sbatch file per (experiment, N, seed) cell, the layout used on the Northeastern Explorer cluster; set `REPO` to your clone path before running them.

## Evaluation protocol

All methods are evaluated with the same procedure (`evaluate_policy` in `src/heuristic.py`): 50 episodes per configuration on freshly sampled instance layouts, greedy action selection for the learned policies, and identical seeds across methods. Reported KPIs are mean return, success rate, customers served, crash rate, distance traveled, and tardiness.

## Citation

```bibtex
@article{dehghani2026uavattention,
  title   = {Attention-Based Deep Reinforcement Learning for UAV Routing
             under Deadline and Battery Constraints},
  author  = {Dehghani, Mohammad and Jain, Akshat},
  journal = {IISE Transactions},
  note    = {Under review},
  year    = {2026}
}
```

## Acknowledgments

The environment originated as a fork of Akshat Jain's RL-UAV-Test notebook and was substantially extended for this paper (decoupled layout seeding, partial completion terminal bonus, shaped potential reward, action mask in the observation). Experiments were run on the Northeastern University Explorer cluster.

## License

MIT. See LICENSE.
