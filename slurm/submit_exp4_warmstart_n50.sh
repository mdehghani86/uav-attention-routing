#!/bin/bash
# N=50 warm-start from N=25 attention checkpoint. 2 seeds, 200 iters each.
# Prereq: models/ppo_attn_N25_pad25_s{0,1}.pt must exist.

set -u
REPO=${REPO:-$HOME/uav-attention-routing}
LOGDIR=$REPO/logs_exp4
mkdir -p "$LOGDIR"

for SEED in 0 1; do
  TAG="exp4_n50_warmstart_s${SEED}"
  SCRIPT="$LOGDIR/${TAG}.sbatch"
  cat > "$SCRIPT" <<EOF
#!/bin/bash
#SBATCH --job-name=${TAG}
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=${LOGDIR}/${TAG}_%j.out
#SBATCH --error=${LOGDIR}/${TAG}_%j.err

echo "=== ${TAG} start \$(date) on \$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
module load anaconda3/2024.06
cd ${REPO}
export OMP_NUM_THREADS=4
python -u -m experiments.exp4_attention_warmstart_n50 --seed ${SEED}
echo "=== ${TAG} done \$(date) ==="
EOF
done

echo "Generated $(ls ${LOGDIR}/*.sbatch | wc -l) N=50 sbatch scripts in ${LOGDIR}/"
echo "Submit with: for s in ${LOGDIR}/*.sbatch; do sbatch \$s; done"
