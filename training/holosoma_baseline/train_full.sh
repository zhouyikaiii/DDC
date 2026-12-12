#!/usr/bin/env bash
# 8 卡 WBT 全量训练(9814 条动作,路线A CPU 加载)
# 默认"稳"方案:每卡 2048 env + buffer_size=384(实测峰值 ~6.5GB/卡,余量充足)
# 想要更高吞吐:把 NUM_ENVS 改 24576(每卡 3072,峰值 ~8.3GB,余量薄)
# 想保留默认大 buffer:NUM_ENVS=8192(每卡 1024)、并删掉下面的 buffer_size 行
set -e
export OMNI_KIT_ACCEPT_EULA=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 抗碎片,边界配置必加
# 本机 `/sbin/ldconfig -p` 输出正常但退出码=255,triton 用 check_output 找 libcuda 会因此抛错、torch.compile 崩。
# 设 TRITON_LIBCUDA_PATH 让 triton 直接用该路径、跳过 ldconfig(driver.py:libcuda_dirs 会优先读这个 env)。
export TRITON_LIBCUDA_PATH=${TRITON_LIBCUDA_PATH:-/usr/lib/x86_64-linux-gnu}
# 选卡:用环境变量 CUDA_VISIBLE_DEVICES 覆盖(共享机器上避开别人占用的卡,如 0,1,2,3,4,6,7),默认全部 8 张
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NPROC=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}')   # 进程数 = 可见卡数

NUM_ENVS=${NUM_ENVS:-16384}            # 全局总数,torchrun 自动 /8 = 每卡 2048
BUFFER=${BUFFER:-384}
DATA=${DATA:?Set DATA to the validated train720 directory; use tools/train_baseline.py}

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"   # cd 到脚本所在的仓库根目录;改名/搬家也不用再改这行
MC=--command.setup_terms.motion_command.params.motion_config
TORCHRUN=${TORCHRUN:-torchrun}  # Resolved from the activated training environment.

# 可选 fine-tune 续训:CKPT=<model.pt> 载入该 checkpoint(含 global_step)续训;
# ITERS=<n> 覆盖 num_learning_iterations(续训须设得 > checkpoint 的 step,否则立即停)。
CKPT=${CKPT:-}
ITERS=${ITERS:-}
PROJECT=${PROJECT:-}       # wandb 项目名(消融用 balance_ablation);空=用配置默认 WholeBodyTracking
RUN_NAME=${RUN_NAME:-}     # 每个 run 的命名入口(wandb run 名);空=自动时间戳名
EXTRA_ARGS=()
[ -n "$CKPT" ]  && EXTRA_ARGS+=("--training.checkpoint=$CKPT")
[ -n "$ITERS" ] && EXTRA_ARGS+=("--algo.config.num_learning_iterations=$ITERS")
[ -n "${SEED:-}" ] && EXTRA_ARGS+=("--training.seed=$SEED")
[ -n "$PROJECT" ]  && EXTRA_ARGS+=("--training.project=$PROJECT")
[ -n "$RUN_NAME" ] && EXTRA_ARGS+=("--logger.name=$RUN_NAME")

"$TORCHRUN" --standalone --nproc_per_node=$NPROC src/holosoma/holosoma/train_agent.py \
    exp:g1-29dof-wbt-fast-sac \
    logger:wandb \
    --logger.video.enabled=False \
    --training.num-envs=$NUM_ENVS \
    --algo.config.buffer_size=$BUFFER \
    "$MC.motion_dir=$DATA" \
    "${EXTRA_ARGS[@]}"
