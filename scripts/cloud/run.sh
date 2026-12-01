#!/bin/bash
# 云端一键训练（单文件，逻辑内嵌）。启动：bash /code/workspace/run.sh
# 只有 /data 持久；token 只从 /data/secrets/gh_token 读，不写进本文件、不进仓库、不进 URL。
set -uo pipefail

PY=/data/env/py38/bin/python
export LD_LIBRARY_PATH=/data/env/py38/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}
export TENSORBOARD_LOGDIR=${TENSORBOARD_LOGDIR:-/data/tb/$(date +%m%d_%H%M)}
mkdir -p "$TENSORBOARD_LOGDIR" /data/runs_logs /data/ckpt

NAME=go2_train
LOG=/data/runs_logs/${NAME}_$(date +%H%M%S).log
ENVS=${ENVS:-64}
ITERS=${ITERS:-50}
SMOKE_ITERS=${SMOKE_ITERS:-1}

run() {
  local t="$1"; shift
  echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"
  timeout "$t" "$@" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "FAIL: $*" | tee -a "$LOG"; exit 1; fi
}

cd /code/workspace
rm -rf repo
if [ -f /data/secrets/gh_token ]; then
  GH_TOKEN=$(cat /data/secrets/gh_token)
  echo "clone via token" | tee -a "$LOG"
  timeout 900 git -c credential.helper='!f(){ echo username=x-access-token; echo password=$GH_TOKEN; };f' \
    clone --depth 1 https://github.com/magickkdd/RL-locomotion.git repo 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -ne 0 ] && exit 1
else
  run 900 git clone --depth 1 https://github.com/magickkdd/RL-locomotion.git repo
fi
cd repo || exit 1

run 600  "$PY" -m pip install -e extern/rsl_rl
run 1800 "$PY" -m pip install -e .
cd RL_Environment || exit 1

CKPT=/data/ckpt/$(date +%m%d_%H%M)
mkdir -p "$CKPT"
echo "=== envs=$ENVS iters=$ITERS tb=$TENSORBOARD_LOGDIR ckpt=$CKPT ===" | tee -a "$LOG"

# smoke：确认环境能起来、event 文件能生成
run 600 "$PY" train.py task=Go2 headless=True sim.no_camera=True num_envs=$ENVS max_iterations=$SMOKE_ITERS
find "$TENSORBOARD_LOGDIR" -name "events.out.tfevents*" | head -3 | tee -a "$LOG"

# 长训
run 7200 "$PY" train.py task=Go2 headless=True sim.no_camera=True num_envs=$ENVS max_iterations=$ITERS

# 归档：ckpt + event 一起放 /data/runs_logs，便于下载（不依赖平台留存）
cp -v "$TENSORBOARD_LOGDIR"/*/*/model_*.pt "$CKPT"/ 2>&1 | tail -3 | tee -a "$LOG" || true
tar czf "/data/runs_logs/go2_ckpt_$(date +%m%d_%H%M).tgz" -C "$CKPT" . 2>/dev/null || true
echo "=== DONE ckpt=$CKPT tb=$TENSORBOARD_LOGDIR ===" | tee -a "$LOG"
