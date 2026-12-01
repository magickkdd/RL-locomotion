#!/bin/bash
# 云端一键训练（单文件，逻辑内嵌）。启动：bash /code/workspace/run.sh
# 只有 /data 持久；token 只从 /data/secrets/gh_token 读，不写进本文件、不进仓库、不进 URL。
# 可调：ENVS（默认 64）/ ITERS（默认 50）/ JOBS（编译并行度，默认 8）/ SMOKE_ITERS（默认 1）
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
export JOBS=${JOBS:-8}

run() {   # 失败即退出
  local t="$1"; shift
  echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"
  timeout "$t" "$@" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "FAIL: $*" | tee -a "$LOG"; exit 1; fi
}

attempt() {   # 失败返回非零，不退出（用于可回退步骤）
  local t="$1"; shift
  echo "[$(date +%H:%M:%S)] TRY: $*" | tee -a "$LOG"
  timeout "$t" "$@" 2>&1 | tee -a "$LOG"
  return "${PIPESTATUS[0]}"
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

run 600 "$PY" -m pip install -e extern/rsl_rl

# --- 编译前打印版本（py3.8 需要 vendored pybind11 <= 2.13）---
PB_H=extern/pybind11/include/pybind11/detail/common.h
PB_VER=$(awk '/PYBIND11_VERSION_MAJOR/{m=$3} /PYBIND11_VERSION_MINOR/{n=$3} /PYBIND11_VERSION_PATCH/{p=$3} END{printf "%s.%s.%s", m, n, p}' "$PB_H" 2>/dev/null)
PY_VER=$("$PY" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null || echo "?")
echo "pybind11=$PB_VER python=$PY_VER" | tee -a "$LOG"

# --- 编译 MPC 绑定：pip 失败回退到 setup.py build_ext --inplace；两次都失败才退出 ---
if ! attempt 1800 "$PY" -m pip install -e .; then
  echo "pip install -e . 失败，回退 setup.py build_ext --inplace" | tee -a "$LOG"
  if ! attempt 1800 "$PY" setup.py build_ext --inplace; then
    echo "BUILD FAILED。若日志出现 'PYTHON < 3.9 IS UNSUPPORTED'，说明 vendored pybind11 版本过高（应为 2.13.x，支持 py3.8）。" | tee -a "$LOG"
    exit 1
  fi
fi
# 编译后立刻验证，不要等到训练时才 ImportError
run 120 "$PY" -c "import mpc_osqp; print('mpc_osqp OK')"

# --- 训练前：URDF 里所有 mesh 必须真实存在 ---
run 120 "$PY" - <<'PY'
import pathlib, re, sys
urdf = pathlib.Path("assets/go2/urdf/urdf/go2_description.urdf")
if not urdf.exists():
    print(f"MISSING URDF: {urdf}"); sys.exit(1)
text = urdf.read_text()
missing = []
for fn in re.findall(r'filename="([^"]+)"', text):
    p = fn
    if p.startswith("package://"):
        rest = p[len("package://"):]                  # <pkg>/<path> -> assets/<pkg>/<path>
        p = pathlib.Path("assets") / rest
    path = pathlib.Path(p) if pathlib.Path(p).is_absolute() else (urdf.parent / p)
    if not path.exists():
        missing.append(f"{fn} -> {path.resolve()}")
if missing:
    print("MISSING MESH FILES:")
    for m in missing:
        print("  " + m)
    sys.exit(1)
print(f"URDF meshes OK ({len(re.findall(chr(34) + 'filename=' + chr(34), text))} refs)")
PY

cd RL_Environment || exit 1
CKPT=/data/ckpt/$(date +%m%d_%H%M)
mkdir -p "$CKPT"
echo "=== envs=$ENVS iters=$ITERS jobs=$JOBS tb=$TENSORBOARD_LOGDIR ckpt=$CKPT ===" | tee -a "$LOG"

run 600 "$PY" train.py task=Go2 headless=True sim.no_camera=True num_envs=$ENVS max_iterations=$SMOKE_ITERS
find "$TENSORBOARD_LOGDIR" -name "events.out.tfevents*" | head -3 | tee -a "$LOG"

run 7200 "$PY" train.py task=Go2 headless=True sim.no_camera=True num_envs=$ENVS max_iterations=$ITERS

cp -v "$TENSORBOARD_LOGDIR"/*/*/model_*.pt "$CKPT"/ 2>&1 | tail -3 | tee -a "$LOG" || true
tar czf "/data/runs_logs/go2_ckpt_$(date +%m%d_%H%M).tgz" -C "$CKPT" . 2>/dev/null || true
echo "=== DONE ckpt=$CKPT tb=$TENSORBOARD_LOGDIR ===" | tee -a "$LOG"
