#!/bin/bash
# 云端一键训练（单文件，逻辑内嵌）。启动：bash /code/workspace/run.sh
# 只有 /data 持久；token 只从 /data/secrets/gh_token 读，不写进本文件、不进仓库、不进 URL。
# 可调：ENVS=64 / ITERS=3000(上限) / SMOKE_ITERS=1 / JOBS=8
# MPC：MPC_THREADS=1(串行) / MPC_DECIMATION=2(50 Hz)
# 早停：MIN_ITERS=200 / STOP_LEN=98(占 max_episode_length 的百分比) / STOP_PATIENCE=20
set -uo pipefail

# py3.8 + 新 setuptools 的 distutils shim 是训练启动失败的主因：强制用 stdlib distutils
export SETUPTOOLS_USE_DISTUTILS=stdlib

PY=/data/env/py38/bin/python
export LD_LIBRARY_PATH=/data/env/py38/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}
export PIP_CACHE_DIR=/data/pipcache
mkdir -p /data/runs_logs /data/ckpt /data/cache "$PIP_CACHE_DIR"

# TensorBoard 目录由平台注入（如 /train-events/jobs/<id>/tb/var/log/training），保留平台值
if [ -z "${TENSORBOARD_LOGDIR:-}" ]; then
  export TENSORBOARD_LOGDIR=/data/tb/$(date +%m%d_%H%M)
fi
mkdir -p "$TENSORBOARD_LOGDIR" 2>/dev/null || true

NAME=go2_train
LOG=/data/runs_logs/${NAME}_$(date +%H%M%S).log
ENVS=${ENVS:-64}
# ITERS 是迭代上限，不是目标：早停达标会提前结束
ITERS=${ITERS:-3000}
SMOKE_ITERS=${SMOKE_ITERS:-1}
export JOBS=${JOBS:-8}

# MPC 并行：MPC_THREADS 个线程跑各 env 的 QP；MPC_DECIMATION 是每隔几个控制周期解一次 MPC
# （2 = 50 Hz 默认，4 = 25 Hz）。两个都要 export 才能传进 python 子进程。
# 默认 1/2 = 原始串行行为：线程池实测只有 1.00x（63% 时间在 GIL 内跑 numpy），
# decimation=4 只省 9%，收益不足抵风险。代码保留，想试时改这两个值即可。
export MPC_THREADS=${MPC_THREADS:-1}
export MPC_DECIMATION=${MPC_DECIMATION:-2}

# 早停：按 episode length 判定，参数走环境变量，不改训练算法与超参
export MIN_ITERS=${MIN_ITERS:-200}
export STOP_LEN=${STOP_LEN:-98}
export STOP_PATIENCE=${STOP_PATIENCE:-20}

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

# ---------------------------------------------------------------------------
# 1) 取代码：/data/repo 复用 → 3 次重试 → codeload 兜底
# ---------------------------------------------------------------------------
cd /code/workspace || exit 1
REPO=repo
repo_reuse=no
# 逐文件刷新时 git 会打 "Updating files: xx%" 进度，慢盘上容易被 timeout/平台打断；
# 统一关掉进度输出，并且用单步 checkout 代替 reset --hard。
export GIT_PROGRESS_DELAY=99999 GIT_TERMINAL_PROMPT=0
if [ -d /data/repo/.git ]; then
  echo "[$(date +%H:%M:%S)] try reuse /data/repo" | tee -a "$LOG"
  git -C /data/repo config core.sparseCheckout false >>"$LOG" 2>&1 || true
  git -C /data/repo config advice.detachedHead false >>"$LOG" 2>&1 || true
  # 两段式：先只取对象（不动工作区），成功后单步切到 FETCH_HEAD
  if timeout 300 git -C /data/repo fetch --depth 1 origin main >>"$LOG" 2>&1; then
    echo "fetch ok -> checkout -f FETCH_HEAD" | tee -a "$LOG"
    if timeout 300 git -C /data/repo checkout -f -q FETCH_HEAD >>"$LOG" 2>&1; then
      rm -rf "$REPO"
      if cp -a /data/repo "$REPO"; then
        repo_reuse=yes
        echo "repo_reuse=yes (copy ok)" | tee -a "$LOG"
      else
        echo "repo_reuse: cp -a failed (rc=$?)" | tee -a "$LOG"
      fi
    else
      echo "reuse failed: checkout -f FETCH_HEAD rc=$?, fall back to clone" | tee -a "$LOG"
    fi
  else
    echo "reuse failed: fetch rc=$?, fall back to clone" | tee -a "$LOG"
  fi
  # cp -a 若被中断不报错（2>/dev/null || true 会吞掉），用文件数与可导入性兜底校验
  if [ "$repo_reuse" = yes ]; then
    need=$(git -C /data/repo ls-files | wc -l)
    have=$(git -C "$REPO" ls-files 2>/dev/null | wc -l)
    if [ "$need" -eq 0 ] || [ "$have" -ne "$need" ] || [ ! -f "$REPO/extern/rsl_rl/rsl_rl/env/vec_env.py" ]; then
      echo "repo_reuse=yes but copy looks broken (tracked $have/$need, vec_env.py missing?), fall back to clone" | tee -a "$LOG"
      repo_reuse=no
      rm -rf "$REPO"
    fi
  fi
fi

if [ "$repo_reuse" = no ]; then
  ok=no
  for i in 1 2 3; do
    rm -rf "$REPO"
    echo "[$(date +%H:%M:%S)] clone attempt $i/3" | tee -a "$LOG"
    if [ -f /data/secrets/gh_token ]; then
      GH_TOKEN=$(cat /data/secrets/gh_token)
      timeout 600 git -c credential.helper='!f(){ echo username=x-access-token; echo password=$GH_TOKEN; };f' \
        clone --depth 1 https://github.com/magickkdd/RL-locomotion.git "$REPO" >>"$LOG" 2>&1 && ok=yes
    else
      timeout 600 git clone --depth 1 https://github.com/magickkdd/RL-locomotion.git "$REPO" >>"$LOG" 2>&1 && ok=yes
    fi
    [ "$ok" = yes ] && break
    sleep 10
  done
  if [ "$ok" = no ]; then
    echo "clone retry exhausted -> codeload" | tee -a "$LOG"
    rm -rf "$REPO" repo.tgz
    if timeout 600 curl -L --retry 5 --retry-all-errors -o repo.tgz \
         https://codeload.github.com/magickkdd/RL-locomotion/tar.gz/refs/heads/main >>"$LOG" 2>&1; then
      mkdir -p "$REPO" && tar xzf repo.tgz -C "$REPO" --strip-components=1 && ok=yes
    fi
  fi
  [ "$ok" = yes ] || { echo "clone: reuse/retry/codeload all failed" | tee -a "$LOG"; exit 1; }
  # 存回持久盘，供后续任务复用（中断会留下半截仓库，显式检查避免下次复用到坏副本）
  rm -rf /data/repo && cp -a "$REPO" /data/repo
  if [ "$?" -ne 0 ]; then
    echo "WARN: 存回 /data/repo 失败，本次任务继续，但下次无法复用" | tee -a "$LOG"
    rm -rf /data/repo
  fi
fi
cd "$REPO" || exit 1

# ---------------------------------------------------------------------------
# 2) 防线：rsl_rl/env 必须真的在仓库里（根 .gitignore 的 env/ 曾把它误伤，
#    导致 clone 后 import rsl_rl.env 才报 ModuleNotFoundError，天书报错）
# ---------------------------------------------------------------------------
if [ ! -f extern/rsl_rl/rsl_rl/env/vec_env.py ]; then
  echo "rsl_rl.env missing (被 .gitignore env/ 误伤?): extern/rsl_rl/rsl_rl/env/vec_env.py not found" | tee -a "$LOG"
  echo "  fix: 根 .gitignore 用 /env/ 锚定，并确认该目录已入库" | tee -a "$LOG"
  ls -la extern/rsl_rl/rsl_rl/ 2>&1 | tee -a "$LOG" || true
  exit 1
fi

# ---------------------------------------------------------------------------
# 3) rsl_rl：PYTHONPATH 直连优先（省 2 min），失败再 pip install -e
# ---------------------------------------------------------------------------
export PYTHONPATH="$PWD/extern/rsl_rl:${PYTHONPATH:-}"
if ! attempt 120 "$PY" -c "import rsl_rl; print('rsl_rl OK', rsl_rl.__file__)"; then
  echo "PYTHONPATH import failed -> pip install -e extern/rsl_rl" | tee -a "$LOG"
  run 600 "$PY" -m pip install -e extern/rsl_rl
fi

# ---------------------------------------------------------------------------
# 4) 编译 MPC：缓存命中则跳过（key = mpc_osqp.cc + extern/osqp/src/*.c 的 md5）
# ---------------------------------------------------------------------------
CACHE=/data/cache
mkdir -p "$CACHE"
KEY=$(cat MPC_Controller/convex_MPC/mpc_osqp.cc extern/osqp/src/*.c | md5sum | cut -d' ' -f1)
CACHE_DIR="$CACHE/mpc_osqp_$KEY"
cache_hit=no
if [ -d "$CACHE_DIR" ] && PYTHONPATH="$CACHE_DIR" "$PY" -c "import mpc_osqp" >>"$LOG" 2>&1; then
  cp "$CACHE_DIR"/mpc_osqp*.so ./ 2>/dev/null && cache_hit=yes
fi

PB_H=extern/pybind11/include/pybind11/detail/common.h
PB_VER=$(awk '/PYBIND11_VERSION_MAJOR/{m=$3} /PYBIND11_VERSION_MINOR/{n=$3} /PYBIND11_VERSION_PATCH/{p=$3} END{printf "%s.%s.%s", m, n, p}' "$PB_H" 2>/dev/null)
PY_VER=$("$PY" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null || echo "?")
echo "pybind11=$PB_VER python=$PY_VER cache_hit=$cache_hit repo_reuse=$repo_reuse" | tee -a "$LOG"

if [ "$cache_hit" = no ]; then
  if ! attempt 1800 "$PY" -m pip install -e .; then
    echo "pip install -e . 失败，回退 setup.py build_ext --inplace" | tee -a "$LOG"
    if ! attempt 1800 "$PY" setup.py build_ext --inplace; then
      echo "BUILD FAILED。若日志出现 'PYTHON < 3.9 IS UNSUPPORTED'，说明 vendored pybind11 版本过高（应为 2.13.x，支持 py3.8）。" | tee -a "$LOG"
      exit 1
    fi
  fi
  mkdir -p "$CACHE_DIR" && cp mpc_osqp*.so "$CACHE_DIR"/ 2>/dev/null || true
fi

# 编译后立刻验证
run 120 "$PY" -c "import mpc_osqp; print('mpc_osqp OK')"

# ---------------------------------------------------------------------------
# 5) 训练侧第三方依赖：一次性装齐（幂等，装进 /data 持久盘）
# ---------------------------------------------------------------------------
DEPS="hydra-core omegaconf absl-py scipy pyyaml"
if ! "$PY" -c "import hydra, omegaconf, absl, scipy, yaml, numpy" >/dev/null 2>&1; then
  run 900 "$PY" -m pip install $DEPS
fi

# ---------------------------------------------------------------------------
# 6) distutils / tensorboard 直接验证（setuptools 过新时回退）
# ---------------------------------------------------------------------------
TB_CMD="from torch.utils.tensorboard import SummaryWriter; print('tb OK')"
if ! attempt 120 "$PY" -c "$TB_CMD"; then
  echo "tb check failed -> 回退 setuptools==59.5.0" | tee -a "$LOG"
  run 300 "$PY" -m pip install "setuptools==59.5.0" wheel
  if ! attempt 120 "$PY" -c "$TB_CMD"; then
    echo "SETUPTOOLS_USE_DISTUTILS=$SETUPTOOLS_USE_DISTUTILS" | tee -a "$LOG"
    "$PY" -c "import setuptools, sys; print('setuptools', setuptools.__version__, 'python', sys.version)" 2>&1 | tee -a "$LOG" || true
    echo "tb check STILL failing, exit" | tee -a "$LOG"
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# 7) 训练前：URDF 里所有 mesh 必须真实存在（计数与循环用同一正则）
# ---------------------------------------------------------------------------
run 120 "$PY" - <<'PY'
import pathlib, re, sys
urdf = pathlib.Path("assets/go2/urdf/urdf/go2_description.urdf")
if not urdf.exists():
    print(f"MISSING URDF: {urdf}"); sys.exit(1)
text = urdf.read_text()
refs = re.findall(r'filename="([^"]+)"', text)
if len(refs) == 0:
    print("URDF has 0 mesh refs — 格式变了？拒绝静默通过"); sys.exit(1)
missing = []
for fn in refs:
    p = fn
    if p.startswith("package://"):
        p = pathlib.Path("assets") / p[len("package://"):]
    path = pathlib.Path(p) if pathlib.Path(p).is_absolute() else (urdf.parent / p)
    if not path.exists():
        missing.append(f"{fn} -> {path.resolve()}")
if missing:
    print("MISSING MESH FILES:")
    for m in missing:
        print("  " + m)
    sys.exit(1)
print(f"URDF meshes OK (n={len(refs)})")
PY

# ---------------------------------------------------------------------------
# 8) 全链路 import 检查：照 train.py / tasks/go2.py 顺序逐个导入，
#    一次报出所有缺失模块（替代在 smoke 里逐个试错）。
#    必须在 cd 进 RL_Environment 之后跑：MPC_Controller 的顶层模块靠 cwd 解析，
#    在仓库根跑会误报 ModuleNotFoundError。
# ---------------------------------------------------------------------------
cd RL_Environment || exit 1
ls ../extern/rsl_rl/rsl_rl/env/vec_env.py >/dev/null 2>&1 || { echo "rsl_rl.env missing (被 .gitignore env/ 误伤?)"; exit 1; }

run 600 "$PY" - <<'PY'
import importlib.util, subprocess, sys

# (label, module to probe with find_spec, import statement in train.py order)
CHAIN = [
    ("isaacgym",       "isaacgym",                          "import isaacgym"),
    ("hydra",          "hydra",                             "import hydra"),
    ("omegaconf",      "omegaconf",                         "import omegaconf"),
    ("yaml",           "yaml",                              "import yaml"),
    ("absl",           "absl",                              "import absl"),
    ("scipy",          "scipy",                             "import scipy"),
    ("numpy",          "numpy",                             "import numpy"),
    ("torch",          "torch",                             "import torch"),
    ("tensorboard",    "torch.utils.tensorboard",           "from torch.utils.tensorboard import SummaryWriter"),
    ("rsl_rl",         "rsl_rl",                            "import rsl_rl"),
    ("rsl_rl.runners", "rsl_rl.runners",                    "from rsl_rl.runners import OnPolicyRunner"),
    ("rsl_rl.env",     "rsl_rl.env",                        "from rsl_rl.env import VecEnv"),
    ("MPC_Controller.Parameters", "MPC_Controller.Parameters",
     "from MPC_Controller.Parameters import Parameters"),
    ("MPC_Controller.robot_runner.RobotRunnerFSM", "MPC_Controller.robot_runner.RobotRunnerFSM",
     "from MPC_Controller.robot_runner.RobotRunnerFSM import RobotRunnerFSM"),
    ("mpc_osqp",       "mpc_osqp",                          "import mpc_osqp"),
]

failures = []
for label, probe, stmt in CHAIN:
    try:
        if importlib.util.find_spec(probe) is None:
            raise ModuleNotFoundError(f"No module named '{probe}'")
        exec(stmt, {})
        print(f"ok       {label}", flush=True)
    except BaseException as e:
        msg = f"{type(e).__name__}: {e}"
        failures.append((label, msg))
        print(f"MISSING  {label}  <- {msg}", flush=True)
        # isaacgym stub 是 train.py 第一条 import，它缺了后面全是连坐，不再往下探
        if label == "isaacgym":
            break

if failures:
    for label, msg in failures:
        print(f"\nmissing module: {label}  ({msg})")
    # pip show 用的是发行包名，和 import 名不一定一致（absl-py / hydra-core / pyyaml）
    pkgs = []
    for label, _ in failures:
        pkg = {"absl": "absl-py", "hydra": "hydra-core", "yaml": "pyyaml"}.get(
            label.split(".")[0], label.split(".")[0])
        if pkg not in pkgs:
            pkgs.append(pkg)
    for pkg in pkgs:
        print(f"\n--- pip show {pkg} ---")
        r = subprocess.run([sys.executable, "-m", "pip", "show", pkg],
                           capture_output=True, text=True)
        print((r.stdout or r.stderr).strip())
    print("\nIMPORT CHAIN FAILED", flush=True)
    sys.exit(1)

print("IMPORT CHAIN OK", flush=True)
PY

# ---------------------------------------------------------------------------
# 9) 训练：参数合法性预检 → smoke(max_iterations=1) → 长训(max_iterations=$ITERS)
# ---------------------------------------------------------------------------
# cfg/config.yaml 顶层无 sim 键（sim 是 cfg.task 下的子键），Go2.yaml 的
# enableCameraSensors 本已为 False，所以训练命令不带任何 sim.* 覆盖。
# 带 sim.no_camera=True 会被 Hydra 判成未知键直接退出。
TRAIN_ARGS="task=Go2 headless=True num_envs=$ENVS"
if [ "$(grep -c "sim\." <<< "$TRAIN_ARGS")" -ne 0 ]; then
  echo "TRAIN_ARGS 里出现 sim.* 覆盖，config.yaml 顶层没有 sim 键，会触发 Hydra 报错: $TRAIN_ARGS" | tee -a "$LOG"
  exit 1
fi

CKPT=/data/ckpt/$(date +%m%d_%H%M)
mkdir -p "$CKPT"
echo "=== envs=$ENVS iters=$ITERS jobs=$JOBS tb=$TENSORBOARD_LOGDIR ckpt=$CKPT ===" | tee -a "$LOG"
echo "=== mpc: MPC_THREADS=$MPC_THREADS MPC_DECIMATION=$MPC_DECIMATION ===" | tee -a "$LOG"
echo "=== early stop: MIN_ITERS=$MIN_ITERS STOP_LEN=$STOP_LEN(% of max_episode_length) STOP_PATIENCE=$STOP_PATIENCE ===" | tee -a "$LOG"
echo "=== smoke: max_iterations=$SMOKE_ITERS, TRAIN_ARGS=$TRAIN_ARGS ===" | tee -a "$LOG"

run 600 "$PY" train.py $TRAIN_ARGS max_iterations=$SMOKE_ITERS
EVENTS=$(find "$TENSORBOARD_LOGDIR" -name "events.out.tfevents*" | head -3)
echo "events: ${EVENTS:-NONE}" | tee -a "$LOG"
[ -n "$EVENTS" ] || { echo "smoke 后没有 events 文件，停止（先修 logger）" | tee -a "$LOG"; exit 1; }

echo "=== long run: max_iterations=$ITERS (上限), TRAIN_ARGS=$TRAIN_ARGS ===" | tee -a "$LOG"
run 21600 "$PY" train.py $TRAIN_ARGS max_iterations=$ITERS

# ---------------------------------------------------------------------------
# 10) 归档：ckpt（含 model_best.pt）+ TensorBoard 一并放 /data/runs_logs
# ---------------------------------------------------------------------------
# -name "model_*.pt" 同时匹配 model_<iter>.pt / model_best.pt / model_final.pt
find "$TENSORBOARD_LOGDIR" -name "model_*.pt" -exec cp -v {} "$CKPT"/ \; 2>&1 | tail -5 | tee -a "$LOG" || true
if [ -f "$CKPT/model_best.pt" ]; then
  echo "model_best.pt OK ($(stat -c %s "$CKPT/model_best.pt") bytes)" | tee -a "$LOG"
else
  echo "WARN: model_best.pt 未生成（lenbuffer 未达到 50 条 episode？）" | tee -a "$LOG"
fi
STAMP=$(date +%m%d_%H%M)
tar czf "/data/runs_logs/go2_ckpt_${STAMP}.tgz" -C "$CKPT" . 2>/dev/null || true
tar czf "/data/runs_logs/go2_tb_${STAMP}.tgz" -C "$(dirname "$TENSORBOARD_LOGDIR")" "$(basename "$TENSORBOARD_LOGDIR")" 2>/dev/null || true
echo "=== DONE ckpt=$CKPT tb=$TENSORBOARD_LOGDIR (cache_hit=$cache_hit repo_reuse=$repo_reuse) ===" | tee -a "$LOG"
