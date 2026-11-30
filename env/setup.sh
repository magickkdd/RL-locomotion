#!/usr/bin/env bash
# =============================================================================
# rl_locomotion — M0 环境安装脚本
#
# 设计约束（来自项目计划，勿违反）：
#   - 不依赖 sudo，所有东西装在 $HOME 下
#   - 不改 ~/.bashrc（激活方式显式 source）
#   - 所有 pip 调用一律 `python -m pip`
#   - 主链：Miniforge(TUNA→官方) → conda env `legged` → pinocchio 取 conda-forge
#   - 每步上限 20 min，超时视为该步失败
#   - 回退链：get-pip.py --user + virtualenv + PyPI 轮子
#
# 用法：
#   bash env/setup.sh              # 主链，失败自动回退
#   bash env/setup.sh --fallback   # 直接走回退链
#   PREFIX=$HOME/miniforge3 bash env/setup.sh
# =============================================================================
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/setup.log"
: > "$LOG"

STEP_TIMEOUT="${STEP_TIMEOUT:-1200}"          # 20 min
ENV_NAME="${ENV_NAME:-legged}"
PREFIX="${PREFIX:-$HOME/miniforge3}"
PY_VER="${PY_VER:-3.11}"

PIP_PKGS=(mujoco qpsolvers osqp robot-descriptions onnx onnxruntime matplotlib pytest pyyaml)

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG"; }
run()  { log "RUN: $*"; timeout "$STEP_TIMEOUT" "$@" >>"$LOG" 2>&1; local rc=$?; \
         if [ $rc -eq 124 ]; then log "TIMEOUT(>${STEP_TIMEOUT}s): $*"; else log "exit=$rc: $*"; fi; return $rc; }

# ---------------------------------------------------------------------------
# 0) 首行自检：venv 模块是否可用（决定主链 / 回退链）
# ---------------------------------------------------------------------------
MODE="main"
if ! python3 -c "import venv" >/dev/null 2>&1; then
  log "venv 模块不可用 → 回退链"
  MODE="fallback"
fi
[ "${1:-}" = "--fallback" ] && MODE="fallback"
log "MODE=$MODE  ROOT=$ROOT  PREFIX=$PREFIX  ENV=$ENV_NAME  py=$PY_VER"

# ---------------------------------------------------------------------------
# 自检函数
# ---------------------------------------------------------------------------
verify() {
  local PY="$1"
  log "自检：$PY -c 'import pinocchio, mujoco'"
  "$PY" - <<'PY' 2>&1 | tee -a "$LOG"
import sys
import numpy, pinocchio, mujoco
print(f"python      {sys.version.split()[0]}")
print(f"numpy       {numpy.__version__}")
print(f"pinocchio   {pinocchio.__version__}")
print(f"mujoco      {mujoco.__version__}")
print("SELFCHECK_OK")
PY
  local rc=${PIPESTATUS[0]}
  [ $rc -eq 0 ] && log "SELFCHECK_OK" || log "SELFCHECK_FAIL rc=$rc"
  return $rc
}

# ===========================================================================
# 主链
# ===========================================================================
install_main() {
  # --- 1. 下载 Miniforge：TUNA → 官方 -------------------------------------
  local installer="$HOME/Miniforge3-Linux-x86_64.sh"
  if [ ! -s "$installer" ] || [ "$(stat -c%s "$installer")" -lt 50000000 ]; then
    local urls=(
      "https://mirrors.tuna.tsinghua.edu.cn/github-release/conda-forge/miniforge/LatestRelease/Miniforge3-Linux-x86_64.sh"
      "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    )
    local ok=0
    for u in "${urls[@]}"; do
      log "下载尝试: $u"
      if run curl -fSL --retry 2 -o "$installer" "$u" && [ "$(stat -c%s "$installer")" -gt 50000000 ]; then
        ok=1; log "下载成功: $(stat -c%s "$installer") bytes"; break
      fi
      rm -f "$installer"
    done
    [ $ok -eq 1 ] || { log "Miniforge 下载失败"; return 1; }
  else
    log "复用已下载的 installer: $(stat -c%s "$installer") bytes"
  fi

  # --- 2. 安装 Miniforge ---------------------------------------------------
  if [ ! -x "$PREFIX/bin/conda" ]; then
    run bash "$installer" -b -p "$PREFIX" || return 1
  else
    log "复用已有 conda: $PREFIX"
  fi

  # --- 3. 创建 env（pinocchio 取 conda-forge，TUNA 镜像） -----------------
  local MAMBA="$PREFIX/bin/mamba"; [ -x "$MAMBA" ] || MAMBA="$PREFIX/bin/conda"
  if [ ! -x "$PREFIX/envs/$ENV_NAME/bin/python" ]; then
    run "$MAMBA" create -y -n "$ENV_NAME" \
      --override-channels \
      -c "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge" \
      -c conda-forge \
      "python=$PY_VER" pinocchio || return 1
  else
    log "复用已有 env: $ENV_NAME"
  fi

  local PY="$PREFIX/envs/$ENV_NAME/bin/python"
  [ -x "$PY" ] || { log "env python 不存在: $PY"; return 1; }

  # --- 4. pip 部分（一律 python -m pip） ----------------------------------
  run "$PY" -m pip install --no-input --upgrade pip || return 1
  run "$PY" -m pip install --no-input "${PIP_PKGS[@]}" || return 1

  # --- 5. 自检 -------------------------------------------------------------
  verify "$PY" || return 1
  log "主链完成。激活： source $PREFIX/bin/activate $ENV_NAME"
  return 0
}

# ===========================================================================
# 回退链：get-pip.py --user + virtualenv + PyPI 轮子
# ===========================================================================
install_fallback() {
  local VENV="$HOME/venvs/$ENV_NAME"
  local getpip="$HOME/get-pip.py"

  if ! python3 -m pip --version >/dev/null 2>&1; then
    log "下载 get-pip.py"
    run curl -fsSL --retry 2 -o "$getpip" "https://bootstrap.pypa.io/get-pip.py" || return 1
    run python3 "$getpip" --user || return 1
  fi
  python3 -m pip --version >>"$LOG" 2>&1 || { log "pip 仍不可用"; return 1; }

  if ! python3 -m virtualenv --version >/dev/null 2>&1; then
    run python3 -m pip install --user --no-input virtualenv || return 1
  fi
  if [ ! -x "$VENV/bin/python" ]; then
    run python3 -m virtualenv -p python3 "$VENV" || return 1
  fi

  local PY="$VENV/bin/python"
  run "$PY" -m pip install --no-input --upgrade pip || return 1
  # pinocchio 在回退链只能走 PyPI 的 pin 轮子
  run "$PY" -m pip install --no-input pin "${PIP_PKGS[@]}" || return 1

  verify "$PY" || return 1
  log "回退链完成。激活： source $VENV/bin/activate"
  return 0
}

# ---------------------------------------------------------------------------
if [ "$MODE" = "main" ]; then
  install_main && { log "RESULT=main"; echo "RESULT=main  activate: source $PREFIX/bin/activate $ENV_NAME" | tee -a "$LOG"; exit 0; }
  log "主链失败，转回退链"
fi
install_fallback && { log "RESULT=fallback"; echo "RESULT=fallback  activate: source $HOME/venvs/$ENV_NAME/bin/activate" | tee -a "$LOG"; exit 0; }

log "RESULT=FAILED 详见 $LOG"
exit 1
