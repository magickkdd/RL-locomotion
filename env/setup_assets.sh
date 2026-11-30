#!/usr/bin/env bash
# =============================================================================
# rl_locomotion — 资产获取（M0）
#
#   MJCF : mujoco_menagerie/unitree_go2，固定 commit（只下 go2.xml/scene.xml/assets/*.obj）
#   URDF : robot-descriptions 的 go2_description（含 mesh）
#   版本/commit 写入 assets/go2/SOURCE.md
#
# 为什么不用整仓 clone：GitHub 到本机带宽低（实测 ~20 KB/s），
# 而 go2 子目录只有 ~1MB，逐文件下载可断点重试、可控。
#
# 用法： PY=$HOME/miniforge3/envs/legged/bin/python bash env/setup_assets.sh
# =============================================================================
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/assets/go2"
PY="${PY:-python3}"
REPO="google-deepmind/mujoco_menagerie"
SUBDIR="unitree_go2"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$ROOT/logs" "$DEST/mjcf/assets"
echo "== 资产目标目录: $DEST"

# ---------------------------------------------------------------------------
# 1) 解析固定 commit 与文件清单
# ---------------------------------------------------------------------------
echo "== [1/4] 解析 $REPO@$SUBDIR 文件清单"
if ! git clone --quiet --depth 1 --filter=blob:none --no-checkout \
      "https://github.com/$REPO.git" "$TMP/mm" >>"$ROOT/logs/assets.log" 2>&1; then
  echo "ERROR: 无法获取仓库元数据（需要访问 github.com）" >&2; exit 1
fi
COMMIT="$(git -C "$TMP/mm" rev-parse HEAD)"
echo "   commit = $COMMIT"

# 只要模型与网格，不要 png/README/mjx
git -C "$TMP/mm" ls-tree -r --name-only HEAD "$SUBDIR" \
  | grep -E "^${SUBDIR}/(go2\.xml|scene\.xml|assets/.*\.obj)$" > "$TMP/files.txt"
N="$(wc -l < "$TMP/files.txt")"
echo "   需下载 $N 个文件"
[ "$N" -ge 5 ] || { echo "ERROR: 文件清单异常（$N 个）" >&2; exit 1; }

# ---------------------------------------------------------------------------
# 2) 逐文件下载：raw.githubusercontent -> jsDelivr 回退
# ---------------------------------------------------------------------------
# 实测：jsDelivr ~900 KB/s，raw.githubusercontent ~20 KB/s（本机到 GitHub 被限速）
fetch_one() {
  local path="$1" out="$DEST/mjcf/${1#$SUBDIR/}"
  local cdn="https://cdn.jsdelivr.net/gh/$REPO@$COMMIT/$path"
  local raw="https://raw.githubusercontent.com/$REPO/$COMMIT/$path"
  mkdir -p "$(dirname "$out")"
  if [ -s "$out" ]; then return 0; fi
  if curl -fsSL --retry 3 --retry-delay 2 --max-time 180 -o "$out" "$cdn"; then return 0; fi
  curl -fsSL --retry 3 --retry-delay 2 --max-time 180 -o "$out" "$raw" || { rm -f "$out"; return 1; }
  return 0
}
export -f fetch_one
export DEST SUBDIR REPO COMMIT

echo "== [2/4] 下载文件（6 路并行）"
if ! xargs -a "$TMP/files.txt" -P 6 -I{} bash -c 'fetch_one "{}"' >>"$ROOT/logs/assets.log" 2>&1; then
  :
fi
MISSING=0
while IFS= read -r p; do
  [ -s "$DEST/mjcf/${p#$SUBDIR/}" ] || { echo "   MISSING: ${p#$SUBDIR/}"; MISSING=$((MISSING+1)); }
done < "$TMP/files.txt"
[ "$MISSING" -eq 0 ] || { echo "ERROR: $MISSING 个文件下载失败，见 logs/assets.log" >&2; exit 1; }
echo "$COMMIT" > "$DEST/mjcf/COMMIT"

# ---------------------------------------------------------------------------
# 3) URDF：robot-descriptions（预置其缓存 + sparse-checkout，只取 urdf/config）
#
# robot-descriptions 会把 unitree_ros 整仓 checkout 到 ~/.cache（含所有机型的
# mesh，本机带宽下要几十分钟）。它复用已存在的合法 git 仓库（见 _cache.py
# clone_to_directory），所以这里先按它的 pinned commit 做「partial clone +
# sparse-checkout」预置缓存，再用它的 API 解析路径 —— 来源与版本仍由
# robot-descriptions 决定。
# ---------------------------------------------------------------------------
echo "== [3/4] 获取 go2 URDF（robot-descriptions）"
PINNED="$("$PY" - <<'PY'
from robot_descriptions._repositories import REPOSITORIES
print(REPOSITORIES["unitree_ros"].commit)
PY
)" || PINNED="267182b8521c8d6a631bab1fe63836873237a525"
CACHE="${ROBOT_DESCRIPTIONS_CACHE:-$HOME/.cache/robot_descriptions}/unitree_ros"
echo "   pinned commit = $PINNED"
echo "   cache = $CACHE"

if [ ! -f "$CACHE/robots/go2_description/urdf/go2_description.urdf" ]; then
  rm -rf "$CACHE"; mkdir -p "$(dirname "$CACHE")"
  git init -q "$CACHE" || { echo "ERROR: git init 失败" >&2; exit 1; }
  git -C "$CACHE" remote add origin https://github.com/unitreerobotics/unitree_ros.git
  # 只取 commit 树，不取 blob
  if ! timeout 300 git -C "$CACHE" fetch --quiet --depth 1 --filter=blob:none origin "$PINNED" >>"$ROOT/logs/assets.log" 2>&1; then
    echo "ERROR: 无法 fetch unitree_ros@$PINNED（需要访问 github.com）" >&2; exit 1
  fi
  git -C "$CACHE" sparse-checkout init --cone
  git -C "$CACHE" sparse-checkout set robots/go2_description/urdf robots/go2_description/config
  git -C "$CACHE" checkout -q FETCH_HEAD || { echo "ERROR: checkout 失败" >&2; exit 1; }
fi

URDF_SRC="$("$PY" - <<'PY'
import pathlib, sys
try:
    from robot_descriptions.go2_description import PACKAGE_PATH
except Exception as e:
    print(f"LOADER_FAIL: {type(e).__name__}: {e}", file=sys.stderr)
    sys.exit(1)
print(pathlib.Path(PACKAGE_PATH).resolve())
PY
)" || { echo "ERROR: robot-descriptions 加载 go2 失败" >&2; exit 1; }
echo "   URDF 包目录 = $URDF_SRC"
rm -rf "$DEST/urdf"; mkdir -p "$DEST/urdf"; cp -r "$URDF_SRC/." "$DEST/urdf/"

# ---------------------------------------------------------------------------
# 4) 校验 + SOURCE.md
# ---------------------------------------------------------------------------
echo "== [4/4] 校验与记录"
"$PY" - <<PY
import pathlib, mujoco
p = pathlib.Path("$DEST/mjcf/scene.xml")
m = mujoco.MjModel.from_xml_path(str(p))
print(f"   MJCF OK: nq={m.nq} nv={m.nv} nu={m.nu} nbody={m.nbody} mass={m.body_subtreemass[1]:.3f}kg")
PY
[ $? -eq 0 ] || { echo "ERROR: MJCF 加载失败" >&2; exit 1; }

RD_VER="$("$PY" -c 'import importlib.metadata as m; print(m.version("robot-descriptions"))' 2>/dev/null || echo unknown)"
{
  echo "# Go2 资产来源（自动生成，勿手改）"
  echo
  echo "生成时间：$(date -Iseconds)"
  echo
  echo "## MJCF"
  echo "- 仓库：https://github.com/$REPO"
  echo "- 子目录：$SUBDIR"
  echo "- commit：\`$COMMIT\`"
  echo "- 主文件：\`mjcf/scene.xml\`（含地面），本体：\`mjcf/go2.xml\`"
  echo "- 执行器：12 个 \`<motor>\`（力矩控制，ctrlrange 见 xml）"
  echo "- home 关键帧：qpos z=0.27, 腿部 [0, 0.9, -1.8]"
  echo
  echo "## URDF"
  echo "- 来源：robot-descriptions $RD_VER → go2_description（unitree_ros）"
  echo "- pinned commit：\`$PINNED\`"
  echo "- 主文件：\`urdf/urdf/go2_description.urdf\`（只取 urdf/config，未下 mesh；动力学不需要）"
  echo "- 用途：Pinocchio 动力学（M1）；与 MJCF 的质量/惯量对照见 \`docs/assets.md\`"
} > "$DEST/SOURCE.md"

echo "== 完成"
du -sh "$DEST/mjcf" "$DEST/urdf"
