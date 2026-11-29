#!/usr/bin/env bash
# 声之形 (ShengZhiXing) · 云端一条命令零干扰自动部署入口
# 用法: curl -fsSL https://gh-proxy.com/https://raw.githubusercontent.com/llsdk156/shengzhixing/main/deploy.sh | bash
set -euo pipefail

REPO="${SZX_GITHUB_REPO:-llsdk156/shengzhixing}"
TAG="${SZX_RELEASE_TAG:-v1.0.1}"
ASSET="shengzhixing_oneclick_ecs.run"
RAW_URL="https://github.com/${REPO}/releases/download/${TAG}/${ASSET}"
TMP_RUN="/tmp/${ASSET}"

if [ "$(id -u)" -ne 0 ]; then
  echo "[错误] 请以 root 身份运行（例如: curl ... | sudo bash）"
  exit 1
fi

echo "============================================================"
echo " 声之形 · GitHub Release 一条命令零干扰部署"
echo " 仓库: ${REPO} | 版本: ${TAG}"
echo " 承诺: 不装/不动 Nginx，绝不触碰原有 80 端口项目！"
echo "============================================================"

DOWNLOADED=0
if [ -n "${GITHUB_TOKEN:-}" ]; then
  echo "[下载] 检测到 GITHUB_TOKEN，通过 GitHub API 拉取私有仓库 Release..."
  ASSET_API_URL=$(curl -fsSL \
    -H "Authorization: Bearer ${GITHUB_TOKEN}" \
    -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/${REPO}/releases/tags/${TAG}" \
    | python3 -c "import sys,json; assets=json.load(sys.stdin).get('assets',[]); print(next((a['url'] for a in assets if a['name']=='${ASSET}'), ''))")
  if [ -n "$ASSET_API_URL" ]; then
    if curl -fL --progress-bar \
      -H "Authorization: Bearer ${GITHUB_TOKEN}" \
      -H "Accept: application/octet-stream" \
      -o "$TMP_RUN" "$ASSET_API_URL"; then
      if head -n 1 "$TMP_RUN" | grep -q '^#!/usr/bin/env bash' && grep -aqm 1 '^__ARCHIVE_BELOW__$' "$TMP_RUN"; then
        DOWNLOADED=1
      fi
    fi
  fi
else
  CANDIDATES=(
    "https://gh-proxy.com/${RAW_URL}"
    "https://hk.gh-proxy.com/${RAW_URL}"
    "https://ghfast.top/${RAW_URL}"
    "${RAW_URL}"
  )
  for URL in "${CANDIDATES[@]}"; do
    echo "[下载] 尝试线路: $URL"
    if curl -fL --connect-timeout 15 --retry 2 --progress-bar -o "$TMP_RUN" "$URL"; then
      if head -n 1 "$TMP_RUN" | grep -q '^#!/usr/bin/env bash' && grep -aqm 1 '^__ARCHIVE_BELOW__$' "$TMP_RUN"; then
        DOWNLOADED=1
        echo "[下载] 校验通过！(安装包大小: $(du -h "$TMP_RUN" | cut -f1))"
        break
      else
        echo "[提示] 镜像返回内容异常，自动切换下一线路..."
        rm -f "$TMP_RUN"
      fi
    else
      echo "[提示] 当前线路不可用，自动切换下一线路..."
      rm -f "$TMP_RUN"
    fi
  done
fi

if [ "$DOWNLOADED" -ne 1 ]; then
  echo "[错误] 未能下载安装包，请确认 Release ${TAG} 已发布或网络畅通：$RAW_URL"
  exit 1
fi

chmod +x "$TMP_RUN"
bash "$TMP_RUN"
rm -f "$TMP_RUN"
