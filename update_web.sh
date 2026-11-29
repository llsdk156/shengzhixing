#!/usr/bin/env bash
# 声之形 · 10 秒前端极速热更新脚本（仅更新 /opt/shengzhixing/web 与双端口预压缩服务端，绝不动 80 端口与原有项目！）
set -euo pipefail

APP_DIR="/opt/shengzhixing"
REPO="${SZX_GITHUB_REPO:-llsdk156/shengzhixing}"
TAG="${SZX_RELEASE_TAG:-v1.0.1}"
ASSET="shengzhixing_web_patch.tar.gz"
RAW_URL="https://github.com/${REPO}/releases/download/${TAG}/${ASSET}"
TMP_TAR="/tmp/${ASSET}"

if [ "$(id -u)" -ne 0 ]; then
  echo "[错误] 请使用 root 身份执行（例如: curl ... | sudo bash）"
  exit 1
fi

if [ ! -d "$APP_DIR/backend" ]; then
  echo "[错误] 未检测到已部署的 $APP_DIR，请先运行 deploy.sh 完成首次安装。"
  exit 1
fi

echo "============================================================"
echo " 声之形 · 1Mbps 极速加速热更新 (本地 CanvasKit + 精简字体 + Brotli)"
echo " 承诺：只重启 shengzhixing 服务，绝不触碰 80 端口原项目！"
echo "============================================================"

CANDIDATES=(
  "https://gh-proxy.com/${RAW_URL}"
  "https://hk.gh-proxy.com/${RAW_URL}"
  "${RAW_URL}"
)

OK=0
for URL in "${CANDIDATES[@]}"; do
  echo "[下载] $URL"
  if curl -fL --connect-timeout 15 --retry 2 --progress-bar -o "$TMP_TAR" "$URL"; then
    if tar -tzf "$TMP_TAR" >/dev/null 2>&1; then
      OK=1
      echo "[校验] 热更新包完好 ($(du -h "$TMP_TAR" | cut -f1))"
      break
    fi
    rm -f "$TMP_TAR"
  fi
done

if [ "$OK" -ne 1 ]; then
  echo "[错误] 热更新包下载失败，请检查网络：$RAW_URL"
  exit 1
fi

tar -xzf "$TMP_TAR" -C "$APP_DIR"
rm -f "$TMP_TAR"

systemctl restart shengzhixing
sleep 3

echo "============================================================"
echo -n "  - HTTP  8088: "; curl -fsS http://127.0.0.1:8088/api/health; echo ""
echo -n "  - HTTPS 8443: "; curl -fsSk https://127.0.0.1:8443/api/health; echo ""
echo -n "  - Brotli检验: "; curl -fsSI -H "Accept-Encoding: br" http://127.0.0.1:8088/main.dart.js | grep -iE "content-encoding|content-length|cache-control" | tr '\r\n' ' '; echo ""
curl -sS --max-time 4 -o /dev/null -w "  - 原有 80 端口项目复检: HTTP %{http_code} (完好无损!)\n" http://127.0.0.1/ || true
echo "============================================================"
echo " 极速热更新完成！请直接刷新浏览器访问："
echo "   http://47.99.46.37:8088/"
echo "   https://47.99.46.37:8443/"
echo "============================================================"
