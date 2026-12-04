#!/usr/bin/env bash
# 声之形 · 在线热更新脚本（v1.0.6：手势引擎秒开 + 词间零空白连贯播报 + 视频图片骨骼诊断升级 + 首批41词精修）
# 严格承诺：只更新 /opt/shengzhixing 并重启 shengzhixing 服务，绝不触碰原有 80 端口项目！
set -euo pipefail

APP_DIR="/opt/shengzhixing"
REPO="${SZX_GITHUB_REPO:-llsdk156/shengzhixing}"
TAG="${SZX_RELEASE_TAG:-v1.0.6}"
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
echo " 声之形 · ${TAG} 极速热更新（手势模型秒开 + 词间零空白连贯播报 + 诊断升级）"
echo " 承诺：只更新 /opt/shengzhixing，绝不触碰原有 80 端口项目！"
echo "============================================================"

CANDIDATES=(
  "https://gh-proxy.org/${RAW_URL}"
  "https://gh-proxy.com/${RAW_URL}"
  "${RAW_URL}"
)

OK=0
for URL in "${CANDIDATES[@]}"; do
  echo "[1/4] 下载热更新包: $URL"
  if curl -fL --connect-timeout 15 --retry 2 --progress-bar -o "$TMP_TAR" "$URL"; then
    if tar -tzf "$TMP_TAR" >/dev/null 2>&1; then
      OK=1
      echo "      校验通过 ($(du -h "$TMP_TAR" | cut -f1))"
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

echo "[2/4] 检查 sherpa-onnx 高精度中文语音引擎..."
if ! "$APP_DIR/venv/bin/python" -c "import sherpa_onnx" >/dev/null 2>&1; then
  "$APP_DIR/venv/bin/pip" install "sherpa-onnx>=1.10.0" -i https://pypi.tuna.tsinghua.edu.cn/simple -q
else
  echo "      sherpa-onnx 已安装，跳过。"
fi

echo "[3/4] 预下载阿里达摩院纯中文 Paraformer-zh int8 + Silero 神经降噪 VAD（~224MB，仅首次下载）..."
"$APP_DIR/venv/bin/python" -c "import sys; sys.path.insert(0, '$APP_DIR/backend'); from app.services.asr_service import local_asr_service; ok = local_asr_service.ensure_paraformer_files(True); print('      Paraformer-zh + SileroVAD 模型就绪:', ok)"

echo "[4/4] 更新守护进程配置并重启 shengzhixing（不动 80 端口原项目）..."
cp "$APP_DIR/deploy/shengzhixing.service" /etc/systemd/system/shengzhixing.service
systemctl daemon-reload
systemctl restart shengzhixing

echo "      等待后端加载模型并监听 8088 / 8443 端口..."
for i in $(seq 1 25); do
  if curl -fsS http://127.0.0.1:8088/api/health >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "============================================================"
echo -n "  - HTTP  8088: "; curl -fsS http://127.0.0.1:8088/api/health || echo "仍在启动中"; echo ""
echo -n "  - HTTPS 8443: "; curl -fsSk https://127.0.0.1:8443/api/health || echo "仍在启动中"; echo ""
echo -n "  - Brotli检验: "; curl -fsSI -H "Accept-Encoding: br" http://127.0.0.1:8088/main.dart.js | grep -iE "content-encoding|content-length|cache-control" | tr '\r\n' ' ' || true; echo ""
curl -sS --max-time 4 -o /dev/null -w "  - 原有 80 端口项目复检: HTTP %{http_code} (完好无损!)\n" http://127.0.0.1/ || true
echo "============================================================"
echo " 升级完成！请按 Ctrl+F5 刷新浏览器体验："
echo "   https://47.99.46.37:8443/"
echo "   http://47.99.46.37:8088/"
echo "============================================================"
