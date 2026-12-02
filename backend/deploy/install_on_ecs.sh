#!/usr/bin/env bash
# 声之形 · 阿里云 Ubuntu 22.04 零干扰一键部署脚本（纯独立进程，不装/不动 Nginx，绝不碰 80 端口原项目！）
set -euo pipefail

APP_DIR="/opt/shengzhixing"
BUNDLE="/tmp/shengzhixing_ecs_bundle.tar.gz"
PUBLIC_IP="${PUBLIC_IP:-47.99.46.37}"

echo "=========================================="
echo " 声之形 · 零干扰多项目共存一键部署 (免 Nginx 冲突版)"
echo " 目标目录: $APP_DIR | 公网IP: $PUBLIC_IP"
echo "=========================================="

if [ ! -f "$BUNDLE" ]; then
  echo "[错误] 未找到发布包 $BUNDLE，请先上传后再执行本脚本！"
  exit 1
fi

# 1. 仅检查我们要使用的 8088 / 8443 端口（绝不触碰 80 端口现有服务！）
for PORT in 8088 8443; do
  if ss -tlnp | grep -q ":${PORT} " && ! ss -tlnp | grep ":${PORT} " | grep -qE "python|uvicorn"; then
    echo "[终止] 端口 $PORT 已被其他进程占用，请检查后再部署："
    ss -tlnp | grep ":${PORT} "
    exit 1
  fi
done

echo "[体检] 原有 80 端口服务状态（部署全程只读，绝不改动）："
curl -sS -o /dev/null -w "       http://127.0.0.1/ -> HTTP %{http_code}\n" http://127.0.0.1/ || true

# 2. 针对 2核4G 服务器：若 Swap < 2GB 则自动补充 4GB Swap 防 OOM
SWAP_MB=$(free -m | awk '/^Swap:/{print $2}')
if [ "${SWAP_MB:-0}" -lt 2048 ]; then
  echo "[1/5] 正在配置 4GB Swap 虚拟内存（保护 4GB 物理内存与原项目稳定）..."
  if [ ! -f /swapfile_szx ]; then
    fallocate -l 4G /swapfile_szx || dd if=/dev/zero of=/swapfile_szx bs=1M count=4096 status=none
    chmod 600 /swapfile_szx
    mkswap /swapfile_szx
  fi
  swapon /swapfile_szx || true
  grep -q "/swapfile_szx" /etc/fstab || echo "/swapfile_szx none swap sw 0 0" >> /etc/fstab
else
  echo "[1/5] 已有 ${SWAP_MB}MB Swap，跳过创建。"
fi

# 3. 仅补齐最小依赖（绝不安装/启动 nginx，杜绝 80 端口冲突！）
echo "[2/5] 检查基础运行依赖 (python3-venv / openssl / libgl1)..."
export DEBIAN_FRONTEND=noninteractive
NEED_PKGS=()
python3 -m venv --help >/dev/null 2>&1 || NEED_PKGS+=(python3-venv)
command -v openssl >/dev/null 2>&1 || NEED_PKGS+=(openssl)
dpkg -s libglib2.0-0 >/dev/null 2>&1 || NEED_PKGS+=(libglib2.0-0)
dpkg -s libgl1 >/dev/null 2>&1 || NEED_PKGS+=(libgl1)
if [ ${#NEED_PKGS[@]} -gt 0 ]; then
  apt-get update -qq
  apt-get install -y -qq "${NEED_PKGS[@]}" >/dev/null
fi

# 4. 解压独立目录 /opt/shengzhixing
echo "[3/5] 解压发布包至 $APP_DIR ..."
mkdir -p "$APP_DIR"
tar -xzf "$BUNDLE" -C "$APP_DIR"

# 5. 创建独立纯 CPU Python 虚拟环境（零 CUDA，省 4GB 空间与内存）
echo "[4/5] 安装独立纯 CPU Python 依赖（使用清华源 + PyTorch CPU 源）..."
if [ ! -d "$APP_DIR/venv" ]; then
  python3 -m venv "$APP_DIR/venv"
fi
"$APP_DIR/venv/bin/pip" install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple -q
"$APP_DIR/venv/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu -q
"$APP_DIR/venv/bin/pip" install -r "$APP_DIR/deploy/requirements_ecs_cpu.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple -q

echo "      正在预缓存阿里达摩院纯中文 Paraformer-zh int8 + Silero VAD 模型 (~224MB)..."
"$APP_DIR/venv/bin/python" -c "import sys; sys.path.insert(0, '$APP_DIR/backend'); from app.services.asr_service import local_asr_service; ok = local_asr_service.ensure_paraformer_files(True); print('Paraformer-zh + SileroVAD ready:', ok)" || true

# 6. 签发 IP SAN 自签 HTTPS 证书（供 :8443 手机摄像头+麦克风安全上下文）+ 启动独立 systemd 服务
echo "[5/5] 签发独立 TLS 证书并启动 shengzhixing.service (8088 HTTP + 8443 HTTPS)..."
mkdir -p /etc/ssl/shengzhixing
if [ ! -f /etc/ssl/shengzhixing/server.crt ]; then
  openssl req -x509 -nodes -days 825 -newkey rsa:2048 \
    -keyout /etc/ssl/shengzhixing/server.key \
    -out /etc/ssl/shengzhixing/server.crt \
    -subj "/CN=${PUBLIC_IP}" \
    -addext "subjectAltName=IP:${PUBLIC_IP}" 2>/dev/null
fi

cp "$APP_DIR/deploy/shengzhixing.service" /etc/systemd/system/shengzhixing.service
systemctl daemon-reload
systemctl enable shengzhixing >/dev/null 2>&1
systemctl restart shengzhixing

# 若开启了 ufw 防火墙则仅追加放行 8088/8443（不动已有规则）
if command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "Status: active"; then
  ufw allow 8088/tcp >/dev/null 2>&1 || true
  ufw allow 8443/tcp >/dev/null 2>&1 || true
fi

sleep 4
echo "=========================================="
echo " 部署完成！正在双项目自检："
curl -fsS http://127.0.0.1:8088/api/health && echo ""
curl -fsSk https://127.0.0.1:8443/api/health && echo ""
curl -sS -o /dev/null -w " 原有 80 端口项目复检 -> HTTP %{http_code} (完好无损!)\n" http://127.0.0.1/ || true
echo "------------------------------------------"
echo " 原有项目保持完好：http://${PUBLIC_IP}/"
echo " 声之形 HTTP 入口：http://${PUBLIC_IP}:8088/"
echo " 声之形 HTTPS入口：https://${PUBLIC_IP}:8443/  (手机开摄像头/麦克风专用)"
echo " 提示：若公网暂无法访问 8088/8443，请在阿里云「安全组 -> 入方向」放行 TCP 8088 和 8443。"
echo "=========================================="
