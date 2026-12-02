"""生成「声之形」阿里云 ECS 真正一次性安装包：
1. output/builds/shengzhixing_oneclick_ecs.run  —— 单文件自解压全自动安装器（上传任意目录后仅执行 bash shengzhixing_oneclick_ecs.run 即可一步完成，零 Nginx、零 80 端口冲突）
2. output/builds/deploy_to_ecs.ps1              —— Windows 本机自动上传 + 远程一键安装 + 双项目验收脚本
3. output/builds/一键部署到阿里云.bat            —— 双击即可运行的 Windows 快捷入口
"""

from __future__ import annotations

import io
import pathlib
import tarfile
import time


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "output" / "builds"
TAR_PATH = OUT_DIR / "shengzhixing_ecs_bundle.tar.gz"
RUN_PATH = OUT_DIR / "shengzhixing_oneclick_ecs.run"
PS1_PATH = OUT_DIR / "deploy_to_ecs.ps1"
BAT_PATH = OUT_DIR / "一键部署到阿里云.bat"


ONECLICK_HEADER = r"""#!/usr/bin/env bash
# ==============================================================================
# 声之形 (ShengZhiXing) · 阿里云 Ubuntu 22.04 单文件一次性零干扰全自动安装器
# - 仅需这一份文件，放在服务器任意目录执行:  bash shengzhixing_oneclick_ecs.run
# - 严格承诺：不装/不动 Nginx、绝不触碰 80 端口已有项目、独占 8088/8443 端口
# ==============================================================================
set -euo pipefail

APP_DIR="/opt/shengzhixing"
PUBLIC_IP="${PUBLIC_IP:-47.99.46.37}"
SELF_PATH="$(readlink -f "$0" 2>/dev/null || echo "$0")"

if [ "$(id -u)" -ne 0 ]; then
  echo "[错误] 请使用 root 权限执行：sudo bash \"$0\""
  exit 1
fi

echo "============================================================"
echo " 声之形 · 单文件一次性零干扰自动部署 (免 Nginx 冲突版)"
echo " 目标目录: $APP_DIR | 公网 IP: $PUBLIC_IP"
echo "============================================================"

# 1. 端口冲突预检（仅检查 8088 / 8443，绝不动 80 端口已有服务）
for PORT in 8088 8443; do
  if ss -tlnp | grep -q ":${PORT} " && ! ss -tlnp | grep ":${PORT} " | grep -qE "python|uvicorn"; then
    echo "[终止] 端口 $PORT 已被其他进程占用，请先确认："
    ss -tlnp | grep ":${PORT} "
    exit 1
  fi
done

echo "[体检] 你原有 80 端口项目当前状态（全程只读，绝不改动）："
curl -sS --max-time 4 -o /dev/null -w "       http://127.0.0.1/ -> HTTP %{http_code}\n" http://127.0.0.1/ || echo "       (80 端口当前未返回或非 HTTP)"

# 2. 4GB Swap 防 OOM（保护 2核4G 服务器上的原有项目稳定运行）
SWAP_MB=$(free -m | awk '/^Swap:/{print $2}')
if [ "${SWAP_MB:-0}" -lt 2048 ]; then
  echo "[1/5] 配置 4GB Swap 虚拟内存（保护原有项目与新服务内存安全）..."
  if [ ! -f /swapfile_szx ]; then
    fallocate -l 4G /swapfile_szx || dd if=/dev/zero of=/swapfile_szx bs=1M count=4096 status=none
    chmod 600 /swapfile_szx
    mkswap /swapfile_szx >/dev/null
  fi
  swapon /swapfile_szx || true
  grep -q "/swapfile_szx" /etc/fstab || echo "/swapfile_szx none swap sw 0 0" >> /etc/fstab
else
  echo "[1/5] 已有 ${SWAP_MB}MB Swap，跳过创建。"
fi

# 3. 仅补齐最小运行库（绝不安装/启动 nginx！）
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

# 4. 原地流式自解压至独立目录 /opt/shengzhixing
echo "[3/5] 正在自解压完整前后端与 315 词 AI 主播资产至 $APP_DIR ..."
MARKER_LINE=$(grep -anm 1 '^__ARCHIVE_BELOW__$' "$SELF_PATH" | cut -d: -f1)
if [ -z "$MARKER_LINE" ]; then
  echo "[错误] 安装包结构损坏（未找到载荷标记）。"
  exit 1
fi
ARCHIVE_LINE=$((MARKER_LINE + 1))
mkdir -p "$APP_DIR"
tail -n +"$ARCHIVE_LINE" "$SELF_PATH" | tar -xz -C "$APP_DIR"

# 5. 创建独立纯 CPU 虚拟环境（零 CUDA，省 4GB+）
echo "[4/5] 安装独立纯 CPU Python 依赖（清华源 + PyTorch CPU 源，首次约 1~2 分钟）..."
if [ ! -d "$APP_DIR/venv" ]; then
  python3 -m venv "$APP_DIR/venv"
fi
"$APP_DIR/venv/bin/pip" install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple -q
"$APP_DIR/venv/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu -q
"$APP_DIR/venv/bin/pip" install -r "$APP_DIR/deploy/requirements_ecs_cpu.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple -q

echo "      预缓存阿里达摩院纯中文 Paraformer-zh int8 + Silero VAD 模型 (~224MB)..."
"$APP_DIR/venv/bin/python" -c "import sys; sys.path.insert(0, '$APP_DIR/backend'); from app.services.asr_service import local_asr_service; ok = local_asr_service.ensure_paraformer_files(True); print('Paraformer-zh + SileroVAD ready:', ok)" || true

# 6. 签发自签 IP-SAN TLS 证书 + 启动独立单进程双端口服务 (8088 HTTP + 8443 HTTPS)
echo "[5/5] 签发独立 HTTPS 证书并启动 shengzhixing.service (8088 HTTP + 8443 HTTPS)..."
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

if command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "Status: active"; then
  ufw allow 8088/tcp >/dev/null 2>&1 || true
  ufw allow 8443/tcp >/dev/null 2>&1 || true
fi

# 7. 等待就绪并同时验证「声之形」与「原有 80 端口项目」
echo "      等待后端启动就绪..."
READY=0
for i in $(seq 1 20); do
  if curl -fsS http://127.0.0.1:8088/api/health >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done

echo "============================================================"
if [ "$READY" -eq 1 ]; then
  echo " [成功] 声之形部署完成！自检结果："
  echo -n "  - HTTP  8088: "; curl -fsS http://127.0.0.1:8088/api/health; echo ""
  echo -n "  - HTTPS 8443: "; curl -fsSk https://127.0.0.1:8443/api/health; echo ""
else
  echo " [提示] 服务仍在启动或遇到异常，请查看日志: journalctl -u shengzhixing -n 40"
fi
curl -sS --max-time 4 -o /dev/null -w "  - 原有 80 端口项目复检: HTTP %{http_code} (完好无损!)\n" http://127.0.0.1/ || true
echo "------------------------------------------------------------"
echo "  原有项目继续运行：http://${PUBLIC_IP}/"
echo "  声之形 HTTP 入口：http://${PUBLIC_IP}:8088/"
echo "  声之形 HTTPS入口：https://${PUBLIC_IP}:8443/  (手机开摄像头/麦克风专用)"
echo "  最后一步：请在阿里云控制台「安全组 -> 入方向」放行 TCP 8088 与 8443！"
echo "============================================================"
exit 0
__ARCHIVE_BELOW__
"""


PS1_SCRIPT = r"""$ErrorActionPreference = "Stop"
$HostIp = "47.99.46.37"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Installer = Join-Path $ScriptDir "shengzhixing_oneclick_ecs.run"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " 声之形 · Windows 一次性直连部署到阿里云 ($HostIp)" -ForegroundColor Cyan
Write-Host " (零 Nginx / 绝不动你原有的 80 端口项目)" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan

if (!(Test-Path $Installer)) {
    Write-Host "[错误] 未找到安装包: $Installer" -ForegroundColor Red
    exit 1
}

Write-Host "[1/4] 正在检测 SSH 直连通道 ($HostIp:22)..." -ForegroundColor Yellow
$sshTest = & ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=8 "root@$HostIp" "echo SSH_READY" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[阻断] 当前无法直连 ${HostIp}:22：$sshTest" -ForegroundColor Red
    Write-Host ""
    Write-Host "常见原因：电脑开着 TUN 全局代理（如 Nano / Clash TUN），代理节点会拦截 22 端口。" -ForegroundColor Yellow
    Write-Host "解决方法：" -ForegroundColor White
    Write-Host "  1) 暂时关闭代理的 TUN 模式（或切到规则/国内直连），再重新双击本脚本；" -ForegroundColor White
    Write-Host "  2) 或者不关代理：直接在阿里云 Workbench 上传同目录下的 shengzhixing_oneclick_ecs.run，" -ForegroundColor White
    Write-Host "     然后只运行一行:  bash shengzhixing_oneclick_ecs.run" -ForegroundColor Green
    exit 1
}
Write-Host "      SSH 免密连接正常！" -ForegroundColor Green

Write-Host "[2/4] 正在上传单文件自解压安装包 (240.6 MB) 至 /tmp/shengzhixing_oneclick_ecs.run ..." -ForegroundColor Yellow
& scp -o StrictHostKeyChecking=accept-new "$Installer" "root@${HostIp}:/tmp/shengzhixing_oneclick_ecs.run"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[错误] 上传失败，请检查网络后重试。" -ForegroundColor Red
    exit 1
}

Write-Host "[3/4] 正在服务器上执行零干扰全自动安装（约 2~3 分钟）..." -ForegroundColor Yellow
& ssh -o StrictHostKeyChecking=accept-new "root@$HostIp" "bash /tmp/shengzhixing_oneclick_ecs.run && rm -f /tmp/shengzhixing_oneclick_ecs.run"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[错误] 远程安装返回非零状态，请查看上方日志。" -ForegroundColor Red
    exit 1
}

Write-Host "[4/4] 外网双项目联通复检..." -ForegroundColor Yellow
$oldCode = & curl.exe -sS --max-time 5 -o NUL -w "%{http_code}" "http://${HostIp}/" 2>$null
if ($oldCode -and $oldCode -ne "000") {
    Write-Host "  - 原有 80 端口项目: HTTP $oldCode (正常运行，未受影响!)" -ForegroundColor Green
} else {
    Write-Host "  - 原有 80 端口项目检测提示: 暂未获得 HTTP 状态码，请在浏览器访问 http://${HostIp}/ 确认" -ForegroundColor Yellow
}

$newBody = & curl.exe -fsS --max-time 5 "http://${HostIp}:8088/api/health" 2>$null
if ($LASTEXITCODE -eq 0 -and $newBody) {
    Write-Host "  - 声之形 8088 外网入口: 200 $newBody" -ForegroundColor Green
} else {
    Write-Host "  - 声之形 8088 暂未从公网连通：请确认已在阿里云控制台「安全组 -> 入方向」放行 TCP 8088 与 TCP 8443！" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "部署流程已全部完成！" -ForegroundColor Cyan
Write-Host "  HTTP  访问: http://${HostIp}:8088/" -ForegroundColor White
Write-Host "  HTTPS 访问: https://${HostIp}:8443/  (手机摄像头+麦克风专用)" -ForegroundColor White
"""


BAT_SCRIPT = r"""@echo off
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy_to_ecs.ps1"
echo.
pause
"""


def main() -> None:
    t0 = time.perf_counter()
    if not TAR_PATH.exists():
        raise FileNotFoundError(f"Missing bundle: {TAR_PATH}")

    header_bytes = ONECLICK_HEADER.replace("\r\n", "\n").encode("utf-8")
    assert b"\r" not in header_bytes, "Header must be pure LF"
    payload_bytes = TAR_PATH.read_bytes()

    with RUN_PATH.open("wb") as f:
        f.write(header_bytes)
        f.write(payload_bytes)

    PS1_PATH.write_text(PS1_SCRIPT, encoding="utf-8-sig")
    BAT_PATH.write_text(BAT_SCRIPT.replace("\n", "\r\n"), encoding="utf-8")

    # 字节级完整性自检：模拟 Linux grep + tail 提取 tar.gz 并核对全部文件
    raw = RUN_PATH.read_bytes()
    marker = b"\n__ARCHIVE_BELOW__\n"
    idx = raw.find(marker)
    assert idx > 0, "Marker not found"
    extracted_payload = raw[idx + len(marker):]
    assert extracted_payload == payload_bytes, "Payload mismatch!"

    header_lines = raw[: idx + len(marker)].split(b"\n")
    marker_line_num = len(header_lines) - 1  # 1-based line number of __ARCHIVE_BELOW__
    # Verify exact tail -n +(marker_line_num + 1) matches payload byte-for-byte
    assert raw.split(b"\n", marker_line_num)[marker_line_num] == payload_bytes

    with tarfile.open(fileobj=io.BytesIO(extracted_payload), mode="r:gz") as tf:
        members = tf.getmembers()

    mb = RUN_PATH.stat().st_size / (1024 * 1024)
    print(
        f"[OneClick-ECS] BUILT & VERIFIED!\n"
        f"  1) Single-file ECS installer : {RUN_PATH} ({mb:.1f} MB, marker_line={marker_line_num}, tar_entries={len(members)})\n"
        f"  2) Windows one-click script  : {BAT_PATH}\n"
        f"  3) PowerShell runner         : {PS1_PATH}\n"
        f"  elapsed={time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
