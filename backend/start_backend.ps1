# 声之形 — 一键启动本地多模态后端（输出局域网 IP 供真机连接）
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$lanIp = (Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -notmatch "Loopback|vEthernet|WSL" -and $_.IPAddress -notlike "169.254.*" } | Select-Object -First 1 -ExpandProperty IPAddress)
Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  声之形 FastAPI 实时后端启动中..." -ForegroundColor Green
Write-Host "  本机地址: http://127.0.0.1:8000/docs"
if ($lanIp) {
  Write-Host "  真机同 Wi-Fi 连接地址: http://$($lanIp):8000" -ForegroundColor Yellow
}
Write-Host "==================================================" -ForegroundColor Cyan

& ".\.venv\Scripts\uvicorn.exe" app.main:app --host 0.0.0.0 --port 8000 --reload
