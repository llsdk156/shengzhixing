# 声之形 (ShengZhiXing)

面向听障与健听人群的跨平台无障碍双向手语沟通、学习、权威教学与 3D 互动社区应用（Flutter Web/Mobile + FastAPI + 315 词高清《国家通用手语》真人 AI 主播林清 + 离线 MediaPipe 42 点双手动态手语识别 + 实时语音识别/神经 AI 语音播报）。

## 一条命令部署到 Ubuntu 22.04 服务器（零干扰、不动 80 端口）

> 生产完整运行包（含已编译 Flutter Web + 315 词高清/极速 AI 主播片段 + 328 词双手动态手语识别模型）托管于 GitHub Release `v1.0.0`。  
> 采用独立目录 `/opt/shengzhixing` + 免 Nginx 单进程双端口服务（`8088` HTTP + `8443` HTTPS），绝不干扰服务器原有 80 端口项目。

```bash
curl -fsSL https://gh-proxy.com/https://raw.githubusercontent.com/llsdk156/shengzhixing/main/deploy.sh | bash
```

*(如直连 GitHub 畅通，也可使用：)*
```bash
curl -fsSL https://raw.githubusercontent.com/llsdk156/shengzhixing/main/deploy.sh | bash
```

部署完成后，在云服务器安全组入方向放行 **`TCP 8088`** 与 **`TCP 8443`**：
- HTTP 访问：`http://<服务器IP>:8088/`
- HTTPS 访问（手机开启摄像头识别手语 + 麦克风收音）：`https://<服务器IP>:8443/`

### 已部署服务器 10 秒热更新前端（不动 80 端口与原有数据）
```bash
curl -fsSL https://gh-proxy.com/https://raw.githubusercontent.com/llsdk156/shengzhixing/main/update_web.sh | bash
```

## 工程目录
- `backend/` — FastAPI + SQLAlchemy + WebSocket + 本地 `faster-whisper` 语音识别 + Edge Neural AI 语音播报 + V10 连贯手语视频队列/合成引擎 + `backend/deploy/` 零干扰云部署脚本。
- `mobile_flutter/` — Flutter Web/Android/iOS 客户端（55/45 双边沟通、无闪烁三层 `<canvas>` AI 主播舞台、学习实验室、AI 情景对话、3D 手势回合对战、无障碍社区圈子）。
- `unity_3d/` — Unity URP 写实 3D 工程资产与脚本。
- `.agent/skills/anti-ai-design/SKILL.md` — 「声之形」专属去 AI 味无障碍设计规范。
- `.github/workflows/mobile_ci.yml` — Backend 测试 + 移动端 CI 流水线。

## 本地开发快速启动
```powershell
cd backend
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000 --reload
```
