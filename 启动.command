#!/bin/bash
set -e
cd "$(dirname "$0")"

PORT=8080
PY="./.venv/bin/python"

if [ ! -x "$PY" ]; then
  echo "尚未安装运行环境，请先双击“安装.command”。"
  read -r -p "按回车键退出……"
  exit 1
fi

if lsof -ti:"$PORT" >/dev/null 2>&1; then
  echo "端口 $PORT 已被占用，请先关闭正在运行的旧版本。"
  read -r -p "按回车键退出……"
  exit 1
fi

echo "正在启动 AI 图片水印清理工具……"
"$PY" server.py > server.log 2>&1 &
SERVER_PID=$!
sleep 2

if kill -0 "$SERVER_PID" >/dev/null 2>&1; then
  open "http://127.0.0.1:$PORT/"
  echo "服务已启动：http://127.0.0.1:$PORT/"
  echo "关闭本窗口即可停止服务。"
  wait "$SERVER_PID"
else
  echo "启动失败："
  cat server.log
  read -r -p "按回车键退出……"
  exit 1
fi

