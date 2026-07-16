#!/bin/bash
set -e
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "未找到 Python 3。请先从 https://www.python.org/downloads/ 安装 Python 3.10 或更高版本。"
  read -r -p "按回车键退出……"
  exit 1
fi

echo "正在创建独立运行环境……"
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt

echo ""
echo "安装完成。以后直接双击“启动.command”即可。"
read -r -p "按回车键关闭窗口……"

