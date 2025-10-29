@echo off
REM ================================================
REM JSIC WinterHack 2026 - 机器人导航仿真启动脚本
REM ================================================
chcp 65001 >nul
echo ================================================
echo JSIC WinterHack 2026 机器人导航仿真
echo ================================================
echo.

REM 检查Python是否安装
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到Python，请先安装Python 3.x
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo 正在启动机器人导航仿真程序...
echo.

REM 运行主程序
python main.py

REM 如果程序出错，暂停以便查看错误信息
if errorlevel 1 (
    echo.
    echo [错误] 程序执行出错，请检查错误信息
    pause
    exit /b 1
)

echo.
echo 程序已结束
pause

