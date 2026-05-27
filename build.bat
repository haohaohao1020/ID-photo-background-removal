@echo off
echo ========================================
echo 证件照抠图工具 - 打包脚本
echo ========================================
echo.

echo [1/3] 检查并安装 PyInstaller...
pip install pyinstaller -i https://pypi.tuna.tsinghua.edu.cn/simple

echo.
echo [2/3] 开始打包...
pyinstaller --onefile --windowed --name "证件照抠图工具" --icon=NONE id_photo_editor.py

echo.
echo [3/3] 打包完成！
echo.
echo 可执行文件位于 dist 目录中
echo.
pause
