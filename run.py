#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
JSIC WinterHack 2026 - 机器人导航仿真启动脚本
直接运行此文件等同于运行 main.py
"""
import sys
import os

# 确保当前目录在Python路径中
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

if __name__ == "__main__":
    print("=" * 50)
    print("JSIC WinterHack 2026 机器人导航仿真")
    print("=" * 50)
    print()
    
    try:
        # 导入并运行主程序
        from main import main
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n[错误] 程序执行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

