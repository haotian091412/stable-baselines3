import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comparison_tool.app import app

if __name__ == '__main__':
    print("=" * 60)
    print("VecEnv 并行训练效果对比工具")
    print("=" * 60)
    print()
    print("服务地址: http://localhost:5001")
    print()
    print("功能说明:")
    print("  - 对比 DummyVecEnv (单线程) 和 SubprocVecEnv (多进程)")
    print("  - 记录 FPS、Reward 收敛曲线、CPU 利用率")
    print("  - 支持动态调整环境数量 (n_envs)")
    print("  - 实时数据刷新展示")
    print()
    print("=" * 60)
    print("请在浏览器中打开: http://localhost:5001")
    print("=" * 60)
    print()
    
    app.run(debug=True, host='0.0.0.0', port=5001, threaded=True, use_reloader=False)
