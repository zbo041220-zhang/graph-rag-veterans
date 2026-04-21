import subprocess
import sys
import os
from pathlib import Path

def main():
    base_dir = Path(__file__).parent
    app_path = base_dir / "app.py"
    
    if not app_path.exists():
        print(f"错误: 找不到应用文件 {app_path}")
        return
    
    print("=" * 60)
    print("🚀 RAG 文档问答系统 - Web 版")
    print("=" * 60)
    print()
    print("正在启动 Streamlit 服务器...")
    print(f"应用地址: http://localhost:8501")
    print()
    print("按 Ctrl+C 停止服务器")
    print("=" * 60)
    
    try:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", "8501"],
            cwd=str(base_dir),
            check=True
        )
    except KeyboardInterrupt:
        print("\n\n服务器已停止")
    except subprocess.CalledProcessError as e:
        print(f"\n启动失败: {e}")
        print("\n请确保已安装依赖:")
        print(f"  cd {base_dir}")
        print("  pip install -r requirements.txt")

if __name__ == "__main__":
    main()
