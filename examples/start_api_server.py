"""
启动 Curriculum RL API 服务器
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from stable_baselines3.curriculum.api_server import create_default_api_server


def main():
    port = 5001
    print(f"Starting Curriculum RL API Server on port {port}...")
    print(f"Available endpoints:")
    print(f"  GET  /api/health          - Health check")
    print(f"  GET  /api/status          - Current status")
    print(f"  GET  /api/chart-data      - Chart data")
    print(f"  GET  /api/difficulty-levels - Difficulty levels")
    print(f"  POST /api/evaluate        - Evaluate and update")
    print(f"  GET  /api/experiments     - List experiments")
    print(f"\nPress Ctrl+C to stop the server")

    server = create_default_api_server(port=port)
    server.start()


if __name__ == "__main__":
    main()
