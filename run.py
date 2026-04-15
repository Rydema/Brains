"""
NeuroLinked Brain - Entry Point

Starts the neuromorphic brain simulation and web dashboard.
Usage: python run.py [--neurons N] [--port P]
"""

import argparse
import sys
import os

# Force unbuffered output so logs appear immediately
os.environ["PYTHONUNBUFFERED"] = "1"

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description="NeuroLinked Neuromorphic Brain")
    parser.add_argument("--neurons", type=int, default=100_000,
                       help="Total neuron count (default: 100000, max: 1000000)")
    parser.add_argument("--port", type=int, default=8000,
                       help="Server port (default: 8000)")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                       help="Server host (default: 0.0.0.0)")
    args = parser.parse_args()

    # Override config
    from brain.config import BrainConfig
    BrainConfig.TOTAL_NEURONS = min(args.neurons, 1_000_000)
    BrainConfig.PORT = args.port
    BrainConfig.HOST = args.host

    print("""
    ================================================
              N E U R O L I N K E D
         Neuromorphic Brain Simulation
    ================================================
      Neurons:    {:>10,}
      Regions:    11
      Dashboard:  http://localhost:{}
    ================================================
    """.format(BrainConfig.TOTAL_NEURONS, BrainConfig.PORT))

    import uvicorn
    from server import app

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        ws_max_size=16 * 1024 * 1024,  # 16MB websocket messages
    )


if __name__ == "__main__":
    main()
