"""Compatibility launcher for the private provider; the public UI is Open WebUI."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description='Private DMOM OpenAI-compatible provider')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=17866)
    args = parser.parse_args()
    uvicorn.run('app.main:app', host=args.host, port=args.port)


if __name__ == '__main__':
    main()
