"""
Local Web UI launcher for Indian Stock Analyzer.
Starts the identical Flask app that runs on Vercel (`api/index.py`) on localhost.
DISCLAIMER: For analysis only. No trades are placed.

Usage:
    python web_app.py
    python web_app.py --port 8000 --no-browser
"""
import argparse
import sys
import threading
import webbrowser

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from api.index import app


def main():
    parser = argparse.ArgumentParser(description="Run Indian Stock Analyzer Web UI locally")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Port (default 5000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 62)
    print(" Indian Stock Analyzer Web UI — ANALYSIS ONLY (NO TRADES)")
    print(f" Open in browser: {url}")
    print("=" * 62)

    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
