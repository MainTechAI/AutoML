"""python -m automl_studio [--port 8765] [--no-browser] [--desktop]"""
import argparse
import socket
import threading
import webbrowser


def free_port(preferred: int) -> int:
    for port in (preferred, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("no free port")


def main():
    ap = argparse.ArgumentParser(description="AutoML Studio: build classifiers in your browser.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--desktop", action="store_true", help="open in a native window (pip install pywebview)")
    args = ap.parse_args()
    if args.desktop:
        from .desktop import main as desktop_main
        raise SystemExit(desktop_main(["--port", str(args.port)]))
    import uvicorn
    port = free_port(args.port)
    url = f"http://127.0.0.1:{port}/"
    print(f"AutoML Studio is running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run("automl_studio.server:app", host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
