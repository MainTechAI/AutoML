"""python -m automl_studio [--port 8765] [--no-browser] [--desktop] [--hosted [ORIGIN]]"""
import argparse
import os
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


def open_link(url: str) -> str:
    """Open a link in the browser; returns the address the browser was given.

    The command line of a browser can be read by the other users of a computer (``ps``), so the local page is not
    opened with the link that carries the token: the browser gets a code that works once and only for two minutes
    (server.one_time_link). Not a file that redirects to the link, as Jupyter does it: a browser installed as a
    snap (Firefox on Ubuntu) cannot read the studio folder, and the app would not open at all there. The link of
    the online interface is opened as it is: that page needs the token itself."""
    from urllib.parse import urlparse
    parts = urlparse(url)
    if parts.hostname == "127.0.0.1" and "token=" in parts.query:
        from . import server
        url = server.one_time_link(parts.port)
    webbrowser.open(url)
    return url


def require_extra(extra: str) -> None:
    """``pip install automl-studio`` installs the library and this command, but not the web app's packages (they
    are an optional extra): say how to get them instead of failing with a ModuleNotFoundError."""
    import importlib.util
    missing = [m for m in ("fastapi", "uvicorn") if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit(f"AutoML Studio needs packages that are not installed ({', '.join(missing)}).\n"
                         f'Install them with:  pip install "automl-studio[{extra}]"')


def main():
    ap = argparse.ArgumentParser(description="AutoML Studio: build classifiers in your browser.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--desktop", action="store_true",
                    help='open in a native window (pip install "automl-studio[desktop]")')
    ap.add_argument("--hosted", nargs="?", const="default", metavar="ORIGIN",
                    help="open the online interface (Vercel), connected to this computer")
    args = ap.parse_args()
    require_extra("desktop" if args.desktop else "studio")
    if args.desktop:
        from .desktop import main as desktop_main
        raise SystemExit(desktop_main(["--port", str(args.port)]))
    import uvicorn
    port = free_port(args.port)
    if args.hosted and args.hosted != "default":
        os.environ["AUTOML_STUDIO_ORIGINS"] = ",".join(filter(None, [os.environ.get("AUTOML_STUDIO_ORIGINS"),
                                                                     args.hosted.rstrip("/")]))
    from . import server  # after AUTOML_STUDIO_ORIGINS is final
    url = server.local_link(port)
    print(f"AutoML Studio is running at {url}  (Ctrl+C to stop)", flush=True)
    if args.hosted:
        link = server.hosted_link(port, server.DEFAULT_HOSTED_ORIGIN if args.hosted == "default"
                                  else args.hosted.rstrip("/"))
        print(f"Online interface, connected to this computer: {link}", flush=True)
        url = link
    if not args.no_browser:
        threading.Timer(1.0, open_link, args=(url,)).start()
    uvicorn.run(server.app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
