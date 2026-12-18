"""Launch the Bokeh Lab window: ``python -m summicron.gui`` (the stub bridge; ``--real`` runs the real renderer).

This is the ONLY module that imports ``webview``. The page and the pictures are served
by a small WSGI app (``bridge.make_wsgi_app``) so that ``/img/<id>.png`` is same-origin.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import bridge, identity

MIN_SIZE = (1280, 800)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bokeh-lab", description=f"{identity.APP_NAME} demo window")
    ap.add_argument("--profile", choices=("fast", "slow", "stall"), default="fast", help="fake timing profile")
    ap.add_argument("--scene", choices=("kitchen", "christmas"), default="christmas", help="prepared scene")
    ap.add_argument("--real", action="store_true",
                    help="run the real renderer through RealBridge (the stub stays the default until W-11)")
    ap.add_argument("--debug", action="store_true", help="open the web inspector")
    return ap


def _dialogs(webview, window_ref: list) -> dict:
    def choose_open():
        res = window_ref[0].create_file_dialog(webview.FileDialog.OPEN, allow_multiple=False,
                                               file_types=("Photos (*.heic;*.HEIC;*.heif)",))
        return str(res[0]) if res else None

    def choose_save(name: str):
        res = window_ref[0].create_file_dialog(webview.FileDialog.SAVE, save_filename=name)
        if not res:
            return None
        return str(res if isinstance(res, (str, Path)) else res[0])

    return {"open": choose_open, "save": choose_save}


def _wire_drop(webview, window, bridge_obj) -> None:
    """Dropped files reach Python, not the page: pywebview 6.2.1 puts ``pywebviewFullPath`` only on the event
    given to a Python handler on ``window.dom.document.events.drop``. The handler pushes the path to the page
    (``window.dropOpen``), whose own ``openPath`` then calls ``openImage(path)``, so the contract is unchanged."""
    # The app is one page (index.html, no navigation, no reload key or menu in a release build), so the
    # handler is registered once, at the first ``loaded``. A reload would need a second registration.
    state = {"done": False}

    def on_drop(event) -> None:
        path = bridge.drop_path(event)
        try:
            window.evaluate_js(f"window.dropOpen({json.dumps(path)})")
        except Exception:  # noqa: BLE001  (window closed)
            pass

    def on_loaded() -> None:
        if state["done"]:
            return
        state["done"] = True
        window.dom.document.events.drop += webview.dom.DOMEventHandler(on_drop, True, True)

    window.events.loaded += on_loaded


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    window_ref: list = [None]
    try:
        import webview
    except ImportError:
        print("pywebview is not installed in this environment.", file=sys.stderr)
        return 2
    try:
        if args.real:
            stub = bridge.RealBridge(dialogs=_dialogs(webview, window_ref))
        else:
            stub = bridge.StubBridge(profile=args.profile, scene=args.scene, dialogs=_dialogs(webview, window_ref))
    except bridge.MissingAssetsError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    app = bridge.make_wsgi_app(stub)
    window = webview.create_window(identity.APP_NAME, url=app, js_api=stub, width=MIN_SIZE[0], height=MIN_SIZE[1],
                                   min_size=MIN_SIZE)
    window_ref[0] = window
    stub.attach_window(window)
    _wire_drop(webview, window, stub)
    webview.start(debug=args.debug)
    stub._close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
