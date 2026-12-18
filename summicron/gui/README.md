# summicron/gui

Python side of the Bokeh Lab window (section 36). Phase W adds `RealBridge` (python -m summicron.gui --real) next to the stub; the render runs in `worker.py`'s subprocess pool.

- `__main__.py`: launches the window (`python -m summicron.gui`); the only module that imports `webview`.
- `bridge.py`: the JS to Python contract (docstring) the shared scheduler base, the demo `StubBridge` with prepared pictures, `RealBridge`, plus the WSGI app.
- `_core.py`: the only place that touches `summicron.render` / `summicron.depth` (signature pins).
- `lenses.py`: rack entries built from the shipped tensors' metadata.
- `messages.py`: renderer text to codes (the text fence; no renderer sentence crosses the bridge).
- `identity.py`: app name and number formatting.
- `web/`: the page (see its README).

Install: `pip install 'isummicron[gui]'` (pywebview); run `isummicron gui`.

## Launcher app (developer's Mac only)

`bash scripts/s36/make_launcher_app.sh [--tree PATH] [--env isummicron-gui] [--dest ~/Applications] [--name "Bokeh Lab"]` builds an unsigned `Bokeh Lab.app` that runs `<env python> -m summicron.gui --real` from the checkout (it sets `PYTHONPATH` to the tree, so the env's editable install does not matter). Re-run it after moving the tree; it replaces the bundle.
The log is `~/Library/Logs/BokehLab/launcher.log` (truncated at each start); a failed start shows an alert naming it.
This is a thin launcher for the developer's own Mac only, not a distributable app: it needs the checkout and the conda env. The self-contained app is Phase P (0.5.4).
