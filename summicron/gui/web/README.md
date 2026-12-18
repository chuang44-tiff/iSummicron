# summicron/gui/web

The page of the Bokeh Lab window. Vanilla JS and CSS, no network, no build step.

- `index.html`: structure.
- `app.css`: the colour tokens live only in the `:root` block (ten greys plus one accent `--scale`); every other rule uses `var(--...)`. A test enforces this.
- `app.js`: bridge adapter, state, layout, pictures, jobs, input.
- `strings.js`: every user-facing sentence (the page owns all text).
- `fonts/`: Barlow Semi Condensed (see its README).

Drag and drop is always on (capture-phase listeners on `window`). A drop is delivered to Python by pywebview 6 (the full path exists only there), which calls `window.dropOpen(path)`; the page then calls `openImage(path)`. The `window.__app` probe handle exists only with the stub bridge.
