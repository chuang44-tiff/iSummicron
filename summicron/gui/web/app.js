"use strict";
/* Bokeh Lab web front end. Vanilla JS, no network. Sections:
   1. bridge adapter (the only place that names bridge calls)
   2. helpers and strings
   3. state
   4. layout
   5. pictures: photo, zoom view (tiles of true full-size pixels), zoom control
   6. rack, focus readout, status line, export, drawer, key sheet, test panel
   7. job control and bridge events
   8. input
*/

/* ================= 1. bridge adapter ================= */
const B = (() => {
  const api = () => (window.pywebview && window.pywebview.api) || null;
  const call = (name, ...a) => {
    const f = api() && api()[name];
    if (typeof f !== "function") return Promise.reject(new Error("bridge: no " + name));
    try { return Promise.resolve(f.apply(api(), a)); } catch (e) { return Promise.reject(e); }
  };
  return {
    available: () => !!api(),
    has: (n) => !!(api() && typeof api()[n] === "function"),
    chooseImage: () => call("chooseImage"),
    openImage: (path) => call("openImage", path),
    focusInfo: (imageId, x, y) => call("focusInfo", imageId, x, y),
    listLenses: () => call("listLenses"),
    startPreview: (o) => call("startPreview", o),
    startFullSize: (o) => call("startFullSize", o),
    protect: (jobId) => call("protect", jobId),
    fullSizeRegion: (src, x, y, w, h) => call("fullSizeRegion", src, x, y, w, h),
    saveFullSize: (jobId) => call("saveFullSize", jobId),
    cancel: (jobId) => call("cancel", jobId),
    revealInFinder: (path) => call("revealInFinder", path),
    debugForce: (state) => call("debugForce", state),
    uiReady: () => (api() && typeof api().uiReady === "function" ? call("uiReady") : Promise.resolve()),
  };
})();

(() => {
/* ================= 2. helpers and strings ================= */
const STR = window.STR;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const now = () => performance.now();
const dpr = () => window.devicePixelRatio || 1;
const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
const floor4 = (v) => Math.floor(v / 4) * 4;
const eq = (a, b) => !!a && !!b && Math.abs(a[0] - b[0]) < 1e-6 && Math.abs(a[1] - b[1]) < 1e-6;
const html = (h) => ({ __html: h });
const nspan = (v) => '<span class="n">' + esc(v) + "</span>";

/* {name} -> text or numeral; {name} followed by a unit -> numeral with a quiet unit */
function fmt(id, p) {
  p = p || {};
  return esc(STR[id]).replace(/\{(\w+)\}( (?:mm|px|m|s|%)(?![A-Za-z]))?/g, (m, k, unit) => {
    const v = p[k];
    if (v == null) return "";
    if (typeof v === "object" && v.__html != null) return v.__html + (unit || "");
    const numeric = typeof v === "number" || /^[\d.]+$/.test(String(v));
    if (!numeric) return esc(v) + (unit || "");
    return '<span class="n">' + esc(v) + (unit ? '<span class="u">' + unit.trim() + "</span>" : "") + "</span>";
  });
}
const plain = (id, p) => STR[id].replace(/\{(\w+)\}/g, (m, k) => (p && p[k] != null ? (p[k].__html ? "" : p[k]) : ""));
const dist = (m) => (m < 10 ? m.toFixed(2) : m.toFixed(1));
const secs = (s) => (s < 10 ? s.toFixed(1) : String(Math.round(s)));
const upFirst = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
const fnum = (n) => (+n > 0 ? String(+(+n).toFixed(1)) : ""); /* an unknown f-number (0 or null) prints nothing */
const fnumTag = (n) => (+n > 0 ? "f/" + fnum(n) : "");
function setS() { document.querySelectorAll("[data-s]").forEach((e) => { e.innerHTML = fmt(e.dataset.s); }); }

/* <lens-tag> A lens row carries ``tag`` and ``shownAs`` only when it must be told apart from another of the same focal
   length and f-number; the rule lives in gui/lenses.py (with_tags). The export row label IS the file name the save
   dialog offers (it mirrors gui/identity.py export_name, tag included); only the stale-lens message uses ``shownAs``.
   No DOM, no STR: tests/adversarial/test_s36_lenses_adversarial.py and test_s38_twin_adversarial.py evaluate this block. */
const LENSTAG = (() => {
  const safeStem = (s) => s.replace(/[^\p{L}\p{N}_.\- ]+/gu, "_").replace(/^[ .]+|[ .]+$/g, "") || "photo";
  const whole = (v) => { const r = Math.round(v); return v % 1 === 0.5 && r % 2 ? r - 1 : r; }; /* Python's half-even */
  const exportLabel = (stem, l, fn) => safeStem(stem) + "-" + (l ? whole(l.focalMm) : "") + "mm" + (l ? "-f" + (fn(l.fNumber) || "0") : "") +
    (l && l.tag ? "-" + l.tag : "") + ".jpg";
  const paren = (l) => (l && l.tag && (l.shownAs || l.line2) ? " (" + (l.shownAs || l.line2) + ")" : null);
  const staleParams = (a, b) => ({ shown: a ? a.focalMm : "", wanted: b ? b.focalMm : "", shownTag: paren(a), wantedTag: paren(b) });
  return { exportLabel, staleParams };
})();
/* </lens-tag> */

/* <progress-logic> Pure functions for the progress line. No DOM, no STR:
   tests/unit/test_s36_gui_progress.py evaluates this block on its own. Times are in seconds. */
const PROG = (() => {
  const SEED = { preview: 9, full: 60, export: 60 };  /* expected time when no run of that key has finished yet */
  const CAP = 0.92;                                    /* the bar never claims more than this before "done" */
  const PHASES = ["read", "back", "front", "finish"];
  /* "preview", "full:full", "full:4096", "export:full", "export:2048"; the automatic full size counts as "full".
     Each engine has its own times: "preview:gpu", "full:4096:tiled" */
  function runKey(kind, size, engine) {
    const k = kind === "preview" ? "preview" : kind + ":" + (size == null || size === "auto" ? "full" : String(size));
    return engine ? k + ":" + engine : k;
  }
  function expectedFor(store, key) {
    const v = store ? store[key] : null;
    if (typeof v === "number" && v > 0 && isFinite(v)) return v;
    return SEED[String(key).split(":")[0]] || 60;
  }
  const MIN_LEARN = 1, MAX_LEARN = 1800; /* below 1 s: answered from a held result; above 30 min: the machine slept */
  function learn(store, key, elapsed) {
    if (typeof elapsed === "number" && elapsed >= MIN_LEARN && elapsed <= MAX_LEARN) store[key] = elapsed;
    return store;
  }
  /* a finished run teaches its expected time only when it really rendered: the bridge's elapsedS (else the page clock)
     must lie in [1 s, 30 min]; a held/instant answer (elapsedS 0.0) and a sleeping machine teach nothing */
  function learnFrom(store, key, elapsedS, wallSecs) {
    const el = typeof elapsedS === "number" && isFinite(elapsedS) ? elapsedS : wallSecs;
    if (typeof el === "number") learn(store, key, el); /* learn() applies the [1 s, 30 min] bounds */
    return store;
  }
  /* a progress or done event names the engine of this run: the run moves to that engine's key and expected time.
     Two engines in one run mean the CPU took over, so its time covers both tries and teaches nothing (run.mixed).
     Returns the engine to guess for the next run: the last gpu or tiled seen */
  function noteEngine(run, store, engine, last) {
    if (run.engine !== engine) {
      if (run.engine) run.mixed = true;
      run.engine = engine;
      const key = String(run.key).replace(/:(gpu|tiled|reference)$/, "") + ":" + engine;
      if (key !== run.key) { run.key = key; run.exp = expectedFor(store, key); }
    }
    return engine === "reference" ? last : engine;
  }
  /* a memory retry continues the run it replaces: same clock, key, expected time, bar floor and background flag */
  function inherit(run, prev) {
    if (!prev) return run;
    run.t0 = prev.t0; run.key = prev.key; run.exp = prev.exp; run.frac = prev.frac || 0; run.bg = !!prev.bg;
    return run;
  }
  /* Esc with no form, sheet or drawer open. st: {run: {kind, stopReq, bg} | null, autoAt, pendingFull}.
     action: "stop" (the running preview or full size), "cancel-auto" (the countdown), "drop-pending", "none";
     autoOff (Esc on any full size, or on the countdown): the automatic full size stays off until the next tap, lens switch or opened photo */
  function escape(st) {
    const r = st.run;
    if (r && r.kind !== "export" && !r.stopReq) return { action: "stop", autoOff: r.kind === "full" }; /* any full size, auto or F */
    if (st.autoAt) return { action: "cancel-auto", autoOff: true };
    if (st.pendingFull) return { action: "drop-pending", autoOff: false };
    return { action: "none", autoOff: false };
  }
  /* the Notes drawer keeps the last max lines */
  function capNotes(list, max) { if (list.length > max) list.splice(0, list.length - max); return list; }
  /* stage code -> phase index; -1 means "keep the phase so far" (an unknown line after the blur started) */
  function phaseOf(stage, step, steps) {
    if (stage === "blur") return steps > 0 && step === steps ? 2 : 1; /* the last step carries the silent front pass */
    if (stage === "finish" || stage === "save") return 3;
    if (stage === "other") return -1;
    return 0; /* read-photo, read-depth, load-lens, prepare */
  }
  /* the phase never goes back within one run */
  function nextPhase(prev, stage, step, steps) { return Math.max(prev > 0 ? prev : 0, phaseOf(stage, step, steps)); }
  const phaseName = (i) => PHASES[Math.min(Math.max(i | 0, 0), PHASES.length - 1)];
  /* time-based and forward-only: min(elapsed / expected, CAP), never below the last value */
  function barFrac(prev, elapsed, expected) {
    const f = expected > 0 ? Math.min(Math.max(elapsed, 0) / expected, CAP) : 0;
    return Math.max(prev > 0 ? prev : 0, f);
  }
  /* {id: "left", n} -> "about n s left"; {id: "longer", n} -> "longer than usual, n s" (n = elapsed) */
  function timeLeft(expected, elapsed) {
    if (elapsed > expected) return { id: "longer", n: Math.max(1, Math.floor(elapsed)) }; /* never "0 s" */
    const r = expected - elapsed;
    const n = r > 20 ? Math.round(r / 5) * 5 : r >= 10 ? Math.round(r / 2) * 2 : Math.round(r);
    return { id: "left", n: Math.max(n, 1) };
  }
  /* whole seconds before the automatic full size starts: 3, 2, 1 */
  const countdown = (msLeft) => Math.min(3, Math.max(1, Math.ceil(msLeft / 1000)));
  return { SEED, CAP, MIN_LEARN, MAX_LEARN, runKey, expectedFor, learn, learnFrom, noteEngine, inherit, escape, capNotes, phaseOf, nextPhase, phaseName, barFrac, timeLeft, countdown };
})();
/* </progress-logic> */

/* <input-logic> Pure pieces of the focus button and the scroll wheel. No DOM. */
const FOC = (() => {
  /* the armed-focus state machine. ev: "button" | "key" (toggle), "click" (a plain click on the photo), "esc", "open" (a photo opened),
     "close" (no photo). Returns {armed, consumed, setFocus}: setFocus is true for the click that uses the arm; consumed is true for an Esc
     that only disarmed. Never armed by itself: only "button" and "key" arm, and only with a photo. */
  function next(armed, ev, hasPhoto) {
    if (ev === "button" || ev === "key") return { armed: !!hasPhoto && !armed, consumed: false, setFocus: false };
    if (ev === "click") return { armed: false, consumed: false, setFocus: !!armed && !!hasPhoto };
    if (ev === "esc") return { armed: false, consumed: !!armed, setFocus: false };
    return { armed: false, consumed: false, setFocus: false }; /* open, close */
  }
  /* plain wheel and two-finger scroll -> zoom factor; pixels per line for deltaMode 1, per page for 2.
     A mouse notch (about 100 px) is clamped to 80 px, a modest step of 1.27; a trackpad sends many small deltas, so it stays smooth. */
  const WHEEL_K = 0.003, WHEEL_CLAMP = 80;
  function wheelFactor(deltaY, deltaMode) {
    const dy0 = deltaMode === 1 ? deltaY * 16 : deltaMode === 2 ? deltaY * 400 : deltaY;
    if (!isFinite(dy0)) return 1;
    return Math.exp(-Math.max(-WHEEL_CLAMP, Math.min(WHEEL_CLAMP, dy0)) * WHEEL_K);
  }
  /* what a click on the photo does. mods: {altKey, ctrlKey}; dbl: it completes a double-click.
     ctrl-click is a right-click on macOS: ignored, the arm stays. Option-click sets the focus directly, at any zoom.
     An armed click is always a focus pick and never part of a double-click. Double-click zoom is for unarmed clicks only. */
  function click(armed, mods, dbl) {
    if (mods && mods.ctrlKey) return { action: "ignore", armed: !!armed };
    if (mods && mods.altKey) return { action: "direct", armed: false };
    if (armed) return { action: "pick", armed: false };
    return { action: dbl ? "zoom" : "none", armed: false };
  }
  /* the A key arms only when no overlay (key sheet, Notes drawer, export form, test panel) is open: Esc closes those first */
  const keyArms = (o) => !!o.photo && !o.keysOn && !o.drawerOn && !o.xopen && !o.tpOn;
  return { next, click, keyArms, wheelFactor, WHEEL_K, WHEEL_CLAMP };
})();
/* </input-logic> */
/* <limit-logic> What this Mac's memory allows, and which crash sentence applies. Pure: no DOM, no strings. */
const LIM = (() => {
  /* v: "full" | "4096" | "2048"; lensCap and memMax are 0 when there is none. 2048 is always offered. */
  function allowed(v, longEdge, lensCap, memMax) {
    if (v === "2048") return true;
    if (lensCap && longEdge > lensCap) return false;
    return !(memMax && (v === "full" ? longEdge : +v) > memMax);
  }
  const pick = (want, longEdge, lensCap, memMax) =>
    allowed(want, longEdge, lensCap, memMax) ? want : allowed("4096", longEdge, lensCap, memMax) ? "4096" : "2048";
  /* the renderer (guard) or the automatic start (memory-cap) made this render smaller on a memory-limited Mac */
  const memoryReduced = (R, memMax) => !!(memMax && R && R.scale < 0.999 && (R.reducedBy === "guard" || R.reducedBy === "memory-cap"));
  const crashId = (hasPicture) => (hasPicture ? "S-ERR-INTERNAL" : "S-ERR-INTERNAL-FIRST");
  return { allowed, pick, memoryReduced, crashId };
})();
/* </limit-logic> */
const url = (u) => u; /* image URLs arrive from the bridge and are used as given */

/* ================= 3. state ================= */
const q = new URLSearchParams(location.search);
const S = {
  stub: false, photo: null, lenses: [], lensId: null,
  focus: null, depthM: undefined, anchor: null, snapUntil: 0,
  edge: true, /* the Edge lights switch. Like the focus point it is part of what a picture is: runs and held results carry it */
  prev: {}, lastPrev: null, full: {}, lastFull: null,
  run: null, pendingPrev: false, pendingFull: null, pvTimer: 0, autoTimer: 0, autoAt: 0,
  learned: {}, /* run key -> seconds of the last finished run with that key (expected time of the next one) */
  engine: null, /* "gpu" or "tiled", as last named by an event: the guess for the next run's key */
  cpuSaid: new Set(), /* reason lines already in the Notes this session */
  tookN: 0, /* counts finished renders: the newer of two times is the one shown */
  armed: false, /* one focus pick is armed (button or key A); never on by itself */
  autoOff: false, /* Esc cancelled the automatic full size: it waits for the next tap, lens switch or opened photo */
  barDone: 0, /* until this time the bar shows 100 % for the run that just finished */
  fmode: "auto", fsNoFit: false, noFit: "", retried: {}, ended: new Set(), lastFullTime: null,
  view: { z: 0, cx: 0.5, cy: 0.5 }, /* z: device px per full-size px; 0 is Fit; cx, cy: view centre as fractions of the frame */
  rings: false, surround: 0, railOn: true,
  problem: null, notes: [], unknown: 0,
  exports: [], xopen: false, xsize: "full", xwant: "full", xsuggest: null,
  pbox: null, opening: null, emptyMode: null,
  keysOn: false, drawerOn: false, tpOn: false,
};
let G = { pw: 0, ph: 0, px: 0, py: 0 };
const lens = () => S.lenses.find((l) => l.id === S.lensId) || null;
/* a coarse-tensor lens carries maxLongEdge (2048): above it a photo renders at that size only */
const lensOverCap = () => { const l = lens(); return !!(l && l.maxLongEdge && S.photo && Math.max(S.photo.w, S.photo.h) > l.maxLongEdge); };
/* xwant is the size the user picked; a capped lens shows 2048, and any other lens restores the pick */
const memMax = () => (S.photo && S.photo.memMaxPx) || 0;
const sizeAllowed = (v) => { const l = lens(); return LIM.allowed(v, S.photo ? Math.max(S.photo.w, S.photo.h) : 0, (l && l.maxLongEdge) || 0, memMax()); };
function clampXsize() { S.xsize = lensOverCap() ? "2048" : S.xwant; if (S.photo && S.photo.memMaxPx) S.xsize = LIM.pick(S.xsize, Math.max(S.photo.w, S.photo.h), 0, S.photo.memMaxPx); }
const fullMatch = () => { const r = S.full[S.lensId]; return r && eq(r.focus, S.focus) && r.edge === S.edge ? r : null; };
/* the full-size result whose pixels the viewer can still fetch */
const zoomFull = () => { const r = fullMatch(); return r && !deadJobs.has(r.jobId) ? r : null; };
function sr() { const r = S.full[S.lensId]; return r && eq(r.focus, S.focus) ? r : S.lastFull || r || null; }
function srStale() {
  const r = sr(); if (!r) return null;
  if (!eq(r.focus, S.focus)) return "focus";
  if (r.lensId !== S.lensId) return "lens";
  return null;
}
const lensById = (id) => S.lenses.find((l) => l.id === id);
const userAction = () => { if (S.problem) { S.problem = null; updateStatus(); } };

/* ================= 4. layout ================= */
/* One rule: the photo is the largest box of its aspect ratio inside the table minus a 16 px margin on every side.
   Table = window minus the rail (200 px, 0 when hidden) minus the status line (28 px). Nothing else shares the table. */
function layout() {
  const W = innerWidth, H = innerHeight;
  const railW = S.railOn ? 200 : 0;
  document.documentElement.style.setProperty("--rail", railW + "px");
  const WA = W - railW, HA = H - 28, m = 16;
  const a = S.photo ? S.photo.w / S.photo.h : 3 / 4;
  let pw = WA - 2 * m, ph = Math.round(pw / a);
  if (ph > HA - 2 * m) { ph = HA - 2 * m; pw = Math.round(ph * a); }
  const px = Math.round((WA - pw) / 2), py = Math.round((HA - ph) / 2);
  const ps = $("photo").style;
  ps.left = px + "px"; ps.top = py + "px"; ps.width = pw + "px"; ps.height = ph + "px";
  const cvz = $("zv"), zw = Math.round(pw * dpr()), zh = Math.round(ph * dpr());
  if (cvz.width !== zw || cvz.height !== zh) { cvz.width = zw; cvz.height = zh; }
  G = { pw, ph, px, py };
  normView();
  drawAll();
}

/* ================= 5. pictures ================= */
const TS = 1024;
const tiles = new Map();           /* key -> {img|null, loading, failed, retryAt} */
const failCount = new Map();       /* tile key -> failed loads so far (a tile is tried 3 times, with backoff) */
const deadJobs = new Set();        /* full-size jobs whose pixels can no longer be fetched (evicted, cancelled) */
const tq = [];                     /* queue of {key, job, tx, ty, w, h, want} */
let inflight = 0;
let deferTiles = false;            /* while the view is being panned, no new tile is requested; they follow when it settles */
let raf = 0;
const scheduleDraw = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; drawView(); }); };

function loadImg(u) {
  return new Promise((res, rej) => {
    const im = new Image(); im.decoding = "async"; im.src = url(u);
    (im.decode ? im.decode() : new Promise((r) => { im.onload = r; })).then(() => res(im)).catch(() => {
      im.onload = () => res(im); im.onerror = () => rej(new Error("image"));
    });
  });
}
function pumpTiles() {
  while (inflight < 4 && tq.length) {
    const t = tq.shift();
    if (deadJobs.has(t.job)) { tiles.delete(t.key); continue; }
    if (tiles.get(t.key) && (tiles.get(t.key).img || tiles.get(t.key).loading)) continue;
    if (t.want && !t.want(t.tx, t.ty)) { tiles.delete(t.key); continue; }
    tiles.set(t.key, { img: null, loading: true }); inflight++;
    B.fullSizeRegion(t.job, t.tx * TS, t.ty * TS, t.w, t.h).then((r) => {
      if (!r || r.error || !r.url) { const e = new Error("region"); e.gone = true; throw e; }
      return loadImg(r.url);
    }).then((im) => {
      tiles.set(t.key, { img: im, loading: false });
      failCount.delete(t.key);
      evictTiles();
    }).catch((err) => {
      if (err && err.gone) { killJob(t.job); return; } /* the bridge no longer has this job: never ask again */
      const n = (failCount.get(t.key) || 0) + 1, back = 400 * Math.pow(2, n);
      failCount.set(t.key, n);
      if (n >= 3) { killJob(t.job); return; }
      tiles.set(t.key, { img: null, loading: false, failed: true, retryAt: now() + back });
      setTimeout(scheduleDraw, back + 20);
    }).then(() => { inflight--; pumpTiles(); scheduleDraw(); });
  }
}
/* the full-size pixels of this job are gone: drop its tiles; the viewer falls back to the preview pixels and says so */
function killJob(job) {
  deadJobs.add(job);
  for (const k of Array.from(tiles.keys())) if (k.indexOf(job + ":") === 0) { tiles.delete(k); failCount.delete(k); }
}
/* a decoded 1024 px tile is about 4 MB: keep the newest 80 (320 MB) and drop the oldest */
function evictTiles() {
  for (const k of tiles.keys()) { if (tiles.size <= 80) break; const e = tiles.get(k); if (e && e.img) tiles.delete(k); }
}
function needTile(R, tx, ty, want) {
  const key = R.jobId + ":" + tx + ":" + ty;
  let e = tiles.get(key);
  if (e && e.failed && now() >= e.retryAt) { tiles.delete(key); e = null; }
  if (e) return !!e.img;
  if (deferTiles || deadJobs.has(R.jobId)) return false;
  const w = Math.min(TS, R.w - tx * TS), h = Math.min(TS, R.h - ty * TS);
  if (w <= 0 || h <= 0) return true;
  tq.push({ key, job: R.jobId, tx, ty, w, h, want }); pumpTiles();
  return false;
}
/* draw the window [x0,x0+ww) x [y0,y0+wh) of result R (rendered px) into ctx at scale k device px per rendered px.
   Returns true when every tile under the window is present. */
function drawTiles(ctx, R, x0, y0, ww, wh, k, want, allOrNothing) {
  const tx0 = Math.floor(Math.max(x0, 0) / TS), tx1 = Math.floor((Math.min(x0 + ww, R.w) - 1) / TS);
  const ty0 = Math.floor(Math.max(y0, 0) / TS), ty1 = Math.floor((Math.min(y0 + wh, R.h) - 1) / TS);
  let complete = true; const todo = [];
  for (let ty = ty0; ty <= ty1; ty++) for (let tx = tx0; tx <= tx1; tx++) {
    if (!needTile(R, tx, ty, want)) { complete = false; continue; }
    todo.push([tx, ty, tiles.get(R.jobId + ":" + tx + ":" + ty).img]);
  }
  if (!complete && allOrNothing) return false;
  ctx.imageSmoothingEnabled = k < 1; ctx.imageSmoothingQuality = "high"; /* nearest above 100 %, smoothed when shrinking */
  for (const [tx, ty, im] of todo) {
    const ix0 = Math.max(x0, tx * TS), iy0 = Math.max(y0, ty * TS);
    const ix1 = Math.min(x0 + ww, tx * TS + im.naturalWidth), iy1 = Math.min(y0 + wh, ty * TS + im.naturalHeight);
    if (ix1 <= ix0 || iy1 <= iy0) continue;
    ctx.drawImage(im, ix0 - tx * TS, iy0 - ty * TS, ix1 - ix0, iy1 - iy0,
      Math.round((ix0 - x0) * k), Math.round((iy0 - y0) * k), Math.round((ix1 - ix0) * k), Math.round((iy1 - iy0) * k));
  }
  return complete;
}

/* --- the photo at fit --- */
let picWanted = null;
function pickPicture() {
  if (!S.photo) return null;
  const P = S.prev[S.lensId];
  if (P && eq(P.focus, S.focus) && P.edge === S.edge) return { url: P.url, kind: "preview" };
  if (S.lastPrev) {
    const L = S.lastPrev, here = eq(L.focus, S.focus);
    const kind = here && L.lensId !== S.lensId ? "stale-lens" : here && L.edge !== S.edge ? "stale-edge" : "stale-focus";
    return { url: L.url, kind, shown: L.lensId };
  }
  return { url: S.photo.originalUrl, kind: "original" };
}
function showPicture() {
  const p = pickPicture(), box = $("photo");
  box.classList.toggle("has", !!(p && p.url));
  if (!p || !p.url) { picWanted = null; return; }
  if (picWanted === p.url) return;
  picWanted = p.url;
  const img = $("pimg");
  if (img.getAttribute("src") === url(p.url)) { drawView(); return; }
  loadImg(p.url).then((im) => {
    if (picWanted !== p.url) return;
    img.src = im.src; drawView(); updateStatus();
  }).catch(() => { if (picWanted === p.url) img.src = url(p.url); });
}

/* --- the view: one mapping for the picture, the focus mark and the field rings ---
   The view is a window onto the FULL-SIZE frame (S.photo.w x S.photo.h), whatever pixels fill it.
   z is device px per full-size px (1 = 100 %); z = 0 is Fit. A reduced render sits in the same window, scaled. */
const FW = () => (S.photo ? S.photo.w : 1);
const FH = () => (S.photo ? S.photo.h : 1);
const fitScale = () => (S.photo && G.pw ? (G.pw * dpr()) / S.photo.w : 1);
const ZMAX = 4;
function viewRect() {
  const R = FW(), Rh = FH(), z = S.view.z;
  if (z === 0) return { x0: 0, y0: 0, vw: R, vh: Rh, R, Rh };
  const d = dpr(), vw = G.pw * d / z, vh = G.ph * d / z;
  let x0 = Math.round(S.view.cx * R - vw / 2), y0 = Math.round(S.view.cy * Rh - vh / 2);
  x0 = vw >= R ? Math.round((R - vw) / 2) : clamp(x0, 0, R - Math.ceil(vw));
  y0 = vh >= Rh ? Math.round((Rh - vh) / 2) : clamp(y0, 0, Rh - Math.ceil(vh));
  return { x0, y0, vw, vh, R, Rh };
}
/* keep the stored centre equal to the centre the view really has (so a pan never builds up hidden overshoot) */
function normView() {
  if (!S.photo) return;
  const v = S.view;
  if (v.z !== 0 && v.z <= fitScale() * 1.0005) { v.z = 0; }
  if (v.z === 0) { v.cx = 0.5; v.cy = 0.5; return; }
  v.z = clamp(v.z, fitScale(), ZMAX);
  const r = viewRect(); v.cx = (r.x0 + r.vw / 2) / r.R; v.cy = (r.y0 + r.vh / 2) / r.Rh;
}
/* frame fraction -> CSS px inside the photo box, and back */
function imgToBox(fx, fy) {
  const { x0, y0, vw, vh, R, Rh } = viewRect();
  return [((fx * R - x0) / vw) * G.pw, ((fy * Rh - y0) / vh) * G.ph];
}
function boxToImg(lx, ly) {
  const { x0, y0, vw, vh, R, Rh } = viewRect();
  return [(x0 + lx * vw) / R, (y0 + ly * vh) / Rh];
}
const tileSeen = (r, tx, ty) => {
  const { x0, y0, vw, vh, R, Rh } = viewRect(), kx = r.w / R, ky = r.h / Rh;
  return tx * TS < (x0 + vw) * kx && (tx + 1) * TS > x0 * kx && ty * TS < (y0 + vh) * ky && (ty + 1) * TS > y0 * ky;
};
function drawView() {
  const box = $("photo");
  const on = S.view.z > 0 && !!S.photo && box.classList.contains("has");
  box.classList.toggle("zoomed", on);
  placeMark(); drawRings(); updateZoomUI();
  if (!on) return;
  const cv = $("zv"), ctx = cv.getContext("2d"), z = S.view.z, im = $("pimg");
  const { x0, y0, vw, vh, R, Rh } = viewRect();
  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--well");
  ctx.fillRect(0, 0, cv.width, cv.height);
  /* underneath: whatever picture is on the table, stretched to the full-size frame */
  if (im.naturalWidth) {
    const kx = im.naturalWidth / R, ky = im.naturalHeight / Rh;
    const sx0 = Math.max(x0, 0), sy0 = Math.max(y0, 0), sx1 = Math.min(x0 + vw, R), sy1 = Math.min(y0 + vh, Rh);
    ctx.drawImage(im, sx0 * kx, sy0 * ky, (sx1 - sx0) * kx, (sy1 - sy0) * ky,
      Math.round((sx0 - x0) * z), Math.round((sy0 - y0) * z), Math.round((sx1 - sx0) * z), Math.round((sy1 - sy0) * z));
  }
  /* on top: true render pixels from fullSizeRegion, tile by tile */
  const r = zoomFull();
  if (r) {
    const kx = r.w / R, ky = r.h / Rh;
    drawTiles(ctx, r, x0 * kx, y0 * ky, vw * kx, vh * ky, z / kx, (tx, ty) => S.view.z > 0 && zoomFull() === r && tileSeen(r, tx, ty));
  }
  $("grade").innerHTML = gradeHtml();
}
/* every tile under the view is on screen as true render pixels */
function viewTilesLoaded(r) {
  const v = viewRect(), kx = r.w / v.R, ky = r.h / v.Rh;
  const tx0 = Math.floor(Math.max(v.x0 * kx, 0) / TS), tx1 = Math.floor((Math.min((v.x0 + v.vw) * kx, r.w) - 1) / TS);
  const ty0 = Math.floor(Math.max(v.y0 * ky, 0) / TS), ty1 = Math.floor((Math.min((v.y0 + v.vh) * ky, r.h) - 1) / TS);
  for (let ty = ty0; ty <= ty1; ty++) for (let tx = tx0; tx <= tx1; tx++) {
    const t = tiles.get(r.jobId + ":" + tx + ":" + ty);
    if (!(t && t.img)) return false;
  }
  return true;
}
function placeMark() {
  const m = $("mark");
  if (!S.photo || !S.focus) { m.classList.remove("on"); return; }
  const [x, y] = imgToBox(S.focus[0], S.focus[1]);
  const inside = x >= 0 && y >= 0 && x <= G.pw && y <= G.ph;
  m.classList.toggle("on", inside);
  m.style.left = x + "px"; m.style.top = y + "px";
  const P = S.prev[S.lensId];
  const solid = P && eq(P.focus, S.focus) && P.edge === S.edge && !(S.run && S.run.kind === "preview" && !(eq(S.run.focus, S.focus) && S.run.edge === S.edge)) && !S.pvTimer && !S.pendingPrev;
  m.classList.toggle("dashed", !solid);
}
/* field rings: 0.3 and 0.8 of the way from the frame centre to the corner, drawn through the same mapping */
function drawRings() {
  const sv = $("rings");
  if (!S.photo || !S.rings) { sv.innerHTML = ""; return; }
  const v = viewRect(), hd = (Math.hypot(v.R, v.Rh) / 2) * (G.pw / v.vw), [cx, cy] = imgToBox(0.5, 0.5);
  const shapes = '<circle cx="' + cx + '" cy="' + cy + '" r="' + 0.8 * hd + '"/><circle cx="' + cx + '" cy="' + cy + '" r="' + 0.3 * hd + '"/>';
  sv.setAttribute("viewBox", "0 0 " + G.pw + " " + G.ph);
  sv.innerHTML = '<g class="rg rg-under">' + shapes + '</g><g class="rg rg-over">' + shapes + "</g>";
}
function drawAll() {
  showPicture(); drawView(); updateRail(); updateStatus(); updateEmpty();
}
function updateEmpty() {
  const mode = S.emptyMode;
  $("e1").textContent = mode === "nodepth" ? plain("S-NODEPTH-1") : mode === "unreadable" ? plain("S-UNREADABLE") : plain("S-EMPTY-1");
  $("e2").textContent = mode === "nodepth" ? plain("S-NODEPTH-2") : mode === "unreadable" ? "" : plain("S-EMPTY-2");
  $("photo").classList.toggle("noimg", !S.photo);
}

/* ================= 6. rail, status, export, drawer, keys, test panel ================= */
function buildRack() {
  const rack = $("rack");
  rack.innerHTML = S.lenses.map((L, i) => {
    return '<button class="lens" type="button" data-id="' + esc(L.id) + '" aria-pressed="false" title="' + esc(plain("S-TIP-LENS", { n: i + 1 })) + '">' +
      '<div class="row">' + (L.design ? '<span class="dn' + (L.design.length > 8 ? " own" : "") + '">' + esc(L.design) + "</span>" : "") + '<span class="fl n">' + esc(L.focalMm) + '<span class="u">mm</span></span><span class="fn n">f/' + esc(fnum(L.fNumber)) + '</span><span class="held"></span></div>' +
      '<div class="lay" aria-hidden="true"></div>' +
      '<div class="more" title="' + esc(upFirst(L.citation || "")) + '"><p>' + esc(L.line1 || "") + "</p><p>" + esc(L.line2 || "") + "</p>" +
      "<p>" + (L.apertureAssumed ? esc(STR["S-LENS-APERTURE"]) : "") + "</p><p>" + esc(STR["S-LENS-FRAMING"]) + "</p></div></button>";
  }).join("");
  rack.querySelectorAll(".lens").forEach((b) => b.addEventListener("mousedown", (e) => { e.preventDefault(); selectLens(b.dataset.id); }));
  rack.querySelectorAll(".lens").forEach((b) => { const el = b.querySelector(".lay"); layoutSvg(b.dataset.id).then((svg) => { if (svg) el.innerHTML = svg; }); });
  updateRail();
}
/* Optical layout drawing, one static file per lens: web/lenses/lens<id>.svg, made offline by a generator script in the development repository.
   Inlined (not <img>) so its currentColor follows the card colour. A lens without a file shows nothing. */
const LAYOUTS = {};
/* defence in depth before innerHTML: the file must parse as an svg and hold no script, foreignObject, link or on* attribute */
function safeSvg(t) {
  if (!t || !/^\s*<svg[\s>]/.test(t)) return false;
  const doc = new DOMParser().parseFromString(t, "image/svg+xml");
  const root = doc.documentElement;
  if (!root || root.nodeName !== "svg" || doc.getElementsByTagName("parsererror").length) return false;
  for (const el of root.querySelectorAll("*")) {
    if (/^(script|foreignobject|a|use|image|style|animate|set)$/i.test(el.localName)) return false;
  }
  for (const el of [root, ...root.querySelectorAll("*")]) {
    for (const a of el.attributes) if (/^on/i.test(a.name) || /href/i.test(a.name)) return false;
  }
  return true;
}
function layoutSvg(id) {
  if (!/^[A-Za-z0-9_.-]+$/.test(String(id))) return Promise.resolve(null);
  if (!LAYOUTS[id]) {
    LAYOUTS[id] = fetch("lenses/lens" + id + ".svg", { cache: "force-cache" })
      .then((r) => (r.ok ? r.text() : ""))
      .then((t) => (safeSvg(t) ? t.replace(/\sid="[^"]*"/g, "") : null))
      .catch(() => null);
  }
  return LAYOUTS[id];
}
function lensWord(id) {
  const r = S.run;
  if (r && r.lensId === id && r.kind === "preview" && eq(r.focus, S.focus) && r.edge === S.edge) return fmt("S-LENS-RENDERING");
  const F = S.full[id];
  if (F && eq(F.focus, S.focus) && F.edge === S.edge) { const px = Math.max(F.w, F.h); return F.scale >= 0.999 ? fmt("S-LENS-FULL") : fmt("S-LENS-REDUCED", { px }); }
  const P = S.prev[id];
  if (P && eq(P.focus, S.focus) && P.edge === S.edge) return fmt("S-LENS-PREVIEW");
  return "";
}
function updateRail() {
  document.querySelectorAll(".lens").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.id === S.lensId));
    b.querySelector(".held").innerHTML = lensWord(b.dataset.id);
  });
  /* focus readout */
  const fd = $("fdist"), fs = $("fsub"), fu = $("fused");
  if (!S.photo || !S.focus) { fd.innerHTML = "&ndash;"; fd.className = "n none"; fs.textContent = S.photo ? plain(S.armed ? "S-ARMED-HINT" : S.missed ? "S-FOCUS-PRESS-FIRST" : "S-FOCUS-PRESS") : ""; fu.innerHTML = ""; }
  else if (S.depthM === null) { fd.innerHTML = "&ndash;"; fd.className = "n none"; fs.textContent = plain("S-FOCUS-NODEPTH"); }
  else if (typeof S.depthM === "number") { fd.className = "n"; fd.innerHTML = esc(dist(S.depthM)) + '<span class="u">m</span>'; fs.textContent = plain("S-FOCUS-SUB"); }
  else { fd.className = "n"; }
  /* shown only when the focus actually used differs from the depth at the tap (to 2 decimals) */
  if (S.photo && S.focus && S.anchor && eq(S.anchor.focus, S.focus) && S.anchor.m != null &&
      !(typeof S.depthM === "number" && S.depthM.toFixed(2) === S.anchor.m.toFixed(2))) {
    fu.innerHTML = "<span>" + esc(STR["S-FOCUS-USED"]) + '</span><span class="n">' + esc(dist(S.anchor.m)) + '<span class="u">m</span></span>';
  } else fu.innerHTML = "";
  const fb = $("fset"); fb.disabled = !S.photo; fb.setAttribute("aria-pressed", String(S.armed));
  if (S.armed && S.focus) fs.textContent = plain("S-FOCUS-REPICK"); /* choosing a new spot: the old distance stays until the click */
  document.body.classList.toggle("nofocus", !!S.photo && !S.focus);
  const es = $("edge"); es.disabled = !S.photo; es.setAttribute("aria-checked", String(S.edge));
  $("edgeval").textContent = STR[S.edge ? "S-ON" : "S-OFF"];
  updateExport();
}
/* --- the focus button: arms ONE focus pick; nothing else ever sets the focus by a plain click --- */
function setArmed(on) {
  S.armed = !!on && !!S.photo; S.missed = false; document.body.classList.remove("missed");
  document.body.classList.toggle("armed", S.armed);
  updateRail(); updateStatus();
}
function armEvent(ev) { const t = FOC.next(S.armed, ev, !!S.photo); setArmed(t.armed); return t; }

/* --- status line --- */
/* a run's expected time is fixed when it starts (a full size turned into an export keeps it, so the bar never jumps back) */
function stampRun(run, size) {
  run.key = PROG.runKey(run.kind, size, run.exact ? null : S.engine); run.exp = PROG.expectedFor(S.learned, run.key); run.frac = 0; run.ph = 0;
  return run;
}
const runSecs = (r) => (now() - r.t0) / 1000;
function leftHtml(r) {
  const t = PROG.timeLeft(r.exp, runSecs(r));
  return fmt(t.id === "left" ? "S-LEFT" : "S-LONGER", { s: t.n });
}
/* "Blurring background, about 30 s left" (the export row); after a "Preview: " prefix the phase word starts lowercase */
function stageHtml(r, afterPrefix) {
  const w = fmt("ST-PH-" + PROG.phaseName(r.ph));
  return (afterPrefix ? w.charAt(0).toLowerCase() + w.slice(1) : w) + ", " + leftHtml(r);
}
const elapsedHtml = (r) => nspan(secs((now() - r.t0) / 1000)).replace("</span>", '<span class="u">s</span></span>');
const elapsedGap = (r) => '<span class="el">' + elapsedHtml(r) + "</span>"; /* 12 px after a sentence */
const PREF = { preview: "S-PREFIX-PREVIEW", full: "S-PREFIX-FULL", export: "S-PREFIX-EXPORT" };
function jobText(r) {
  if (r.bg && r.kind === "full") return fmt("S-FS-BG") + ", " + leftHtml(r); /* the automatic full size */
  return esc(STR[PREF[r.kind]]) + stageHtml(r, true);
}
function problemIcon() {
  return '<svg class="ic" viewBox="0 0 12 12" role="img" aria-label="' + esc(STR["S-ERR-ICON"]) + '"><circle class="ic-s" cx="6" cy="6" r="5.2"/><path class="ic-s" d="M6 3v3.6M6 8.4v.4"/></svg>';
}
/* while one focus pick is armed the hint leads; a running render keeps its own text after it */
function messageHtml() {
  const m = baseMessage();
  if (!S.armed || m.problem || S.opening) return m;
  const hint = fmt("S-ARMED-HINT");
  const busy = !!S.run || (S.autoAt && S.autoAt > now()); /* a run, or the countdown to the automatic full size, keeps its own text */
  return { h: busy ? hint + esc(STR["S-JOIN"]) + m.h : hint };
}
/* the time of the newest render held for the current lens and focus, or null: {kind, s, px, cpu, n} */
function shownTook() {
  let t = null;
  for (const r of [S.prev[S.lensId], S.full[S.lensId]]) if (r && r.took && eq(r.focus, S.focus) && r.edge === S.edge && !(t && t.n > r.took.n)) t = r.took;
  return t;
}
function baseMessage() {
  if (S.problem) return { h: problemIcon() + S.problem, problem: true };
  const r = S.run;
  if (S.opening) return { h: fmt("S-OPENING", { name: S.opening }) };
  if (r) {
    if (r.stopReq) {
      const age = now() - r.stopReq;
      if (age >= 1500) return { h: esc(STR["S-STOPPING-LONG"]) + elapsedGap(r) + (S.pendingPrev ? ' <span class="seg-next">' + esc(STR["S-NEXT-PREVIEW"]) + "</span>" : "") };
      if (age >= 300) return { h: esc(STR["S-STOPPING"]) + elapsedGap(r) };
    }
    let h = jobText(r);
    if (r.kind === "export" && S.pendingPrev) h += ' <span class="seg-next">' + esc(STR["S-PREVIEW-AFTER"]) + "</span>";
    return { h };
  }
  if (S.autoAt && S.autoAt > now()) return { h: fmt("S-FS-COUNTDOWN", { n: PROG.countdown(S.autoAt - now()) }) };
  const R = fullMatch(); /* only the full size of this lens and focus says something about its size */
  if (R && R.reducedBy === "lens-limit") return { h: fmt("S-FS-LENSLIMIT", { px: Math.max(R.w, R.h) }) }; /* outranks TOOSMALL */
  if (LIM.memoryReduced(R, memMax())) return { h: fmt("S-FS-MEMSMALL", { px: Math.max(R.w, R.h) }) };
  if (R && R.scale < 0.999 && Math.max(R.w, R.h) < 4096) return { h: fmt(memMax() ? "S-FS-TOOSMALL-MEM" : "S-FS-TOOSMALL") };
  if (R && R.reducedBy === "memory-cap") return { h: fmt("S-FS-CAPHINT") };
  if (S.noFullAsset) return { h: fmt("S-DEMO-NOFULL") };
  if (S.fsNoFit === [S.lensId, S.focus, S.edge].join() && !R) return { h: fmt("S-FS-PRESSF") };
  if (S.rings) return { h: fmt("S-RINGS-ON") };
  if (S.photo && !S.focus) return { h: fmt(S.missed ? "S-FOCUS-PRESS-FIRST" : "S-FOCUS-PRESS") };
  const t = shownTook();
  if (t) {
    if (t.kind === "full" && t.px) return { h: fmt(t.cpu ? "S-FS-READY-REDUCED-CPU" : "S-FS-READY-REDUCED", { px: t.px, s: secs(t.s) }) };
    const id = t.kind === "full" ? (t.cpu ? "S-FS-READY-CPU" : "S-FS-READY") : (t.cpu ? "S-PREVIEW-TOOK-CPU" : "S-PREVIEW-TOOK");
    return { h: fmt(id, { s: secs(t.s) }) };
  }
  return { h: "" };
}
function gradeHtml() {
  if (!S.photo) return "";
  const p = pickPicture();
  if (S.view.z > 0) {
    /* the label claims full-size pixels only when every tile under the view is on screen; a stale picture warning outranks the preview labels */
    const r = zoomFull();
    if (r && viewTilesLoaded(r)) return r.scale >= 0.999 ? fmt("S-GRADE-FULL", { zoom: Math.round(S.view.z * 100) }) : fmt("S-GRADE-REDUCED", { px: Math.max(r.w, r.h), pct: Math.round(r.scale * 100) });
    if (p && p.kind.indexOf("stale") === 0) return staleHtml(p);
    return r ? fmt("S-GRADE-LOADING") : fmt("S-GRADE-COARSE");
  }
  if (p.kind === "original") return fmt("S-GRADE-ORIGINAL");
  if (p.kind === "preview") return fmt("S-GRADE-PREVIEW");
  return staleHtml(p);
}
function staleHtml(p) {
  if (p.kind === "stale-lens") return fmt("S-GRADE-STALE-LENS", LENSTAG.staleParams(lensById(p.shown), lens()));
  return fmt(p.kind === "stale-edge" ? "S-GRADE-STALE-EDGE" : "S-GRADE-STALE-FOCUS");
}
function updateStatus() {
  $("grade").innerHTML = gradeHtml();
  const m = messageHtml(), msg = $("msg");
  msg.innerHTML = m.h; msg.className = m.problem ? "problem" : "";
  $("demo").innerHTML = S.stub ? esc(plain(now() < S.snapUntil ? "S-DEMO-SNAP" : "S-DEMO-SCENE")) : "";
  const n = S.notes.length + (S.unknown ? 0 : 0) + (S.unknown ? 1 : 0);
  const nt = $("notes"); nt.innerHTML = n ? fmt("S-NOTES") : ""; /* the word only: a session-long count climbs like an error count */
  nt.classList.toggle("hidden", !n); nt.title = plain("T-NOTES");
  /* progress line */
  /* time-based, forward only; 100 % for a moment when a run finishes; while a photo opens only the wheel turns */
  const pr = $("progress"), r = S.run, bar = pr.firstElementChild;
  const flash = !r && !S.opening && S.barDone > now();
  pr.classList.toggle("on", !S.opening && (!!r || flash));
  $("spin").classList.toggle("on", !!S.opening || !!r);
  if (r && !S.opening) {
    if (!r.stopReq) r.frac = PROG.barFrac(r.frac, runSecs(r), r.exp); /* stopping: the bar holds still */
    pr.classList.toggle("bg", !!r.bg && r.kind === "full");
    bar.style.width = (100 * r.frac) + "%";
  } else bar.style.width = flash ? "100%" : "";
  fitStatus();
}
function fitStatus() {
  const demo = $("demo"), notes = $("notes"), msg = $("msg");
  demo.classList.remove("hidden"); notes.classList.toggle("hidden", !notes.innerHTML);
  msg.querySelectorAll(".seg-next").forEach((e) => e.classList.remove("hidden"));
  const over = () => msg.scrollWidth > msg.clientWidth + 1;
  if (!over()) return; demo.classList.add("hidden");
  if (!over()) return; notes.classList.add("hidden");
  if (!over()) return; msg.querySelectorAll(".seg-next").forEach((e) => e.classList.add("hidden"));
}
/* --- the zoom control: level, steps, Fit, navigator, and the one honest caption --- */
const zPct = (z) => Math.round(z * 100);
function zoomCaption() {
  const r = zoomFull(), z = S.view.z;
  if (z > 0 && !r) {
    const p = pickPicture(); /* a stale-picture warning (the grade line) outranks the preview-pixels caption */
    return p && p.kind.indexOf("stale") === 0 ? "" : "<div>" + esc(STR[memMax() ? "S-ZOOM-PREVIEW-MEM" : "S-ZOOM-PREVIEW"]) + "</div>";
  }
  if (r && r.scale < 0.999) {
    const cap = r.reducedBy === "lens-limit" ? "<div>" + fmt("S-FS-LENSLIMIT", { px: Math.max(r.w, r.h) }) + "</div>" : "";
    let h = cap || "<div>" + fmt(r.reducedBy === "guard" ? "S-FS-GUARD" : "S-FS-CAP", { px: Math.max(r.w, r.h), pct: Math.round(r.scale * 100) }) + "</div>";
    if (z > 0) h += "<div>" + fmt("S-ZOOM-RENDERPX", { k: +(z / (r.w / FW())).toFixed(1) }) + "</div>";
    return h;
  }
  return "";
}
function updateZoomUI() {
  if (!S.photo) return;
  const z = S.view.z, fit = z === 0, cur = fit ? fitScale() : z;
  const lv = $("zlevel");
  lv.innerHTML = fit ? esc(STR["S-ZOOM-FIT"]) : fmt("S-ZOOM-PCT", { z: zPct(z) });
  $("zout").disabled = fit; $("zfit").hidden = fit; $("zin").disabled = cur >= ZMAX * 0.9995;
  const cap = $("zcap"), h = zoomCaption();
  cap.innerHTML = h; cap.classList.toggle("on", !!h);
  const nav = $("znav");
  nav.classList.toggle("on", !fit);
  if (fit) return;
  const A = S.photo.w / S.photo.h, NW = A >= 1 ? 132 : Math.round(132 * A), NH = A >= 1 ? Math.round(132 / A) : 132;
  nav.style.width = NW + "px"; nav.style.height = NH + "px";
  const src = $("pimg").getAttribute("src");
  if (src && $("znavimg").getAttribute("src") !== src) $("znavimg").setAttribute("src", src);
  const v = viewRect(), rs = $("zrect").style;
  /* the rectangle sits inside the 1 px border: left/top are relative to the padding box */
  rs.left = (v.x0 / v.R) * NW + "px"; rs.top = (v.y0 / v.Rh) * NH + "px";
  rs.width = Math.min(1, v.vw / v.R) * NW + "px"; rs.height = Math.min(1, v.vh / v.Rh) * NH + "px";
}

/* --- export --- */
/* middle truncation: "christmas-scene-50mm-f2.jpg" -> "christmas…50mm-f2.jpg"; the full name is in the tooltip */
const midTrunc = (n) => (n.length > 21 ? n.slice(0, 9) + "\u2026" + n.slice(-11) : n);
const expName = () => {
  const stem = S.photo ? S.photo.name.replace(/(.)\.[^.]*$/, "$1") : "photo";
  return LENSTAG.exportLabel(stem, lens(), fnum);
};
const longEdge = () => (S.xsize === "full" ? (S.photo ? Math.max(S.photo.w, S.photo.h) : 0) : +S.xsize);
function heldForExport() {
  const R = fullMatch(); if (!R) return false;
  const px = S.xsize === "full" ? Math.max(S.photo.w, S.photo.h) : +S.xsize;
  const same = Math.max(R.w, R.h) === px;
  return same || (S.xsize === "full" && R.scale >= 0.999);
}
function updateExport() {
  clampXsize();
  const ex = $("export"), can = !!S.photo && !!S.focus;
  ex.classList.toggle("open", S.xopen && can);
  document.body.classList.toggle("xopen", S.xopen && can);
  $("xform").setAttribute("aria-hidden", String(!(S.xopen && can)));
  const xo = $("xopen"); xo.disabled = !can; xo.title = plain("T-EXPORT");
  /* rows: newest first; with a protected row running, that row and one earlier */
  const running = S.exports.find((e) => e.state === "running");
  let rows = S.exports.slice(0, 3); if (running) rows = [running].concat(S.exports.filter((e) => e !== running).slice(0, 1));
  $("xrows").innerHTML = rows.map((e, i) => {
    const idx = S.exports.indexOf(e);
    if (e.state === "running") {
      const stop = S.run && S.run.kind === "export" && S.run.stopReq ? (now() - S.run.stopReq >= 1500 ? STR["S-STOPPING-LONG"] : STR["S-STOPPING"]) : null;
      const rr = S.run && S.run.kind === "export" ? S.run : null;
      return '<div class="xrow run"><div class="l1"><span class="name" title="' + esc(e.name) + '">' + esc(midTrunc(e.name)) + '</span><button class="act link" type="button" data-x="cancel" title="' + esc(plain("T-STOP-EXPORT")) + '">' + esc(STR["S-X-CANCEL"]) + "</button></div>" +
        '<div class="l2">' + (stop ? esc(stop) + (rr ? elapsedGap(rr) : "") : rr ? stageHtml(rr) : "") + '</div><div class="l3">' + esc(STR["S-X-PROTECTED"]) + "</div></div>";
    }
    const word = e.state === "saved" ? "S-X-SAVED" : e.state === "cancelled" ? "S-X-CANCELLED" : "S-X-FAILED";
    const tag = e.state === "saved" ? 'button type="button" data-x="reveal" data-i="' + idx + '" title="' + esc(e.name + "\n" + plain("S-TIP-REVEAL")) + '"' : 'div title="' + esc(e.name) + '"';
    return '<div class="xrow"><div class="l1">' + "<" + tag + ' class="name">' + esc(midTrunc(e.name)) + "</" + tag.split(" ")[0] + "><span>" + esc(STR[word]) + "</span></div></div>";
  }).join("");
  /* form */
  const l = lens();
  $("xsum").innerHTML = l ? fmt("S-X-SUMMARY", { focal: l.focalMm, n: fnum(l.fNumber), dist: S.depthM ? dist(S.depthM) : "" }).replace(/ f\/(?=,)/, "") : "";
  const lim = lensOverCap();
  $("xseg").innerHTML = [["full", "S-X-FULL"], ["4096", "S-X-4096"], ["2048", "S-X-2048"]].map(([v, id]) => {
    const off = !sizeAllowed(v);
    return '<button type="button" role="radio" data-v="' + v + '" aria-checked="' + (S.xsize === v) + '"' + (off ? " disabled" : "") + ' title="' + esc(plain(off ? (lim ? "T-SEG-LENSLIMIT" : "T-SEG-MEMLIMIT") : "T-SEG")) + '">' + esc(STR[id]) + "</button>";
  }).join("");
  $("xseg").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { if (b.disabled) return; S.xsize = S.xwant = b.dataset.v; updateExport(); }));
  $("xedge").innerHTML = fmt("S-X-LONGEDGE", { px: longEdge() }) + (memMax() && !lim ? "<br>" + fmt("S-X-MEMLIMIT", { px: memMax() }) : "");
  const held = S.photo && S.focus && heldForExport();
  let hh = fmt(held ? "S-X-HELD" : "S-X-NEW");
  const shown = S.photo && S.focus ? pickPicture() : null;
  if (shown && shown.kind === "stale-edge") hh += " " + fmt("S-GRADE-STALE-EDGE");
  else if (srStale() === "focus" || (shown && shown.kind.indexOf("stale") === 0)) hh += " " + fmt("S-X-STALE");
  $("xheld").innerHTML = hh;
  $("xcancel").title = plain("T-XCANCEL-FORM"); $("xgo").title = plain("T-XGO");
  $("xrows").querySelectorAll("[data-x]").forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.x === "cancel") cancelExport();
    else { const e = S.exports[+b.dataset.i]; if (e && e.path) B.revealInFinder(e.path).catch(() => {}); }
  }));
}
function openExport(on) {
  if (on && !(S.photo && S.focus)) return;
  if (on) setArmed(false); /* an open form and an armed pick never overlap: Esc closes the form */
  S.xopen = on; clampXsize(); updateExport();
  if (on) setTimeout(() => { const s = $("xseg").querySelector('[aria-checked="true"]'); if (s) s.focus(); }, 0);
}
async function doExport() {
  if (!S.photo || !S.focus) return;
  userAction(); clampXsize();
  const size = S.xsize === "full" ? "full" : +S.xsize, exact = false; /* exports are tiled; the exact engine is only the page's retry after a tiled refusal */
  const row = { name: expName(), state: "running", path: null };
  S.xopen = false;
  S.exports.unshift(row);
  const saveIt = async (jobId) => {
    try {
      const r = await B.saveFullSize(jobId);
      if (r && r.path) { row.state = "saved"; row.path = r.path; }
      else if (r && r.cancelled) row.state = "cancelled";
      else { row.state = "failed"; S.problem = esc(STR["S-ERR-SAVE"]); }
    } catch (e) { row.state = "failed"; S.problem = esc(STR["S-ERR-SAVE"]); }
    updateExport(); updateStatus();
  };
  if (heldForExport()) { row.state = "running"; row.saving = true; updateExport(); await saveIt(fullMatch().jobId); return; }
  const r = S.run;
  if (r && r.kind === "full" && r.lensId === S.lensId && eq(r.focus, S.focus) && r.edge === S.edge && r.jobId != null && !r.stopReq) {
    try { await B.protect(r.jobId); } catch (e) { /* fall through to queue */ }
    r.kind = "export"; r.bg = false; r.row = row; r.exportSize = size; updateExport(); updateStatus(); return;
  }
  /* a new protected job; it pre-empts a running preview or view, which is re-queued */
  if (r && r.kind !== "export") { S.pendingPrev = r.kind === "preview" || S.pendingPrev; if (r.kind === "full") S.pendingFull = { size: "full" }; requestStop(r); S.pendingExport = { row, size, exact, lensId: S.lensId, focus: S.focus.slice(), edge: S.edge }; }
  else if (r) { S.pendingExport = { row, size, exact, lensId: S.lensId, focus: S.focus.slice(), edge: S.edge }; }
  else startExportJob({ row, size, exact, lensId: S.lensId, focus: S.focus.slice(), edge: S.edge });
  updateExport(); updateStatus();
}
function startExportJob(x, prev) {
  S.pendingExport = null;
  const run = PROG.inherit(stampRun({ kind: "export", jobId: null, lensId: x.lensId, focus: x.focus, edge: x.edge, t0: now(), row: x.row, exportSize: x.size, stage: "prepare" }, x.size), prev);
  S.run = run;
  /* a request names the edge lights setting only when it is off: on is the bridge's default */
  B.startFullSize({ imageId: S.photo.imageId, lensId: x.lensId, focusXY: x.focus, size: x.size, exact: x.exact, forExport: true, ...(x.edge === false && { edgeLights: false }) }).then((r) => {
    if (!r || r.error || r.jobId == null) {   /* a refused start (e.g. a retry size the bridge rejects): end the row, say why */
      x.row.state = "failed"; jobEnded(run); showError({ kind: (r && r.error) || "internal" }); updateExport(); updateStatus(); return;
    }
    run.jobId = r.jobId; if (run.cancelNow) B.cancel(run.jobId).catch(() => {});
  }).catch(() => { jobEnded(run); x.row.state = "failed"; S.problem = esc(STR["S-ERR-SAVE"]); updateExport(); updateStatus(); });
  updateExport(); updateStatus();
}
function cancelExport() {
  const r = S.run; if (r && r.kind === "export") requestStop(r);
}

/* --- drawer, keys, test panel --- */
function addNote(evt) {
  const code = evt.code, p = evt.params || {};
  const known = ["depth-lidar", "hdr-tone", "sdr", "engine-fast", "engine-exact", "sharpness"];
  if (code === "demo-predates") return logLine(fmt("S-DEMO-PREDATES"));
  if (code === "reduced") return logLine(fmt("S-LOG-REDUCED", { px: p.px }));
  if (code === "lens-limit") return logLine(fmt("S-NOTE-LENSLIMIT", { px: p.px }));
  if (code === "exact-retry") return logLine(fmt("S-LOG-EXACT-RETRY"));
  if (known.indexOf(code) >= 0) return logLine(fmt("S-LOG-" + code, p));
  S.unknown++; renderDrawer(); updateStatus();
}
/* step counts live in the Notes drawer only: one line per run, updated in place */
function stepLog(run, k, n) {
  if (!run.stepNote) { run.stepNote = { t: (now() - T0) / 1000, h: "" }; S.notes.push(run.stepNote); PROG.capNotes(S.notes, NOTES_MAX); }
  run.stepNote.h = esc(STR[PREF[run.kind]]) + fmt("S-LOG-STEP", { k, n });
  renderDrawer();
}
const NOTES_MAX = 200;
function logLine(h) { S.notes.push({ t: (now() - T0) / 1000, h }); PROG.capNotes(S.notes, NOTES_MAX); renderDrawer(); updateStatus(); }
function renderDrawer() {
  const lines = S.notes.map((n) => '<div class="dl"><span class="ts n">' + esc(secs(n.t)) + '<span class="u">s</span></span><span>' + n.h + "</span></div>");
  if (S.unknown) lines.push('<div class="dl"><span class="ts n"></span><span>' + fmt(S.unknown === 1 ? "S-LOG-UNKNOWN-ONE" : "S-LOG-UNKNOWN", { n: S.unknown }) + "</span></div>");
  $("dlines").innerHTML = lines.join("");
  $("dlines").scrollTop = 1e9;
}
function toggleDrawer(on) {
  if (on) setArmed(false);
  S.drawerOn = on; $("drawer").classList.toggle("on", on); $("drawer").setAttribute("aria-hidden", String(!on));
}
function buildKeys() {
  $("keys").innerHTML = '<div class="kt">' + esc(STR["K-TITLE"]) + "</div>" + STR["K-ROWS"].map((r) => '<div class="kr"><span class="kk">' + esc(r[0]) + '</span><span class="ka">' + esc(r[1]) + "</span></div>").join("");
}
function toggleKeys(on) { if (on) setArmed(false); S.keysOn = on; $("keys").classList.toggle("on", on); $("keys").setAttribute("aria-hidden", String(!on)); }
function buildTP() {
  $("tp").innerHTML = STR["D-GROUPS"].map(([g, items]) => '<div class="tg">' + esc(g) + "</div>" + items.map(([k, lab]) =>
    '<button class="btn" type="button" data-d="' + k + '"><span>' + esc(lab) + "</span></button>").join("")).join("") +
    '<div class="tf">' + esc(STR["S-DEMO-PREDATES"]) + "</div>";
  $("tp").querySelectorAll("[data-d]").forEach((b) => b.addEventListener("click", () => debugForce(b.dataset.d)));
}
function toggleTP(on) { if (!S.stub) return; if (on) setArmed(false); S.tpOn = on; $("tp").classList.toggle("on", on); $("tp").setAttribute("aria-hidden", String(!on)); }
async function debugForce(name) {
  if (name === "fs-mode-toggle") { S.fmode = S.fmode === "auto" ? "fonly" : "auto"; cancelAuto(); updateStatus(); if (S.fmode === "auto") scheduleAuto(); }
  let res = null;
  try { res = await B.debugForce(name); } catch (e) { /* ignore */ }
  if (res && res.lenses) await loadLenses();
  if (res && res.open) await openPath(res.open);
  if (res && res.noFullAsset != null) S.noFullAsset = !!res.noFullAsset;
  updateStatus();
}

/* ================= 7. job control and bridge events ================= */
let T0 = now();
async function loadLenses() {
  const ls = await B.listLenses();
  S.lenses = (ls || []).map((l) => Object.assign({ apertureAssumed: false }, l));
  if (!lensById(S.lensId)) S.lensId = S.lenses.length ? S.lenses[0].id : null;
  buildRack(); drawAll();
}
function selectLens(id) {
  if (id === S.lensId || !lensById(id)) return;
  userAction(); S.lensId = id; S.autoOff = false; S.noFit = ""; clampXsize();
  const P = S.prev[id], r = S.run;
  const mine = r && !r.stopReq && r.kind !== "export" && r.lensId === id && eq(r.focus, S.focus) && r.edge === S.edge; /* this lens's render is still running */
  if (S.photo && S.focus && !mine && !(P && eq(P.focus, S.focus) && P.edge === S.edge)) schedulePreview(0);
  else {
    /* nothing to start for this lens: drop what an earlier switch queued, and stop another lens's render (never an export) */
    clearTimeout(S.pvTimer); S.pvTimer = 0; S.pendingPrev = false; S.pendingFull = null;
    if (r && r.kind !== "export" && r.lensId !== id) requestStop(r);
    scheduleAuto();
  }
  drawAll();
}
/* The Edge lights switch. Like a lens switch: a held preview that matches is shown at once, else the preview is made
   again. A preview or full size made with the other setting is stopped; an export keeps the setting it started with. */
function setEdge(on) {
  if (on === S.edge) return;
  userAction(); S.edge = on; S.autoOff = false; S.noFit = "";
  if (!on) logLine(fmt("S-LOG-EDGE-OFF"));
  S.pendingFull = null;
  const r = S.run, P = S.prev[S.lensId];
  if (r && r.kind !== "export" && r.edge !== on) requestStop(r);
  if (S.photo && S.focus) {
    if (!(P && eq(P.focus, S.focus) && P.edge === on)) schedulePreview(400);
    else { clearTimeout(S.pvTimer); S.pvTimer = 0; S.pendingPrev = false; scheduleAuto(); }
  }
  drawAll();
}
function schedulePreview(delay) {
  clearTimeout(S.pvTimer); cancelAuto();
  S.pvTimer = setTimeout(() => { S.pvTimer = 0; requestPreview(); }, delay == null ? 400 : delay);
  updateStatus(); placeMark();
}
function requestPreview() {
  clearTimeout(S.pvTimer); S.pvTimer = 0;
  if (!S.photo || !S.focus) return;
  const P = S.prev[S.lensId];
  const r = S.run;
  if (r) {
    S.pendingPrev = true;
    if (r.kind !== "export") requestStop(r);
    updateStatus(); placeMark(); return;
  }
  startPreviewNow();
}
function startPreviewNow(exact) {
  S.pendingPrev = false;
  const run = stampRun({ kind: "preview", jobId: null, lensId: S.lensId, focus: S.focus.slice(), edge: S.edge, t0: now(), stage: "read-photo", exact: !!exact });
  S.run = run;
  const req = { imageId: S.photo.imageId, lensId: run.lensId, focusXY: run.focus, ...(run.edge === false && { edgeLights: false }) };
  if (exact) req.exact = true;
  B.startPreview(req).then((r) => { run.jobId = r.jobId; if (run.cancelNow) B.cancel(run.jobId).catch(() => {}); })
    .catch((e) => { jobEnded(run); showError({ kind: "internal", exc: (e && e.name) || "Error" }); });
  updateRail(); updateStatus(); placeMark();
}
function startFull(size, exact) {
  cancelAuto();
  if (!S.photo || !S.focus) return;
  const r = S.run;
  if (r) { S.pendingFull = { size }; if (r.kind !== "export") requestStop(r); updateStatus(); return; }
  startFullNow(size, exact);
}
function startFullNow(size, exact, prev) {
  S.pendingFull = null; S.fsNoFit = false; S.noFullAsset = false;
  const run = PROG.inherit(stampRun({ kind: "full", jobId: null, lensId: S.lensId, focus: S.focus.slice(), edge: S.edge, t0: now(), stage: "read-photo", size, exact: !!exact, bg: size === "auto" }, size), prev);
  S.run = run;
  B.startFullSize({ imageId: S.photo.imageId, lensId: run.lensId, focusXY: run.focus, size, exact: !!exact, forExport: false, ...(run.edge === false && { edgeLights: false }) }).then((r) => {
    if (r && r.error) { refused(run); jobEnded(run); showError({ kind: r.error }); updateStatus(); return; }
    if (!r || r.jobId == null) {
      refused(run); jobEnded(run);
      if (size !== "auto") showError({ kind: "internal" });
      updateStatus(); return;
    }
    run.jobId = r.jobId; if (run.cancelNow) B.cancel(run.jobId).catch(() => {});
  }).catch((e) => { refused(run); jobEnded(run); showError({ kind: "internal", exc: (e && e.name) || "Error" }); });
  updateRail(); updateStatus();
}
/* An automatic full size that failed (run.bg, kept by its retries). Call before anything that schedules the next automatic
   start, or the countdown repeats for ever. A stopped or replaced run is not a failure. */
function refused(run) { if (run.bg && !run.stopReq) S.fsNoFit = S.noFit = [run.lensId, run.focus, run.edge].join(); }
function scheduleAuto() {
  cancelAuto();
  if (S.fmode !== "auto" || S.autoOff || !S.photo || !S.focus || S.run) return;
  if (fullMatch() || S.pendingPrev || S.pvTimer) return;
  if (S.noFit === [S.lensId, S.focus, S.edge].join()) return; /* already refused: the status says to press F */
  const P = S.prev[S.lensId]; if (!(P && eq(P.focus, S.focus) && P.edge === S.edge)) return;
  S.autoAt = now() + 3000; /* the status line counts down to it (3, 2, 1) */
  S.autoTimer = setTimeout(() => { S.autoAt = 0; if (!S.run && !fullMatch()) startFull("auto"); else updateStatus(); }, 3000);
}
function cancelAuto() { clearTimeout(S.autoTimer); S.autoAt = 0; }
function requestStop(run) {
  if (run.stopReq) return;
  run.stopReq = now();
  if (run.jobId != null) B.cancel(run.jobId).catch(() => {}); else run.cancelNow = true;
  setTimeout(updateAll, 310); setTimeout(updateAll, 1510);
  updateAll();
}
function updateAll() { updateStatus(); updateZoomUI(); updateExport(); }
function jobEnded(run) {
  if (S.run !== run) return;
  S.run = null;
  if (S.pendingExport) { startExportJob(S.pendingExport); return; }
  if (S.pendingPrev && S.photo && S.focus) { startPreviewNow(); return; }
  if (S.pendingFull) { const f = S.pendingFull; startFullNow(f.size); return; }
  scheduleAuto();
  updateAll(); updateRail(); placeMark();
}
function showError(e) {
  const k = e.kind;
  let internal = false;
  if (k === "memory") S.problem = e.suggestionPx ? fmt("S-ERR-MEMORY", { px: e.suggestionPx }) : fmt("S-ERR-MEMORY-NOSUGGEST");
  else if (k === "unreadable") S.problem = fmt("S-UNREADABLE");
  else if (k === "no-depth") S.problem = fmt("S-NODEPTH-1") + " " + fmt("S-NODEPTH-2");
  else if (k === "bad-input") S.problem = fmt("S-ERR-BADINPUT");
  else { S.problem = fmt(LIM.crashId(!!(S.lastPrev || S.lastFull))); internal = true; }
  /* the exception class name goes into the log line only */
  logLine(internal ? fmt("S-LOG-ERR-INTERNAL", { exc: e.exc || "Error" }) : S.problem); updateStatus();
}

/* why the CPU stood in for the GPU: the Notes line for each engineReason */
const CPU_LINE = { "no-mlx": "S-LOG-CPU-NOMLX", "no-metal": "S-LOG-CPU-NOMETAL", memory: "S-LOG-CPU-MEMORY",
  "gpu-error": "S-LOG-CPU-FAILED", "gpu-died": "S-LOG-CPU-FAILED", forced: "S-LOG-CPU-FORCED" };
async function onDone(evt, run) {
  const kind = evt.kind || run.kind;
  const elapsed = evt.elapsedS != null ? evt.elapsedS : (now() - run.t0) / 1000;
  if (evt.settings && evt.settings.engine) S.engine = PROG.noteEngine(run, S.learned, evt.settings.engine, S.engine);
  if (run.stopReq && run.kind !== "export") { jobEnded(run); return; } /* cached, not shown */
  /* only a real finish teaches the expected time (stopped, cancelled, failed and demo-without-pixels runs do not) */
  const learnIt = () => { if (!run.stopReq) { if (!run.mixed) PROG.learnFrom(S.learned, run.key, evt.elapsedS, runSecs(run)); S.barDone = now() + 250; setTimeout(updateStatus, 260); } };
  /* the CPU stood in for the GPU (the demo and the exact engine send no reason) */
  const st = evt.settings || {}, cpu = st.engine === "tiled" && !!st.engineReason;
  const sayCpu = () => { /* each sentence once per session */
    const id = cpu && CPU_LINE[st.engineReason];
    if (id && !S.cpuSaid.has(id)) { S.cpuSaid.add(id); logLine(fmt(id)); }
  };
  if (run.kind === "preview") {
    learnIt(); sayCpu();
    if (evt.imageUrl) {
      const entry = { url: evt.imageUrl, focus: run.focus, edge: run.edge, lensId: run.lensId, w: evt.w, h: evt.h,
        took: { kind: "preview", s: elapsed, cpu, n: ++S.tookN } };
      try { await loadImg(evt.imageUrl); } catch (e) { /* show anyway */ }
      S.prev[run.lensId] = entry; S.lastPrev = entry;
    }
    if (evt.anchorM != null || evt.anchorM === null) S.anchor = { focus: run.focus, m: evt.anchorM };
    S.run = null; showPicture(); drawAll();
    afterEnd();
    return;
  }
  /* full size or export */
  const R = { jobId: evt.jobId, lensId: run.lensId, focus: run.focus, edge: run.edge, w: evt.w, h: evt.h, scale: evt.scale != null ? evt.scale : 1,
    anchorM: evt.anchorM, reducedBy: evt.reducedBy || null, settings: evt.settings || {}, elapsedS: elapsed };
  if (evt.demoNoFull || (!evt.w && !evt.h)) { S.noFullAsset = true; refused(run); S.run = null; afterEnd(); return; }
  learnIt(); sayCpu();
  S.full[run.lensId] = R; S.lastFull = R;
  if (R.anchorM != null) S.anchor = { focus: run.focus, m: R.anchorM };
  if (run.kind === "full") { const px = R.reducedBy ? Math.max(R.w, R.h) : 0; R.took = { kind: "full", s: elapsed, px, cpu, n: ++S.tookN }; S.lastFullTime = elapsed;
    /* the status line gives way to the next preview, so the result line is always kept in the log drawer */
    logLine(px ? fmt(cpu ? "S-FS-TOOK-REDUCED-CPU" : "S-FS-TOOK-REDUCED", { px, s: secs(elapsed) })
      : fmt(cpu ? "S-FS-TOOK-CPU" : "S-FS-TOOK", { s: secs(elapsed) })); }
  if (run.row && run.kind === "export") {
    S.run = null; /* save the held result */
    try {
      const r = await B.saveFullSize(R.jobId);
      if (r && r.path) { run.row.state = "saved"; run.row.path = r.path; }
      else if (r && r.cancelled) run.row.state = "cancelled";
      else { run.row.state = "failed"; S.problem = esc(STR["S-ERR-SAVE"]); }
    } catch (e) { run.row.state = "failed"; S.problem = esc(STR["S-ERR-SAVE"]); }
  }
  S.run = null;
  /* the "Rendered at N px" log line comes from the bridge's "reduced" note, once */
  drawAll(); afterEnd({ lensId: run.lensId, focus: run.focus, edge: run.edge });
}
/* auto: a full-size or export render just finished for this lens and focus */
function afterEnd(auto) {
  if (S.pendingExport) { startExportJob(S.pendingExport); return; }
  if (S.pendingPrev && S.photo && S.focus) { startPreviewNow(); return; }
  if (S.pendingFull) { const f = S.pendingFull; startFullNow(f.size); return; }
  /* the photo must not sit on the original (or an older picture) beside a finished render: make the preview for the same lens and focus */
  if (auto && S.photo && S.focus && auto.lensId === S.lensId && eq(auto.focus, S.focus) && auto.edge === S.edge) {
    const P = S.prev[S.lensId];
    if (!(P && eq(P.focus, S.focus) && P.edge === S.edge)) { startPreviewNow(); return; }
  }
  updateAll(); updateRail(); placeMark(); scheduleAuto();
}
window.bridgeEvent = function (evt) {
  if (!evt || !evt.type) return;
  try { handleEvent(evt); } catch (e) { if (window.console) console.error(e); }
};
function handleEvent(evt) {
  const run = S.run;
  if (evt.type === "note") { addNote(evt); return; }
  /* a job that already sent its end event never speaks again (a late "stopping" notice must not be adopted by the run that follows it) */
  if (evt.jobId != null && S.ended.has(evt.jobId)) return;
  if (evt.jobId != null && (evt.type === "done" || evt.type === "error" || evt.type === "cancelled")) S.ended.add(evt.jobId);
  if (!run) return;
  if (run.jobId == null && evt.jobId != null) run.jobId = evt.jobId;
  if (evt.jobId != null && run.jobId != null && evt.jobId !== run.jobId) return;
  if (evt.type === "progress") {
    if (evt.engine) S.engine = PROG.noteEngine(run, S.learned, evt.engine, S.engine);
    run.stage = evt.stage || run.stage;
    run.ph = PROG.nextPhase(run.ph, run.stage, evt.step, evt.steps);
    if (evt.stage === "blur" && evt.steps) stepLog(run, evt.step, evt.steps);
    if (evt.stopping && !run.stopReq) run.stopReq = now();
    updateAll(); return;
  }
  if (evt.type === "done") { onDone(evt, run); return; }
  if (evt.type === "cancelled") {
    if (run.row) { run.row.state = "cancelled"; }
    jobEnded(run); updateAll(); return;
  }
  if (evt.type === "error") {
    if (run.kind === "full" && run.stopReq) { jobEnded(run); updateAll(); return; } /* stopped or replaced: as if cancelled */
    const k = evt.kind;
    if (k === "memory" && evt.suggestionPx && run.kind !== "preview" && !run.retried && !S.retried[run.jobId]) {
      S.retried[run.jobId] = true;
      const was = run; S.run = null;
      /* the retry continues the same run (clock, expected time, bar floor, background flag) before its first status update */
      if (was.kind === "export") startExportJob({ row: was.row, size: evt.suggestionPx, exact: false, edge: was.edge, lensId: was.lensId, focus: was.focus }, was);
      else startFullNow(evt.suggestionPx, false, was);
      if (S.run) S.run.retried = true;
      return;
    }
    if (k === "tiled-refused" && !run.exact) {
      logLine(fmt("S-LOG-EXACT-RETRY")); S.run = null;
      if (run.kind === "preview") startPreviewNow(true); else if (run.kind === "full") { startFullNow(run.size, true); S.run.bg = run.bg; } /* run.size can be a retry's px */
      else startExportJob({ row: run.row, size: run.exportSize, exact: true, lensId: run.lensId, focus: run.focus, edge: run.edge });
      return;
    }
    if (run.row) run.row.state = "failed";
    if (k === "tiled-refused") { S.problem = fmt("S-ERR-INTERNAL"); logLine(fmt("S-LOG-ERR-INTERNAL", { exc: evt.exc || "Error" })); }
    else showError(evt);
    refused(run); jobEnded(run); updateAll();
  }
}

/* --- open --- */
async function chooseAndOpen() {
  userAction();
  try { const p = await B.chooseImage(); if (p) await openPath(p); } catch (e) { showError({ kind: "internal", exc: (e && e.name) || "Error" }); }
}
async function openPath(path) {
  const base = String(path).split(/[\\/]/).pop();
  S.opening = base; updateStatus();
  let r;
  try { r = await B.openImage(path); } catch (e) { r = { error: "unreadable" }; }
  S.opening = null;
  if (!r || r.error) {
    const k = r && r.error;
    if (S.photo) { S.problem = k === "no-depth" ? fmt("S-NODEPTH-1") + " " + fmt("S-NODEPTH-2") : fmt("S-UNREADABLE"); }
    else S.emptyMode = k === "no-depth" ? "nodepth" : "unreadable";
    drawAll(); return;
  }
  clearTimeout(S.pvTimer); cancelAuto(); S.pvTimer = 0;
  if (S.run && S.run.kind !== "export" && S.run.jobId != null) B.cancel(S.run.jobId).catch(() => {});
  if (S.run && S.run.kind !== "export") S.run = null;
  lastTap = null;
  S.photo = { imageId: r.imageId, name: r.name || base, w: r.w, h: r.h, originalUrl: r.originalUrl, memMaxPx: r.memMaxPx || 0 };
  S.emptyMode = null; S.focus = null; S.depthM = undefined; S.anchor = null; S.autoOff = false; S.edge = true; setArmed(false);
  S.prev = {}; S.lastPrev = null; S.full = {}; S.lastFull = null; S.problem = null;
  S.view = { z: 0, cx: 0.5, cy: 0.5 }; S.noFullAsset = false; S.fsNoFit = false; S.noFit = ""; S.pendingPrev = false; S.pendingFull = null; S.retried = {};
  tiles.clear(); failCount.clear(); deadJobs.clear(); S.pbox = null;
  document.title = S.photo.name;
  picWanted = null; layout(); showPicture();
}

/* --- focus --- */
let focusSeq = 0;
function setFocus(fx, fy, noPreview) {
  userAction(); S.autoOff = false; S.noFit = "";
  S.focus = [clamp(fx, 0, 1), clamp(fy, 0, 1)]; S.depthM = S.depthM === undefined ? undefined : S.depthM;
  const f = S.focus.slice(), seq = ++focusSeq;
  B.focusInfo(S.photo.imageId, f[0], f[1]).then((r) => {
    if (seq !== focusSeq) return;
    if (r && r.snapXY) { S.focus = [r.snapXY[0], r.snapXY[1]]; S.snapUntil = now() + 4000; setTimeout(updateStatus, 4050); schedulePreview(400); }
    S.depthM = r && r.depthM != null ? r.depthM : null; updateRail(); updateStatus(); placeMark();
  }).catch(() => { S.depthM = null; updateRail(); });
  updateRail(); placeMark();
  if (!noPreview) schedulePreview(400);
}

/* ================= 8. input =================
   Pointer rules, in one place:
   - At Fit, a click sets the focus point at once (the mark moves with the click). A second click within 500 ms and 8 px is a
     double-click: it puts the focus back where it was, cancels the preview the first click started, and toggles Fit / 100 % at that point.
   - Zoomed, a drag of 5 px or more pans. A click without a drag does nothing: panning must never move the focus.
     Option-click sets the focus point while zoomed (at once).
   - Space-drag pans like a plain drag; Space never sets focus.
   - A press that moves less than 5 px is a click; one that moves 5 px or more is a drag and never a click, at any zoom. */
const TAP_PX = 5, DBL_MS = 500, DBL_PX = 8;
let lastTap = null, drag = null, spaceDown = false, navDrag = false, panT = 0;
const boxRect = () => $("photo").getBoundingClientRect();
const boxFrac = (e) => { const r = boxRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; };
const effZ = () => (S.view.z === 0 ? fitScale() : S.view.z);

/* move the view centre, kept inside the frame (a view larger than the frame stays centred) */
function setCenter(cx, cy) {
  const v = viewRect(), hx = v.vw / 2 / v.R, hy = v.vh / 2 / v.Rh;
  S.view.cx = v.vw >= v.R ? 0.5 : clamp(cx, hx, 1 - hx);
  S.view.cy = v.vh >= v.Rh ? 0.5 : clamp(cy, hy, 1 - hy);
}
/* a pan or continuous zoom is in progress: tiles for the new place are requested when it has been still for 140 ms */
function panned() {
  deferTiles = true; clearTimeout(panT);
  panT = setTimeout(() => { deferTiles = false; scheduleDraw(); }, 140);
  scheduleDraw();
}
/* zoom to z (device px per full-size px; 0 or below the fit scale is Fit) so that frame point img stays under box fraction box */
function zoomTo(z, img, box) {
  if (!S.photo) return;
  if (z <= fitScale() * 1.0005) S.view = { z: 0, cx: 0.5, cy: 0.5 };
  else {
    z = Math.min(z, ZMAX);
    const vw = G.pw * dpr() / z, vh = G.ph * dpr() / z;
    S.view = { z, cx: img[0] - (box[0] - 0.5) * vw / FW(), cy: img[1] - (box[1] - 0.5) * vh / FH() };
    normView();
  }
  drawAll();
}
/* what a zoom keeps still: the pointer if it is over the photo, else (at Fit) the focus point, else the view centre */
function anchorPoint(ui) {
  if (!ui && S.pbox) return { img: boxToImg(S.pbox[0], S.pbox[1]), box: S.pbox };
  if (S.view.z > 0) return { img: boxToImg(0.5, 0.5), box: [0.5, 0.5] };
  if (S.focus) {
    const [x, y] = imgToBox(S.focus[0], S.focus[1]);
    return { img: S.focus.slice(), box: [x / G.pw, y / G.ph] };
  }
  return { img: [0.5, 0.5], box: [0.5, 0.5] };
}
function toggleZoom(a, ui) {
  if (!S.photo) return;
  if (S.view.z !== 0) zoomTo(0); else { const t = a || anchorPoint(ui); zoomTo(1, t.img, t.box); }
}
function stepZoom(dir, ui) {
  if (!S.photo) return;
  const cur = effZ(), fit = fitScale(), stops = [0.5, 1, 2, 4].filter((v) => v > fit * 1.001);
  let next;
  if (dir > 0) next = stops.find((v) => v > cur * 1.001);
  else { if (S.view.z === 0) return; const lower = stops.filter((v) => v < cur * 0.999); next = lower.length ? lower[lower.length - 1] : 0; }
  if (next == null) return;
  const a = anchorPoint(ui); zoomTo(next, a.img, a.box);
}
function zoomAtClient(z, clientX, clientY) {
  const r = boxRect(), box = [(clientX - r.left) / r.width, (clientY - r.top) / r.height];
  S.pbox = box; panned();
  zoomTo(clamp(z, fitScale(), ZMAX), boxToImg(box[0], box[1]), box);
}
function nudge(k, big) {
  if (S.view.z === 0) return;
  const v = viewRect(), f = big ? 0.5 : 0.1;
  const dx = k === "ArrowLeft" ? -1 : k === "ArrowRight" ? 1 : 0, dy = k === "ArrowUp" ? -1 : k === "ArrowDown" ? 1 : 0;
  setCenter(S.view.cx + (dx * f * v.vw) / v.R, S.view.cy + (dy * f * v.vh) / v.Rh); panned();
}
function onTap(e) {
  const box = boxFrac(e), img = boxToImg(box[0], box[1]);
  const tNow = now(), lt = lastTap, dbl = !!lt && tNow - lt.t < DBL_MS && Math.hypot(e.clientX - lt.x, e.clientY - lt.y) < DBL_PX;
  const c = FOC.click(S.armed, { altKey: e.altKey, ctrlKey: e.ctrlKey }, dbl);
  if (c.action === "ignore") return; /* ctrl-click: never a focus pick, the arm stays */
  if (c.action === "direct" || c.action === "pick") { /* Option-click, or the click that uses the arm: a focus pick, never part of a double-click */
    lastTap = null; setArmed(false); setFocus(img[0], img[1]); return;
  }
  if (c.action === "zoom") { lastTap = null; toggleZoom({ img, box }); return; }
  if (!S.focus) { S.missed = true; document.body.classList.add("missed"); updateRail(); updateStatus(); } /* before the first focus only: point at the button; nothing arms, nothing renders */
  lastTap = { t: tNow, x: e.clientX, y: e.clientY }; /* a plain click while not armed does nothing but time a possible double-click */
}
function bindPhoto() {
  const box = $("photo");
  box.title = plain("T-PHOTO");
  box.addEventListener("pointermove", (e) => {
    if (!S.photo) return;
    S.pbox = boxFrac(e);
    if (!drag) return;
    if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) >= TAP_PX) {
      drag.moved = true;
      if (S.view.z > 0) document.body.classList.add("panning");
    }
    if (drag.moved && S.view.z > 0) {
      const k = dpr() / S.view.z;
      setCenter(drag.cx - ((e.clientX - drag.x) * k) / FW(), drag.cy - ((e.clientY - drag.y) * k) / FH()); panned();
    }
  });
  box.addEventListener("pointerleave", () => { S.pbox = null; });
  box.addEventListener("pointerdown", (e) => {
    if (!S.photo || e.button !== 0) return;
    drag = { x: e.clientX, y: e.clientY, cx: S.view.cx, cy: S.view.cy, moved: false };
    try { box.setPointerCapture(e.pointerId); } catch (err) { /* no live pointer (synthetic event) */ }
  });
  const end = () => { drag = null; document.body.classList.remove("panning"); };
  box.addEventListener("pointercancel", end);
  box.addEventListener("lostpointercapture", end);
  box.addEventListener("pointerup", (e) => {
    const d = drag; end();
    if (d && !d.moved && !spaceDown && e.button === 0) onTap(e);
  });
  /* a press that ends anywhere else (outside the photo, outside the window, focus lost) must not leave a drag or Space behind */
  addEventListener("pointerup", end); addEventListener("pointercancel", end);
  const release = () => { end(); navDrag = false; spaceDown = false; };
  addEventListener("blur", release);
  document.addEventListener("visibilitychange", release);
  /* the arm is for the next click here and now: leaving the window or hiding the page drops it */
  addEventListener("blur", () => armEvent("close"));
  document.addEventListener("visibilitychange", () => { if (document.hidden) armEvent("close"); });
  box.addEventListener("wheel", (e) => {
    if (!S.photo) return; e.preventDefault();
    if (e.ctrlKey || e.metaKey) { /* pinch (reported as ctrl-wheel) and cmd-scroll */
      const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
      zoomAtClient(effZ() * Math.exp(-dy * 0.01), e.clientX, e.clientY);
    } else if (e.deltaY) { /* mouse wheel and two-finger scroll zoom at the pointer; pan is drag, Space-drag or the arrows */
      zoomAtClient(effZ() * FOC.wheelFactor(e.deltaY, e.deltaMode), e.clientX, e.clientY);
    }
  }, { passive: false });
  /* trackpad pinch (WebKit gesture events) */
  let g0 = null;
  box.addEventListener("gesturestart", (e) => { e.preventDefault(); g0 = effZ(); });
  box.addEventListener("gesturechange", (e) => {
    e.preventDefault(); if (g0 == null || !S.photo) return;
    const r = boxRect(), cx = e.clientX != null ? e.clientX : r.left + (S.pbox ? S.pbox[0] : 0.5) * r.width, cy = e.clientY != null ? e.clientY : r.top + (S.pbox ? S.pbox[1] : 0.5) * r.height;
    zoomAtClient(g0 * e.scale, cx, cy);
  });
  box.addEventListener("gestureend", (e) => { e.preventDefault(); g0 = null; });
  /* the zoom control is part of the photo box but never a click on the photo */
  const zc = $("zoomctl");
  ["pointerdown", "pointerup", "pointercancel"].forEach((n) => zc.addEventListener(n, (e) => e.stopPropagation()));
  zc.addEventListener("pointermove", (e) => { e.stopPropagation(); S.pbox = null; });
  $("zout").addEventListener("click", () => stepZoom(-1, true));
  $("zin").addEventListener("click", () => stepZoom(1, true));
  $("zfit").addEventListener("click", () => zoomTo(0));
  $("zlevel").addEventListener("click", () => toggleZoom(null, true));
  [["zout", "T-ZOOM-OUT"], ["zin", "T-ZOOM-IN"], ["zfit", "T-ZOOM-FIT"], ["zlevel", "T-ZOOM-LEVEL"], ["znav", "T-ZOOM-NAV"]].forEach(([id, t]) => { $(id).title = plain(t); });
  $("zout").textContent = STR["S-ZOOM-MINUS"]; $("zin").textContent = STR["S-ZOOM-PLUS"]; $("zfit").textContent = STR["S-ZOOM-FIT"];
  /* the navigator: press or drag to put the view centre there */
  const nav = $("znav");
  const at = (e) => { const r = nav.getBoundingClientRect(); setCenter((e.clientX - r.left - 1) / (r.width - 2), (e.clientY - r.top - 1) / (r.height - 2)); panned(); };
  nav.addEventListener("pointerdown", (e) => { if (e.button !== 0) return; navDrag = true; nav.setPointerCapture(e.pointerId); document.body.classList.add("panning"); at(e); });
  nav.addEventListener("pointermove", (e) => { if (navDrag) at(e); });
  const navEnd = () => { navDrag = false; document.body.classList.remove("panning"); };
  nav.addEventListener("pointerup", navEnd); nav.addEventListener("pointercancel", navEnd); nav.addEventListener("lostpointercapture", navEnd);
  bindDrop();
}

/* drag and drop onto the window. Capture phase on window: pywebview's own document-level drop handler stops
   propagation, so bubbling listeners would never fire. The file's full path only exists in Python (pywebview 6
   puts pywebviewFullPath on the event its Python handler gets), which calls window.dropOpen(path) here;
   dropOpen then calls openPath, that is openImage(path). */
let dropTimer = 0;
function bindDrop() {
  const box = $("photo");
  const hl = (on) => box.classList.toggle("drag", on);
  ["dragenter", "dragover"].forEach((n) => window.addEventListener(n, (e) => {
    e.preventDefault(); if (e.dataTransfer) e.dataTransfer.dropEffect = "copy"; hl(true);
  }, true));
  window.addEventListener("dragleave", (e) => { if (e.relatedTarget === null || !document.documentElement.contains(e.relatedTarget)) hl(false); }, true);
  window.addEventListener("drop", (e) => {
    e.preventDefault(); hl(false);
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (!f) return;          /* text or other non-file data: ignore, no "unreadable" */
    if (f.pywebviewFullPath) { openPath(f.pywebviewFullPath); return; }
    S.opening = (f && f.name) || "\u2026"; updateStatus();
    clearTimeout(dropTimer);
    dropTimer = setTimeout(() => { if (S.opening) { S.opening = null; dropFailed(); } }, 4000);   /* a late dropOpen still opens, and clears the message */
  }, true);
  window.dropOpen = (path) => {
    clearTimeout(dropTimer);
    if (!S.opening && !path) return;       /* nothing pending and nothing to open (a non-file drop) */
    if (path) openPath(path); else { S.opening = null; dropFailed(); }
  };
}
function dropFailed() {
  if (S.photo) S.problem = fmt("S-UNREADABLE"); else S.emptyMode = "unreadable";
  drawAll();
}

function cycleSurround() {
  S.surround = (S.surround + 1) % 3;
  const v = ["var(--booth)", "var(--mid)", "var(--black)"][S.surround];
  $("table").style.setProperty("background", v);
  try { localStorage.setItem("surround", String(S.surround)); } catch (e) { /* ignore */ }
}
function onKey(e) {
  const t = e.target;
  if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA")) return;
  const k = e.key, meta = e.metaKey || e.ctrlKey;
  if (k === " " && t && t.id === "edge") return; /* Space presses the focused switch */
  if (k === " ") { spaceDown = true; if (S.photo) e.preventDefault(); return; }
  if (k === "Shift" || k === "Meta" || k === "Control" || k === "Alt") return;
  const lower = k.length === 1 ? k.toLowerCase() : k;
  if (meta) {
    if (lower === "o") { e.preventDefault(); chooseAndOpen(); }
    else if (lower === "e") { e.preventDefault(); openExport(!S.xopen); }
    else if (lower === "0") { e.preventDefault(); zoomTo(0); }
    else if (lower === "1") { e.preventDefault(); const a = anchorPoint(); zoomTo(1, a.img, a.box); }
    else if (lower === "=" || lower === "+") { e.preventDefault(); stepZoom(1); }
    else if (lower === "-") { e.preventDefault(); stepZoom(-1); }
    return;
  }
  if (k === "Escape" && S.armed) { armEvent("esc"); return; } /* Esc while armed only disarms */
  if (k === "Escape") {
    userAction();
    if (S.keysOn) toggleKeys(false);
    else if (S.xopen) openExport(false);
    else if (S.tpOn) toggleTP(false);
    else if (S.drawerOn) toggleDrawer(false);
    else {
      const e = PROG.escape({ run: S.run, autoAt: S.autoAt, pendingFull: S.pendingFull });
      if (e.autoOff) S.autoOff = true;
      if (e.action === "stop") { S.pendingFull = null; requestStop(S.run); } /* a full-size render queued behind it is stopped too */
      else if (e.action === "cancel-auto") { cancelAuto(); updateStatus(); }
      else if (e.action === "drop-pending") S.pendingFull = null;
    }
    return;
  }
  if (S.keysOn && (k === "?" )) { toggleKeys(false); return; }
  if (k === "Enter") {
    if (document.activeElement && document.activeElement.closest && document.activeElement.closest("#xform")) { if (S.xopen) { doExport(); } return; }
    if (document.activeElement && document.activeElement.tagName === "BUTTON" && document.activeElement.id !== "") return;
    userAction(); if (S.photo && S.focus) { clearTimeout(S.pvTimer); S.pvTimer = 0; requestPreview(); } return;
  }
  if (k.indexOf("Arrow") === 0) {
    const a = document.activeElement;
    if (S.view.z > 0 && !(a && a.closest && a.closest("#xform"))) { e.preventDefault(); nudge(k, e.shiftKey); }
    return;
  }
  userAction();
  if (/^[1-9]$/.test(k)) { const L = S.lenses[+k - 1]; if (L) selectLens(L.id); return; }
  switch (lower) {
    case "a": if (FOC.keyArms({ photo: !!S.photo, keysOn: S.keysOn, drawerOn: S.drawerOn, xopen: S.xopen, tpOn: S.tpOn })) armEvent("key"); break;
    case "f": if (S.photo && S.focus) startFull("full"); break;
    case "z": toggleZoom(); break;
    case "g": S.rings = !S.rings; document.body.classList.toggle("rings", S.rings); drawRings(); updateStatus(); break;
    case "b": cycleSurround(); break;
    case "h": S.railOn = !S.railOn; layout(); break;
    case "`": toggleDrawer(!S.drawerOn); break;
    case "?": toggleKeys(!S.keysOn); break;
    case "~": toggleTP(!S.tpOn); break;
  }
}

/* ================= boot ================= */
function boot() {
  setS(); buildKeys(); buildTP();
  try { const v = +localStorage.getItem("surround"); if (v > 0 && v < 3) { S.surround = v - 1; cycleSurround(); } } catch (e) { /* ignore */ }
  bindPhoto();
  $("xopen").addEventListener("click", () => openExport(true));
  $("fset").addEventListener("click", (e) => { armEvent("button"); e.currentTarget.blur(); });
  $("fset").title = plain("T-SETFOCUS");
  /* a mouse click leaves no focus ring behind; Return or Space keep the focus on the switch */
  $("edge").addEventListener("click", (e) => { setEdge(!S.edge); if (e.detail) e.currentTarget.blur(); });
  $("xcancel").addEventListener("click", () => openExport(false));
  $("xgo").addEventListener("click", doExport);
  $("notes").addEventListener("click", () => toggleDrawer(!S.drawerOn));
  $("empty").addEventListener("click", () => {});
  $("photo").addEventListener("click", () => { if (!S.photo) chooseAndOpen(); });
  addEventListener("keydown", onKey);
  addEventListener("keyup", (e) => { if (e.key === " ") spaceDown = false; });
  addEventListener("contextmenu", (e) => e.preventDefault());
  addEventListener("resize", layout);
  setInterval(() => { if (S.run) updateAll(); else if (S.autoAt || S.barDone > now()) updateStatus(); }, 100);
  S.stub = B.has("debugForce");
  $("edgeblock").classList.toggle("hidden", S.stub); /* the demo's pictures are prepared */
  T0 = now();
  loadLenses().catch(() => {}).then(() => { layout(); updateEmpty(); });
  layout();
  (document.fonts && document.fonts.ready ? document.fonts.ready : Promise.resolve()).then(() => {
    document.body.classList.add("ready"); document.documentElement.dataset.ready = "1"; layout(); B.uiReady().catch(() => {});
  });
  /* probe handle for window tests; only with the stub bridge */
  if (S.stub) window.__app = { S, openPath, setFocus, arm: (on) => setArmed(on !== false), startFull, debugForce, layout, panTo, viewInfo, redraw: drawView };
}

/* probe helpers (stub bridge only): move the view centre, and read what the view shows */
function panTo(cx, cy) { setCenter(cx, cy); drawView(); }
function viewInfo() {
  const v = viewRect(), r = zoomFull(), list = [];
  if (r && S.view.z > 0) {
    const kx = r.w / v.R, ky = r.h / v.Rh;
    for (let ty = Math.floor(v.y0 * ky / TS); ty <= Math.floor(((v.y0 + v.vh) * ky - 1) / TS); ty++) {
      for (let tx = Math.floor(v.x0 * kx / TS); tx <= Math.floor(((v.x0 + v.vw) * kx - 1) / TS); tx++) {
        const t = tiles.get(r.jobId + ":" + tx + ":" + ty);
        list.push({ tx, ty, loaded: !!(t && t.img), src: t && t.img ? t.img.src : null });
      }
    }
  }
  const P = S.prev[S.lensId];
  return { z: S.view.z, x0: v.x0, y0: v.y0, vw: v.vw, vh: v.vh, R: v.R, Rh: v.Rh, pw: G.pw, ph: G.ph, dpr: dpr(), tiles: list,
    previewUrl: P ? P.url : null, fullW: r ? r.w : null, fullH: r ? r.h : null };
}

function whenBridge(fn) {
  if (B.available()) { fn(); return; }
  let done = false; const go = () => { if (!done) { done = true; fn(); } };
  window.addEventListener("pywebviewready", go);
  window.addEventListener("pywebview_api_ready", go);
}

whenBridge(boot);
})();
