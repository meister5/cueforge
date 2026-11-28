# GPU Waveform Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the laggy QPainter waveforms with GPU-rendered, vsync-paced waveforms that show rekordbox's own 3Band waveform data and keep every existing editing interaction.

**Architecture:** Per frame, numpy reduces a precomputed max-pyramid ("mips") of the track's 3-band waveform to one height triple per screen column (cheap: one value per pixel column). The heights go to the GPU as a 1-row float texture; one fragment shader draws the three layered bands in the chosen colour mode. Overlays (grid, cues, loops, mix windows, vocal line, playhead) are drawn with QPainter on top in the same `QOpenGLWidget`. A CPU renderer that builds the same picture with numpy into a `QImage` is the fallback when OpenGL isn't usable.

**Tech Stack:** Python 3.12+, PySide6 6.12 (`QOpenGLWidget`, `QOpenGLShaderProgram`, `QOpenGLTexture`, `QOpenGLContext`), numpy, existing `pyrekordbox` reader.

**Spec:** `docs/superpowers/specs/2026-11-28-gpu-waveform-design.md`

## Global Constraints

- Frame rate while playing on Eren's laptop: **≥ 60 fps target, ≥ 30 fps minimum**.
- Default colour mode **3Band** (low blue, mid amber/orange, high white); also **Blue** and **RGB** modes in Settings.
- Playhead fixed in the centre; waveform scrolls under it.
- Tracks rekordbox analysed draw rekordbox's own data (`PWV7`, 150 entries/s, for both detail and overview); others draw CueForge's own 3-band data (100 fps `track.wave`).
- No GPU failure may produce a black/blank waveform: automatic CPU fallback + Settings toggle **"Use GPU waveform"** (default on).
- Every current interaction keeps working: cue drag (snap / Alt free), flag click/double-click/right-click, scrub, wheel + button zoom (2–120 s window), overview click-to-seek, loops, MIX IN/OUT windows, vocal line, section shading, selection highlight.
- rekordbox timeline offset (`audio.rekordbox_time_offset`) applied to rekordbox waveform data exactly as for grid and vocals.

## Review Focus

- **Track not in rekordbox / no PWV7** → falls back to CueForge's `track.wave`, never blank. (Task 2 test `test_display_wave_falls_back_to_cueforge`.)
- **Windows display scaling 125/150 %** → GL viewport and column count use physical pixels (`width() * devicePixelRatioF()`), no blurry or half-width waveform. (Task 4 test `test_columns_follow_device_pixel_ratio`.)
- **View partly before 0 s or past the end** (start/end of track, extreme zoom 2 s / 120 s) → zero heights there, no index errors. (Task 2 test `test_column_heights_out_of_range_are_zero`.)
- **GPU context or shader fails** → CPU renderer used, picture identical in layout. (Task 4 test `test_factory_falls_back_without_gl`.)
- **Very long file (60-min mix, 540k PWV7 entries)** → mips build < 50 ms, per-frame column reduce < 2 ms. (Task 2 test `test_long_track_is_fast`.)

---

### Task 1: Read rekordbox's 3-band waveform (PWV7)

**Files:**
- Modify: `cueforge/rbsource.py` (parser + `RekordboxLibrary.analysis`)
- Modify: `cueforge/library.py` (store in npz cache; `ANALYSIS_VERSION = 7`; lazy property)
- Test: `tests/test_rekordbox_source.py`

**Interfaces:**
- Produces: `rbsource.parse_pwv3(data: bytes, tag: bytes = b"PWV7") -> tuple[float, np.ndarray | None]` — returns `(150.0, uint8[N,3])`, columns **(low, mid, high)** after reordering from file order; `(0.0, None)` when absent. (The overview is drawn from PWV7's mips too, so the spec's `PWV6` isn't needed — same data at lower resolution.)
- Produces: `RBAnalysis.wave3: np.ndarray | None` (not in `to_dict`), `RBAnalysis.wave3_fps: float` (in `to_dict`).
- Produces: `Track.rb_wave -> np.ndarray | None` (lazy from npz key `"rbwave"`), `Track.rb_wave_fps -> float` (from `rb["wave3_fps"]`).

- [ ] **Step 1: Verify the byte order on real data (laptop).** Scratch script `C:\Users\Eren\dev\scratch\pwv7_order.py`: for 10 party tracks, read PWV7 entries (tag header length from bytes 4–8, entry count u32 at offset 12 of tag body per Deep Symmetry docs; confirm count × 3 + header = tag length), resample each of the 3 byte columns to 100 fps, correlate with `track.wave[:, 0..2]` (CueForge low/mid/high). Record which file column matches low, mid, high (expect mean r > 0.6 on the diagonal). Put the found order in a module constant `PWV7_ORDER` with a comment citing this check.
- [ ] **Step 2: Write the failing test**

```python
def test_parse_pwv7_three_bands():
    blob = _anlz_blob(b"PWV7", entries=[(10, 20, 30)] * 300)   # built in file order
    fps, arr = parse_pwv3(blob, b"PWV7")
    assert fps == 150.0 and arr.shape == (300, 3) and arr.dtype == np.uint8
    assert tuple(arr[0]) == _reordered((10, 20, 30))          # helper applies PWV7_ORDER

def test_parse_pwv3_absent():
    assert parse_pwv3(_anlz_blob(b"PVDI", entries=[(0,0,0)]), b"PWV7") == (0.0, None)
```

- [ ] **Step 3: Run** `pytest tests/test_rekordbox_source.py -k pwv -v` → FAIL (`parse_pwv3` undefined).
- [ ] **Step 4: Implement `parse_pwv3`** reusing the tag walk of `parse_pvdi`; in `analysis()` read it from the `.2EX` sibling alongside PVDI. In `library.analyze`, when `rb` has `wave3`, save it into the existing `np.savez_compressed` call as `rbwave=`; set `rb["wave3_fps"]`; bump `ANALYSIS_VERSION` to 7. `Track._load_arrays` loads `rbwave` when present.
- [ ] **Step 5: Run** `pytest -q` → all pass.
- [ ] **Step 6: Commit** `feat: read rekordbox 3-band waveform (PWV7)`.

### Task 2: Display data — mips and per-column heights

**Files:**
- Create: `cueforge/gui/wavedata.py`
- Test: `tests/test_wavedata.py`

**Interfaces:**
- Consumes: `Track.rb_wave`, `Track.rb_wave_fps`, `Track.wave` (uint8[N,3] @ `WAVE_FPS`), `audio.rekordbox_time_offset`.
- Produces:
  - `class DisplayWave` with fields `fps: float`, `t0: float` (time of entry 0 in CueForge's timeline), `mips: list[np.ndarray]` (level 0 = float32[N,3] in 0..1; level k = max over pairs of level k-1).
  - `display_wave(track) -> DisplayWave | None` — rekordbox data if present (t0 = −offset), else CueForge wave (t0 = 0), else None. Normalise each source to 0..1 (rekordbox: divide by its 99.5th percentile per band; CueForge: /255).
  - `column_heights(dw: DisplayWave, t_left: float, t_right: float, columns: int) -> np.ndarray` float32[columns,3] — max per column over its time span, choosing the mip level where one column covers ≥ 1 entry; zeros outside the data.

- [ ] **Step 1: Write the failing tests**

```python
def test_mips_halve_and_keep_max():
    dw = DisplayWave.from_array(np.array([[0,0,0],[1,0,0],[0,.5,0],[0,0,.2]], np.float32), fps=4, t0=0)
    assert dw.mips[1].tolist() == [[1,0,0],[0,.5,.2]]

def test_column_heights_out_of_range_are_zero():
    dw = DisplayWave.from_array(np.ones((400, 3), np.float32), fps=100, t0=0)   # 4 s
    h = column_heights(dw, -2.0, 6.0, 8)
    assert (h[:2] == 0).all() and (h[2:6] == 1).all() and (h[6:] == 0).all()

def test_display_wave_falls_back_to_cueforge(tmp_path):
    t = _track_with_wave(tmp_path, rb_wave=None)          # helper: CueForge wave only
    dw = display_wave(t)
    assert dw is not None and dw.fps == WAVE_FPS and dw.t0 == 0

def test_display_wave_prefers_rekordbox_with_offset(tmp_path):
    t = _track_with_wave(tmp_path, rb_wave=np.full((1500, 3), 100, np.uint8), name="a.m4a", offset=0.036)
    dw = display_wave(t)
    assert dw.fps == 150.0 and abs(dw.t0 + 0.036) < 1e-9

def test_long_track_is_fast():
    dw = DisplayWave.from_array(np.random.rand(540_000, 3).astype(np.float32), fps=150, t0=0)  # time this
    # build < 0.05 s, 100 calls of column_heights(dw, 1000, 1010, 2000) < 0.2 s
```

- [ ] **Step 2: Run** `pytest tests/test_wavedata.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement** `DisplayWave.from_array(arr, fps, t0)`, `display_wave`, `column_heights` (vectorised: map column edges to entry indices at the chosen level, `np.maximum.reduceat`, mask out-of-range).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: waveform display data with mip pyramid`.

### Task 3: Renderers — GPU shader and CPU fallback

**Files:**
- Create: `cueforge/gui/wavegl.py`
- Test: `tests/test_wavegl.py`

**Interfaces:**
- Consumes: `column_heights` output (float32[columns,3]).
- Produces:
  - `COLOR_MODES = ("3band", "blue", "rgb")`; `band_colors(mode) -> list[tuple[float,float,float]]` (3Band: low `(0.13, 0.43, 1.0)`, mid `(1.0, 0.61, 0.16)`, high `(0.94, 0.94, 1.0)` — tune by eye against rekordbox in Task 6).
  - `render_cpu(heights: np.ndarray, width: int, height: int, mode: str) -> QImage` — same layering as the shader: low drawn full scale behind, mid at 0.72, high at 0.42, mirrored around the vertical centre (current visual weights in `waveform.py`).
  - `class GLWaveRenderer`: `initialize() -> bool` (compile shader, create texture; False on any failure), `draw(heights: np.ndarray, viewport_w: int, viewport_h: int, mode: str) -> None` (upload heights as RGB32F `width×1` texture, draw one full-viewport quad), `cleanup() -> None`.
  - `gl_available() -> bool` — one-time probe: `QOffscreenSurface` + `QOpenGLContext.create()` + compile the shader; cached.

- [ ] **Step 1: Write the failing tests**

```python
def test_cpu_render_layout():
    h = np.zeros((10, 3), np.float32); h[5] = [1.0, 0, 0]
    img = render_cpu(h, 10, 100, "3band")
    assert img.width() == 10 and img.height() == 100
    assert QColor(img.pixel(5, 50)) != QColor(img.pixel(0, 50))      # column 5 has a bar at centre
    assert QColor(img.pixel(5, 2)) == QColor(img.pixel(0, 2))        # full-scale low still leaves the edge margin

def test_band_colors_modes():
    assert len(band_colors("3band")) == 3 and band_colors("blue") != band_colors("rgb")
```

- [ ] **Step 2: Run** with `QT_QPA_PLATFORM=offscreen pytest tests/test_wavegl.py -v` → FAIL.
- [ ] **Step 3: Implement** `render_cpu` with numpy (build `uint8[h,w,4]` by comparing each row's distance from centre to the scaled band heights, back-to-front low → mid → high), `band_colors`, `GLWaveRenderer` (GLSL 1.20/ES 2.0-compatible shader so it works on Windows ANGLE and desktop GL), `gl_available`.
- [ ] **Step 4: Run** → PASS (GL itself isn't exercised in CI; Task 6 verifies on the laptop).
- [ ] **Step 5: Commit** `feat: GPU and CPU waveform renderers`.

### Task 4: Widgets on the new renderers + vsync pacing

**Files:**
- Modify: `cueforge/gui/waveform.py` (split drawing: band rendering → renderer; overlays stay QPainter)
- Modify: `cueforge/gui/editor.py` (construct via factory; frame-driven position updates)
- Modify: `cueforge/gui/main_window.py` (`QSurfaceFormat` with `setSwapInterval(1)` set before the app creates windows; keep 16 ms timer only for the CPU path)
- Modify: `cueforge/gui/app.py` (set default surface format)
- Test: `tests/test_waveform_widgets.py`

**Interfaces:**
- Consumes: `display_wave`, `column_heights`, `render_cpu`, `GLWaveRenderer`, `gl_available`, `mix_windows`, `vocal_runs`.
- Produces:
  - `make_detail(use_gpu: bool, parent=None) -> DetailWaveform` and `make_overview(use_gpu: bool, parent=None) -> OverviewWaveform`. Both return objects with the **same public API and signals as today** (`set_track`, `invalidate`, `set_position`, `zoom`, `window_s`, `snap_enabled`, `selected_cue`, `seekRequested`, `cueSelected`, `cueMoveStarted`, `cueMoved`, `cueMoveFinished`, `cueRenameRequested`, `contextRequested`, `scrubStarted`, `scrubFinished`). Implementation: shared logic in mixins `_DetailLogic`/`_OverviewLogic`; concrete classes `DetailWaveformGL(_DetailLogic, QOpenGLWidget)` / `DetailWaveformCPU(_DetailLogic, QWidget)` (same for overview). `DetailWaveform`/`OverviewWaveform` names stay importable (aliases of the CPU classes) for existing imports.
  - Signal `frameRequested` on GL widgets: emitted from `frameSwapped` while `self.animating` is True; the editor connects it to `update_position()`, giving one position update per display refresh.
  - Env `CUEFORGE_FPS=1`: draw measured fps in the top-left corner (rolling 1 s average of paint intervals).

- [ ] **Step 1: Write the failing tests** (offscreen Qt; GL not available there, so these cover the CPU path and the factory)

```python
def test_factory_falls_back_without_gl(monkeypatch):
    monkeypatch.setattr(wavegl, "gl_available", lambda: False)
    w = make_detail(use_gpu=True)
    assert isinstance(w, DetailWaveformCPU)

def test_detail_paints_track(qapp, analyzed_track):
    w = make_detail(use_gpu=False); w.resize(800, 200); w.set_track(analyzed_track); w.set_position(30.0)
    img = w.grab().toImage()
    assert _non_background_pixels(img) > 0.2 * 800 * 200 * 0.5

def test_columns_follow_device_pixel_ratio(qapp, analyzed_track, monkeypatch):
    w = make_detail(use_gpu=False); w.resize(800, 200)
    monkeypatch.setattr(w, "devicePixelRatioF", lambda: 1.5)
    assert w._columns() == 1200

def test_cue_drag_still_moves_cue(qapp, analyzed_track):
    # press on a flag rect from w._flags, move 100 px, release -> cueMoved emitted, cueMoveFinished emitted
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen pytest tests/test_waveform_widgets.py -v` → FAIL.
- [ ] **Step 3: Implement.** Move the band-drawing parts of both `paintEvent`s onto the renderers (GL: `paintGL` → `renderer.draw(...)` then `QPainter(self)` overlays; CPU: `paintEvent` → `drawImage(render_cpu(...))` then the same overlay code). Cache `display_wave(track)` per track (invalidate on `set_track`/`invalidate`). Overview: compute its column heights once per resize/track (static) and only redraw overlays + playhead. Editor: build with `make_detail(self.settings.gpu_waveform)`; set `animating` while the player plays.
- [ ] **Step 4: Run** `pytest -q` → all pass.
- [ ] **Step 5: Commit** `feat: GPU waveform widgets with vsync-paced updates`.

### Task 5: Settings — GPU toggle and colour mode

**Files:**
- Modify: `cueforge/settings.py` (`gpu_waveform: bool = True`, `waveform_colors: str = "3band"`)
- Modify: `cueforge/gui/dialogs.py` (Settings → new "Waveform" group: checkbox "Use GPU waveform (turn off if the waveform looks broken)", combo "Colours: 3Band / Blue / RGB")
- Modify: `cueforge/gui/editor.py` (apply colour mode live; GPU toggle takes effect after restart — say so in the checkbox tooltip)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `COLOR_MODES`.
- Produces: `AppSettings.gpu_waveform`, `AppSettings.waveform_colors`; widgets expose `set_color_mode(mode: str)`.

- [ ] **Step 1: Write the failing test** `test_settings_waveform_defaults`: fresh `AppSettings()` → `gpu_waveform is True and waveform_colors == "3band"`; round-trip through save/load keeps `"rgb"`; unknown value loads as `"3band"`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** `pytest -q` → PASS.
- [ ] **Step 5: Commit** `feat: waveform settings (GPU toggle, colour mode)`.

### Task 6: Verify on Eren's laptop and tune the look

**Files:**
- Modify: `cueforge/gui/wavegl.py` (colour constants / band weights only, if tuning needs it)
- Modify: `cueforge/selftest.py` (add step `"gpu"`: reports `gl_available()` and renderer kind; not a failure when False)
- Modify: `README.md` (Settings section: GPU toggle, colour modes)

- [ ] **Step 1:** Pull, rebuild the venv install, run from source with `CUEFORGE_FPS=1`, party folder, Phrasing cues. Play a track 30 s at default zoom, then at 2 s and 120 s zoom, then scrub and drag a cue. Read the fps overlay via screenshot zooms. **Pass: ≥ 60 fps steady while playing at default zoom; never < 30 fps in any of these.**
- [ ] **Step 2:** Open the same track in rekordbox (3Band), screenshot both at matching zoom; adjust colours/weights in `band_colors`/layer scales until the shapes and colours match by eye. Commit tuning.
- [ ] **Step 3:** Re-test every interaction listed in Global Constraints by driving the app; fix anything broken (each fix gets a regression test in `tests/test_waveform_widgets.py`).
- [ ] **Step 4:** Settings → untick "Use GPU waveform", restart, confirm the CPU path looks the same and stays ≥ 30 fps.
- [ ] **Step 5:** Bump version to 1.4.0, build the exe (`dist_new`), run `--selftest` (expect `"gpu": {"ok": true, ...}`), commit, tag `v1.4.0` from the laptop, confirm CI release.
