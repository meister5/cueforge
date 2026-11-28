# GPU waveform viewer (rekordbox 3Band look)

## Why
The detail waveform lags and doesn't look like rekordbox. Eren DJs on rekordbox with the **3Band** waveform colour and
wants CueForge's viewer to feel like it: smooth (30 fps minimum, 60 target), GPU-accelerated, same look.

## Goals
- Scrolling detail waveform and overview rendered on the GPU, vsync'd, 60 fps on his laptop while playing, scrubbing
  and zooming.
- Playhead fixed in the centre, waveform scrolls under it (rekordbox behaviour).
- For tracks rekordbox analysed: draw **rekordbox's own 3-band waveform data** (ANLZ `PWV7` detail, `PWV6` overview),
  so it is the same picture rekordbox shows. Other tracks: CueForge's own 3-band data, same renderer.
- 3Band colours by default (rekordbox's low = blue, mid = amber/orange, high = white); Blue and RGB modes in Settings.
- Everything that's drawn today stays: beat grid + bar numbers, cue flags, loop regions, MIX IN / MIX OUT windows,
  vocal line, section shading, selection, drag-to-move cues, scrub, zoom, hover, right-click menus.

## Non-goals
- No change to analysis, cues, export.
- No Rust rewrite.

## Anti-goals
- A GPU path that crashes or shows a black box on machines with bad drivers. There must be an automatic fallback.
- Losing any editing interaction the current widget has.

## Approaches considered
1. **GPU (chosen by Eren):** upload the whole track's waveform once as a texture; a shader draws the visible window each
   frame; grid/cues/overlays drawn on top. Smooth zoom, 60 fps easily.
2. Pre-rendered image strips blitted on the CPU: simpler, but zoom is chunkier and weak machines suffer.
3. Rewrite the UI in Qt Quick/QML: GPU too, but a much bigger rewrite of the editor. Rejected as overkill.

## Design
- **Data:** `rbsource` also parses `PWV7` (3 bytes per entry, 150 entries/s) and `PWV6` (3 bytes × 1200) from the
  `.2EX` file; stored with the track's rekordbox analysis (cache version bump). Band order is verified against
  CueForge's own band energies on real files before use. Timeline offset (m4a priming) applied like grid and vocals.
- **Renderer:** `QOpenGLWidget` (Qt's OpenGL widget; works on Windows via ANGLE/desktop GL). The waveform is a
  1-D texture (RGB = low/mid/high amplitudes). A fragment shader, per pixel column, samples the max over the column's
  time span (precomputed mip levels for zoomed-out views) and draws the three stacked bands with rekordbox's 3Band
  colours and layering. Overlays (grid lines, flags, text, loop/mix bands, vocal line) are drawn with QPainter on top
  of the GL content in the same widget — cheap, because they're a few hundred primitives.
- **Frame pacing:** repaint is driven by the display refresh (`frameSwapped` + vsync), not a fixed timer; the playhead
  position comes from the existing interpolated player clock, so motion is smooth.
- **Fallback:** if OpenGL context creation or shader compile fails, use a CPU version of the same renderer
  (cached image strips). A Settings toggle "Use GPU waveform" exists for manual override.
- **Look:** dark background, centre playhead, beat ticks along the bottom like rekordbox, bar numbers, phrase lines
  brighter. Colour modes: 3Band (default), Blue, RGB.

## Verification
- Frame-time logging in a debug mode; measure on Eren's laptop while playing: ≥ 60 fps target, ≥ 30 fps minimum.
- Visual side-by-side screenshot against rekordbox on the same track.
- All existing editor interactions re-tested by driving the app.

## Left to the builder
Exact shader math for band layering, mip level count, colour constants (matched by eye against rekordbox screenshots).
