"""Waveform band rendering: a GPU path (one fragment shader) and an identical-looking CPU fallback.

Input for both is `column_heights(...)`: float32[columns, 3] low/mid/high amplitudes in 0..1, one row per pixel
column. Bands are mirrored around the vertical centre and layered back to front: low (full scale), mid, high."""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtGui import QImage

log = logging.getLogger(__name__)

COLOR_MODES = ("3band", "blue", "rgb")
BAND_SCALES = (1.0, 0.72, 0.42)          # visual weight of low / mid / high
EDGE_MARGIN = 3                          # px kept free at top and bottom
BACKGROUND = (0x11 / 255, 0x13 / 255, 0x17 / 255)

_COLORS = {
    # rekordbox 3Band: blue lows, amber mids, white highs
    "3band": ((0.13, 0.43, 1.0), (1.0, 0.61, 0.16), (0.94, 0.94, 1.0)),
    "blue": ((0.05, 0.30, 0.78), (0.22, 0.56, 1.0), (0.76, 0.88, 1.0)),
    "rgb": ((0.90, 0.18, 0.16), (0.30, 0.85, 0.25), (0.35, 0.55, 1.0)),
}


def band_colors(mode: str) -> tuple[tuple[float, float, float], ...]:
    return _COLORS.get(mode, _COLORS["3band"])


def _amp(height: int) -> float:
    return max(1.0, height / 2 - EDGE_MARGIN)


def render_cpu(heights: np.ndarray, width: int, height: int, mode: str) -> QImage:
    """The same picture the shader draws, built with numpy."""
    width, height = max(1, int(width)), max(1, int(height))
    h = np.zeros((width, 3), np.float32)
    n = min(width, len(heights))
    h[:n] = heights[:n]
    img = np.empty((height, width, 4), np.uint8)
    img[..., :3] = (np.array(BACKGROUND) * 255).astype(np.uint8)
    img[..., 3] = 255
    dist = np.abs(np.arange(height, dtype=np.float32) + 0.5 - height / 2)[:, None]
    amp = _amp(height)
    for b, col in enumerate(band_colors(mode)):
        mask = dist <= (h[:, b] * BAND_SCALES[b] * amp)[None, :]
        mask &= (h[:, b] > 0)[None, :]
        img[mask, :3] = (np.array(col) * 255 + 0.5).astype(np.uint8)
    q = QImage(img.data, width, height, width * 4, QImage.Format_RGBA8888)
    return q.copy()


# ---------------------------------------------------------------------------------------------------- GPU path
_VERT = """
attribute highp vec2 a_pos;
void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }
"""

_FRAG = """
#ifdef GL_ES
precision mediump float;
#endif
uniform sampler2D u_tex;
uniform vec2 u_vp;        // viewport size in px
uniform vec2 u_origin;    // viewport origin in window px (GL: from bottom-left)
uniform float u_amp;      // px for amplitude 1.0
uniform vec3 u_scales;
uniform vec3 u_c0;
uniform vec3 u_c1;
uniform vec3 u_c2;
uniform vec3 u_bg;
void main() {
    vec2 fc = gl_FragCoord.xy - u_origin;
    vec3 h = texture2D(u_tex, vec2(fc.x / u_vp.x, 0.5)).rgb;
    float d = abs(fc.y - u_vp.y * 0.5);
    vec3 c = u_bg;
    if (h.r > 0.0 && d <= h.r * u_scales.x * u_amp) c = u_c0;
    if (h.g > 0.0 && d <= h.g * u_scales.y * u_amp) c = u_c1;
    if (h.b > 0.0 && d <= h.b * u_scales.z * u_amp) c = u_c2;
    gl_FragColor = vec4(c, 1.0);
}
"""


class GLWaveRenderer:
    """Draws band heights with one full-viewport quad. Call initialize()/draw()/cleanup() with a current GL context."""

    def __init__(self):
        self.prog = None
        self.tex = None
        self.vbo = None
        self._tex_w = 0

    def initialize(self) -> bool:
        try:
            from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram
            prog = QOpenGLShaderProgram()
            if not (prog.addShaderFromSourceCode(QOpenGLShader.Vertex, _VERT)
                    and prog.addShaderFromSourceCode(QOpenGLShader.Fragment, _FRAG)):
                log.warning("waveform shader compile failed: %s", prog.log())
                return False
            prog.bindAttributeLocation("a_pos", 0)
            if not prog.link():
                log.warning("waveform shader link failed: %s", prog.log())
                return False
            vbo = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
            if not vbo.create():
                return False
            vbo.bind()
            quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32).tobytes()
            vbo.allocate(quad, len(quad))
            vbo.release()
            self.prog, self.vbo = prog, vbo
            return True
        except Exception as e:  # any driver / binding problem -> CPU fallback
            log.warning("GPU waveform unavailable: %s", e)
            return False

    def _upload(self, heights: np.ndarray) -> None:
        from PySide6.QtOpenGL import QOpenGLTexture
        w = max(1, len(heights))
        if self.tex is None or self._tex_w != w:
            if self.tex is not None:
                self.tex.destroy()
            tex = QOpenGLTexture(QOpenGLTexture.Target2D)
            tex.setFormat(QOpenGLTexture.RGBA8_UNorm)
            tex.setSize(w, 1)
            tex.setMinMagFilters(QOpenGLTexture.Nearest, QOpenGLTexture.Nearest)
            tex.setWrapMode(QOpenGLTexture.ClampToEdge)
            tex.allocateStorage()
            self.tex, self._tex_w = tex, w
        rgba = np.zeros((w, 4), np.uint8)
        rgba[: len(heights), :3] = (np.clip(heights, 0, 1) * 255 + 0.5).astype(np.uint8)
        self.tex.setData(QOpenGLTexture.RGBA, QOpenGLTexture.UInt8, rgba.tobytes())

    def draw(self, heights: np.ndarray, viewport_w: int, viewport_h: int, mode: str,
             origin: tuple[int, int] = (0, 0)) -> None:
        from PySide6.QtGui import QOpenGLContext, QVector2D, QVector3D
        gl = QOpenGLContext.currentContext().functions()
        GL_FLOAT, GL_TRIANGLE_STRIP = 0x1406, 0x0005
        self._upload(heights)
        gl.glViewport(int(origin[0]), int(origin[1]), int(viewport_w), int(viewport_h))
        p = self.prog
        p.bind()
        self.tex.bind(0)
        p.setUniformValue1i(p.uniformLocation("u_tex"), 0)
        p.setUniformValue(p.uniformLocation("u_vp"), QVector2D(float(viewport_w), float(viewport_h)))
        p.setUniformValue(p.uniformLocation("u_origin"), QVector2D(float(origin[0]), float(origin[1])))
        p.setUniformValue1f(p.uniformLocation("u_amp"), float(_amp(viewport_h)))
        p.setUniformValue(p.uniformLocation("u_scales"), QVector3D(*BAND_SCALES))
        for name, col in zip(("u_c0", "u_c1", "u_c2"), band_colors(mode)):
            p.setUniformValue(p.uniformLocation(name), QVector3D(*col))
        p.setUniformValue(p.uniformLocation("u_bg"), QVector3D(*BACKGROUND))
        self.vbo.bind()
        p.enableAttributeArray(0)
        p.setAttributeBuffer(0, GL_FLOAT, 0, 2, 0)
        gl.glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        p.disableAttributeArray(0)
        self.vbo.release()
        self.tex.release()
        p.release()

    def cleanup(self) -> None:
        for o in (self.tex, self.vbo):
            try:
                if o is not None:
                    o.destroy()
            except Exception:
                pass
        self.tex = self.vbo = self.prog = None


_gl_ok: bool | None = None


def gl_available() -> bool:
    """One-time probe: can we create an OpenGL context and build the waveform shader? (needs a QApplication)"""
    global _gl_ok
    if _gl_ok is not None:
        return _gl_ok
    ok = False
    try:
        from PySide6.QtGui import QOffscreenSurface, QOpenGLContext
        surf = QOffscreenSurface()
        surf.create()
        ctx = QOpenGLContext()
        if ctx.create() and surf.isValid() and ctx.makeCurrent(surf):
            r = GLWaveRenderer()
            ok = r.initialize()
            r.cleanup()
            ctx.doneCurrent()
    except Exception as e:
        log.warning("OpenGL probe failed: %s", e)
        ok = False
    _gl_ok = ok
    return ok
