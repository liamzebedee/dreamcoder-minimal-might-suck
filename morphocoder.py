# morphocoder.py — minDreamCoder over a 3D voxel cell-program domain.
#
# A single seed cell runs one closed-vocab Lisp program every tick; the same
# program, run locally by every cell, must self-assemble into a target shape.
# Wake-sleep: evolve populations per target (wake), compress shared idioms with
# Stitch (sleep/abstraction), dream typed programs to train a recognition model
# (sleep/dream). Everything renders live in an OpenGL window.
#
# Runtime semantics mirror the Rust `morpheus` simulator (see ../morpheus):
#   - every cell runs the whole program every tick; state persists per cell
#   - is-seed is persistent, true only for the origin cell
#   - replicate-toward spawns a default-state child into an empty in-bounds
#     neighbor, resolved after all cells have evaluated
#   - gradients read the PREVIOUS tick's emissions
#   - fixed point when no growth and no state change
# Deviation: read-gradient uses the spec's GPU-native diffusion falloff
# (high near source, decaying) instead of morpheus's exact min-distance — it
# is the same monotone coordination signal but cheap to batch on the GPU.
#
# Usage: python morphocoder.py [--seed N]

# ---- libstdc++ bootstrap: conda's libstdc++ predates GLIBCXX_3.4.29 that
# ---- pyglm needs; re-exec once with the system lib preloaded so the single
# ---- command still works without touching the environment.
import os, sys
if os.environ.get("MORPHO_BOOTSTRAPPED") != "1":
    _syslib = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
    if os.path.exists(_syslib):
        os.environ["MORPHO_BOOTSTRAPPED"] = "1"
        pre = os.environ.get("LD_PRELOAD", "")
        os.environ["LD_PRELOAD"] = _syslib + (":" + pre if pre else "")
        os.execv(sys.executable, [sys.executable] + sys.argv)

# Heavy/native imports happen AFTER the bootstrap re-exec above.
from mc_sim import *          # noqa: F401,F403  (DSL + simulator)
from mc_learn import *        # noqa: F401,F403  (State + training)

# 12. UI — moderngl window, instanced voxel cards, freetype text
# ============================================================================
import moderngl
import moderngl_window as mglw
import freetype

def perspective(fov, asp, n, f):
    t = 1.0 / math.tan(math.radians(fov) / 2)
    m = np.zeros((4, 4), np.float32)
    m[0, 0] = t / asp; m[1, 1] = t
    m[2, 2] = (f + n) / (n - f); m[2, 3] = (2 * f * n) / (n - f)
    m[3, 2] = -1.0
    return m

def look_at(eye, ctr, up):
    f = ctr - eye; f /= np.linalg.norm(f)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s; m[1, :3] = u; m[2, :3] = -f
    m[0, 3] = -s.dot(eye); m[1, 3] = -u.dot(eye); m[2, 3] = f.dot(eye)
    return m

CUBE = np.array([
    # pos(3) normal(3) per triangle vertex, unit cube centered at 0
    [-.5,-.5,-.5,0,0,-1],[ .5, .5,-.5,0,0,-1],[ .5,-.5,-.5,0,0,-1],
    [-.5,-.5,-.5,0,0,-1],[-.5, .5,-.5,0,0,-1],[ .5, .5,-.5,0,0,-1],
    [-.5,-.5, .5,0,0, 1],[ .5,-.5, .5,0,0, 1],[ .5, .5, .5,0,0, 1],
    [-.5,-.5, .5,0,0, 1],[ .5, .5, .5,0,0, 1],[-.5, .5, .5,0,0, 1],
    [-.5,-.5,-.5,-1,0,0],[-.5,-.5, .5,-1,0,0],[-.5, .5, .5,-1,0,0],
    [-.5,-.5,-.5,-1,0,0],[-.5, .5, .5,-1,0,0],[-.5, .5,-.5,-1,0,0],
    [ .5,-.5,-.5,1,0,0],[ .5, .5, .5,1,0,0],[ .5,-.5, .5,1,0,0],
    [ .5,-.5,-.5,1,0,0],[ .5, .5,-.5,1,0,0],[ .5, .5, .5,1,0,0],
    [-.5,-.5,-.5,0,-1,0],[ .5,-.5,-.5,0,-1,0],[ .5,-.5, .5,0,-1,0],
    [-.5,-.5,-.5,0,-1,0],[ .5,-.5, .5,0,-1,0],[-.5,-.5, .5,0,-1,0],
    [-.5, .5,-.5,0,1,0],[ .5, .5, .5,0,1,0],[ .5, .5,-.5,0,1,0],
    [-.5, .5,-.5,0,1,0],[-.5, .5, .5,0,1,0],[ .5, .5, .5,0,1,0],
], np.float32)

VOX_VS = """
#version 330
in vec3 in_pos; in vec3 in_norm;
in vec3 i_off; in vec4 i_col; in float i_scale;
uniform mat4 u_vp;
out vec3 v_n; out vec4 v_c; out vec3 v_wp;
void main(){
  vec3 wp = i_off + in_pos * i_scale;
  gl_Position = u_vp * vec4(wp,1.0);
  v_n = in_norm; v_c = i_col; v_wp = wp;
}"""
VOX_FS = """
#version 330
in vec3 v_n; in vec4 v_c; in vec3 v_wp;
out vec4 f;
uniform vec3 u_eye;
void main(){
  vec3 N = normalize(v_n);
  vec3 L = normalize(vec3(0.5,1.0,0.7));
  float diff = max(dot(N,L),0.0);
  vec3 V = normalize(u_eye - v_wp);
  float rim = pow(1.0 - max(dot(N,V),0.0), 2.0);
  vec3 col = v_c.rgb * (0.28 + 0.72*diff) + rim*0.18*vec3(0.5,0.7,1.0);
  col = pow(col, vec3(1.0/2.2));
  f = vec4(col, v_c.a);
}"""

LINE_VS = """
#version 330
in vec2 in_p; uniform vec2 u_res;
void main(){ gl_Position = vec4(in_p/u_res*2.0-1.0,0,1); }"""
LINE_FS = """
#version 330
out vec4 f; uniform vec4 u_c;
void main(){ f = u_c; }"""

TEXT_VS = """
#version 330
in vec2 in_p; in vec2 in_uv; uniform vec2 u_res;
out vec2 uv;
void main(){ uv=in_uv; gl_Position=vec4(in_p/u_res*2.0-1.0,0,1); }"""
TEXT_FS = """
#version 330
in vec2 uv; out vec4 f; uniform sampler2D u_t; uniform vec3 u_c;
void main(){ float a=texture(u_t,uv).r; f=vec4(u_c,a); }"""

class App(mglw.WindowConfig):
    title = "morphocoder"
    window_size = (1600, 900)
    resizable = True
    gl_version = (3, 3)
    samples = 4

    def __init__(self, **kw):
        super().__init__(**kw)
        c = self.ctx
        self.voxp = c.program(vertex_shader=VOX_VS, fragment_shader=VOX_FS)
        self.linep = c.program(vertex_shader=LINE_VS, fragment_shader=LINE_FS)
        self.textp = c.program(vertex_shader=TEXT_VS, fragment_shader=TEXT_FS)
        self.cube_vbo = c.buffer(CUBE.tobytes())
        self.inst_vbo = c.buffer(reserve=4 * 8 * 200000, dynamic=True)
        self.vao = c.vertex_array(self.voxp, [
            (self.cube_vbo, "3f 3f", "in_pos", "in_norm"),
            (self.inst_vbo, "3f 4f 1f/i", "i_off", "i_col", "i_scale")])
        self.line_vbo = c.buffer(reserve=4 * 2 * 4096, dynamic=True)
        self.line_vao = c.vertex_array(self.linep,
                                       [(self.line_vbo, "2f", "in_p")])
        self.text_vbo = c.buffer(reserve=4 * 4 * 60000, dynamic=True)
        self.text_vao = c.vertex_array(self.textp,
                                       [(self.text_vbo, "2f 2f", "in_p", "in_uv")])
        self._build_font()
        load_checkpoint()        # show whatever's already learnt immediately
        # The render loop is very Python-heavy; a trainer *thread* gets
        # GIL-starved by it.  Run training in a separate PROCESS (full speed,
        # logs to the same console) and refresh the UI from the checkpoint.
        import multiprocessing as mp
        try:
            mp.set_start_method("spawn")
        except RuntimeError:
            pass
        self.proc = mp.Process(target=train_loop, daemon=True)
        self.proc.start()
        log("trainer process pid=%d started" % self.proc.pid)
        threading.Thread(target=self._refresh, daemon=True).start()

    def _refresh(self):
        # cheap: reload the checkpoint the trainer process writes each target
        while True:
            time.sleep(1.5)
            try:
                load_checkpoint(quiet=True)
            except Exception:
                pass

    # ---- font atlas -------------------------------------------------------
    def _build_font(self):
        path = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
        face = freetype.Face(path)
        face.set_pixel_sizes(0, 18)
        self.glyph = {}
        cols = 16
        cell = 24
        atlas = np.zeros((cell * 6, cell * cols), np.uint8)
        for i in range(32, 127):
            face.load_char(chr(i), freetype.FT_LOAD_RENDER)
            g = face.glyph
            bw, bh = g.bitmap.width, g.bitmap.rows
            r, col = (i - 32) // cols, (i - 32) % cols
            x0, y0 = col * cell, r * cell
            if bw and bh:
                bm = np.array(g.bitmap.buffer, np.uint8).reshape(bh, bw)
                atlas[y0:y0 + bh, x0:x0 + bw] = bm
            self.glyph[chr(i)] = (x0, y0, bw, bh, g.bitmap_left,
                                  g.bitmap_top, g.advance.x >> 6)
        self.atlas_h, self.atlas_w = atlas.shape
        tex = self.ctx.texture((self.atlas_w, self.atlas_h), 1,
                               atlas.tobytes())
        tex.build_mipmaps = False
        self.font_tex = tex
        self.line_h = 22

    def _text_quads(self, s, x, y):
        q = []
        for ch in s:
            if ch not in self.glyph:
                ch = " "
            x0, y0, bw, bh, bl, bt, adv = self.glyph[ch]
            if bw and bh:
                px, py = x + bl, y - (bh - bt)
                u0, v0 = x0 / self.atlas_w, (y0 + bh) / self.atlas_h
                u1, v1 = (x0 + bw) / self.atlas_w, y0 / self.atlas_h
                q += [px, py, u0, v0,  px + bw, py, u1, v0,
                      px + bw, py + bh, u1, v1,
                      px, py, u0, v0,  px + bw, py + bh, u1, v1,
                      px, py + bh, u0, v1]
            x += adv
        return q

    def draw_text(self, s, x, y, col=(0.8, 0.85, 0.9)):
        q = self._text_quads(s, x, y)
        if not q:
            return
        d = np.array(q, np.float32)
        self.text_vbo.orphan(d.nbytes)
        self.text_vbo.write(d.tobytes())
        self.textp["u_res"] = self.wnd.size
        self.textp["u_c"] = col
        self.font_tex.use(0); self.textp["u_t"] = 0
        self.ctx.enable(moderngl.BLEND)
        self.text_vao.render(moderngl.TRIANGLES, vertices=len(d) // 4)

    def draw_lines(self, pts, col, mode=moderngl.LINE_STRIP):
        if len(pts) < 2:
            return
        d = np.array(pts, np.float32).reshape(-1)
        self.line_vbo.orphan(d.nbytes)
        self.line_vbo.write(d.tobytes())
        self.linep["u_res"] = self.wnd.size
        self.linep["u_c"] = (col[0], col[1], col[2],
                             col[3] if len(col) > 3 else 1.0)
        self.line_vao.render(mode, vertices=len(d) // 2)

    def draw_rect(self, x, y, w, h, col):
        d = np.array([x, y, x + w, y, x + w, y + h,
                      x, y, x + w, y + h, x, y + h], np.float32)
        self.line_vbo.orphan(d.nbytes)
        self.line_vbo.write(d.tobytes())
        self.linep["u_res"] = self.wnd.size
        self.linep["u_c"] = (col[0], col[1], col[2],
                             col[3] if len(col) > 3 else 1.0)
        self.ctx.enable(moderngl.BLEND)
        self.line_vao.render(moderngl.TRIANGLES, vertices=6)

    def measure(self, s):
        return sum(self.glyph.get(ch, self.glyph[" "])[6] for ch in s)

    # token -> colour for code syntax highlighting
    _KW = {"begin", "iff", "when", "set", "emit", "rep", "read", "nbr", "get",
           "add", "sub", "mul", "eq", "lt", "gt", "le", "ge", "band",
           "bor", "bnot"}
    _CONST = {"z", "one", "neg", "true", "false", "is-seed"}
    _DSYM = {"px", "nx", "py", "ny", "pz", "nz"}

    def _tcol(self, tok):
        if tok in ("(", ")"):       return (0.32, 0.35, 0.40)
        if tok in self._KW:         return (0.42, 0.66, 1.00)
        if tok in SLOT_IX:          return (0.45, 0.85, 0.55)
        if tok in GRAD_IX:          return (0.45, 0.82, 0.92)
        if tok in self._DSYM:       return (0.90, 0.55, 0.95)
        if tok in self._CONST:      return (0.95, 0.65, 0.35)
        return (0.70, 0.74, 0.80)

    def draw_code(self, prog, x, y, maxlines, lh=18):
        lines = pretty(prog).split("\n")
        if len(lines) > maxlines:
            lines = lines[:maxlines - 1] + ["  ; ...(%d more)" %
                                            (len(lines) - maxlines + 1)]
        sp = self.glyph[" "][6]
        for ln in lines:
            cx = x
            # walk the line keeping every space (incl. indentation) so spacing
            # comes from the source string, never reconstructed from a split
            cur = ""
            for c in ln + "\0":
                if c in "() \0":
                    if cur:
                        self.draw_text(cur, cx, y, self._tcol(cur))
                        cx += self.measure(cur)
                        cur = ""
                    if c == " ":
                        cx += sp
                    elif c in "()":
                        self.draw_text(c, cx, y, self._tcol(c))
                        cx += self.measure(c)
                else:
                    cur += c
            y -= lh
        return y

    # ---- voxel card -------------------------------------------------------
    def _color(self, fit):
        if fit > 0.95:
            return (0.30, 0.85, 0.45)
        if fit < 0.5:
            t = fit / 0.5
            return (0.25 + 0.1 * t, 0.45 + 0.2 * t, 0.95 - 0.2 * t)
        t = (fit - 0.5) / 0.45
        return (0.35 + 0.55 * t, 0.65 - 0.1 * t, 0.75 - 0.55 * t)

    def draw_card(self, ti, vx, vy, vw, vh, ang, selected):
        c = self.ctx
        c.viewport = (vx, vy, vw, vh)
        c.scissor = (vx, vy, vw, vh)
        c.clear(0.07, 0.078, 0.10)
        c.enable(moderngl.DEPTH_TEST)
        rad = 40.0
        eye = np.array([math.cos(ang) * rad, 22.0,
                        math.sin(ang) * rad], np.float32)
        view = look_at(eye, np.zeros(3, np.float32),
                        np.array([0, 1, 0], np.float32))
        proj = perspective(42, vw / max(vh, 1), 1.0, 200.0)
        vp = (proj @ view).T.astype(np.float32)
        self.voxp["u_vp"].write(vp.tobytes())
        self.voxp["u_eye"] = tuple(eye)
        inst = []
        for p in (ti["target_vox"] - C):
            inst.append([p[0], p[2], p[1], 0.62, 0.62, 0.66, 0.18, 0.92])
        col = self._color(ti["best_fit"])
        for p in (ti["best_vox"] - C):
            inst.append([p[0], p[2], p[1], col[0], col[1], col[2], 1.0, 0.95])
        if inst:
            d = np.array(inst, np.float32)
            self.inst_vbo.orphan(d.nbytes)
            self.inst_vbo.write(d.tobytes())
            c.enable(moderngl.BLEND)
            self.vao.render(moderngl.TRIANGLES, vertices=36, instances=len(d))
        c.scissor = None
        c.viewport = (0, 0, *self.wnd.size)
        if selected:
            self.draw_rect(vx, vy, vw, 2, (0.42, 0.66, 1.0))
            self.draw_rect(vx, vy + vh - 2, vw, 2, (0.42, 0.66, 1.0))
            self.draw_rect(vx, vy, 2, vh, (0.42, 0.66, 1.0))
            self.draw_rect(vx + vw - 2, vy, 2, vh, (0.42, 0.66, 1.0))
        elif ti["improved"]:
            self.draw_rect(vx, vy + vh - 2, vw, 2, (0.30, 0.85, 0.45))
        tag = "OK " if ti["best_fit"] > 0.95 else ""
        self.draw_text("%s%s %.2f" % (tag, ti["name"], ti["best_fit"]),
                       vx + 6, vy + vh - 16, (0.72, 0.78, 0.86))

    # ---- input ------------------------------------------------------------
    def on_mouse_press_event(self, x, y, button):
        try:
            H = self.wnd.size[1]
            gy = H - y                   # mouse origin top-left -> GL
            for key, (bx, by, bw, bh) in getattr(self, "_btn", {}).items():
                if bx <= x <= bx + bw and by <= gy <= by + bh:
                    if key == "train":
                        (STATE.run_train.clear if STATE.run_train.is_set()
                         else STATE.run_train.set)()
                    elif key == "orbit":
                        (STATE.run_orbit.clear if STATE.run_orbit.is_set()
                         else STATE.run_orbit.set)()
                    return
            for idx, cx, cy, cw, ch in getattr(self, "_cards", []):
                if cx <= x <= cx + cw and cy <= gy <= cy + ch:
                    with STATE.lock:
                        STATE.selected = idx
                    return
        except Exception as e:
            print("click ignored:", e)

    def on_close(self):
        STATE.stop.set()
        try:
            self.proc.terminate()
        except Exception:
            pass

    # ---- main frame -------------------------------------------------------
    def _button(self, key, label, x, y, w, h, on):
        bg = (0.16, 0.34, 0.22) if on else (0.30, 0.18, 0.18)
        self.draw_rect(x, y, w, h, bg)
        self.draw_rect(x, y, w, 1, (0.4, 0.45, 0.5))
        self.draw_text(label, x + 10, y + h // 2 - 6, (0.85, 0.9, 0.95))
        self._btn[key] = (x, y, w, h)

    def on_render(self, t, dt):
        try:
            self._frame(t, dt)
        except Exception as e:
            import traceback; traceback.print_exc()

    def _frame(self, t, dt):
        c = self.ctx
        W, H = self.wnd.size
        c.clear(0.055, 0.06, 0.075)
        S = STATE.snapshot()
        CTRL = 38
        gy = H - CTRL
        # ---- control bar ----
        self.draw_rect(0, gy, W, CTRL, (0.10, 0.11, 0.135))
        self._btn = {}
        self._button("train", "TRAIN: " + ("RUNNING" if S["training"]
                      else "PAUSED"), 8, gy + 5, 170, CTRL - 10,
                      S["training"])
        self._button("orbit", "ORBIT: " + ("ON" if S["orbit"] else "OFF"),
                      186, gy + 5, 120, CTRL - 10, S["orbit"])
        mean = S["curve"][-1] if S["curve"] else 0.0
        nsolved = sum(1 for x in S["targets"] if x["best_fit"] > 0.95)
        self.draw_text("iter %d  %-11s  %3.0fs  mean %.3f  solved %d/12  "
                       "fps %.0f" % (S["iter"] + 1, S["phase"],
                       S["el"], mean, nsolved, 1.0 / max(dt, 1e-3)),
                       320, gy + 12, (0.82, 0.88, 0.95))
        # ---- left: voxel card grid ----
        LW = int(W * 0.42)
        cols, rows = 3, 4
        cw, ch = LW // cols, (H - CTRL) // rows
        self._cards = []
        for i, ti in enumerate(S["targets"][:12]):
            cxg, cyg = i % cols, i // cols
            vx = cxg * cw + 3
            vy = (H - CTRL) - (cyg + 1) * ch + 3
            self._cards.append((i, vx, vy, cw - 6, ch - 6))
            ang = (t * 0.35 + i) if S["orbit"] else (i * 1.3)
            self.draw_card(ti, vx, vy, cw - 6, ch - 6, ang,
                           i == S["sel"])
        # ---- right: code-centric panel ----
        px = LW + 16
        pw = W - px - 12
        sel = S["targets"][S["sel"]]
        y = H - CTRL - 24
        self.draw_text("> %s   fit %.3f   %s" % (
            sel["name"], sel["best_fit"],
            "SOLVED" if sel["best_fit"] > 0.95 else "evolving"),
            px, y, (0.55, 0.78, 1.0) if sel["best_fit"] > 0.95
            else (0.85, 0.7, 0.4))
        # sparkline of mean-best
        if len(S["curve"]) > 1:
            cc = S["curve"][-220:]
            x0, yb, ww, hh = W - 250, H - CTRL - 28, 230, 22
            pts = []
            for k, v in enumerate(cc):
                pts.append(x0 + ww * k / max(len(cc) - 1, 1))
                pts.append(yb + hh * min(max(v, 0.0), 1.0))
            self.draw_lines(pts, (0.4, 0.85, 0.55))
        y -= 30
        self.draw_text("BEST PROGRAM", px, y, (0.5, 0.62, 0.78)); y -= 22
        y = self.draw_code(sel["best_prog"], px, y, 14)
        y -= 14
        self.draw_text("DREAMS  (sampled from prior, simulated)", px, y,
                       (0.5, 0.62, 0.78))
        y -= 22
        for dm in S["dreams"][:7]:
            self.draw_text("~%-14s iou %.2f  %dvox" % (
                dm["near"], dm["iou"], dm["nv"]), px, y, (0.55, 0.7, 0.6))
            y -= 17
            self.draw_text(dm["src"][:74], px + 12, y, (0.5, 0.53, 0.58))
            y -= 20
            if y < 150:
                break
        # ---- library ----
        if y > 170:
            y -= 6
            self.draw_text("LIBRARY  (stitch abstractions)", px, y,
                           (0.5, 0.62, 0.78))
            y -= 22
            for e in S["library"][:6]:
                self.draw_text("%s  used %dx" % (e["id"], e["usage"]),
                               px, y, (0.45, 0.7, 1.0))
                y -= 18
                self.draw_text(e["sexpr"][:74], px + 12, y,
                               (0.55, 0.6, 0.65))
                y -= 20
                if y < 40:
                    break


if __name__ == "__main__":
    print("device=%s  seed=%d  recog=%s stitch=%s dreams=%s" % (
        DEV, SEED, USE_RECOG, USE_STITCH, USE_DREAMS), flush=True)
    try:
        mglw.run_window_config(App, args=["--window", "pyglet"])
    finally:
        STATE.stop.set()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)            # skip daemon-thread teardown (noisy abort)

