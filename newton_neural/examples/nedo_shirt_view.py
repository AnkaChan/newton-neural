# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Draw the shirt and table with the same OpenGL passes in the window and in EGL playback."""

import numpy as np
import pyglet
import warp as wp
from pyglet import gl
from pyglet.graphics.shader import Shader, ShaderProgram
from pyglet.image.buffer import Framebuffer
from pyglet.window import key, mouse

WIDTH, HEIGHT = 1920, 1080
SHADOW = 1536

VERTEX = """
#version 330 core
in vec3 position;
in vec3 normal;
in vec3 pattern;
uniform mat3 camera;
uniform bool shadow;
uniform vec4 left_tool, right_tool;
out vec3 p, n, uv, light;
void main(){
    p = position;
    uv = pattern;
    if(pattern.z>2.5){
        vec4 tool = pattern.z<3.5 ? left_tool : right_tool;
        p+=tool.xyz+vec3(pattern.y*tool.w,0.,0.);
    }
    n = normal;
    light = vec3(p.x+.44*p.z,p.y+.32*p.z,-p.z)*vec3(1.55,1.55,1.);
    gl_Position=vec4(shadow ? light : camera*p-vec3(0,.350,0),1.);
}
"""

FRAGMENT = """
#version 330 core
in vec3 p,n,uv,light;
uniform bool shadow;
uniform sampler2D depth;
uniform mat3 camera;
out vec4 color;

float noise(vec2 xy){
    vec3 a=fract(vec3(xy.xyx)*.1031);
    a+=dot(a,a.yzx+33.33);
    return fract((a.x+a.y)*a.z);
}

// Blend neighboring yarn samples and fade detail smaller than a pixel.
float yarn(vec2 st){
    vec2 cell=floor(st);
    vec2 t=smoothstep(vec2(0.),vec2(1.),fract(st));
    float a=mix(noise(cell),noise(cell+vec2(1.,0.)),t.x);
    float b=mix(noise(cell+vec2(0.,1.)),noise(cell+vec2(1.)),t.x);
    vec2 footprint=fwidth(st);
    return (mix(a,b,t.y)-.5)*(1.-smoothstep(.65,1.65,max(footprint.x,footprint.y)));
}

float visibility(){
    vec3 c=light*.5+.5;
    if(any(greaterThan(abs(light.xy),vec2(.98)))) return 1.;
    float sum=0.;
    for(int i=0;i<32;++i){
        float t=float(i)*2.4;
        vec2 tap=vec2(cos(t),sin(t))*sqrt(float(i)+.5);
        float z=texture(depth,c.xy+tap*.00095).r;
        sum+=smoothstep(.0004,.003,c.z-z);
    }
    return 1.-sum/32.;
}

vec3 jersey(){
    vec3 dye=vec3(.145,.435,.525);
    vec3 trim=vec3(.98,.89,.73);
    vec2 st=uv.xy;
    float cuff=.256-abs(st.x);
    float collar=length((st-vec2(0,.2))*vec2(1.,1.47))-.064;
    float hem=st.y+.2;
    float edge=min(cuff,min(collar,hem));
    if(collar<.011 || cuff<.009) dye*=.62;
    if(abs(cuff-.016)<.003 || abs(cuff-.024)<.0017) dye=trim;
    if(abs(edge-.009)<.0008 || abs(edge-.006)<.0006) dye*=.82+.36*step(.4,fract((st.x+st.y)*300.));
    vec2 badge=st-vec2(.082,.083);
    if(uv.z>0. && length(badge)<.025){
        if(badge.y>0.) dye=vec3(1.,.58,.29);
        else if(fract(badge.y*180.+.15)<.6) dye=trim;
    }
    float slub=yarn(st*vec2(120.,1000.));
    float fiber=yarn(st*1100.);
    return dye*(1.+.065*slub+.095*fiber);
}

void main(){
    if(shadow) return;
    float sun=visibility();
    if(uv.z>2.5){
        vec3 N=normalize(n);
        vec3 V=-normalize(transpose(camera)[2]);
        vec3 L=normalize(vec3(-.44,-.32,1.));
        float highlight=pow(max(0.,dot(N,normalize(V+L))),32.);
        vec3 accent=uv.z<3.5 ? vec3(1.,.51,.10) : vec3(.05,.81,.76);
        vec3 dye=uv.x<.5 ? vec3(.14,.17,.21) : uv.x<1.5 ? vec3(.55,.61,.66) :
            uv.x<2.5 ? vec3(.96,.96,.93) : uv.x<3.5 ? accent : vec3(.08,.095,.105);
        vec3 lit=dye*(.48+.17*N.z+.5*sun*max(0.,dot(N,L)));
        color=vec4(lit+highlight*sun*.39+(uv.x>2.5 && uv.x<3.5 ? .32*accent : vec3(0.)),1.);
    }else if(uv.z>1.){
        float grain=noise(floor(p.xy*vec2(14.,1800.)));
        vec3 wood=vec3(.89,.84,.765)*(.99+.018*grain-.175*length(p.xy));
        color=vec4(wood*(.71+.29*sun),1.);
    }else{
        vec3 N=normalize(n);
        vec3 V=-normalize(transpose(camera)[2]);
        if(dot(N,V)<0.) N=-N;
        float lambert=max(0.,dot(N,normalize(vec3(-.44,-.32,1.))));
        float sheen=pow(1.-abs(dot(N,V)),3.);
        vec3 rgb=jersey()*(.52+.13*N.z+.52*lambert*sun)+vec3(.1*sheen);
        color=vec4(rgb,1.);
    }
}
"""


@wp.kernel
def _subdivide(
    q: wp.array[wp.vec3],
    indices: wp.array[int],
    weights: wp.array[float],
    offsets: wp.array[int],
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
):
    i = wp.tid()
    value = wp.vec3(0.0)
    for j in range(offsets[i], offsets[i + 1]):
        value += weights[j] * q[indices[j]]
    points[i] = value
    normals[i] = wp.vec3(0.0)


@wp.kernel
def _normals(points: wp.array[wp.vec3], faces: wp.array[wp.vec3i], normals: wp.array[wp.vec3]):
    tri = faces[wp.tid()]
    a, b, c = tri[0], tri[1], tri[2]
    n = wp.cross(points[b] - points[a], points[c] - points[a])
    wp.atomic_add(normals, a, n)
    wp.atomic_add(normals, b, n)
    wp.atomic_add(normals, c, n)


class Surface:
    """Precompute subdivision weights and capture refinement and normal generation on CUDA."""

    def __init__(self, faces, rest):
        count = len(rest)
        a, b, c = faces.T
        edge = np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
        ends, first, inv = np.unique(edge, axis=0, return_index=True, return_inverse=True)
        ab, bc, ca = (count + inv).reshape(3, -1)
        self.faces = np.concatenate([np.column_stack(t) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
        # Each interior edge gets 3/8 per endpoint and 1/8 per opposite vertex.
        opposite = np.concatenate((c, a, b))
        last = np.full(len(ends), -1)
        np.maximum.at(last, inv, np.arange(len(inv)))
        boundary = first == last
        ids = np.arange(count + len(ends))
        middle = ids[count:]
        src, dst = np.hstack((ends.T, ends.T[::-1]))
        degree = np.bincount(dst)
        rim = np.zeros(count, dtype=bool)
        rim[ends[boundary]] = True
        # Boundary vertices only average their two neighbours on the same opening.
        keep = ~rim[dst] | np.tile(boundary, 2)
        rows = np.concatenate((ids[:count], dst[keep], middle, middle, middle[~boundary], middle[~boundary]))
        cols = np.concatenate((ids[:count], src[keep], *ends.T, opposite[first[~boundary]], opposite[last[~boundary]]))
        blend = np.where(boundary, 0.5, 0.375)
        weights = np.concatenate(
            (
                np.where(rim, 0.75, 0.625),
                np.where(rim, 0.125, 0.375 / degree)[dst[keep]],
                blend,
                blend,
                np.full(2 * sum(~boundary), 0.125),
            )
        )
        order = np.argsort(rows, kind="stable")
        offsets = np.r_[0, np.bincount(rows).cumsum()]
        self.q = wp.array(rest, dtype=wp.vec3)
        self.points = wp.empty(len(ids), dtype=wp.vec3)
        self.normals = wp.empty_like(self.points)
        self.triangles = wp.array(self.faces, dtype=wp.vec3i)
        self.stencil = [
            wp.array(cols[order], dtype=int),
            wp.array(weights[order], dtype=float),
            wp.array(offsets, dtype=int),
        ]
        self.output = wp.empty((2, len(ids)), dtype=wp.vec3, device="cpu", pinned=True)
        self._update()
        with wp.ScopedCapture() as capture:
            self._update()
        self.graph = capture.graph

    def _update(self):
        wp.launch(_subdivide, len(self.points), inputs=[self.q, *self.stencil, self.points, self.normals])
        wp.launch(_normals, len(self.faces), inputs=[self.points, self.triangles, self.normals])
        wp.copy(self.output[0], self.points)
        wp.copy(self.output[1], self.normals)

    def refine(self, positions):
        self.q.assign(positions)
        wp.capture_launch(self.graph)
        wp.synchronize_stream()
        return self.output.numpy()


def gripper_mesh(program):
    """Build the two parallel grippers in wrist coordinates, in millimeters."""

    positions, normals, attributes = [], [], []

    def facet(points, color, jaw):
        a, b, c, d = np.asarray(points)
        n = np.cross(b - a, c - a)
        n = n / np.linalg.norm(n)
        positions.extend((a, b, c, a, c, d))
        normals.extend([n] * 6)
        attributes.extend([(color, jaw)] * 6)

    def extrusion(rim, z, height, color, jaw=0, front=False):
        lower = [(x, y, z) for x, y in rim]
        upper = [(x, y, z + height) for x, y in rim]
        if front:
            lower, upper = [[(x, -z, y) for x, y, z in row] for row in (lower, upper)]
        for j in range(len(rim)):
            facet((lower[j - 1], lower[j], upper[j], upper[j - 1]), color, jaw)
        for row in (lower[::-1], upper):
            for j in range(1, len(row) - 1):
                facet((row[0], row[j], row[j + 1], row[0]), color, jaw)

    def block(x, y, z, w, d, h, color, jaw=0, r=1.0):
        a, b = w / 2, d / 2
        rim = [
            (x + i, y + j)
            for i, j in (
                (-a + r, -b),
                (a - r, -b),
                (a, -b + r),
                (a, b - r),
                (a - r, b),
                (-a + r, b),
                (-a, b - r),
                (-a, -b + r),
            )
        ]
        extrusion(rim, z, h, color, jaw)

    def cylinder(x, y, z, r, h, color, jaw=0, front=False, sides=24):
        rim = [(x + r * np.cos(a), y + r * np.sin(a)) for a in np.arange(sides) * 2 * np.pi / sides]
        extrusion(rim, z, h, color, jaw, front)

    black, steel, ceramic, accent, rubber = range(5)
    # Motor housing, guide rail, mounting flange and recessed fasteners.
    block(0, 0, 58, 90, 37, 8, black, r=3)
    block(0, 0, 66, 90, 38, 28, ceramic, r=6)
    block(0, 0, 94, 88, 36, 6, steel, r=5)
    block(0, -19, 74, 35, 3, 11, black)
    block(0, -20, 77, 26, 3, 5, accent)
    cylinder(0, 0, 100, 18, 8, black)
    cylinder(0, 0, 108, 19, 3, accent)
    cylinder(0, 0, 111, 19, 6, steel)
    cylinder(0, 0, 117, 13, 7, black)
    cylinder(0, 0, 124, 9, 1, steel)
    cylinder(0, 0, 125, 5, 1, rubber)
    for side in (-1, 1):
        for y in (-10, 10):
            cylinder(side * 34, y, 100, 3.8, 1, black)
            cylinder(side * 34, y, 101, 2, 1, steel, sides=6)
        cylinder(side * 31, 80, 19, 3, 1, steel, front=True)
        cylinder(side * 31, 80, 20, 1.6, 1, black, front=True, sides=6)
        # Each sliding carriage and pad use the same jaw displacement as the collision shape.
        block(0, 0, 49, 19, 34, 10, steel, side)
        block(0, 0, 16, 10, 29, 33, black, side)
        block(0, 0, 0, 10, 36, 16, rubber, side)
        block(0, 0, 15, 11, 35, 3, accent, side)
        for z in (26, 40):
            cylinder(0, z, 14, 2.4, 1.5, steel, side, front=True, sides=8)
    # The vertex shader uses the third component to select the wrist transform.
    pattern = np.vstack([np.column_stack((attributes, np.full(len(positions), tool))) for tool in (3, 4)])
    return program.vertex_list(
        2 * len(positions),
        gl.GL_TRIANGLES,
        position=("f", (np.asarray(positions * 2) * 0.001).ravel()),
        normal=("f", np.asarray(normals * 2).ravel()),
        pattern=("f", pattern.ravel()),
    )


class View:
    def __init__(self, rest, faces, fps):
        self.fps = fps
        self.window = pyglet.window.Window(
            WIDTH,
            HEIGHT,
            "NeDO  /  Shirt",
            vsync=False,
            config=gl.Config(double_buffer=True, depth_size=24, red_size=8, green_size=8, blue_size=8),
        )
        print("OpenGL", gl.gl_info.get_renderer())
        self.program = ShaderProgram(Shader(VERTEX, "vertex"), Shader(FRAGMENT, "fragment"))
        self.depth = pyglet.image.Texture.create(
            SHADOW, SHADOW, internalformat=gl.GL_DEPTH_COMPONENT24, fmt=gl.GL_DEPTH_COMPONENT, blank_data=False
        )
        self.map = Framebuffer()
        self.map.attach_texture(self.depth, attachment=gl.GL_DEPTH_ATTACHMENT)
        self.map.bind()
        gl.glDrawBuffer(gl.GL_NONE)
        gl.glReadBuffer(gl.GL_NONE)
        if not self.map.is_complete:
            raise RuntimeError(self.map.get_status())
        self.map.unbind()
        self.surface = Surface(faces, rest)
        rest, _ = self.surface.refine(rest)
        faces = self.surface.faces
        self.mesh = self.program.vertex_list_indexed(
            len(rest),
            gl.GL_TRIANGLES,
            faces.flatten().tolist(),
            position="f",
            normal="f",
            pattern=("f", rest.flatten()),
        )
        self.table = self.program.vertex_list_indexed(
            4,
            gl.GL_TRIANGLES,
            [0, 1, 2, 2, 3, 0],
            position=("f", [-2, -2, 0, 2, -2, 0, 2, 2, 0, -2, 2, 0]),
            normal="f",
            pattern=("f", [0, 0, 2] * 4),
        )
        self.aim(0.0, 52.0)
        self.grippers = gripper_mesh(self.program)
        self.status = pyglet.text.Label("", x=48, y=HEIGHT - 64, font_size=22, color=(42, 48, 48, 255), weight="bold")
        self.rate = pyglet.text.Label(
            "", x=WIDTH - 48, y=HEIGHT - 66, anchor_x="right", font_size=25, weight="bold", color=(24, 64, 69, 255)
        )
        self.hint = pyglet.text.Label("", x=48, y=38, font_size=16, color=(55, 56, 52, 255))

    def aim(self, yaw, pitch):
        self.yaw, self.pitch = yaw, pitch
        az, el = np.deg2rad([yaw, pitch])
        x, y = np.cos(az), np.sin(az)
        c, s = np.cos(el), np.sin(el)
        self.camera = np.array([[x, y, 0], [-y * s, x * s, c], [-y * c, x * c, -s]]) * np.array(
            [[1.93], [1.93 * WIDTH / HEIGHT], [1.0]]
        )

    def draw(self, positions, joints, frame, measured_fps):
        q, normals = self.surface.refine(positions)
        # Write the two buffers as contiguous arrays, avoiding per-component ctypes conversion.
        np.ctypeslib.as_array(self.mesh.position)[:] = q.ravel()
        np.ctypeslib.as_array(self.mesh.normal)[:] = normals.ravel()
        gl.glEnable(gl.GL_DEPTH_TEST)
        program = self.program
        with program:
            program["camera"] = self.camera.T.flatten().tolist()
            program["left_tool"] = joints[0, [0, 1, 2, 7]].tolist()
            program["right_tool"] = joints[1, [0, 1, 2, 7]].tolist()
            program["shadow"] = True
            self.map.bind()
            gl.glViewport(0, 0, SHADOW, SHADOW)
            gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
            self.mesh.draw(gl.GL_TRIANGLES)
            self.grippers.draw(gl.GL_TRIANGLES)
            self.map.unbind()
            gl.glViewport(0, 0, *self.window.get_framebuffer_size())
            self.window.clear()
            program["shadow"] = False
            gl.glActiveTexture(gl.GL_TEXTURE0)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.depth.id)
            self.table.draw(gl.GL_TRIANGLES)
            self.mesh.draw(gl.GL_TRIANGLES)
            self.grippers.draw(gl.GL_TRIANGLES)
            gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        gl.glDisable(gl.GL_DEPTH_TEST)
        if frame is None:
            phase = "Manual"
            hint = (
                "Left / right click to grip or release     Drag to move     Shift-drag to lift     "
                "Ctrl for both     Space to drop     R reset     P play"
            )
        else:
            phase = next(
                name
                for end, name in (
                    (2, "Gathered"),
                    (3.1, "Grasp shoulders"),
                    (4.75, "Lift"),
                    (7.05, "Unfold"),
                    (7.9, "Release"),
                    (9, "Grasp hem"),
                    (11.75, "Fold hem"),
                    (12.65, "Release"),
                    (15.95, "Fold left"),
                    (16.85, "Release"),
                    (20.15, "Fold right"),
                    (24, "Settle"),
                )
                if frame / self.fps < end
            )
            hint = f"Playback     {frame / self.fps:04.1f} s"
        self.status.text = f"NeDO    /    {phase}"
        self.hint.text = hint
        sim, overall = ("--", "--") if measured_fps is None else (f"{value:.1f}" for value in measured_fps)
        self.rate.y = HEIGHT - 66 if frame is None else 38
        self.rate.text = f"Simulation   {sim} FPS       Overall   {overall} FPS"
        self.rate.draw()
        self.status.draw()
        self.hint.draw()

    def present(self):
        self.window.flip()
        gl.glFinish()

    def project(self, q):
        return (q @ self.camera.T + [1.0, 0.650, 0.0]) * [WIDTH / 2, HEIGHT / 2, 1.0]

    def controls(self, shirt, play):
        """Keep two independent grips latched so one mouse can manipulate both sides."""
        self.frame = 0 if play else None
        self.active = 0
        self.pending_release = None

        @self.window.event
        def on_key_press(symbol, modifiers):
            self.pending_release = None
            if symbol == key.ESCAPE:
                self.window.has_exit = True
            elif symbol in (key.R, key.P):
                shirt.reset()
                self.frame = 0 if symbol == key.P else None
            elif symbol == key.SPACE:
                shirt.release()
                self.frame = None
            elif symbol in (key.LEFT, key.RIGHT, key.UP, key.DOWN):
                self.aim(
                    self.yaw + 10 * ((symbol == key.LEFT) - (symbol == key.RIGHT)),
                    np.clip(self.pitch + 5 * ((symbol == key.UP) - (symbol == key.DOWN)), 18, 85),
                )

        @self.window.event
        def on_mouse_press(x, y, button, modifiers):
            if button not in (mouse.LEFT, mouse.RIGHT):
                return
            self.frame = None
            self.active = int(button == mouse.RIGHT)
            if shirt.grasp[self.active] >= 0:
                self.pending_release = button
                return
            projected = self.project(shirt.q)
            distance = np.linalg.norm(projected[:, :2] - [x, y], axis=1)
            candidates = np.flatnonzero((distance < 17) & (shirt.ids < 0))
            if len(candidates):
                score = projected[candidates, 2] + distance[candidates] * 0.00065
                shirt.grip(self.active, candidates[score.argmin()])

        @self.window.event
        def on_mouse_release(x, y, button, modifiers):
            if button == self.pending_release:
                shirt.grip(int(button == mouse.RIGHT), None)
            self.pending_release = None

        def move(delta, both):
            self.pending_release = None
            if self.frame is None:
                for h in range(2):
                    if h == self.active or both:
                        shirt.goals[h] = np.clip(shirt.goals[h] + delta, [-0.42, -0.33, 0.007], [0.42, 0.33, 0.52])

        @self.window.event
        def on_mouse_drag(x, y, dx, dy, buttons, modifiers):
            if not buttons & (mouse.LEFT | mouse.RIGHT):
                return
            if modifiers & key.MOD_SHIFT:
                delta = [0, 0, dy * 0.001]
            else:
                delta = [*np.linalg.solve(self.camera[:2, :2], [2 * dx / WIDTH, 2 * dy / HEIGHT]), 0]
            move(delta, modifiers & key.MOD_CTRL)

        @self.window.event
        def on_mouse_scroll(x, y, scroll_x, scroll_y):
            move([0, 0, 0.018 * scroll_y], False)
