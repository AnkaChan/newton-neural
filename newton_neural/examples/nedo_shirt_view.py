# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Draw the shirt and table with the same OpenGL passes in the window and in EGL playback."""

import numpy as np
import pyglet
from pyglet import gl
from pyglet.graphics.shader import Shader, ShaderProgram
from pyglet.image.buffer import Framebuffer
from pyglet.window import key, mouse

WIDTH, HEIGHT = 1280, 720
SHADOW = 1536

VERTEX = """
#version 330 core
in vec3 position;
in vec3 normal;
in vec3 pattern;
uniform mat3 camera;
uniform bool shadow;
out vec3 p, n, uv, light;
void main(){
    p = position;
    uv = pattern;
    n = normal;
    light = vec3(p.x+.44*p.z,p.y+.32*p.z,-p.z)*vec3(1.55,1.55,1.);
    gl_Position=vec4(shadow ? light : camera*p-vec3(0,.205,0),1.);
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
    float slub=noise(floor(st*vec2(120.,1300.)));
    float fiber=noise(floor(st*1500.));
    return dye*(.92+.065*slub+.095*fiber);
}

void main(){
    if(shadow) return;
    float sun=visibility();
    if(uv.z>1.){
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


class Surface:
    """Round the silhouette with one subdivision pass. The solver keeps the original mesh."""

    def __init__(self, faces, count):
        a, b, c = faces.T
        edge = np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
        ends, first, inv = np.unique(edge, axis=0, return_index=True, return_inverse=True)
        self.left, self.right = ends.T
        opposite = np.concatenate((c, a, b))
        last = np.full(len(ends), -1)
        np.maximum.at(last, inv, np.arange(len(inv)))
        self.up, self.down = opposite[first], opposite[last]
        self.boundary = first == last
        ab, bc, ca = (count + inv).reshape(3, -1)
        self.faces = np.concatenate([np.column_stack(t) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
        self.ids = self.faces.T.ravel()
        self.source, self.target = np.hstack((ends.T, ends.T[::-1]))
        self.degree = np.bincount(self.target)[:, None]
        # Smooth neck, cuffs and hem along the opening to keep the trim straight.
        rim = ends[self.boundary]
        u, v = np.hstack((rim.T, rim.T[::-1]))
        self.rim = np.unique(u)
        self.adjacent = v[np.argsort(u)].reshape(-1, 2)

    def refine(self, q):
        mid = 0.5 * (q[self.left] + q[self.right])
        other = 0.5 * (q[self.up] + q[self.down])
        other[self.boundary] = mid[self.boundary]
        neighbors = np.column_stack([np.bincount(self.target, axis[self.source]) for axis in q.T])
        smooth = 0.625 * q + 0.375 * neighbors / self.degree
        smooth[self.rim] = 0.75 * q[self.rim] + 0.125 * q[self.adjacent].sum(axis=1)
        return np.vstack((smooth, 0.75 * mid + 0.25 * other)).astype(np.float32)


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
        self.surface = Surface(faces, len(rest))
        rest = self.surface.refine(rest)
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
        self.rings = [
            pyglet.shapes.Arc(0, 0, radius=11, thickness=3, color=color) for color in ((255, 173, 68), (88, 242, 219))
        ]
        self.status = pyglet.text.Label("", x=32, y=HEIGHT - 44, font_size=15, color=(42, 48, 48, 255), weight="bold")
        self.rate = pyglet.text.Label(
            "", x=WIDTH - 32, y=HEIGHT - 46, anchor_x="right", font_size=20, weight="bold", color=(24, 64, 69, 255)
        )
        self.hint = pyglet.text.Label("", x=32, y=26, font_size=11, color=(55, 56, 52, 255))

    def aim(self, yaw, pitch):
        self.yaw, self.pitch = yaw, pitch
        az, el = np.deg2rad([yaw, pitch])
        x, y = np.cos(az), np.sin(az)
        c, s = np.cos(el), np.sin(el)
        self.camera = np.array([[x, y, 0], [-y * s, x * s, c], [-y * c, x * c, -s]]) * np.array(
            [[2.16], [2.16 * WIDTH / HEIGHT], [1.0]]
        )

    def draw(self, positions, hands, frame, measured_fps):
        q = self.surface.refine(positions)
        a, b, c = q[self.surface.faces.T]
        normals = np.cross(b - a, c - a)
        ids = self.surface.ids
        smooth = np.column_stack([np.bincount(ids, np.tile(axis, 3), minlength=len(q)) for axis in normals.T])
        self.mesh.position[:] = q.ravel()
        self.mesh.normal[:] = smooth.astype(np.float32).ravel()
        gl.glEnable(gl.GL_DEPTH_TEST)
        program = self.program
        with program:
            program["camera"] = self.camera.T.flatten().tolist()
            program["shadow"] = True
            self.map.bind()
            gl.glViewport(0, 0, SHADOW, SHADOW)
            gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
            self.mesh.draw(gl.GL_TRIANGLES)
            self.map.unbind()
            gl.glViewport(0, 0, *self.window.get_framebuffer_size())
            self.window.clear()
            program["shadow"] = False
            gl.glActiveTexture(gl.GL_TEXTURE0)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.depth.id)
            self.table.draw(gl.GL_TRIANGLES)
            self.mesh.draw(gl.GL_TRIANGLES)
            gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        gl.glDisable(gl.GL_DEPTH_TEST)
        for h, ring in enumerate(self.rings):
            held = hands == h
            if held.any():
                xy = self.project(positions[held].mean(axis=0))[:2]
                ring.position = tuple(xy)
                ring.draw()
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
                    (10, "Gathered"),
                    (76, "Lift"),
                    (168, "Unfold"),
                    (190, "Release"),
                    (300, "Fold"),
                    (360, "Settle"),
                )
                if frame < end
            )
            hint = f"Playback     {frame / self.fps:04.1f} s"
        self.status.text = f"NeDO    /    {phase}"
        self.hint.text = hint
        self.rate.text = f"{measured_fps:.1f} FPS" if measured_fps is not None else "-- FPS"
        self.rate.draw()
        self.status.draw()
        self.hint.draw()

    def present(self):
        self.window.flip()
        gl.glFinish()

    def project(self, q):
        return (q @ self.camera.T + [1.0, 0.795, 0.0]) * [WIDTH / 2, HEIGHT / 2, 1.0]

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
            if np.any(shirt.ids == self.active):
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
