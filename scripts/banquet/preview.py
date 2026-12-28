"""Rasterize the recorded tablecloth experiment in a headless EGL context."""

import argparse
from pathlib import Path

import imageio_ffmpeg
import moderngl as gl
import numpy as np
import trimesh as tm
from arm import BASE, humanoid
from check_cloth import intersecting_pairs
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

ROOT = Path("data/banquet/fingers")
VS = """#version 330
in vec3 p;
in vec3 n;
in vec2 tex;
uniform mat4 world;
uniform mat4 vp;
out vec3 pos;
out vec3 norm;
out vec2 uv;
void main(){
    vec4 x=world*vec4(p,1.);
    pos=x.xyz;
    norm=mat3(world)*n;
    uv=tex;
    gl_Position=vp*x;
}
"""
WOOD = (0.255, 0.097, 0.043)
BRASS = (0.74, 0.424, 0.134)
STEEL = (0.23, 0.27, 0.31)
WHITE = (0.78, 0.74, 0.645)
BLACK = (0.026, 0.028, 0.032)
GLASS = (0.84, 0.93, 0.97)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-10)


def pose(p, r=None):
    m = np.eye(4)
    m[:3, 3] = p
    m[:3, :3] = np.eye(3) if r is None else r
    return m


def camera(eye, aim, scale, ortho=False):
    z = unit(np.subtract(eye, aim))
    x = unit(np.cross([0, 0, 1], z))
    view = pose(eye, np.array([x, np.cross(z, x), z]).T)
    proj = np.diag([1 / scale, 1 / scale, -0.25, 1])
    if not ortho:
        proj = np.array([[1 / scale, 0, 0, 0], [0, 16 / 9 / scale, 0, 0], [0, 0, -1.02, -0.202], [0, 0, -1, 0]])
    return proj @ np.linalg.inv(view)


def matrix(shader, key, m):
    shader[key].write(m.T.astype("f").tobytes())


def lathe(profile):
    return tm.creation.revolve(np.array(profile), sections=56)


def block(dims, center=(0, 0, 0)):
    return tm.creation.box(dims).apply_translation(center)


def particles(points):
    bead = tm.creation.icosphere(1, 0.00295)
    n = len(bead.vertices)
    p = (points[:, None, :] + bead.vertices).reshape(-1, 3)
    tri = (np.arange(len(points))[:, None, None] * n + bead.faces).reshape(-1, 3)
    return p, tri, np.tile(bead.vertex_normals, (len(points), 1))


def surface(points):
    # Sparse particle clouds can cover the entire room after a spill. Reconstruct in tiles.
    if not len(points):
        return
    step = 0.0032
    keys = np.floor(points / 0.1152).astype(int)
    # Pad occupied cubes to include the kernel support beyond the extreme samples.
    keys = np.unique(
        np.vstack([np.floor((points + np.array(delta) * 0.014 - 0.007) / 0.1152) for delta in np.ndindex(2, 2, 2)]),
        axis=0,
    ).astype(int)
    vertices = []
    faces = []
    normals = []
    count = 0
    for key in np.unique(keys, axis=0):
        origin = (key * 36 - 7) * step
        p = (points - origin) / step
        p = p[((p >= 0) & (p < 50)).all(axis=1)]
        grid = np.zeros((51, 51, 51), "f")
        idx = p.astype(int)
        f = p - idx
        for off in np.ndindex(2, 2, 2):
            np.add.at(grid, tuple((idx + off).T), np.prod(np.where(off, f, 1 - f), axis=1))
        grid = gaussian_filter(grid, 1.85)
        if grid.max() < 0.018:
            continue
        v, tri, n, _ = marching_cubes(grid, 0.018)
        center = v[tri].mean(axis=1)
        tri = tri[((center >= 7) & (center < 43)).all(axis=1)]
        vertices.append(v * step + origin)
        normals.append(n)
        faces.append(tri + count)
        count += len(v)
    if count:
        return np.vstack(vertices), np.vstack(faces), np.vstack(normals)


class Renderer:
    def __init__(self, width, gpu):
        import mujoco as mj

        self.ctx = c = gl.create_standalone_context(backend="egl", device_index=gpu)
        self.width = width
        self.frame = c.simple_framebuffer((width * 2, width * 2 * 9 // 16))
        self.shadow = c.depth_texture((2048, 2048))
        self.depth = c.framebuffer(depth_attachment=self.shadow)
        self.shadow.repeat_x = self.shadow.repeat_y = False
        self.color = c.program(vertex_shader=VS, fragment_shader=Path(__file__).with_name("light.glsl").read_text())
        self.dark = c.program(vertex_shader=VS, fragment_shader="#version 330\nvoid main(){}")
        self.sun = camera(np.array([0.7, 0.0, 0.0]) + np.array([-0.72, -0.44, 1.3]) * 2, [0.7, 0, 0], 1.27, True)
        matrix(self.color, "sun", self.sun)
        matrix(self.dark, "vp", self.sun)
        self.library = {}
        self.env = []
        self.model = model = humanoid()
        self.robot = mj.MjData(model)
        for i in np.where(model.geom_group == 2)[0]:
            j = model.geom_dataid[i]
            rows = slice(model.mesh_faceadr[j], model.mesh_faceadr[j] + model.mesh_facenum[j])
            p = model.mesh_vert[model.mesh_vertadr[j] + model.mesh_face[rows].ravel()]
            n = model.mesh_normal[model.mesh_normaladr[j] + model.mesh_facenormal[rows].ravel()]
            rgb = BLACK if model.geom_matid[i] == 0 else (0.639, 0.665, 0.662)
            self.mesh(int(i), (p, np.arange(len(p)), n), rgb)
        visor = tm.creation.icosphere(3, 1.0).apply_scale([0.045, 0.056, 0.073]).apply_translation([0.012, 0, 0.377])
        self.mesh("visor", visor, (0.014, 0.028, 0.034), 6)

        def static(mesh, rgb, kind=0):
            name = "env" + str(len(self.env))
            self.mesh(name, mesh, rgb, kind)
            self.env.append((name, np.eye(4)))

        static(block((0.92, 0.96, 0.07), (1.13, 0, -0.035)), WOOD, 1)
        static(block((0.903, 0.94, 0.008), (1.13, 0, -0.072)), BRASS, 6)
        static(block((0.84, 0.88, 0.082), (1.13, 0, -0.111)), WOOD, 1)
        for x in [0.77, 1.49]:
            for y in [-0.387, 0.387]:
                static(block((0.062, 0.062, 0.76), (x, y, -0.46)), WOOD, 1)
        static(block((18, 18, 0.06), (0, 0, -0.87)), (0.26, 0.205, 0.157), 1)
        static(block((16, 0.08, 6), (0, 1.45, 0)), (0.232, 0.36, 0.33), 3)
        static(block((0.08, 14, 6), (-1.6, 0, 0)), (0.232, 0.36, 0.33), 3)
        static(block((14, 0.05, 0.07), (0, 1.39, -0.805)), (0.089, 0.12, 0.10))
        self.mesh(
            "coupe",
            lathe(
                [
                    (0.0001, 0.001),
                    (0.036, 0.001),
                    (0.037, 0.003),
                    (0.035, 0.005),
                    (0.012, 0.006),
                    (0.005, 0.011),
                    (0.003, 0.022),
                    (0.003, 0.064),
                    (0.005, 0.072),
                    (0.019, 0.078),
                    (0.031, 0.088),
                    (0.043, 0.106),
                    (0.05, 0.125),
                ]
            ),
            GLASS,
            4,
        )
        self.mesh("lip", lathe([(0.0495, 0.1237), (0.0504, 0.1244), (0.05, 0.1255), (0.0485, 0.1255)]), BRASS, 6)
        self.mesh("foot", lathe([(0.035, 0.001), (0.037, 0.002), (0.036, 0.003)]), STEEL, 6)
        self.mesh(
            "wine",
            lathe(
                [
                    (0.0001, 0.001),
                    (0.037, 0.001),
                    (0.038, 0.004),
                    (0.01, 0.007),
                    (0.004, 0.012),
                    (0.003, 0.084),
                    (0.006, 0.092),
                    (0.026, 0.101),
                    (0.039, 0.116),
                    (0.045, 0.14),
                    (0.043, 0.16),
                    (0.035, 0.192),
                ]
            ),
            GLASS,
            4,
        )
        self.mesh("rim", lathe([(0.035, 0.191), (0.035, 0.193), (0.034, 0.193)]), BRASS, 6)
        self.mesh(
            "seal",
            tm.creation.cylinder(0.014, 0.002, sections=40)
            .apply_transform(tm.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            .apply_translation([0, -0.039, 0.105]),
            (0.29, 0.012, 0.007),
        )
        self.mesh(
            "bottle",
            lathe(
                [
                    (0.0001, 0),
                    (0.036, 0),
                    (0.039, 0.004),
                    (0.039, 0.181),
                    (0.037, 0.198),
                    (0.026, 0.214),
                    (0.014, 0.226),
                    (0.014, 0.30),
                    (0.0001, 0.30),
                ]
            ),
            (0.016, 0.052, 0.022),
        )
        self.mesh(
            "foil",
            lathe([(0.0145, 0.238), (0.0145, 0.284), (0.016, 0.286), (0.016, 0.295), (0.0145, 0.30), (0.001, 0.301)]),
            (0.35, 0.03, 0.021),
            6,
        )
        self.mesh("label", lathe([(0.0394, 0.043), (0.0394, 0.145)]), (0.89, 0.80, 0.62))
        self.mesh("labelring", lathe([(0.0396, 0.05), (0.0396, 0.055)]), BRASS, 6)
        self.mesh(
            "plate",
            lathe(
                [
                    (0.0001, -0.009),
                    (0.055, -0.009),
                    (0.071, -0.004),
                    (0.093, 0.008),
                    (0.093, 0.012),
                    (0.083, 0.012),
                    (0.065, 0.001),
                    (0.054, -0.002),
                    (0.0001, -0.002),
                ]
            ),
            WHITE,
        )
        self.mesh("decor", lathe([(0.089, 0.0122), (0.091, 0.0122)]), (0.017, 0.13, 0.17))
        for i, r in enumerate([0.036, 0.034, 0.033]):
            leaf = tm.creation.icosphere(2, 1.0).apply_scale([0.017, 0.006, 0.003]).apply_translation([0.009, 0, r])
            self.mesh("leaf" + str(i), leaf, (0.044, 0.18, 0.023))
            self.mesh(
                "fruit" + str(i),
                tm.creation.icosphere(3, r),
                [(0.95, 0.22, 0.012), (0.94, 0.56, 0.027), (0.56, 0.075, 0.014)][i],
                7,
            )
        fork = [block((0.012, 0.11, 0.004), (0, -0.028, 0)), block((0.027, 0.023, 0.004), (0, 0.037, 0))]
        fork.extend(block((0.003, 0.036, 0.003), (i * 0.008, 0.063, 0.001)) for i in [-1.5, -0.5, 0.5, 1.5])
        self.mesh("fork", tm.util.concatenate(fork), STEEL, 6)
        self.mesh("grip", block((0.015, 0.09, 0.009), (0, -0.038, 0)), (0.088, 0.037, 0.021))
        self.mesh("knife", block((0.019, 0.08, 0.003), (-0.003, 0.044, 0)), STEEL, 6)

    def mesh(self, name, data, color, kind=0):
        if isinstance(data, tm.Trimesh):
            if len(data.faces) < 80:
                data.unmerge_vertices()
            data = (data.vertices, data.faces, data.vertex_normals)
        p, tri, n = data[:3]
        uv = data[3] if len(data) > 3 else np.zeros((len(p), 2))
        buf = self.ctx.buffer(np.column_stack([p, n, uv]).astype("f").tobytes())
        idx = self.ctx.buffer(np.asarray(tri, "i").tobytes())
        vao = self.ctx.vertex_array(self.color, [(buf, "3f 3f 2f", "p", "n", "tex")], idx)
        depth = self.ctx.vertex_array(self.dark, [(buf, "3f 20x", "p")], idx)
        self.library[name] = (color, kind, vao, depth, buf, idx)

    def render(self, cloth, cups, water, q, hands, tri, close, dots, hand, mark=False):
        import mujoco as mj

        c = self.ctx
        if hand:
            aim = (hands[9, :3] + hands[10, :3]) * 0.5 + np.array([0.005, 0.0, 0.022])
            eye = aim + np.array([0.205, -0.70, 0.112])
            scale = 0.30
        elif close:
            eye = [1.65, -0.75, 1.42]
            aim = [0.89, -0.043, 0.091]
            scale = 0.39
        else:
            eye = [1.86, -2.32, 1.03]
            aim = [0.625, 0, 0.049]
            scale = 0.323
        vp = camera(eye, aim, scale)
        self.color["eye"].value = tuple(eye)
        bases = np.zeros((22, 3), "f") + 9
        bases[: len(cups)] = cups[:, :3]
        self.color["bases"].write(bases.tobytes())
        matrix(self.color, "vp", vp)
        objects = self.env.copy()
        self.robot.qpos[:] = q
        mj.mj_forward(self.model, self.robot)
        for i in np.where(self.model.geom_group == 2)[0]:
            objects.append((int(i), pose(self.robot.geom_xpos[i] + BASE, self.robot.geom_xmat[i].reshape(3, 3))))
        torso = self.robot.body("torso_link")
        objects.append(("visor", pose(torso.xpos + BASE, torso.xmat.reshape(3, 3))))
        v = cloth.reshape(-1, 3)
        y, x = cloth.shape[:2]
        # Accumulate area-weighted normals from exactly the faces used for self-contact.
        points = v[tri]
        faces = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        n = np.zeros_like(v)
        for corner in tri.T:
            np.add.at(n, corner, faces)
        n = unit(n)
        if mark:
            pairs = intersecting_pairs(v, tri)
            if len(pairs):
                mask = np.zeros(len(tri), dtype=bool)
                mask[pairs.ravel()] = True
                self.mesh("intersections", (v, tri[mask], n), (1.0, 0.008, 0.025))
                objects.append(("intersections", np.eye(4)))
                tri = tri[~mask]
        self.mesh(
            "linen",
            (v, tri, n.reshape(-1, 3), np.indices((y, x))[::-1].reshape(2, -1).T / [x - 1, y - 1]),
            (0.687, 0.63, 0.555),
            2,
        )
        objects.append(("linen", np.eye(4)))
        transforms = [pose(body[:3], Rotation.from_quat(body[3:]).as_matrix()) for body in cups]
        for tr in transforms[:-8]:
            objects.extend((k, tr) for k in ("lip", "foot", "coupe"))
        for tr, names in zip(
            transforms[-8:],
            [
                "plate decor",
                "fork",
                "knife grip",
                "fruit0 leaf0",
                "fruit1 leaf1",
                "fruit2 leaf2",
                "bottle label seal foil labelring",
                "wine rim",
            ],
            strict=True,
        ):
            objects.extend((k, tr) for k in names.split())
        fluid = particles(water) if dots and len(water) else surface(water[water[:, 2] > -0.65])
        if fluid:
            self.mesh("liquid", fluid, (0.76, 0.315, 0.019), 0 if dots else 5)
            objects.append(("liquid", np.eye(4)))
        c.enable_only(gl.DEPTH_TEST)
        self.depth.use()
        self.depth.clear()
        for name, tr in objects:
            _, kind, _, dep, *_ = self.library[name]
            if kind != 4:
                matrix(self.dark, "world", tr)
                dep.render()
        self.frame.use()
        self.frame.clear(0.68, 0.77, 0.77)
        self.shadow.use(0)
        objects.sort(key=lambda pair: 0 if self.library[pair[0]][1] != 4 else 10 - np.linalg.norm(eye - pair[1][:3, 3]))
        c.enable(gl.BLEND)
        c.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
        for name, tr in objects:
            rgb, kind, vao, *_ = self.library[name]
            if kind == 4:
                self.frame.depth_mask = False
            self.color["base"].value = rgb
            self.color["kind"].value = kind
            matrix(self.color, "world", tr)
            vao.render()
        self.frame.depth_mask = True
        img = Image.frombytes("RGB", self.frame.size, self.frame.read()).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        for key in ("linen", "liquid", "intersections"):
            if key in self.library:
                for resource in self.library.pop(key)[2:]:
                    resource.release()
        return img.resize((self.width, self.width * 9 // 16), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("take")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--frames", type=int, nargs="*")
    p.add_argument("--close", action="store_true")
    p.add_argument("--dots", action="store_true")
    p.add_argument("--hand", action="store_true")
    p.add_argument("--mark", action="store_true", help="Highlight self-intersecting triangles in red")
    args = p.parse_args()
    render = Renderer(args.width, args.gpu)
    src = dict(np.load(ROOT / (args.take + ".npz")))
    label = args.take + ("-detail" if args.close else "") + ("-sph" if args.dots else "")
    if args.hand:
        label += "-hand"
    if args.mark:
        label += "-marked"
    if not args.frames:
        video = imageio_ffmpeg.write_frames(
            str(ROOT / (label + ".mp4")),
            (args.width, args.width * 9 // 16),
            fps=24,
            quality=8,
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        video.send(None)
    for i in args.frames or range(len(src["q"])):
        img = render.render(
            *(src[k][i] for k in ("cloth", "cups", "water", "q", "hands")),
            src["triangles"],
            args.close,
            args.dots,
            args.hand,
            args.mark,
        )
        if args.frames:
            img.save(ROOT / f"{label}-{i}.jpg", quality=96)
        else:
            video.send(img.tobytes())
    if not args.frames:
        video.close()
