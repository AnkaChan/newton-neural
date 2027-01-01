# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Blender construction for the open-cuff latex shell."""

import numpy as np
from atelier import mat, mesh


def latex(name, color, rough, emboss=False):
    m = mat(name, color, 0, rough)
    nodes = m.node_tree.nodes

    def connect(a, b):
        m.node_tree.links.new(a, b)

    def node(t, x, y):
        ob = nodes.new("ShaderNode" + t)
        ob.location = (x, y)
        return ob

    bs = nodes["Principled BSDF"]
    bs.inputs["IOR"].default_value = 1.51
    bs.inputs["Coat Weight"].default_value = 0.048
    bs.inputs["Coat Roughness"].default_value = 0.28
    coords = node("Attribute", -1360, 50)
    coords.attribute_name = "Mould"
    noise = node("TexNoise", -1050, 50)
    connect(coords.outputs["Vector"], noise.inputs["Vector"])
    noise.inputs["Scale"].default_value = 2300.0
    noise.inputs["Detail"].default_value = 2.0
    bump = node("Bump", -700, 50)
    bump.inputs["Distance"].default_value = 0.000088
    bump.inputs["Strength"].default_value = 0.38
    connect(noise.outputs["Fac"], bump.inputs["Height"])
    if emboss:
        # Project the two engraved diagonals in the material's rest frame.
        prod = node("Math", -640, -330)
        prod.operation = "MULTIPLY"
        for i, k in enumerate((-1, 1)):
            dot = node("VectorMath", -1130, -300 - 240 * i)
            dot.operation = "DOT_PRODUCT"
            dot.inputs[1].default_value = (2660, 1840, k * 2570)
            connect(coords.outputs["Vector"], dot.inputs[0])
            wave = node("Math", -900, -300 - 240 * i)
            wave.operation = "SINE"
            connect(dot.outputs["Value"], wave.inputs[0])
            connect(wave.outputs[0], prod.inputs[i])
        relief = node("Bump", -405, -120)
        relief.inputs["Distance"].default_value = 0.00022
        relief.inputs["Strength"].default_value = 0.76
        connect(prod.outputs[0], relief.inputs["Height"])
        connect(bump.outputs[0], relief.inputs["Normal"])
        bump = relief
    connect(bump.outputs[0], bs.inputs["Normal"])
    return m


def materials():
    return [
        latex("Marigold | dipped rubber", "FFBB00", 0.47),
        latex("Grip | crosshatch", "FABB02", 0.46, True),
        latex("Beaded lip", "F28E06", 0.36),
        mat("Flock lining", "FFF0C7", 0, 0.76),
    ]


def shell_mesh(data, mats, parent=None, left=False):
    p = data["open" if left else "closed"]
    faces = [a[::-1].tolist() if left else a.tolist() for a in np.split(data["idx"], data["offsets"])]
    ob = mesh("Wash glove.L" if left else "Wash glove.R", p, faces, mats[0], parent, True)
    ob["Latex"] = True
    g = data["region"]
    data_closed = data["closed"]
    for m in mats[1:]:
        ob.data.materials.append(m)
    for i, f in enumerate(faces):
        if i // 40 in (1, 2):
            ob.data.polygons[i].material_index = 2
        elif (1 <= g[f[0]] <= 5 and np.mean(data_closed[f, :2] ** 2) < 0.00048) or (
            g[f[0]] == 0 and p[f[0], 1] > -0.010
        ):
            ob.data.polygons[i].material_index = 1
    attr = ob.data.attributes.new("Mould", "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", data["open"].astype("f").ravel())
    for i, n in enumerate(("Palm", "Little", "Ring", "Middle", "Index", "Thumb", "Gauntlet", "Lip")):
        ob.vertex_groups.new(name=n).add(np.where(g == i)[0].tolist(), 1.0, "REPLACE")
    sub = ob.modifiers.new("Mould surface", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    thick = ob.modifiers.new("Latex and flock", "SOLIDIFY")
    thick.thickness = 0.00065
    thick.offset = -1.0
    thick.material_offset = 3
    return ob


def deform(ob, p):
    ob.data.vertices.foreach_set("co", p.astype("f").ravel())
    ob.data.update()
