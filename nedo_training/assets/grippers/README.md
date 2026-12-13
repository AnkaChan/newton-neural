# Gripper and hand assets

Kinematic colliders for the NeDO deformable training scenes.
Each asset is one triangle mesh with several closed components.
Each component is one link. Every link is closed, watertight and has outward normals.

![all grippers](preview/all.png)

## Assets

| Name | Source | License | Links | Triangles | Opening [mm] | Notes |
|---|---|---|---|---|---|---|
| `franka_hand` | newton-assets `franka_emika_panda/urdf/fr3_franka_hand.urdf` | Apache-2.0 | 3 | 320 | 80.0 | Parallel jaw. Palm: source collision STL, decimated. Fingers: union of the source collision boxes. |
| `robotiq_2f85` | SuperDex `grippers/2f_85` | BSD-2-Clause | 7 | 3878 | 84.9 | Adaptive parallel jaw. The four-bar loop is replaced by its exact parallelogram solution. |
| `openarm_gripper` | SuperDex `grippers/openarm_v20/left` | Apache-2.0 (with NOTICE) | 3 | 3896 | 139.9 | Two revolute fingers. Closed gap is 1.0 mm (joint limit). |
| `allegro_hand` | newton-assets `wonik_allegro/urdf/allegro_hand_description_left.urdf` | BSD-2-Clause | 17 | 1124 | 184.2 | Left hand. Source collision boxes and fingertip spheres, no decimation. |
| `h1_hand_left` | newton-assets `unitree_h1/urdf/h1_with_hand.urdf` | BSD-3-Clause | 13 | 3880 | 121.1 | Left hand subtree only. Six coupled controls as in the URDF mimic joints. |
| `wuji_hand` | SuperDex `hands/wuji_hand2_beta1/left` | MIT (with NOTICE) | 21 | 3882 | 100.4 | Wuji Hand 2 (Beta 1), left. Only the fingers move between u=0 and u=1. |
| `hand5_generic` | Procedural, `build_assets.py` | Same as this repository | 17 | 3228 | 147.3 | Generic five-finger hand, left. One box and 16 capsules. Original geometry. |
| `hand4_generic` | Procedural, `build_assets.py` | Same as this repository | 14 | 1740 | 179.7 | Generic four-finger robot hand, left. Nine boxes and five capsules. Original geometry. |

"Opening" is the fingertip gap at u=0. For hands it is the thumb to index gap.

Source revisions:

- newton-assets: `https://github.com/newton-physics/newton-assets` at `f8fb7abcbeba2318814a74f3eeb02780ad7925d6`.
- SuperDex: `https://github.com/facebookresearch/project_superdex` at `d4b7497b40e097b74e6f3e1472b93e68146328d1`, directory `assets/bots`.

The `meta` JSON string in each `.npz` holds the exact source file, its SHA-256, the license name and the list of simplifications.
For the two generic hands it holds the primitive of each link and the joint values of the grasp.

## Use

```python
import grippers                      # numpy only; torch is optional

asset = grippers.load("franka_hand")
v = grippers.vertices(asset, 0.3)                    # [V, 3], root frame
v = grippers.vertices(asset, u_array, root_transform)  # u.shape + [V, 3]
T = grippers.link_transforms(asset, q)               # [L, 4, 4]
root = grippers.root_from_tool(asset, tool_world)    # place the tool frame in the world
u = grippers.u_for_gap(asset, 0.004)                 # u that gives a 4 mm fingertip gap
```

`asset.faces` is constant. Feed `vertices(...)` to the kinematic collider at each step.

## Conventions

- Units: metres and radians.
- `vertices` in the file are link-local. `vertex_link[v]` is the link of vertex `v`. Link 0 is the root.
- Forward kinematics: `T_link = T_parent @ joint_origin @ motion(q)`. `joint_type`: 0 fixed, 1 revolute, 2 prismatic.
- Grasp parameter: `q(u) = (1 - u) * q_open + u * q_closed`. u=0 is open. u=1 is closed.
- At u=1 the fingertips do not touch. The gap is about 0.5 mm (`closed_gap_m`). No links overlap for any u in [0, 1].
- `tool` is a 4x4 transform in the root frame.
  - Origin: the pinch point at u=1.
  - z: the approach direction. It points out of the gripper, toward the object.
  - x: the closing direction. It points from pinch group 0 to pinch group 1. Group 0 is the left finger or the thumb.
  - y = z cross x.
- `tool_protrusion_m`: how far the gripper reaches past the pinch point along tool z at u=1. Keep at least this clearance above a table.
- `gap_table` [K, 3]: columns are u, fingertip gap, smallest distance between the two fingertip link groups.
- `pinch_links`, `pad_link`, `pad_point`: the two fingertip link groups and the two pad centres.
- `link_finger`: finger index of each link. -1 is the palm.
- For hands, the grasp is a thumb to index pinch. The other fingers copy the index flexion.
  In the two generic hands the other fingers take 0.8 times the index flexion.
- All hands are left hands. A right hand is the mirror image of the output of `vertices(...)` with the face winding flipped. This is not tested.

Tool frames in the root frame:

| Name | Root link | Tool origin [m] | Tool z | Tool x |
|---|---|---|---|---|
| `franka_hand` | `fr3_hand` | (0, 0, 0.1034) | +z | -y |
| `robotiq_2f85` | `2f_85_world` | (0, 0, 0.1438) | +z | -x |
| `openarm_gripper` | `openarm_left_ee_base_link` | (0, 0, -0.164) | -z | +y |
| hands | palm or wrist link | see `tool` | see below | thumb to index |

For hands, tool z is not a root axis. It is perpendicular to x.
It lies within 50 degrees of the line from the palm centre to the pinch point.
In this cone it is the direction with the smallest `tool_protrusion_m`.
`hand5_generic` and `hand4_generic` do not use the last rule: their tool z is the palm normal, made perpendicular to x.
Always read `tool` from the asset. Do not assume a root axis.

## Simplifications

- Links joined by fixed joints are merged into one link.
- Meshes are decimated to at most about 3,900 triangles per gripper. Fingertip links get a larger share.
- A source mesh that is not watertight, or has many small holes, is replaced by a closed voxel envelope (pitch 0.5 to 1 mm).
- Largest bounding-box error at q=0 against the source: below 1 mm for every asset.
- `robotiq_2f85`: the passive joints follow the drive joint. The two closed loops stay closed (error below 1 micrometre).
- `allegro_hand` and the source Allegro URDF: the palm box overlaps the first finger links. This is in the source.
- `hand5_generic` and `hand4_generic` have no source mesh. Nothing is merged or decimated.

## Generic hands

`hand5_generic` and `hand4_generic` are original geometry. `build_assets.py` makes them from boxes and capsules.
They are not models of a product. No mesh, URDF, MJCF or joint table of another hand was used.

Palm frame (root link): +z points from the wrist to the fingertips, +y points out of the palm, +x points to the thumb side.

| | `hand5_generic` | `hand4_generic` |
|---|---|---|
| Palm box (width x thickness x length) [mm] | 88 x 26 x 96 | 100 x 32 x 100 |
| Fingers | index, middle, ring, pinky | index, middle, ring |
| Finger length, first joint to tip [mm] | 97, 105, 99, 81 | 131 each |
| Finger links (proximal, middle, distal) [mm] | index 46, 27, 24 | 55, 40, 36 |
| Finger shape | capsules, radius 9.2 to 7.5 mm | boxes 22 x 20 mm, capsule tip of radius 11 mm |
| Thumb links (base, metacarpal, proximal, distal) [mm] | 10, 50, 40, 30 | 12, 62, 48, 38 |
| Thumb shape | capsules, radius 12 to 9.5 mm | base and tip capsules, two boxes 22 x 20 mm |
| Joints | 4 thumb, 3 per finger | 4 thumb, 3 per finger |
| Opening (u=0) [mm] | 147.3 | 179.7 |
| Closed gap (u=1) [mm] | 0.5 | 0.5 |

- Thumb joints: `thumb_rotation` turns the thumb about the palm z axis. `thumb_cmc`, `thumb_mcp` and `thumb_ip` curl it.
- Finger joints: `<finger>_mcp`, `<finger>_pip` and `<finger>_dip` curl the finger toward the palm side.
- Grasp: a tip pinch of the thumb and the index finger. The thumb stays in front of the palm, in the plane of the index finger, for all u.
  Only the three curl joints of the thumb move. `thumb_rotation` stays at 90 degrees.
- u=0: the fingers are straight. The thumb points out of the palm.
- u=1: the two tip spheres are 0.5 mm apart. The index joints are at (50, 45, 15) degrees for `hand5_generic` and (35, 50, 20) degrees for `hand4_generic`.
- The builder checks that all other link pairs stay at least 1 mm apart for all u.
- The builder also checks the plane between the two pad centres: the thumb is on one side and all other links are on the other side, for all u.
  This check covers the part of the hand less than 30 mm behind the pads. So a sheet clamped at the pads does not start inside another link.

## Checks

```
python check.py            # all assets
python check.py franka_hand
```

`check.py` needs numpy only. It tests each asset for:

1. closed, watertight links,
2. outward orientation,
3. triangle count,
4. a valid kinematic tree and closed loops,
5. q=0 layout against the source bounds,
6. no finger to finger or finger to palm penetration at u = 0, 0.25, 0.5, 0.75, 1,
7. a pinch point between the fingertips and a monotonic gap.

Link pairs closer than three joints in the tree are neighbours and are not tested for penetration.

## Rebuild

`build_assets.py` rebuilds every `.npz` from the sources. `render_previews.py` draws `preview/*.png`.
For the six assets with a source, the builder needs trimesh, manifold3d, fast-simplification, h5py, yourdfpy, scipy and scikit-image.
It reads newton-assets from the Newton download cache (`~/.cache/newton`).
It reads SuperDex from the path in the environment variable `SUPERDEX_ROOT`.

The two generic hands need only numpy and no source package:

```
python build_assets.py hand5_generic hand4_generic
```

## Licenses

The license texts and notices are in `licenses/<name>/`. For the six assets with a source they are copies of the files next to each source asset.
The meshes of these six assets are modified versions of the sources: simplified, merged and re-meshed.

Permissive licenses. Redistribution is allowed, also in a public repository, if the license text and notices stay with the files:

| Asset | License | Copyright line in the license file |
|---|---|---|
| `franka_hand` | Apache License 2.0 | newton-assets `franka_emika_panda/LICENSE` |
| `openarm_gripper` | Apache License 2.0 | NOTICE: "OpenArm by Enactic (https://openarm.dev)". Keep the NOTICE file. |
| `allegro_hand` | BSD 2-Clause "Simplified" License | "Copyright (c) 2016, SimLab" |
| `robotiq_2f85` | BSD 2-Clause License | "Copyright (c) 2013, ROS-Industrial" |
| `h1_hand_left` | BSD 3-Clause License | "Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")" |
| `wuji_hand` | MIT License | "Copyright (c) 2025 Wuji Technology". Keep the NOTICE file. |
| `hand5_generic`, `hand4_generic` | Same license as this repository | None. Original procedural geometry made for this repository. See the NOTICE files. |

## Not built

- Right-hand variants. Only left hands are built.
