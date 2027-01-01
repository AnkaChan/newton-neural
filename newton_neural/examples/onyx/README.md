# Onyx bathroom cleaning

[Reference demo](https://ankachen.com/artifacts/nedo-onyx-rinse/index.html?v=3aafcb0ebc80) · [Reference film at 1080p60](https://ankachen.com/artifacts/nedo-onyx-rinse/onyx.mp4?v=236d6406a243)

This example builds on [ankac/nedo-solver at 00aacba](https://github.com/AnkaChan/newton-neural/commit/00aacba3fe55e860390dd55903b4d43d5eaad52a). Both simulations import [SolverNeDO](../../nedo.py) and use the [weights](../../_src/nedo/weights/) in this checkout. The links above show the earlier render of the same scene.

## Run the simulation

Use Linux, uv and a GPU driver compatible with the CUDA build of Warp. We tested on an NVIDIA L40 with Python 3.12 and Warp 1.19. Run these commands in Bash. The [runner](run.py) checks the solver path before launching the two 16-second simulations and two controls. It then tests the contact kernel and writes the measurements to `audit.json`.

```bash
git clone --branch ankac/onyx-scrub https://github.com/AnkaChan/newton-neural.git
cd newton-neural
unset PYTHONPATH
uv sync --frozen
export E=newton_neural/examples/onyx
export RUN="$(mktemp -d)"
export OPENBLAS_NUM_THREADS=1 NEDO_HZ=600
echo "$RUN"
uv run --frozen --with-requirements "$E/requirements.txt" python "$E/run.py" "$RUN"
```

Append `--check-only` to repeat the checks on the same files. No Blender installation is needed for this step. The two controls disable left glove contact with the seat and right glove friction with the handle, respectively.

The following measurements come from a 600 Hz run on this branch. Small differences between GPU runs are expected.

| Measurement | With contact and friction | Control |
| --- | ---: | ---: |
| Final seat angle | 94.89° at 16 s | −0.08° at 4 s without glove contact |
| Brush head rise at 6.55 s | 68.12 mm | 0.085 mm without handle friction |

## Scene

Start with [the brush, right glove and water](scrub.py) or [the hinged seat and left glove](scrub_lid.py). [The left wrist controller](scrub_sleeve.py) plans the approach. [The glove generator](wash_glove.py) supplies the mesh and flat rest pattern for both hands.

The film runs for 16 seconds at 60 fps. Simulation frames 0 through 959 appear once in order. Both hands start stationary for 0.35 seconds. The side view tracks the reach until the seat angle first exceeds 0.5 degrees. A closer view then shows the rest of the lift. Both solves include an extra sample at 16 s. Each frame uses the simulated position and orientation of the seat and the vertex positions of both gloves at that time.

| First frame | Action |
| --- | --- |
| 0 | Side view of the kneeling robot at rest. |
| 21 | The left hand reaches from above the knee to the underside of the seat. |
| 96 | Cut to the closer view of the lift. The exact frame is recorded in audit.json. |
| 180 | The right hand approaches a dry ceramic brush cup. |
| 226 | The glove closes around the shaft over 2.1 s. |
| 377 | The hand lifts the brush and splash guard clear of the rim. |
| 446 | A wide view shows the transfer to the bowl. |
| 616 | The brush makes contact with the wall. |
| 691 | The camera shows the loaded glove for 2.05 s. |
| 814 | The brush follows the inner wall. |
| 905 | A wide view shows the end of the stroke. |

## Blender assets

In Blender 4.4, append the collection `Long cuff | utility gloves` from Marigold.blend or use either marked object in the Asset Browser. The left glove is relaxed. The right glove wraps around a 24 mm handle. Set its shape key `Unworn | membrane rest` to 1 to inspect the flat pattern. The intermediate key values are for inspection only. The movie reads particle positions from the simulation. Each glove uses one connected mesh, with a single boundary around the rolled cuff. Keep the Mould attribute for the material coordinates. The vertex groups identify the palm, five fingers, gauntlet and lip. The modifiers smooth the surface and add a 0.65 mm lining. The dimensions are in meters. The gloves are posed meshes without a skeleton.

Append `Onyx | Kneeling service humanoid` from Onyx.blend to get the kneeling robot. Transform keys drive the body. Shape keys store both glove surfaces for frames 1 through 960. The brush and bathroom are in the film scene only. Onyx is an original design inspired by the bathroom reference. It uses no Tesla CAD or controller.

## Coupling

Two SolverNeDO instances use custom Warp forces and a 1/600 s time step. The brush rigid body and lid mechanism use NeDORigidMaximal. All elastic and water particles use NeDODeformable. No part uses the reduced optimizer. The brush, right glove, bristles and water share one solve, with contact and fluid forces evaluated inside each of its 36 iterations. The entire left glove and the hinge share the second solve. The two solves exchange no forces. The wrists follow prescribed paths. Inverse kinematics places the arms. Loads do not feed back to the robot.

The seat and cover form one 1.38 kg link on a revolute joint. The left solve uses 36 iterations per step after 0.5 s of settling. The planned wrist path uses the relaxed finger envelope to approach the underside. The angle in the planner only guides the wrist. The hinge has gravity, damping and soft angular stops. It has no target angle. A Warp kernel evaluates each dynamic membrane vertex against an elliptical annulus, four cylindrical feet and the cover. Contact uses a 1.4 mm envelope, a normal spring and damper, and regularized friction with a coefficient of 0.18. The two bodies receive opposite forces at the same point. The rigid body also receives the moment about the hinge origin. A stationary annular proxy supports the glove at the bowl rim. The fixed knee and joint axle use sphere and capsule contact. The left arm withdraws to a pose just above the knee.

The four-second control disables only glove contact with the moving link. The audit checks that the palm and forearm trajectories match. It reports the angle in each run and the distance between corresponding loaded and control vertices at the peak of the summed normal loads. These distances include sliding and compression. They measure a change in position, not strain.

The brush simulation uses 36 iterations per step and 0.5 s of settling. Twelve samples under the circular splash guard can carry load on the cup rim. The dry cup has a rounded rim, vertical sides and a bottom for bristle contact. It contains no water particles. The guard has no collision forces against the toilet. The check samples its lower perimeter for clearance. The right hand approaches with extended fingers. The inner hand interpolates between 25 poses to close around the handle. Each right palm and finger vertex has an associated moving tangent plane that approximates the inner hand. The planes include up to 2.6 mm of inward grip preload. Contact pressure is unilateral. Tangential springs and damping have a friction limit. This approximation gives the inner surface a preferred registration with the hand. It does not solve independent finger motion or simulate putting on the glove.

The material reference is an unworn, flattened glove. We spread the cuff and compress the two layers toward a plane. An offline optimization balances the stretched edges and diagonals against the flat pattern and a smoothness penalty. The folded thumb and rolled cuff retain thickness. The resulting mesh supplies all membrane spring rest lengths. The hand starts inside a separate open pose. The closing command only changes the inner hand contact planes. Longitudinal bending forces resist sharp buckling along the four fingers.

Each glove has 3,417 dynamic nodes. Springs resist stretch, shear and bending. The same vertices form the visible subdivision cage. Only the palm and finger nodes can contact the handle. Each node has 0.135 g of effective mass. These values are for numerical behavior and have no calibration against a specific latex product. The glove has no self-contact force or collision model for the rest of the robot. Local tangent planes approximate the robot hand inside each glove. Normal stiffness is 760 N/m on the left and 248 N/m on the right. The left hand holds a fixed finger pose. The right hand closes around the brush. Tangential springs reference the moving hand and have a friction limit.

Each cuff has 27 rings of 40 dynamic vertices. The tapered cut follows the arm. The flat pattern has 19% extra length over a 76 mm region above the wrist. The cuff has lower stretch stiffness than the previous cut. Discrete second differences resist bending around and along the tube. Bending resistance increases near the rolled lip and palm seam. No cuff vertex has a hand contact plane or a target position. A moving, tapered elliptical proxy approximates the forearm, with a rounded wrist and a 2.3 mm contact envelope. Contact acts under compression. The friction limit is 0.72 times the normal force. Both cuffs share their respective palm mesh and solver. Both cuffs use 0.5 s of settling. The fit check measures the elliptical radial clearance at the 40 free-edge nodes and the average of their individual axial travel ranges in the forearm frame. The same axial measurement covers the 40 nodes where the cuff joins the palm.

The free handle receives normal and friction forces and their moments. A tangential displacement history and a Coulomb limit model sliding. The handle contact uses a 2.12 mm node envelope and a tangential stiffness of 470 N/m. This keeps the visible subdivision surface clear of the shaft under the new load distribution. The friction coefficient is 0.86. No position constraint connects the handle to the wrist. The zero-friction control disables only glove-to-handle friction. Both runs measure the rise of the brush head at 6.55 s relative to frame zero. The player shows grip offset only after the fingers close.

Each of 120 brush bundles has seven nodes. Two root nodes transfer loads to the core through springs. Stretch springs and discrete curvature forces act along the bundle. Nine rendered fibers share each simulated centerline. The 4,864 SPH particles use a poly6 density estimate and a spiky pressure gradient. Water and brush nodes exchange drag and repulsion. Water can push the core. The basin uses a fixed elliptical cone with a flat bottom and rim. The model omits bundle self-contact, full shaft immersion forces, drainage, cleaning chemistry and dirt removal.

## Water comparison

The reference and rinse caches cover the same prescribed wrist motion. Both use a 7 mm particle spacing, a 14 mm support radius and 36 NeDO iterations per 1/600 s step. The water forces are custom Warp kernels in the maximal NeDO force evaluation. No separate SPH integrator or water animation runs. The pressure term acts on excess density only. There is no calibrated physical viscosity, surface tension, wetting or capillary model.

| Parameter in the force kernels | Reference | Rinse |
| --- | ---: | ---: |
| Pair velocity damping coefficient | 8 | 2 |
| Pair attraction coefficient | 0.65 | 0 |
| Basin sliding coefficient for water | 0.018 | 0.002 |
| Brush node repulsion radius (mm) | 6 | 3.4 |
| Brush repulsion coefficient | 26000 | 14500 |
| Brush drag coefficient | 36 | 16 |

The 9 mm spacing along a bundle leaves gaps between the smaller repulsion regions. Drag still acts within the 14 mm support. Each interaction applies equal and opposite forces to water and bristles. These effective coefficients have no experimental calibration. Several terms change together. The comparison measures the combined effect.

The surface grid spacing is 2.5 mm. The grid origin snaps to multiples of this spacing. The density filter has a 3.4 mm standard deviation. Two smoothing passes follow extraction. The separate comparison video projects every particle and every brush centerline from 10 s to 16 s at 60 fps. It uses no surface reconstruction. The counts measure water above 360 mm in world coordinates, including both splashes and water caught on the brush. The dotted line lies 125 mm above the floor of the bowl.

## Checks

The chart shows the upward support from the cup, normal force on the seat and the sum of brush contact magnitudes at the basin wall. All three use a common scale. Bow is the largest perpendicular distance from a node to the line through its own root and tip. The maximum spans all bundles. The player follows the same bundle throughout the movie in a plane fixed to the brush. The dashed line shows its straight rest shape. The projection preserves scale and can hide motion outside that plane.

The wrist view follows the longitudinal column of the right cuff with the largest root mean square displacement from the initial profile. It plots axial distance and elliptical radius in the forearm frame and omits roll. The gray outline approximates the forearm contact surface.

The interactive finger view projects two longitudinal rows of the index finger onto a plane perpendicular to the brush. Each dot represents the total normal force on one ring of 16 nodes. This diagram omits the other fingers. The three pattern images use the rest mesh and samples 229 and 354.

The thumb check compares the length of the curve through the centers of its 22 rings in both base poses and all simulated samples. It also checks that the tip stays on the palm side in the wrist frame. The thumb load sums the normal force magnitudes at thumb nodes that touch the handle. The three inspection views reuse the solved mesh and handle pose at frame 745 in a studio setting.

The lid check tests the left glove cage against the seat, feet, cover and bowl at 961 samples. It repeats these tests on the subdivided glove with thickness every six frames during the first four seconds and at the peak contact load. The glove check tests nonadjacent cage triangles of both gloves at 961 samples and measures subdivision vertex distance to the shaft. It checks the left glove against the assembled lower body at all 961 samples and the subdivided glove there every twelve frames starting at frame 174. It also tests each cuff and the first two palm rows against the forearm meshes. It omits inner lining thickness. The lid check measures separating planes between the raised seat, lid and tank at rest. Particle margins refer to center positions. These checks cover sampled states and do not guarantee continuous collision avoidance.

## Render and inspect

Use Blender 4.4 with Cycles. The Blender command clears LD_LIBRARY_PATH so OptiX uses the host driver even if the simulator uses a CUDA compatibility library. Continue in the same shell with `blender` on your path. These commands check the meshes, reconstruct the water and render seven preview frames in `$RUN/proof`.

```bash
function onyx_python() {
    uv run --frozen --with-requirements "$E/requirements.txt" python "$E/$1" "${@:2}"
}
function onyx_blender() {
    uv run --frozen env -u LD_LIBRARY_PATH blender -t 6 -b --factory-startup --python-exit-code 1 -P "$E/$1"
}
onyx_blender scrub_check.py
CHECK_LID=1 onyx_blender scrub_render.py
onyx_python scrub_surface.py "$RUN"
PROOF=0,95,96,180,355,745,815 WIDTH=760 SPP=10 onyx_blender scrub_render.py
```

To build the 1080p60 film and local player, run the following commands. Only the optional water comparison needs a previous simulation cache and a CJK font.

```bash
if [ -f reference/sim.npz ] && [ -f "${CJK_FONT:-}" ]; then
    onyx_python scrub_compare.py reference/sim.npz "$RUN/sim.npz" "$CJK_FONT" "$RUN/particles.mp4"
fi
WIDTH=1920 SPP=20 onyx_blender scrub_render.py
INSPECT_FRAME=745 WIDTH=1280 SPP=32 onyx_blender scrub_asset.py
onyx_python scrub_film.py "$RUN" --film
```

Open `$RUN/NeDO-Scrub.html` beside the generated video. To split the frame render across GPUs, set WORKERS to the process count. Set WORKER to a unique zero-based index and CUDA_VISIBLE_DEVICES to the assigned GPU. Encode once after all processes exit.

To export the standalone Blender assets, run these two commands.

```bash
onyx_blender scrub_asset.py
MODEL="$RUN/Onyx.blend" WIDTH=1920 onyx_blender scrub_render.py
```
