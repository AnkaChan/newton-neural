.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Examples
========

Four self-contained examples of neural robot dynamics ship inside the package. Each script records a dataset from
MuJoCo Warp, trains a :class:`~newton_neural.models.FlashNeRD` model, and runs the trained model side by side against
MuJoCo Warp in Newton's viewer. No external downloads are required, and all hyperparameters live as top-level
constants so you can read or adapt them easily.

.. code-block:: console

    uv run -m newton_neural.examples                                # List available examples
    uv run --extra examples -m newton_neural.examples quickstart    # Run with the OpenGL viewer
    uv run -m newton_neural.examples quickstart --viewer null       # Run headless (no display or extra deps)

Available examples
------------------

.. list-table::
   :widths: 18 28 54
   :header-rows: 1

   * - Example
     - Robot / scene
     - What it demonstrates
   * - :github:`quickstart <newton_neural/examples/example_quickstart.py>`
     - Cartpole with three position-controlled joints
     - Complete Record → Train → Evaluate → Deploy pipeline in one file with an explicit PyTorch training loop.
   * - :github:`contact_probes <newton_neural/examples/example_contact_probes.py>`
     - Quadruped on flat ground
     - Fixed ground-plane contact sensing at known foot locations via
       :class:`~newton_neural.contacts.ContactInputProbes` (no collision detection). See :doc:`contact`.
   * - :github:`contact_set <newton_neural/examples/example_contact_set.py>`
     - Quadruped with randomized box platforms per world
     - General collision-detected contact sensing via
       :class:`~newton_neural.contacts.ContactInputSet`, captured together with collision detection in a single CUDA
       graph.
   * - :github:`coupling <newton_neural/examples/example_coupling.py>`
     - Two-link arm pushing a free box
     - Two-way coupling via :class:`~newton_neural.solvers.SolverNeRDMuJoCo`, where the model predicts free-space
       joint accelerations and MuJoCo Warp resolves arm-box contact. See :doc:`coupling`.

Start with ``quickstart``; the other three examples follow the same structure while varying one component. Each
script's module docstring explains its setup, visual success criteria, and verification command.

On the first run, an example records data and trains before launching the viewer; subsequent runs load the cached
checkpoint immediately. All examples also run on CPU, though recording and training are substantially slower without
a GPU.

For RL policy training examples built on ``newton-neural``, see
`Isaac Lab <https://github.com/isaac-sim/IsaacLab>`__.

NeDO examples
-------------

Nine more examples step a scene with :class:`~newton_neural.nedo.SolverNeDO` and its default optimizers. They train
nothing: the weights of the two optimizers are part of the package, so a scene starts at once. On a CUDA device each
example records one frame into a CUDA graph and replays it.

.. experimental::

   The examples with rigid bodies use :class:`~newton_neural.nedo.NeDORigid`. NeDO rigid is an experiment. It may
   change drastically at any time, and its performance is not guaranteed.

.. list-table::
   :widths: 24 76
   :header-rows: 1

   * - Example
     - Scene
   * - :github:`nedo_rigid_chain <newton_neural/examples/example_nedo_rigid_chain.py>`
     - Six links on revolute joints swing down from the horizontal. No contact.
   * - :github:`nedo_box_stack <newton_neural/examples/example_nedo_box_stack.py>`
     - Five free boxes fall onto each other and come to rest. Body-body contact with friction.
   * - :github:`nedo_chain_on_ground <newton_neural/examples/example_nedo_chain_on_ground.py>`
     - A free chain of six capsules on ball joints falls on the ground and settles.
   * - :github:`nedo_cloth_hang <newton_neural/examples/example_nedo_cloth_hang.py>`
     - A cloth of 1089 particles held along one edge swings down.
   * - :github:`nedo_cloth_sphere <newton_neural/examples/example_nedo_cloth_sphere.py>`
     - A cloth of 2401 particles drapes over a fixed sphere. Body-particle contact and self-contact.
   * - :github:`nedo_tet_drop <newton_neural/examples/example_nedo_tet_drop.py>`
     - Two tet blocks, a soft one and a stiff one, fall on the ground.
   * - :github:`nedo_cloth_on_boxes <newton_neural/examples/example_nedo_cloth_on_boxes.py>`
     - A cloth falls over two free boxes and a free ball; the bodies feel the cloth.
   * - :github:`nedo_box_on_soft <newton_neural/examples/example_nedo_box_on_soft.py>`
     - A rigid box falls on a soft tet block and comes to rest on it.
   * - :github:`nedo_grasp <newton_neural/examples/example_nedo_grasp.py>`
     - A driven gripper closes on a soft tet cube and lifts it.

The NeDO examples take Newton's standard example flags. They have no ``--train-steps``, ``--cache-dir`` or
``--world-count``. The cloth on boxes example also accepts ``--self-contact-detector``.

T-shirt teleoperation with NeDO
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``nedo_cloth_teleop`` uses the packaged deformable optimizer, CUDA graphs and the Triton
``spatial_hashing`` detector. The front and back panels share vertices along the sides,
underarms and shoulders. The neck, cuffs and bottom stay open. The example uses its own
OpenGL 3.3 viewer. Use a CUDA GPU and install the examples extra for rendering.

.. code-block:: console

    uv run --extra examples -m newton_neural.examples nedo_cloth_teleop
    uv run --extra examples -m newton_neural.examples nedo_cloth_teleop --playback

Left-click the shirt to send the left Panda hand to that point. Right-click for the
right hand. Aim for a raised wrinkle that fits between the fingers. Each gripper
approaches from above and closes automatically in 1.1 simulated seconds.
Release the mouse button to keep the fingers closed. Click again with
the same button to open and retract. Drag to move across the table and Shift-drag
to lift or lower. The wheel changes the height of the last selected gripper.
Hold Ctrl while dragging to move both. Use the arrow keys to orbit.

Press P to replay the sequence. After two seconds, the grippers reach for the
shoulders, lift the shirt and spread it on the table. They fold each side inward
by grasping a sleeve and the adjacent hem corner. Then they turn the hands and
fold the shoulders toward the hem. On the default mesh, they open the fingers slightly and slide them
toward the hem before lifting to avoid pulling the collar up. Both hands press
the shirt and smooth it toward the hem. The right hand travels farther because
the right shoulder lands farther from the hem. The hands park for the last
3.25 seconds while the simulation continues.
Press Space to stop and release both grippers, R to reset or Esc to quit.

The default shirt has 4,854 particles and 9,536 triangles on a nominal 8 mm grid. To create
the starting pose, we dropped the shirt hem first with a wavy cross section and let it
settle. Reset restores the positions in ``nedo_shirt_start.npy`` in metres, zeroes velocity,
clears solver history and parks the grippers. Replay uses targets tuned for this
crumple and the default settings. It locates the hem corners by their rest coordinates
and searches for the shoulder edge before the last fold. A grasp can miss, slip or
catch several layers. Different GPU or library versions can change the outcome.

The archive ``panda_hand.zip`` contains the hand model, meshes, README and license from
`MuJoCo Menagerie <https://github.com/google-deepmind/mujoco_menagerie/tree/affef0836947b64cc06c4ab1cbf0152835693374/franka_emika_panda>`_.
The example loads the visual meshes, joint axes, limits and primitive collision shapes
from ``mjx_hand.xml``. It rounds the contact edges of the finger pads. Newton computes
forward kinematics for both hands. The wrist and slider trajectories are prescribed.
The fingers close from 23 to 0.5 mm from the centre. At the hem, each finger
initially opens to 12 mm on the default mesh and 23 mm on the finer mesh.
NeDO computes normal forces and friction against the cloth. No attachment holds
the fabric. The pad friction parameter is 2.6. The example omits arm and actuator dynamics, force
feedback and gripper-to-gripper contact. The null viewer test checks for fabric between both sets of pads during
each carry. It repeats the lift
with frictionless fingers and checks that the shirt slips free.

The settings approximate cotton jersey. They have not been calibrated against
material tests. The default ``--drag 1`` damps free particle velocity at 1 per second
in addition to membrane, bending and contact damping. Use ``--drag 0`` to remove
this extra damping. To suppress small vibrations, each particle blends in the mean
velocity of its mesh neighbors before drag. The blend weight is 33% on the
default mesh and 22% on the finer mesh. Particles
on opposite sides of a fold exchange no velocity through this term unless they share
a mesh edge. The solver starts each step from the velocity prediction used in NeDO
deformable training. It uses FP16 network products and seven iterations per step.
The example enables ``particle_fp64_reductions`` to reduce variation between replays.
It uses spatial hashing for self-contact and captures the physics step in a CUDA graph.
A separate CUDA graph subdivides the default render mesh to 38,144 triangles
and computes normals for lighting. This leaves the simulation mesh unchanged.

Use ``--mesh 10000`` for the experimental finer shirt. Both panels together have
19,744 simulation triangles and 78,976 rendered triangles. We transferred the
crumpled pose to the finer pattern and let it settle for another 480 steps.
``nedo_shirt_10k.npz`` stores the rest positions, triangles and settled pose.
This preset uses a 2.25 mm self-contact margin and a wider camera view.
The hands take shorter side folds and a lower arc for the final fold. When
releasing the cloth, each wrist stays still for 250 ms of simulation time.
The fingers open fully in the first 150 ms. After another 100 ms the wrist
lifts straight up before returning to park. This also applies to manual
releases with this mesh.
Use ``--iterations 5`` to try fewer solver iterations. The default is seven.

.. code-block:: console

    uv run --extra examples -m newton_neural.examples nedo_cloth_teleop --mesh 10000 --playback
    uv run --extra examples --with imageio-ffmpeg -m newton_neural.examples nedo_cloth_teleop --mesh 10000 --headless --video shirt.mp4

Each mesh has its own gripper path. The finer shirt can stretch
too far and the shoulders can miss the hem. A 10,000-vertex video or evidence
export reports a failed motion check and keeps the recording for inspection.
Tests and benchmarks enforce the same limits on both meshes.

Playback lasts 27 simulated seconds. The viewer draws every 1/240 second step at
1920 by 1080 with VSync off. It runs as fast as the hardware allows, so wall time can
differ from simulation time. Use ``--headless`` for EGL or ``--benchmark`` to run a single
measured replay in a window. Both check lift, spread, the three folds, stretch and table clearance.
From the last release onward, the mean height of the shoulder vertices must stay
below 65 mm. Throughout the final two seconds, the stack must stay below 90 mm.
On each side, the mean shoulder and hem positions along the length of the shirt
must stay within 20 mm of each other during those two seconds. These limits check
the replay for rebound and drift. The simulated layers still leave a raised collar.
From 1 to 2 seconds and during the final half second of playback, the checks limit
root mean square displacement to 0.05 mm per simulation step and 0.15 mm per video frame.
For the final video frames, the check removes each particle's linear drift to
distinguish slow settling from vibration. It limits total RMS drift to 5 mm over
the final half second. The simulation step check includes all motion.
Set ``EGL_DEVICE_ID`` if EGL numbers GPUs differently.

The counters update every 12 steps using the last 48 completed frames after warm-up.
Simulation FPS measures steps per second of simulation work, including target upload and
synchronized position readback. Overall FPS measures completed frames per wall second,
including input, simulation, mesh updates, drawing and presentation through ``glFinish``.
The null viewer runs simulation checks without OpenGL.

Video and still export redraw the recorded positions and counter values after timing
ends. The 60 FPS video shows every fourth state at simulation speed. Use ``--evidence``
to save PNG images, particle positions in ``trajectory.npy``, gripper coordinates in ``joints.npy``
and timing data in ``frame-times.csv``. Each gripper row holds the XYZ position in metres,
an XYZW quaternion and the two slider positions in metres.
The first 48 frames have no rate sample.

.. code-block:: console

    uv run --extra examples -m newton_neural.examples nedo_cloth_teleop --headless
    uv run --extra examples -m newton_neural.examples nedo_cloth_teleop --headless --benchmark
    uv run --extra examples --with imageio-ffmpeg -m newton_neural.examples nedo_cloth_teleop --headless --video shirt.mp4 --evidence data/shirt
    uv run -m newton_neural.examples nedo_cloth_teleop --viewer null --test

Particle self-contact in SolverNeDO
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Self-contact is off by default. When you enable it, the solver uses Newton's triangle mesh BVH
(``"bvh"``). To use the spatial hash grid from
`standalone NeDO <https://github.com/zhojyu/nedo/tree/7fdfb8c074c44d8257089f992e37cb431ed58933/nedo/collision>`_,
select ``"spatial_hashing"`` when you construct the solver. The grid requires a particle triangle mesh, CUDA and Triton.
The locked Linux environment includes Triton with PyTorch. Use ``"bvh"`` on CPU. To change
detectors, construct a new solver.

.. code-block:: python

   from newton_neural.nedo import SolverNeDO

   solver = SolverNeDO(
       model,
       particle_enable_self_contact=True,
       particle_self_contact_detector="spatial_hashing",
       particle_self_contact_margin=0.005,
       particle_self_contact_gap=0.005,
   )

Both detectors find vertex-triangle and edge-edge pairs within the margin plus the gap. Only the margin
sets the force range. The selection applies to self-contact inside ``solver.step`` with or without a
solver-owned collision pipeline. Rigid contacts, body-particle contacts and direct calls to the Newton
pipeline keep their usual detectors.

The grid uses NeDO's Triton kernels to build the grid, pack the primitives and test distances.
Warp scans and sorts the grid. Newton still builds its mesh acceleration structures and filters at
setup. The grid rebuilds at each scheduled query. A large primitive increases the cell size for the
whole grid and can slow detection.

The kernels write directly to Newton's fixed contact rows. Each edge pair normally produces two
entries from one distance test. With an external edge filter, the grid checks each direction separately
so the filter can exclude just one direction. The detectors can disagree near a distance threshold
because they compute distances differently. Row order can vary between runs. If a row overflows,
the solver can keep different pairs.
Increase ``particle_vertex_contact_buffer_size`` or ``particle_edge_contact_buffer_size`` for dense contact.

If the solver rejects the first network output at the default TF32 precision, try ``precision="fp32"``
with either detector. This changes the network products. Both detectors read single-precision
particle positions.

Run the same scene with each detector using the following commands.

.. code-block:: console

   $ uv run -m newton_neural.examples nedo_cloth_on_boxes --viewer null --num-frames 180 --test
   $ uv run -m newton_neural.examples nedo_cloth_on_boxes --self-contact-detector spatial_hashing --viewer null --num-frames 180 --test

CLI options
-----------

Every example accepts Newton's standard example flags plus three library-specific options:

.. list-table::
   :widths: 26 74
   :header-rows: 1

   * - Option
     - Description
   * - ``--world-count``
     - Number of parallel worlds stepped side by side by each solver. Defaults: ``9`` (``quickstart``), ``16``
       (``contact_probes``), ``16`` (``contact_set``), ``4`` (``coupling``). Camera positions are tuned for the
       defaults.
   * - ``--train-steps``
     - Number of optimizer steps. Defaults: ``2000`` (``4000`` for ``coupling``).
   * - ``--cache-dir``
     - Directory for cached datasets and checkpoints.
   * - ``--viewer``
     - Viewer backend: ``gl`` (default), ``null`` (headless), ``usd``, ``rerun``, ``viser``, or ``rtx``.
   * - ``--num-frames``
     - Number of frames to simulate in headless mode (default: ``100``).
   * - ``--test``
     - Evaluate the example's numerical accuracy checks after the final frame and exit non-zero on failure.
   * - ``--device``
     - Target Warp device (e.g., ``cuda:0`` or ``cpu``).

For headless verification (e.g., in CI or on a server without a display), combine ``--viewer null`` and ``--test``:

.. code-block:: console

    uv run -m newton_neural.examples quickstart --viewer null --num-frames 200 --test

Caching behavior
----------------

Datasets and trained checkpoints are cached under ``$XDG_CACHE_HOME/newton-neural/examples`` (or
``~/.cache/newton-neural/examples`` if ``XDG_CACHE_HOME`` is unset) unless overridden with ``--cache-dir``. Each run
prints its active cache path:

.. code-block:: text

    <cache-dir>/<name>/dataset/
    <cache-dir>/<name>/flashnerd_<train-steps>_steps.pt

- If the checkpoint exists, recording and training are skipped.
- Changing ``--train-steps`` reuses the cached dataset and trains a new checkpoint.
- Editing constants in an example file does **not** invalidate the cache; delete ``<cache-dir>/<name>/`` manually to
  re-record and retrain.
- If a recording is interrupted before completion, the partial dataset remains on disk and subsequent runs fail with
  an error pointing to that directory until you delete it.

Viewer notes
------------

The interactive OpenGL viewer requires ``pyglet`` and ``imgui-bundle``, installed via the ``examples`` extra
(``uv run --extra examples``). Running with ``--viewer null`` needs no extra packages and no display.

Each example renders two separate viewer layers (``MuJoCo Warp`` and ``FlashNeRD``) sharing the same Newton model and
offset spatially so you can compare the reference and learned twins side by side. Interactive picking forces in the
viewer are not forwarded to the solvers because learned models do not accept external perturbation forces.
