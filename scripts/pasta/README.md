# NeDO spaghetti in window light

These Blender scripts render a recorded spaghetti scene from the Pasta Physics Simulator by kogu.
They use a soft window light, a satin steel fork and a close camera that follows the lift.

## Required motion cache

The repository contains only the rendering scripts. The simulation cache, solver and weights are not included.
If you have the companion replay archive, extract only its `data/pasta/take2/` directory into the repository root.
Keep the numbered files together. Each sample has a `.json` file and four binary files with the extensions
`.p`, `.i`, `.mesh` and `.film`. The two stills use samples 84 and 85. The video uses samples 1 through 116.

## Re-render the plate

Run from the repository root with Blender 4.4.3 and an OptiX GPU. The scripts use Blender's Python and NumPy.
Use FFmpeg for the final encoding step.

```bash
SAVE=1 DETAIL=1 NAME=beauty SPP=144 PCT=100 VIEWS='84,1,2.52,6.20,.511;85,11,2.67,4.23,.713,-.135' blender -b --factory-startup --python-exit-code 1 -P scripts/pasta/bistro.py
MOVIE=1 SPP=56 PCT=50 blender -b --factory-startup --python-exit-code 1 -P scripts/pasta/bistro.py
ffmpeg -framerate 24 -i data/pasta/daylight/film/%04d.png -vf 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p' -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:v libx264 -crf 15 -movflags +faststart spaghetti.mp4
```

The first command writes the full plate and a close view under `data/pasta/daylight`. The saved Blender file contains the last still, with all its geometry and materials. For another still, set VIEWS to a comma-separated sample number, azimuth in degrees, camera height, horizontal distance, target height and optional horizontal offset. A Blender unit represents 100 mm. The second command rebuilds the changing surfaces for every sample. The last command encodes the resulting PNG sequence.

## Motion and appearance

The inputs are a scripted fork gesture and a 300-strand serving of ragù. The simulation runs at 300 Hz. Each capture spans six steps. Playback at 24 fps slows the motion by a factor of 50/24. The 116 images start at sample 1. The full plate uses sample 84. The close view uses sample 85.

The cache stores noodle nodes, film sectors, ingredient samples, the free surface and fork transforms. Blender sweeps tubes through the nodes, adds the film thickness, smooths the liquid surface and draws irregular morsels from the meat points. Grated Parmesan, parsley, pepper and fruit pulp are surface decorations attached to the recorded strands and sauce. The simulation does not solve their motion independently. The cutlery and plate meshes, materials, lights, camera and tabletop props are for presentation. The scene does not run the solver inside Blender.
