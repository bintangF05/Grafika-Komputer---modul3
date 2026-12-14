# Module 3 -- 3D Transforms, Projection, Texture & Real-Time

Course: *Grafika Komputer / Computer Graphics* (`25MP7716G030`), S1 Informatika semester 5. Companion to `../../Module3_EN.tex`. **Feeds the UTS directly.**

**Rule:** The transform stack, the z-buffer rasteriser, and the ray tracer are **NumPy only**. Pillow is optional (reference cross-checks). The real-time renderer (`web/`) is Three.js and is the GitHub Pages deliverable.

**Conventions** (pinned at the top of `transforms.py`, never mixed): column vectors, pre-multiply (`p' = M @ p`), chains right-to-left; right-handed; camera looks down `-z`; NDC `[-1,1]^3`, near at `z=-1`; viewport flips `y`.

## Quick Start

```bash
cd code/Module3
python -m pip install -r requirements.txt
python tests.py # -> ALL CHECKS PASSED (9 ok)
python worked_example.py # data/mymodel.obj (vertex ke-1) through every space
python raster3d.py --model data/mymodel.obj --tex data/textures/apit.jpg --w 128 --h 128 --out-prefix out/mymodel_128
python raytrace.py --model data/mymodel.obj --tex data/textures/apit.jpg --w 128 --h 128 --out-prefix out/mymodel_rt_128
python compare.py out/mymodel_128_raster.ppm out/mymodel_rt_128.ppm --diff-out out/diff_mymodel_128.ppm
python broken_scene.py --all # inside-out / zfight / stretched, with evidence
npx serve . # open http://localhost:3000/web/ (Three.js, OrbitControls, Export PPM 512x512)

File	Job	Reproduces
transforms.py	mat4 T/S/R, perspective, look_at, project, viewport, bare perspective_divide_2d	E1, E2, E3
objio.py	Minimal OBJ loader (v/vt/f, fan triangulation, v flip) + save_obj	Custom model (data/mymodel.obj)
make_model.py	Deterministic fallback model & texture generator	Baseline check
raster3d.py	MVP -> near clip -> w-divide -> viewport -> barycentric z-buffer -> perspective-correct texture (data/textures/apit.jpg) -> Lambert; mipmap & culling tests	Lab 1 & Lab 2 rasterisation
raytrace.py	Pinhole rays + Moller-Trumbore, nearest hit, same shading	Lab 2 ray tracing
worked_example.py	Traces data/mymodel.obj (vertex 1) through object->world->view->clip->ndc->screen	Lab 1 space trace
broken_scene.py	3 bugs (inside-out, zfight, stretched) each fixed by one change, with SSIM / depth evidence	Lab 2 diagnose-and-fix
metrics.py / compare.py	PSNR + global SSIM; frame diff + amplified difference image (diff_mymodel_128.ppm, diff_mymodel_mip.ppm)	Lab 2 & Lab 3 comparison
ppm_io.py / srgb.py	P6 PPM r/w and sRGB<->linear (shared with Module 1)	--
tests.py	E1-E5 + pipeline shapes + 1-triangle render + reference-frame match (ref/mymodel_ref.ppm)	Verification suite
web/index.html, web/viewer.js	Three.js 512x512 viewer (setPixelRatio(1)), OrbitControls, directional light, sRGB output, web/assets/mymodel.obj + web/assets/apit.jpg, PPM export	Lab 3 deliverable

What python tests.py Asserts
E1: (2,3,4) translate (1,0,-1) then Ry(90) -> (3,3,-3); bare perspective divide d=2 -> (2,2); the other multiply order -> (5,3,-3).

E2: look_at(eye=(1,0,0), ...) @ p == translate(-1,0,0) @ p (the camera / model duality) for p=(5,0,0).

E3: perspective(.,.,n,f) maps eye z=-n -> NDC -1, z=-f -> +1, z=-3 -> 0.5 (the 1/z crush).

E4: Perspective-correct u at the screen midpoint of a floor edge with w_L=1, w_R=9 is 0.1, not the naive 0.5.

E5: Barycentric depth 0.20/0.50/0.90 at (.25,.25,.5) is 0.625.

Projection pipeline: project / viewport shapes and ranges.

One-triangle render: Fills a plausible region at flat depth.

Reference frame: Re-rendering matches ref/mymodel_ref.ppm.

Notes on Custom Model & Web Integration
Custom 3D model & textures: Replaced the starter scene inputs with data/mymodel.obj and data/textures/apit.jpg across rasterisation (mymodel_128_raster.ppm, mymodel_cull_raster.ppm, mymodel_far_nomip_raster.ppm, mymodel_far_mip_raster.ppm), ray tracing (mymodel_rt_128.ppm), and difference maps (diff_mymodel_128.ppm, diff_mymodel_mip.ppm).

Vertex transform trace (worked_example.py): Traced data/mymodel.obj vertex 1 from Object [-1.588538, 2.315179, -5.154627, 1.0] -> World [-6.154627, 2.315179, 0.588538, 1.0] -> View [-6.154627, 2.315179, -7.411462, 1.0] -> Clip [-7.995095, 4.010008, 5.673154, 7.411462] -> NDC [-1.078747, 0.541055, 0.765457] -> Screen [x=-31.4989, y=137.6835, depth_ndc=0.765457].

Standalone WebGL viewer (web/): Copied mymodel.obj and apit.jpg into web/assets/, configured THREE.WebGLRenderer at fixed 512x512 (setPixelRatio(1)) with THREE.SRGBColorSpace, OrbitControls, auto-fit framing, directional lighting, wireframe toggle, and mymodel_three.ppm export.

Item,Status,Date,Toolchain
python tests.py,ALL CHECKS PASSED (9 ok),2026-12-14,"Windows 11, Python 3.12, NumPy, Pillow"
worked_example.py,verified -- 6-space trace on data/mymodel.obj (vertex 1),2026-12-14,same
raster3d / raytrace / broken_scene / compare,"run green -- generated 28 .ppm/.png outputs in out/ (mipmapping, culling, 128x128 raster vs raytrace, and 3 bug fixes)",2026-12-14,same
web/ Three.js viewer,"verified locally (npx serve . -> http://localhost:3000/web/) -- loads web/assets/mymodel.obj + web/assets/apit.jpg with OrbitControls, sRGB output, and 512x512 PPM export",2026-12-14,Three.js 0.160.0

Setelah di-paste dan disimpan (`Ctrl + S`) di `README.md`, jalankan perintah ini di terminal:

```bash
git add README.md
git commit -m "Update README.md and resolve merge conflict"
git push -u origin main