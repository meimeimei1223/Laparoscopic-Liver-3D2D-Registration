# Graphical interface

`zlreg gui` lets you register one frame yourself, button by button: load a group of frames, make the initial pose (template
matching, placement, rotation with the view ray), scale the depth, run the 20 searches of the registration (all at once, or one per
Ctrl+G), and move the pose by hand. Every button changes what the view shows. The buttons run exactly the commands of the command
line (`zlreg init score|select`, `zlreg row ag`, `zlreg row reg`) or show the results of the paper's files, with the settings of
`config/paths.json`, so a frame registered in the window gives the same pose file as the command line.

## Start

```
build/bin/zlreg.exe gui                         (reads <work root>/config/paths.json)
build/bin/zlreg.exe gui --frame echoPt3/000000  (another first frame)
build/bin/zlreg.exe gui --paths <file>          (another settings file, relative to the work root)
build/bin/zlreg.exe gui --out <folder>          (the session folder, relative to the work root; default gui/<date_time>)
build/bin/zlreg.exe gui --tpl-dir <folder>      (where the template files tpl_<patient>.bin are, if not in <work root>/init/tpl)
build/bin/zlreg.exe gui --tpl-folder <folder>   (the folder of templates for "Generate templates": a cache; default <session>/init/tpl)
build/bin/zlreg.exe gui --ref <folder>          (records of another run to compare the results with, for example the paper's)
build/bin/zlreg.exe gui --classic               (the earlier window with three buttons)
```

The work root is the folder given to CMake (`-DZLREG_WORK_ROOT`) or the environment variable `ZLREG_WORK_ROOT`. It must already hold
the inputs, the depth files, the dominant-zone rules and the initial poses (steps 1-3 of [REPRODUCE.md](REPRODUCE.md)), and
`config/paths.json` (a copy of `configs/paths.json`; `python/register.py` makes it on its first run). Everything the window writes
goes to the session folder.

## Layout and keys

The view is on the left: the frame with the model over it (camera view, key A) or the 3D scene; a line at its top says what was done
and what can be done next. The sidebar is on the right. Its top shows three circles for the parts of the work (input, initial pose,
registration; a click opens that part). Below them, one section for each part, each with a coloured bar. Only the section you work
in is open; the others show a summary, and a click on a heading opens it. Rest the pointer on a button to see what it does.

| key / mouse | action |
|---|---|
| A | camera view over the frame on / off (off: the 3D view) |
| Q | the Pose Library |
| Ctrl+G | the next search of the registration |
| 1 | the view; 2, 3, 4: the detail pages of the initial pose; 5: the registration |
| F12 | a screenshot into `<session>/screenshots` |
| left drag / right drag / wheel (3D view) | turn / move / zoom the view |

## The work, section by section

1. **INPUT**, two ways. "Prepared work folder": the input sets of the work folder (steps 1-3 of [REPRODUCE.md](REPRODUCE.md)).
   "Your own files": drop the files onto the window (a folder is sorted by file type) or choose them: the camera (`K.txt`, or a
   camera file of the dataset with the distortion), the liver model (`liver.obj`) with its 3D annotation (`labels.json`), and for
   every frame the image, the 2D annotation (the annotation tool's JSON: `zone_rle` and `lines`) and the depth
   (`depth_metric.bin`), paired in name order. "Build the input" runs `zlreg source` into `<session>/source`: the frames
   undistorted with the camera file (a 3840 x 2160 image is halved first), the zones and line points undistorted the same way, the
   model, the depth and the dominant-zone rule, as the scripts of the paper do; the input set `own` and the group named after the
   patient are then added to the session. In the prepared work folder: choose a group of frames (one template and one a_g per group) and press "Load the frames of the group": all its
   frames appear as small pictures, and a click on one chooses the frame (an orange tick: registered in this session). Below them:
   the input set (labels), the depth, the arm (the paper uses arm V) and the seed (20260420). The view shows the frame with its
   zones and the five line layers (right and left silhouette, falciform ligament, right and left ridge), and the depth as a point
   cloud (A off; "Depth map" shows it as colours). "Proceed to the initial pose >>" opens the next section.
2. **INITIAL POSE**: first "Generate templates": `zlreg init model` makes the model file of the patient and `zlreg init render`
   renders its 14,742 templates (OpenGL 4.5, a few seconds; about 1.9 GB) into the TEMPLATES folder (choose it, type it, or drop a
   folder or a `tpl_<patient>.bin` onto the window; empty = `<session>/init/tpl`). If the templates are already there, the window
   asks: "Use them" (no rendering), "Make them again" (rendered into a new folder of the session and compared byte by byte with
   them; they are not changed) or "Cancel". The model file and the templates are compared byte by byte with the paper's files.
   From here on the session uses its own initial poses (`<session>/init`, `<session>/config/paths.json`). Then three buttons, in
   turn, each putting the model where that step has it. "Template matching": `zlreg init score` and `init select` for the frames of
   the group (about 45 s), the poses file of the patient, the comparison with the paper's initial poses, and the model as the
   chosen template was rendered (the template, as scored, is shown in the corner). "Place: distance and centre": moved onto the
   frame's liver (distance and centre from the two squares). "Rotate with the view ray": the initial pose. Every pose goes to the
   Pose Library. DETAILS opens pages with the 20 best templates of the group, the two squares of the placement and the rotation
   before and after ("Back to the view" returns).
3. **REGISTRATION** (the paper's settings): "Compute a_g of the group" runs the a0 pre-pass on the frames of the group; the depth is
   then drawn at a_g. "Register (20 searches)" registers the frame and shows every search while it runs; "Search by search
   (Ctrl+G)" holds the same run before every search, and every Ctrl+G press runs the next one (20 presses give the same pose as the
   run above). The view shows the pose of the search chosen, and a panel the plot of E (the distance of the depth points to the
   model + the distance of the 3D lines, mm) of every search, whether it was kept, the table, and buttons to replay the searches.
   RESULTS: "Save the results" writes `<session>/results.csv` (also after every registration): one line per record of the session
   with the frame, the settings, a_g, a, E and the final pose; with a folder of records of another run ("compare with", or `--ref`),
   each line also gives that record and the largest differences of R and t, and whether the pose is the same.
4. **MANUAL** (not the paper's settings): "Move the pose with the mouse" (left drag: turn the model about its centre, right drag:
   move it, wheel: along the view, shift + wheel: the scale of the depth), or "Pick point pairs (Umeyama)": a point on the frame,
   then the same point on the model; with 3 or more pairs "Compute the pose from the pairs" gives a pose by the Umeyama method.
   "Register from this pose (manual)" runs the 20 searches from there. Everything from this section is marked MANUAL and goes to
   `<session>/manual/`.

The 3D view (A off) shows the liver model with its zones and lines, the depth cloud at the scale of the pose shown, the camera with
the frame behind the scene, the lines of the input lifted to 3D with the depth, and line pairs: each lifted point joined to the
nearest point of the model curve of the same layer (for the layers of arm V of the frame).

## Pose Library

Every button that makes a pose adds an entry: the template's pose, the placed pose, the initial pose, each Ctrl+G press, every
registration and every manual pose. An entry holds its name, E, the scale a of the depth (mm = depth in metres x a) and the time.
The selected entry is the current result: it is the one shown, and "Save library" writes `<session>/pose_library_<patient>_<frame>.json` (p_cam = s R p_model + t, OpenCV camera, mm).

## Files of the session

`<session>/<input>_<arm>_<depth>/` is the row folder of the paper's run: the a_g file (`ag/`), the run record
`frame_<patient>_<frame>.json` (as `zlreg row reg`), the pose file and `searches/<patient>_<frame>/search_<k>.json` (every search:
E, kept or not, the kept pose and the scale a; `zlreg row reg --search-log`). Ctrl+G runs go to `<row folder>_ctrlG_<time>/`
(`--search-gate`: the run waits for `gate/.../go_<k>` before search k), manual runs to `manual/`. `gui_log.txt` lists every button
and command with its time; `results.csv` lists the results. A session with its own initial poses also has `init/` (model, scores,
placement, poses, the console output of every `zlreg init` command) and `config/paths.json`; opening the session again resumes it.

## Scripted input

`zlreg gui --script <file> --shots <folder>` feeds key presses and clicks into the same event path as the mouse and keyboard and
saves screenshots (one command per line): `wait <frames>`, `key A` / `key ctrl+G`, `click <label>`, `clickat <label> <x> <y>`,
`drag <label> <x0> <y0> <x1> <y1> [right]`, `wheel <label> <n>`, `waitidle`, `waitsearch`, `shot <name>`, `quit`. Labels are the
button texts and the view names (`view:main`, `view:reg`, `view:manual`, `view:pickframe`, `view:pickmodel`); positions are
fractions of the item. `drop <path>` gives the window a dropped file or folder, `type patient <name>` and `type ref <folder>` fill
those fields. `--rects <file>` writes, every few frames, the place of every item (label, then x0 y0 x1 y1 in window pixels) and a
first line with the state (running job, open section, input set, frame, initial-pose stage, files of the own input), for driving the
window with the real mouse and keyboard from outside.
