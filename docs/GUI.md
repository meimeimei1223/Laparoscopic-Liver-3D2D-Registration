# Graphical interface (quick start)

The interface runs exactly the commands of the command line (`zlreg row ag`, `zlreg row reg`, `zlreg view pose`) with the settings of
`config/paths.json`, so a row-frame registered in the interface gives the same pose file as the command line.

## Start

```
build/bin/zlreg.exe gui                      (reads <work root>/config/paths.json)
build/bin/zlreg.exe gui --paths <file>       (another settings file, relative to the work root)
```

The work root is the folder given to CMake (`-DZLREG_WORK_ROOT`) or the environment variable `ZLREG_WORK_ROOT`. It must already hold the
inputs, the depth files, the dominant-zone rules and the initial poses (steps 1-3 of [REPRODUCE.md](REPRODUCE.md)),
and `config/paths.json` (a copy of `configs/paths.json`; `python/register.py` makes it on its first run).

## Steps

1. Choose the **frame**, the **input** set, the **depth**, the **arm** (S1: zone term; V: zone and 3D line terms) and the random
   **seed** (the paper uses 20260420). The output folder defaults to `gui/<date_time>`; check **Use GPU (V)** before running V.
2. **1 Show the initial pose**: draws the liver model at its initial pose over the frame (left picture).
3. **2 Compute a_g**: runs the a0 pre-pass on every frame of the frame group and takes the median (the table lists the a0 of
   each frame and whether it was used).
4. **3 Register (with a_g)**: registers the frame. The right picture shows the final pose; the table lists the 20 runs (E_acc
   before and after, kept value, scale) and the final values.

Every command, its console output and the log (`gui_log.txt`) are written to the row folder `<output folder>/<input>_<arm>_<depth>/`.

## Scripted run

`zlreg gui --auto "frame=echoPt1/000000;input=hand;depth=raw;arm=V;gpu=1;out=gui/test;shots=gui/test/shots"` presses the three
buttons in order, saves a screenshot after each step and closes the window.
