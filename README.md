# ngplot.py

Command-line plotter for ngspice raw files. Reads binary and ASCII formats,
overlays multiple files on shared axes, and handles mixed real/complex variable
layouts produced by post-processed save expressions.

## Dependencies

- Python 3.6+
- `numpy`
- `matplotlib`

No other packages required. The raw file parser is self-contained.

## Usage

```
ngplot.py [OPTIONS] file1.raw [file2.raw ...]
```

### Options

| Option | Description |
|---|---|
| `-col <name>` | Signal to plot. Repeatable; one subplot per signal. |
| `-list` | Print available signals and exit. |
| `-png <file>` | Save to PNG instead of opening an interactive window. |
| `-h`, `--help` | Show help and exit. |

## Quick start

```bash
# See what's in a raw file
ngplot.py sim.raw

# Plot one signal
ngplot.py sim.raw -col v(out)

# Plot two signals (two subplots, stacked)
ngplot.py sim.raw -col v(in) -col v(out)

# Overlay a corner sweep (one curve per file)
ngplot.py corners/*.raw -col v(out)

# Save to PNG
ngplot.py sim.raw -col v(out) -png bode.png
```

## Signal name matching

Signal names are matched case-insensitively. The `v()` / `i()` wrapper is
optional when it is unambiguous: if only `v(out)` exists, specifying `out`
resolves to it. Similarly for `i(out)`.

If **both** `v(out)` and `i(out)` are present in the raw file, using the bare
name `out` is ambiguous — ngplot prints a warning and skips that trace. Use
the explicit form:

```bash
ngplot.py sim.raw -col v(out)   # voltage at node out
ngplot.py sim.raw -col i(out)   # current through out
```

## Analysis types

### Transient and DC

Each `-col` produces one subplot. The x-axis is formatted with SI prefixes
(e.g. `10 µs`, `1.2 mV`).

### AC

Each `-col` produces **two** subplots (magnitude in dB, phase in degrees),
unless the signal is already a pre-computed real scalar (e.g. saved via
`vdb()`, `vp()`, or a `let` expression). Pre-computed scalars are detected
automatically from their variable type (`decibel`, `phase`) or by checking
whether the stored data is real-valued, and are plotted on a **single**
subplot with the appropriate y-axis label.

```
# Complex transfer function: expands to mag + phase subplots
ngplot.py ac.raw -col av

# Pre-computed dB gain: single subplot, no re-processing
ngplot.py ac.raw -col av_db
```

## Multiple files / corner sweeps

Pass multiple raw files on the command line (shell glob expansion works).
All files are overlaid on the same axes using the `tab10` color cycle — one
color per curve. The analysis type is inferred from the first file; all files
are assumed to contain the same analysis type.

```bash
ngplot.py tt.raw ff.raw ss.raw -col v(out)
ngplot.py corners/*.raw -col v(out)
```

If a single raw file contains **multiple plot blocks** (produced by
`appendwrite` inside a `.control` loop), each block is treated as a separate
curve, equivalent to having multiple files.

```spice
* ngspice .control example: appendwrite corner sweep
.control
  set appendwrite
  foreach corner tt ff ss sf fs
    alter ...
    ac dec 20 1 100Meg
    write sweep.raw v(out)
  end
  quit
.endc
```

```bash
ngplot.py sweep.raw -col v(out)   # overlays all 5 corners
```

## Binary format notes

ngspice binary raw files use a mixed-width layout in AC (`complex` flagged)
files:

- The sweep axis (frequency/time) is always `real64`.
- True AC signal variables are `complex128` (real + imaginary pair).
- Post-processed scalars (`vdb()`, `vp()`, `let`-assigned values) are written
  as `real64` even though the file is flagged `complex`.

The parser auto-detects the per-variable width by trying the plausible
layouts and selecting the one whose total byte count matches the data section
size. This is unambiguous and does not require knowing the ngspice version.

## `-list` output format

```
$ ngplot.py sim.raw

No -col specified. Available signals:

sim  -  AC Analysis  (901 pts)
  x-axis : frequency
  av            (notype)
  av_db         (decibel)
  av_ph         (notype)
  av_ph_rad_uw  (phase)
```

For a file with multiple plot blocks (corner sweep):

```
sweep[0]  -  Transient Analysis  (1001 pts)
  x-axis : time
  v(out)  (voltage)
  i(r1)   (current)

sweep[1]  -  Transient Analysis  (1001 pts)
  ...
```

## Running the tests

```bash
python3 test_ngplot.py
```

The test suite is self-contained: it generates synthetic raw files (binary and
ASCII, transient and AC, including the mixed real/complex layout), runs the
parser and plotter against them, and checks results numerically. No ngspice
installation required.
