#!/usr/bin/env python3
"""
ngplot.py - Plot ngspice raw files.

Usage:
    ngplot.py [OPTIONS] file1.raw [file2.raw ...]

Options:
    -col <name>     Signal to plot (repeatable, one subplot per signal)
    -png <file>     Save plot to PNG instead of showing interactive window
    -h, --help      Show this help

For AC analysis each -col produces two subplots: magnitude (dB) and phase (deg).
Multiple raw files are overlaid on the same axes (one curve per file).
If a raw file contains multiple plots (e.g. from appendwrite corner sweeps),
each plot is treated as a separate curve.

Supports ngspice binary and ASCII raw file formats.
"""

import sys
import os
import struct
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ---------------------------------------------------------------------------
# Raw file parser
# ---------------------------------------------------------------------------

class RawPlot:
    """One plot block from a raw file (there may be several per file)."""

    def __init__(self):
        self.title = ""
        self.date = ""
        self.plotname = ""       # e.g. "Transient Analysis", "AC Analysis"
        self.flags = []          # e.g. ["real"] or ["complex"]
        self.n_vars = 0
        self.n_points = 0
        self.variables = []      # list of (index, name, type_str)
        self.data = {}           # name -> np.ndarray (complex or float)

    @property
    def is_complex(self):
        return "complex" in self.flags

    @property
    def analysis_type(self):
        p = self.plotname.lower()
        if "transient" in p:
            return "tran"
        if "ac" in p:
            return "ac"
        if "dc" in p:
            return "dc"
        if "operating" in p or "op" in p:
            return "op"
        if "noise" in p:
            return "noise"
        return "unknown"

    @property
    def x_name(self):
        """Name of the sweep/time axis (first variable)."""
        if self.variables:
            return self.variables[0][1]
        return None

    @property
    def x(self):
        if self.variables:
            return self.data.get(self.variables[0][1])
        return None


def _parse_ascii_block(lines, start):
    """
    Parse one plot block from ASCII raw file lines starting at 'start'.
    Returns (RawPlot, next_line_index).
    """
    plot = RawPlot()
    i = start

    # Header
    while i < len(lines):
        line = lines[i]
        i += 1
        low = line.lower()

        if low.startswith("title:"):
            plot.title = line[6:].strip()
        elif low.startswith("date:"):
            plot.date = line[5:].strip()
        elif low.startswith("plotname:"):
            plot.plotname = line[9:].strip()
        elif low.startswith("flags:"):
            plot.flags = line[6:].strip().lower().split()
        elif low.startswith("no. variables:"):
            plot.n_vars = int(line.split(":")[1].strip())
        elif low.startswith("no. points:"):
            plot.n_points = int(line.split(":")[1].strip())
        elif low.startswith("variables:"):
            # Variable list follows, one per line, until "values:" or "binary:"
            for _ in range(plot.n_vars):
                vline = lines[i].strip()
                i += 1
                parts = vline.split()
                idx = int(parts[0])
                name = parts[1]
                vtype = parts[2] if len(parts) > 2 else ""
                plot.variables.append((idx, name, vtype))
        elif low.startswith("values:"):
            break  # data follows
        elif low.startswith("binary:"):
            # Shouldn't happen in ASCII block, but guard
            break

    # Data: interleaved, n_points rows of n_vars values
    # Complex values are written as two floats on the same token separated by ','
    # or as consecutive lines depending on ngspice version.
    # ngspice writes: each point as n_vars lines, each line: "<idx>\t<value>"
    # For complex: "<idx>\t<real>,<imag>"
    raw_vals = [[] for _ in range(plot.n_vars)]

    point = 0
    var_idx = 0
    while i < len(lines) and point < plot.n_points:
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        # Check if this is the start of a new plot block
        if line.lower().startswith("title:"):
            i -= 1  # rewind
            break

        parts = line.split("\t")
        val_str = parts[-1].strip() if len(parts) > 1 else parts[0].strip()

        if "," in val_str:
            # complex
            re_s, im_s = val_str.split(",")
            raw_vals[var_idx].append(complex(float(re_s), float(im_s)))
        else:
            try:
                raw_vals[var_idx].append(float(val_str))
            except ValueError:
                pass

        var_idx += 1
        if var_idx >= plot.n_vars:
            var_idx = 0
            point += 1

    for idx, (_, name, _) in enumerate(plot.variables):
        arr = raw_vals[idx]
        if arr and isinstance(arr[0], complex):
            plot.data[name] = np.array(arr, dtype=complex)
        else:
            plot.data[name] = np.array(arr, dtype=float)

    return plot, i


def _parse_binary_block(buf, offset, plot):
    """
    Parse binary data section into plot.data.

    ngspice binary layout in a 'complex' flagged file is NOT uniform:
      - frequency/time axis (var 0): always real64 (8 bytes)
      - signal variables: complex128 (16 bytes) for true AC signals,
        BUT real64 (8 bytes) for post-processed scalars (decibel, phase,
        notype scalars like vdb/vp expressions, etc.)

    We determine per-variable width by trying all combinations and picking
    the layout whose total byte count matches the available data.
    Returns new offset.
    """
    n_vars   = plot.n_vars
    n_points = plot.n_points
    is_complex = plot.is_complex

    if not is_complex:
        # Transient / DC: all real64
        arrays = [[] for _ in range(n_vars)]
        for _ in range(n_points):
            for v in range(n_vars):
                val = struct.unpack_from("<d", buf, offset)[0]
                arrays[v].append(val)
                offset += 8
        for idx, (_, name, _) in enumerate(plot.variables):
            plot.data[name] = np.array(arrays[idx], dtype=float)
        return offset

    # --- Complex file: determine per-variable width ---
    # Axis (var 0) is always real64.
    # For remaining vars, type string hints at width:
    #   'voltage', 'current', 'notype' that are true AC signals -> complex128
    #   'decibel', 'phase', 'frequency', 'time'                 -> real64
    # But 'notype' is ambiguous (used for both raw TF and post-processed scalars).
    #
    # Strategy: infer widths that make n_points * point_bytes == available data bytes.

    avail = len(buf) - offset

    # Type-based heuristic: which vars are likely real64?
    REAL_TYPES = {'decibel', 'phase', 'frequency', 'time', 'temp'}

    def type_hint(vtype):
        """Return True if this variable type should be real64."""
        return vtype.strip().lower() in REAL_TYPES

    # Build candidate width list: axis always real, rest guessed from type
    widths_heuristic = [8]   # var 0 = axis = real64
    for _, _, vtype in plot.variables[1:]:
        widths_heuristic.append(8 if type_hint(vtype) else 16)

    point_size_heuristic = sum(widths_heuristic)
    point_size_all_cplx  = 8 + (n_vars - 1) * 16   # axis real + rest complex
    point_size_all_real  = n_vars * 8
    point_size_all_cplx2 = n_vars * 16              # everything complex incl. axis

    # Pick the layout whose point_size * n_points == avail
    candidates = {
        'heuristic': widths_heuristic,
        'all_cplx':  [8]  + [16] * (n_vars - 1),
        'all_real':  [8]  * n_vars,
        'all_cplx2': [16] * n_vars,
    }

    chosen_widths = None
    for name, widths in candidates.items():
        ps = sum(widths)
        if ps * n_points == avail:
            chosen_widths = widths
            break

    if chosen_widths is None:
        # Fall back to heuristic and hope for the best
        chosen_widths = widths_heuristic

    # Read data with chosen widths
    arrays = [[] for _ in range(n_vars)]
    for _ in range(n_points):
        for v in range(n_vars):
            w = chosen_widths[v]
            if w == 16:
                re, im = struct.unpack_from("<dd", buf, offset)
                arrays[v].append(complex(re, im))
                offset += 16
            else:
                val = struct.unpack_from("<d", buf, offset)[0]
                arrays[v].append(val)
                offset += 8

    for idx, (_, name, _) in enumerate(plot.variables):
        arr = arrays[idx]
        if arr and isinstance(arr[0], complex):
            plot.data[name] = np.array(arr, dtype=complex)
        else:
            plot.data[name] = np.array(arr, dtype=float)

    return offset


def parse_raw_file(path):
    """
    Parse an ngspice raw file (binary or ASCII).
    Returns a list of RawPlot objects (one file may contain multiple plots
    from appendwrite).
    """
    with open(path, "rb") as f:
        raw_bytes = f.read()

    # Detect ASCII vs binary by scanning the header for "Binary:" marker
    # The header is always ASCII text; we scan the first part.
    # Find the boundary between header and data in binary files.

    # Try to decode as ASCII up to the first non-text byte or "Binary:" keyword
    try:
        header_text = raw_bytes.decode("ascii", errors="replace")
    except Exception:
        header_text = ""

    is_binary = False
    binary_marker_pos = -1
    lines_raw = []

    # Look for "Binary:" line (case-insensitive)
    for i, line in enumerate(header_text.split("\n")):
        if line.strip().lower().startswith("binary:"):
            is_binary = True
            # Calculate byte offset of the data section
            # Sum byte lengths of all preceding lines (including \n)
            byte_offset = sum(len(l.encode("ascii", errors="replace")) + 1
                              for l in header_text.split("\n")[:i + 1])
            binary_marker_pos = byte_offset
            break

    if not is_binary:
        # Pure ASCII
        lines = header_text.splitlines()
        plots = []
        i = 0
        while i < len(lines):
            # Skip blank lines between blocks
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i >= len(lines):
                break
            if lines[i].lower().startswith("title:"):
                plot, i = _parse_ascii_block(lines, i)
                if plot.n_points > 0 and plot.variables:
                    plots.append(plot)
            else:
                i += 1
        return plots

    else:
        # Binary: header is ASCII up to and including "Binary:\n",
        # then raw binary data follows.
        # There may be multiple plots concatenated; each has its own ASCII header
        # followed by its own Binary: section.
        plots = []
        search_start = 0

        while search_start < len(raw_bytes):
            # Find next "Title:" in remaining bytes (start of a plot header)
            title_idx = raw_bytes.find(b"Title:", search_start)
            if title_idx == -1:
                break

            # Find "Binary:" marker after this title
            bin_idx = raw_bytes.find(b"\nBinary:", title_idx)
            if bin_idx == -1:
                bin_idx = raw_bytes.find(b"\nbinary:", title_idx)
            if bin_idx == -1:
                break

            header_bytes = raw_bytes[title_idx:bin_idx + 1]
            header_str = header_bytes.decode("ascii", errors="replace")

            # Parse the header into a RawPlot
            plot = RawPlot()
            for line in header_str.splitlines():
                low = line.lower()
                if low.startswith("title:"):
                    plot.title = line[6:].strip()
                elif low.startswith("date:"):
                    plot.date = line[5:].strip()
                elif low.startswith("plotname:"):
                    plot.plotname = line[9:].strip()
                elif low.startswith("flags:"):
                    plot.flags = line[6:].strip().lower().split()
                elif low.startswith("no. variables:"):
                    plot.n_vars = int(line.split(":")[1].strip())
                elif low.startswith("no. points:"):
                    plot.n_points = int(line.split(":")[1].strip())

            # Parse variable list
            var_section = False
            for line in header_str.splitlines():
                low = line.lower().strip()
                if low.startswith("variables:"):
                    var_section = True
                    continue
                if var_section:
                    if low.startswith("binary:") or low.startswith("values:"):
                        break
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        try:
                            idx = int(parts[0])
                            name = parts[1]
                            vtype = parts[2]
                            plot.variables.append((idx, name, vtype))
                        except (ValueError, IndexError):
                            pass

            # Data starts right after "Binary:\n"
            data_start = bin_idx + len(b"\nBinary:") + 1  # skip the \n after "Binary:"
            # skip possible \r
            while data_start < len(raw_bytes) and raw_bytes[data_start:data_start+1] in (b"\r", b"\n"):
                data_start += 1

            if plot.n_vars > 0 and plot.n_points > 0:
                data_end = _parse_binary_block(raw_bytes, data_start, plot)
                plots.append(plot)
                search_start = data_end
            else:
                search_start = bin_idx + 1

        return plots


# ---------------------------------------------------------------------------
# Signal lookup (case-insensitive, with/without v() i() wrapper)
# ---------------------------------------------------------------------------

def _find_signal(plot, name):
    """
    Look up a signal name in plot.data, case-insensitively.

    If the user provides a bare node name (no v()/i() prefix) and both
    v(name) and i(name) exist, returns None and prints a warning — the user
    must be explicit about which one they want.

    If the user provides a fully qualified name (v(out), i(r1), etc.) it is
    matched directly with no ambiguity check.
    """
    lut = {k.lower(): k for k in plot.data}
    nl  = name.lower()

    # --- User gave an explicit v() or i() wrapper: match directly ---
    has_prefix = (nl.startswith("v(") or nl.startswith("i(")) and nl.endswith(")")
    if has_prefix:
        # Try exact, then strip outer wrapper and retry bare name
        if nl in lut:
            return lut[nl]
        # Also try bare name in case raw file stores without wrapper
        stripped = nl[2:-1]
        if stripped in lut:
            return lut[stripped]
        return None

    # --- Bare name: check for ambiguity before resolving ---
    bare_match  = nl in lut
    v_candidate = f"v({nl})"
    i_candidate = f"i({nl})"
    v_match     = v_candidate in lut
    i_match     = i_candidate in lut

    if v_match and i_match:
        print(f"Warning: '{name}' is ambiguous — both v({name}) and i({name}) "
              f"exist. Use the explicit form.", file=sys.stderr)
        return None

    if bare_match:
        return lut[nl]
    if v_match:
        return lut[v_candidate]
    if i_match:
        return lut[i_candidate]
    return None


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _file_label(path):
    """Short label for a file: stem without extension."""
    return os.path.splitext(os.path.basename(path))[0]


def _sig_is_precomputed_real(all_plots, sig_name):
    """
    Return True if the named signal is a real64 scalar in the first plot that
    contains it (e.g. vdb/vp expressions saved as decibel/phase type).
    """
    for _, plots in all_plots:
        for plot in plots:
            key = _find_signal(plot, sig_name)
            if key is not None:
                return not np.iscomplexobj(plot.data[key])
    return False


def _sig_vtype(all_plots, sig_name):
    """Return the variable type string for sig_name from the first match."""
    for _, plots in all_plots:
        for plot in plots:
            for _, name, vtype in plot.variables:
                if name.lower() == sig_name.lower():
                    return vtype.strip().lower()
    return ""


def build_figure(all_plots, col_names):
    """
    all_plots: list of (filepath, [RawPlot, ...])
    col_names: list of signal name strings
    Returns a matplotlib Figure.
    """
    # Determine analysis type from first available plot
    atype = "tran"
    for _, plots in all_plots:
        if plots:
            atype = plots[0].analysis_type
            break

    is_ac = (atype == "ac")

    # For AC: complex signals get 2 subplots (mag+phase),
    #         real pre-computed signals get 1 subplot (plot directly).
    # Determine subplot count and layout upfront.
    subplot_plan = []  # list of ('mag_phase', sig) or ('direct', sig, ylabel)
    for sig_name in col_names:
        if is_ac and not _sig_is_precomputed_real(all_plots, sig_name):
            subplot_plan.append(('mag_phase', sig_name))
        else:
            vtype = _sig_vtype(all_plots, sig_name)
            if 'decibel' in vtype:
                ylabel = f"{sig_name} (dB)"
            elif 'phase' in vtype:
                ylabel = f"{sig_name} (deg)"
            else:
                ylabel = sig_name
            subplot_plan.append(('direct', sig_name, ylabel))

    n_rows = sum(2 if p[0] == 'mag_phase' else 1 for p in subplot_plan)
    n_rows = max(n_rows, 1)

    fig, axes = plt.subplots(n_rows, 1, figsize=(10, 3 * n_rows), squeeze=False)
    axes = axes.flatten()

    # Color cycle — one color per (file, plot_index) pair
    curve_ids = []
    for filepath, plots in all_plots:
        for pi, plot in enumerate(plots):
            curve_ids.append((filepath, pi))

    cmap = plt.cm.tab10
    n_curves = max(len(curve_ids), 1)
    colors = [cmap(i % 10) for i in range(n_curves)]

    ax_idx = 0
    for plan in subplot_plan:
        mode = plan[0]

        if mode == 'mag_phase':
            sig_name = plan[1]
            ax_mag   = axes[ax_idx];     ax_idx += 1
            ax_phase = axes[ax_idx];     ax_idx += 1
            missing  = []

            for curve_i, (filepath, pi) in enumerate(curve_ids):
                plots = dict(all_plots)[filepath]
                if pi >= len(plots):
                    continue
                plot = plots[pi]
                color = colors[curve_i]
                key = _find_signal(plot, sig_name)
                if key is None:
                    label = _file_label(filepath)
                    tag   = label if len(plots) == 1 else f"{label}[{pi}]"
                    missing.append(tag)
                    print(f"Warning: '{sig_name}' not found in {tag}", file=sys.stderr)
                    continue
                freq = np.real(plot.x)
                y    = plot.data[key]
                mag_db    = 20 * np.log10(np.abs(y) + 1e-300)
                phase_deg = np.angle(y, deg=True)
                ax_mag.semilogx(freq, mag_db,    color=color, linewidth=1.0)
                ax_phase.semilogx(freq, phase_deg, color=color, linewidth=1.0)

            ax_mag.set_ylabel("Magnitude (dB)")
            ax_mag.set_title(sig_name)
            ax_mag.grid(True, which="both", linestyle="--", alpha=0.5)
            ax_mag.xaxis.set_major_formatter(ticker.EngFormatter(unit="Hz"))

            ax_phase.set_ylabel("Phase (deg)")
            ax_phase.set_xlabel("Frequency")
            ax_phase.grid(True, which="both", linestyle="--", alpha=0.5)
            ax_phase.xaxis.set_major_formatter(ticker.EngFormatter(unit="Hz"))
            ax_phase.set_ylim(-180, 180)
            ax_phase.set_yticks(range(-180, 181, 45))

            if missing:
                ax_mag.text(0.01, 0.99, f"Not found in: {', '.join(missing)}",
                            transform=ax_mag.transAxes, va="top",
                            fontsize=7, color="red")

        else:  # 'direct'
            sig_name = plan[1]
            ylabel   = plan[2]
            ax       = axes[ax_idx];  ax_idx += 1
            missing  = []

            for curve_i, (filepath, pi) in enumerate(curve_ids):
                plots = dict(all_plots)[filepath]
                if pi >= len(plots):
                    continue
                plot = plots[pi]
                color = colors[curve_i]
                key = _find_signal(plot, sig_name)
                if key is None:
                    label = _file_label(filepath)
                    tag   = label if len(plots) == 1 else f"{label}[{pi}]"
                    missing.append(tag)
                    print(f"Warning: '{sig_name}' not found in {tag}", file=sys.stderr)
                    continue
                x = plot.x
                y = np.real(plot.data[key])

                if is_ac:
                    ax.semilogx(np.real(x), y, color=color, linewidth=1.0)
                    ax.xaxis.set_major_formatter(ticker.EngFormatter(unit="Hz"))
                    ax.set_xlabel("Frequency")
                else:
                    ax.plot(x, y, color=color, linewidth=1.0)
                    if atype == "tran":
                        ax.xaxis.set_major_formatter(ticker.EngFormatter(unit="s"))
                        ax.set_xlabel("Time")
                    else:
                        ax.set_xlabel(plot.x_name or "x")
                    ax.yaxis.set_major_formatter(ticker.EngFormatter())

                ax.set_title(sig_name)
                ax.set_ylabel(ylabel)
                ax.grid(True, which="both" if is_ac else "major",
                        linestyle="--", alpha=0.5)

            if missing:
                ax.text(0.01, 0.99, f"Not found in: {', '.join(missing)}",
                        transform=ax.transAxes, va="top",
                        fontsize=7, color="red")

    fig.tight_layout()
    return fig


def list_signals(all_plots):
    """Print available signals for each raw file / plot block."""
    for filepath, plots in all_plots:
        label = _file_label(filepath)
        for pi, plot in enumerate(plots):
            tag = label if len(plots) == 1 else f"{label}[{pi}]"
            print(f"{tag}  -  {plot.plotname}  ({plot.n_points} pts)")
            x_name = plot.variables[0][1] if plot.variables else "?"
            print(f"  x-axis : {x_name}")
            signals = [(name, vtype) for _, name, vtype in plot.variables[1:]]
            if signals:
                max_name = max(len(n) for n, _ in signals)
                for name, vtype in signals:
                    print(f"  {name:<{max_name}}  ({vtype})")
            else:
                print("  (no signals)")
            print()


def parse_args(argv):
    # Manual parsing to support -col, -png, -list naturally
    raw_files = []
    col_names = []
    png_out = None
    do_list = False
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        elif a == "-col":
            i += 1
            if i >= len(argv):
                print("Error: -col requires an argument", file=sys.stderr)
                sys.exit(1)
            col_names.append(argv[i])
        elif a == "-png":
            i += 1
            if i >= len(argv):
                print("Error: -png requires a filename", file=sys.stderr)
                sys.exit(1)
            png_out = argv[i]
        elif a == "-list":
            do_list = True
        elif a.startswith("-"):
            print(f"Unknown option: {a}", file=sys.stderr)
            sys.exit(1)
        else:
            raw_files.append(a)
        i += 1

    if not raw_files:
        print("Error: no raw files specified", file=sys.stderr)
        print(__doc__)
        sys.exit(1)

    return raw_files, col_names, png_out, do_list


def main():
    raw_files, col_names, png_out, do_list = parse_args(sys.argv[1:])

    all_plots = []  # list of (filepath, [RawPlot])
    for path in raw_files:
        if not os.path.isfile(path):
            print(f"Warning: file not found: {path}", file=sys.stderr)
            continue
        try:
            plots = parse_raw_file(path)
        except Exception as e:
            print(f"Warning: failed to parse {path}: {e}", file=sys.stderr)
            continue
        if not plots:
            print(f"Warning: no plot data found in {path}", file=sys.stderr)
            continue
        all_plots.append((path, plots))

    if not all_plots:
        print("Error: no valid raw files loaded", file=sys.stderr)
        sys.exit(1)

    # -list or no -col: show available signals and exit
    if do_list or not col_names:
        if not col_names:
            print("No -col specified. Available signals:\n")
        list_signals(all_plots)
        sys.exit(0)

    # Brief load summary
    total_curves = sum(len(p) for _, p in all_plots)
    print(f"Loaded {len(all_plots)} file(s), {total_curves} plot(s)")

    fig = build_figure(all_plots, col_names)

    if png_out:
        fig.savefig(png_out, dpi=150, bbox_inches="tight")
        print(f"Saved: {png_out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
