#!/usr/bin/env python3
"""Self-checking tests for ngplot.py"""

import os
import sys
import struct
import tempfile
import numpy as np

# Import the module under test
sys.path.insert(0, os.path.dirname(__file__))
import ngplot

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

def check(name, condition, detail=""):
    if condition:
        print(f"  {PASS}  {name}")
    else:
        print(f"  {FAIL}  {name}" + (f": {detail}" if detail else ""))
    return condition


# ---------------------------------------------------------------------------
# Helpers to write synthetic raw files
# ---------------------------------------------------------------------------

def write_ascii_tran(path, n_points=50, label="v(out)"):
    """Write a minimal ASCII transient raw file."""
    t = np.linspace(0, 1e-3, n_points)
    v = np.sin(2 * np.pi * 1e3 * t)
    with open(path, "w") as f:
        f.write("Title: Test transient\n")
        f.write("Date: Mon Jan  1 00:00:00 2024\n")
        f.write("Plotname: Transient Analysis\n")
        f.write("Flags: real\n")
        f.write(f"No. Variables: 2\n")
        f.write(f"No. Points: {n_points}\n")
        f.write("Variables:\n")
        f.write("\t0\ttime\ttime\n")
        f.write(f"\t1\t{label}\tvoltage\n")
        f.write("Values:\n")
        for i in range(n_points):
            f.write(f"\t0\t{t[i]:.12e}\n")
            f.write(f"\t1\t{v[i]:.12e}\n")
    return t, v


def write_ascii_tran_2sig(path, n_points=50):
    """Write ASCII transient raw file with two signals."""
    t = np.linspace(0, 1e-3, n_points)
    vin  = np.sin(2 * np.pi * 1e3 * t)
    vout = 0.5 * np.sin(2 * np.pi * 1e3 * t - 0.3)
    with open(path, "w") as f:
        f.write("Title: Test\n")
        f.write("Date: Mon Jan  1 00:00:00 2024\n")
        f.write("Plotname: Transient Analysis\n")
        f.write("Flags: real\n")
        f.write("No. Variables: 3\n")
        f.write(f"No. Points: {n_points}\n")
        f.write("Variables:\n")
        f.write("\t0\ttime\ttime\n")
        f.write("\t1\tv(vin)\tvoltage\n")
        f.write("\t2\tv(vout)\tvoltage\n")
        f.write("Values:\n")
        for i in range(n_points):
            f.write(f"\t0\t{t[i]:.12e}\n")
            f.write(f"\t1\t{vin[i]:.12e}\n")
            f.write(f"\t2\t{vout[i]:.12e}\n")
    return t, vin, vout


def write_binary_tran(path, n_points=50):
    """Write a minimal binary transient raw file."""
    t = np.linspace(0, 1e-3, n_points)
    v = np.sin(2 * np.pi * 1e3 * t)
    header = (
        "Title: Binary test\n"
        "Date: Mon Jan  1 00:00:00 2024\n"
        "Plotname: Transient Analysis\n"
        "Flags: real\n"
        "No. Variables: 2\n"
        f"No. Points: {n_points}\n"
        "Variables:\n"
        "\t0\ttime\ttime\n"
        "\t1\tv(out)\tvoltage\n"
        "Binary:\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        for i in range(n_points):
            f.write(struct.pack("<d", t[i]))
            f.write(struct.pack("<d", v[i]))
    return t, v


def write_binary_ac(path, n_points=50):
    """Write a minimal binary AC raw file (complex data)."""
    freq = np.logspace(1, 6, n_points)
    # Simple RC low-pass: H(f) = 1 / (1 + j*f/f0), f0=10kHz
    f0 = 10e3
    H = 1.0 / (1 + 1j * freq / f0)
    header = (
        "Title: AC test\n"
        "Date: Mon Jan  1 00:00:00 2024\n"
        "Plotname: AC Analysis\n"
        "Flags: complex\n"
        "No. Variables: 2\n"
        f"No. Points: {n_points}\n"
        "Variables:\n"
        "\t0\tfrequency\tfrequency\n"
        "\t1\tv(out)\tvoltage\n"
        "Binary:\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        for i in range(n_points):
            # axis: real double
            f.write(struct.pack("<d", freq[i]))
            # complex var: two doubles (re, im)
            f.write(struct.pack("<dd", H[i].real, H[i].imag))
    return freq, H


def write_ascii_appendwrite(path, n_plots=3):
    """Write ASCII raw file with multiple plots (simulating appendwrite)."""
    with open(path, "w") as f:
        for k in range(n_plots):
            n_points = 20
            t = np.linspace(0, 1e-3, n_points)
            v = (k + 1) * 0.5 * np.sin(2 * np.pi * 1e3 * t)
            f.write(f"Title: Sweep {k}\n")
            f.write("Date: Mon Jan  1 00:00:00 2024\n")
            f.write("Plotname: Transient Analysis\n")
            f.write("Flags: real\n")
            f.write("No. Variables: 2\n")
            f.write(f"No. Points: {n_points}\n")
            f.write("Variables:\n")
            f.write("\t0\ttime\ttime\n")
            f.write("\t1\tv(out)\tvoltage\n")
            f.write("Values:\n")
            for i in range(n_points):
                f.write(f"\t0\t{t[i]:.12e}\n")
                f.write(f"\t1\t{v[i]:.12e}\n")
    return n_plots


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_ascii_tran_parse():
    print("Test: ASCII transient parse")
    ok = True
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        path = f.name
    try:
        t_ref, v_ref = write_ascii_tran(path)
        plots = ngplot.parse_raw_file(path)
        ok &= check("one plot returned", len(plots) == 1)
        p = plots[0]
        ok &= check("analysis type tran", p.analysis_type == "tran")
        ok &= check("n_points", p.n_points == 50)
        ok &= check("n_vars == 2", p.n_vars == 2)
        ok &= check("x_name is time", p.x_name == "time")
        key = ngplot._find_signal(p, "v(out)")
        ok &= check("signal found", key is not None)
        if key:
            v = p.data[key]
            ok &= check("data length matches", len(v) == 50)
            ok &= check("data values close", np.allclose(v, v_ref, atol=1e-9),
                        f"max err={np.max(np.abs(v - v_ref)):.2e}")
    finally:
        os.unlink(path)
    return ok


def test_binary_tran_parse():
    print("Test: binary transient parse")
    ok = True
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        path = f.name
    try:
        t_ref, v_ref = write_binary_tran(path)
        plots = ngplot.parse_raw_file(path)
        ok &= check("one plot returned", len(plots) == 1)
        p = plots[0]
        ok &= check("analysis type tran", p.analysis_type == "tran")
        key = ngplot._find_signal(p, "out")  # test without v() wrapper
        ok &= check("signal found without v()", key is not None)
        if key:
            v = p.data[key]
            ok &= check("data length matches", len(v) == 50)
            ok &= check("data values close", np.allclose(v, v_ref, atol=1e-9))
        t = p.x
        ok &= check("x data close", np.allclose(t, t_ref, atol=1e-15))
    finally:
        os.unlink(path)
    return ok


def test_binary_ac_parse():
    print("Test: binary AC parse (complex)")
    ok = True
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        path = f.name
    try:
        freq_ref, H_ref = write_binary_ac(path)
        plots = ngplot.parse_raw_file(path)
        ok &= check("one plot returned", len(plots) == 1)
        p = plots[0]
        ok &= check("analysis type ac", p.analysis_type == "ac")
        ok &= check("is_complex", p.is_complex)
        key = ngplot._find_signal(p, "v(out)")
        ok &= check("signal found", key is not None)
        if key:
            H = p.data[key]
            ok &= check("complex dtype", np.iscomplexobj(H))
            ok &= check("data length", len(H) == 50)
            ok &= check("magnitude close",
                        np.allclose(np.abs(H), np.abs(H_ref), rtol=1e-6))
            ok &= check("phase close",
                        np.allclose(np.angle(H), np.angle(H_ref), atol=1e-6))
        freq = np.real(p.x)
        ok &= check("freq axis close", np.allclose(freq, freq_ref, rtol=1e-9))
    finally:
        os.unlink(path)
    return ok


def test_appendwrite_multiplot():
    print("Test: ASCII multi-plot (appendwrite)")
    ok = True
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        path = f.name
    try:
        n = write_ascii_appendwrite(path, n_plots=3)
        plots = ngplot.parse_raw_file(path)
        ok &= check("three plots returned", len(plots) == 3,
                    f"got {len(plots)}")
        for i, p in enumerate(plots):
            ok &= check(f"plot {i} has data", p.n_points == 20)
    finally:
        os.unlink(path)
    return ok


def test_signal_lookup():
    print("Test: signal name lookup variants")
    ok = True
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        path = f.name
    try:
        write_ascii_tran(path, label="v(vin)")
        plots = ngplot.parse_raw_file(path)
        p = plots[0]
        ok &= check("exact match v(vin)",  ngplot._find_signal(p, "v(vin)") is not None)
        ok &= check("without wrapper vin", ngplot._find_signal(p, "vin") is not None)
        ok &= check("uppercase VIN",       ngplot._find_signal(p, "VIN") is not None)
        ok &= check("missing returns None",ngplot._find_signal(p, "xyz") is None)
    finally:
        os.unlink(path)
    return ok


def write_ascii_tran_v_and_i(path):
    """Write ASCII transient raw file with both v(out) and i(out)."""
    n_points = 10
    t = np.linspace(0, 1e-3, n_points)
    with open(path, "w") as f:
        f.write("Title: Test\n")
        f.write("Date: test\n")
        f.write("Plotname: Transient Analysis\n")
        f.write("Flags: real\n")
        f.write("No. Variables: 3\n")
        f.write(f"No. Points: {n_points}\n")
        f.write("Variables:\n")
        f.write("\t0\ttime\ttime\n")
        f.write("\t1\tv(out)\tvoltage\n")
        f.write("\t2\ti(out)\tcurrent\n")
        f.write("Values:\n")
        for i in range(n_points):
            f.write(f"\t0\t{t[i]:.12e}\n")
            f.write(f"\t1\t{float(i):.12e}\n")
            f.write(f"\t2\t{float(i)*0.001:.12e}\n")


def test_signal_lookup_ambiguous():
    print("Test: ambiguous bare name with v(out) and i(out) both present")
    ok = True
    import io
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        path = f.name
    try:
        write_ascii_tran_v_and_i(path)
        plots = ngplot.parse_raw_file(path)
        p = plots[0]

        # Explicit names must resolve unambiguously
        ok &= check("v(out) explicit resolves", ngplot._find_signal(p, "v(out)") is not None)
        ok &= check("i(out) explicit resolves", ngplot._find_signal(p, "i(out)") is not None)
        ok &= check("v(out) returns voltage key",
                    ngplot._find_signal(p, "v(out)") == "v(out)")
        ok &= check("i(out) returns current key",
                    ngplot._find_signal(p, "i(out)") == "i(out)")

        # Bare 'out' must fail with a warning, not silently pick one
        buf = io.StringIO()
        orig_stderr = sys.stderr
        sys.stderr = buf
        result = ngplot._find_signal(p, "out")
        sys.stderr = orig_stderr
        ok &= check("bare 'out' returns None",    result is None)
        ok &= check("ambiguity warning printed",  "ambiguous" in buf.getvalue())

    finally:
        os.unlink(path)
    return ok


def test_figure_tran():
    print("Test: figure generation (transient, 2 signals)")
    ok = True
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend for testing
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        path = f.name
    try:
        write_ascii_tran_2sig(path)
        plots = ngplot.parse_raw_file(path)
        all_plots = [(path, plots)]
        fig = ngplot.build_figure(all_plots, ["v(vin)", "v(vout)"])
        ok &= check("figure created", fig is not None)
        ok &= check("2 subplots for 2 cols", len(fig.axes) == 2)
    finally:
        os.unlink(path)
    return ok


def test_figure_ac():
    print("Test: figure generation (AC, 1 signal → 2 subplots mag+phase)")
    ok = True
    import matplotlib
    matplotlib.use("Agg")
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        path = f.name
    try:
        write_binary_ac(path)
        plots = ngplot.parse_raw_file(path)
        all_plots = [(path, plots)]
        fig = ngplot.build_figure(all_plots, ["v(out)"])
        ok &= check("figure created", fig is not None)
        ok &= check("2 subplots for 1 AC col (mag+phase)", len(fig.axes) == 2)
    finally:
        os.unlink(path)
    return ok


def test_png_output():
    print("Test: PNG output")
    ok = True
    import matplotlib
    matplotlib.use("Agg")
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as rf:
        raw_path = rf.name
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as pf:
        png_path = pf.name
    try:
        write_binary_tran(raw_path)
        # Simulate CLI with -png
        sys.argv = ["ngplot.py", raw_path, "-col", "v(out)", "-png", png_path]
        # Patch plt.show so it doesn't block
        import matplotlib.pyplot as plt
        orig_show = plt.show
        plt.show = lambda: None
        try:
            ngplot.main()
        except SystemExit:
            pass
        plt.show = orig_show
        ok &= check("PNG file created", os.path.isfile(png_path))
        ok &= check("PNG file non-empty", os.path.getsize(png_path) > 1000)
    finally:
        os.unlink(raw_path)
        if os.path.isfile(png_path):
            os.unlink(png_path)
    return ok


def test_multi_file_overlay():
    print("Test: multi-file overlay (3 raw files, same signal)")
    ok = True
    import matplotlib
    matplotlib.use("Agg")
    paths = []
    try:
        for k in range(3):
            with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
                paths.append(f.name)
            write_ascii_tran(paths[-1])

        all_plots = []
        for p in paths:
            plots = ngplot.parse_raw_file(p)
            all_plots.append((p, plots))

        fig = ngplot.build_figure(all_plots, ["v(out)"])
        ax = fig.axes[0]
        ok &= check("3 lines in subplot", len(ax.lines) == 3,
                    f"got {len(ax.lines)}")
    finally:
        for p in paths:
            if os.path.isfile(p):
                os.unlink(p)
    return ok



def test_list_signals_output():
    print("Test: -list prints signal names")
    ok = True
    import io
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        path = f.name
    try:
        write_ascii_tran_2sig(path)
        plots = ngplot.parse_raw_file(path)
        all_plots = [(path, plots)]
        # Capture stdout
        buf = io.StringIO()
        orig_stdout = sys.stdout
        sys.stdout = buf
        ngplot.list_signals(all_plots)
        sys.stdout = orig_stdout
        output = buf.getvalue()
        ok &= check("x-axis line present",  "x-axis" in output)
        ok &= check("v(vin) listed",         "v(vin)" in output)
        ok &= check("v(vout) listed",        "v(vout)" in output)
        ok &= check("plotname present",      "Transient" in output)
    finally:
        os.unlink(path)
    return ok


def test_no_col_defaults_to_list():
    print("Test: no -col triggers list and exits 0")
    ok = True
    import io
    import matplotlib
    matplotlib.use("Agg")
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        path = f.name
    try:
        write_ascii_tran_2sig(path)
        sys.argv = ["ngplot.py", path]   # no -col
        buf = io.StringIO()
        orig_stdout = sys.stdout
        sys.stdout = buf
        exit_code = None
        try:
            ngplot.main()
        except SystemExit as e:
            exit_code = e.code
        finally:
            sys.stdout = orig_stdout
        output = buf.getvalue()
        ok &= check("exits with code 0",   exit_code == 0, f"got {exit_code}")
        ok &= check("v(vin) in output",    "v(vin)" in output)
        ok &= check("v(vout) in output",   "v(vout)" in output)
        ok &= check("hint message shown",  "No -col" in output)
    finally:
        os.unlink(path)
    return ok


def test_binary_ac_mixed_widths():
    """
    Simulate the layout produced by ngspice when a complex AC run also saves
    post-processed quantities (vdb, vp) - these are written as real64 even
    though the file is flagged 'complex'. Layout per point:
      real64(freq) + complex128(av) + real64(av_db) + real64(av_ph)
    """
    print("Test: binary AC with mixed real/complex variables (vdb/vph layout)")
    ok = True
    import matplotlib
    matplotlib.use("Agg")
    n_points = 50
    freq = np.logspace(0, 6, n_points)
    f0 = 10e3
    H = 1.0 / (1 + 1j * freq / f0)
    av_db  = 20 * np.log10(np.abs(H))
    av_ph  = np.angle(H, deg=True)

    header = (
        "Title: Mixed AC test\n"
        "Date: test\n"
        "Plotname: AC Analysis\n"
        "Flags: complex\n"
        "No. Variables: 4\n"
        f"No. Points: {n_points}\n"
        "Variables:\n"
        "\t0\tfrequency\tfrequency\n"
        "\t1\tav\tnotype\n"
        "\t2\tav_db\tdecibel\n"
        "\t3\tav_ph\tphase\n"
        "Binary:\n"
    )

    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        path = f.name
        f.write(header.encode("ascii"))
        for i in range(n_points):
            f.write(struct.pack("<d",  freq[i]))           # real64 axis
            f.write(struct.pack("<dd", H[i].real, H[i].imag))  # complex128 av
            f.write(struct.pack("<d",  av_db[i]))          # real64 av_db
            f.write(struct.pack("<d",  av_ph[i]))          # real64 av_ph

    try:
        plots = ngplot.parse_raw_file(path)
        ok &= check("one plot", len(plots) == 1)
        p = plots[0]

        freq_read = p.x
        ok &= check("freq axis correct", np.allclose(freq_read, freq, rtol=1e-9))

        key_av = ngplot._find_signal(p, "av")
        ok &= check("av found", key_av is not None)
        if key_av:
            H_read = p.data[key_av]
            ok &= check("av is complex", np.iscomplexobj(H_read))
            ok &= check("av magnitude correct",
                        np.allclose(np.abs(H_read), np.abs(H), rtol=1e-6))

        key_db = ngplot._find_signal(p, "av_db")
        ok &= check("av_db found", key_db is not None)
        if key_db:
            db_read = p.data[key_db]
            ok &= check("av_db is real", not np.iscomplexobj(db_read))
            ok &= check("av_db values correct",
                        np.allclose(db_read, av_db, atol=1e-6))

        key_ph = ngplot._find_signal(p, "av_ph")
        ok &= check("av_ph found", key_ph is not None)
        if key_ph:
            ph_read = p.data[key_ph]
            ok &= check("av_ph is real", not np.iscomplexobj(ph_read))
            ok &= check("av_ph values correct",
                        np.allclose(ph_read, av_ph, atol=1e-6))

        # Build figure: av_db is real so should plot directly (no 20*log10 again)
        all_plots = [(path, plots)]
        fig = ngplot.build_figure(all_plots, ["av_db"])
        ok &= check("figure created", fig is not None)

    finally:
        os.unlink(path)
    return ok


def test_partial_signal_match():
    """Signal present in some files but not all: plot what exists, warn for the rest."""
    print("Test: signal missing in some files warns and skips, plots the rest")
    ok = True
    import io
    import matplotlib
    matplotlib.use("Agg")
    paths = []
    try:
        # File 0: has v(out)
        with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
            paths.append(f.name)
        write_ascii_tran(paths[0], label="v(out)")

        # File 1: has v(other) but NOT v(out)
        with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
            paths.append(f.name)
        write_ascii_tran(paths[1], label="v(other)")

        # File 2: has v(out)
        with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
            paths.append(f.name)
        write_ascii_tran(paths[2], label="v(out)")

        all_plots = [(p, ngplot.parse_raw_file(p)) for p in paths]

        buf = io.StringIO()
        orig_stderr = sys.stderr
        sys.stderr = buf
        fig = ngplot.build_figure(all_plots, ["v(out)"])
        sys.stderr = orig_stderr
        warnings = buf.getvalue()

        ax = fig.axes[0]
        ok &= check("2 lines plotted (files 0 and 2)", len(ax.lines) == 2,
                    f"got {len(ax.lines)}")
        ok &= check("warning printed for missing file", "not found" in warnings,
                    f"stderr: {warnings!r}")
        ok &= check("missing file named in warning",
                    os.path.splitext(os.path.basename(paths[1]))[0] in warnings)

    finally:
        for p in paths:
            if os.path.isfile(p):
                os.unlink(p)
    return ok

# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_ascii_tran_parse,
        test_binary_tran_parse,
        test_binary_ac_parse,
        test_appendwrite_multiplot,
        test_signal_lookup,
    test_signal_lookup_ambiguous,
        test_figure_tran,
        test_figure_ac,
        test_png_output,
        test_multi_file_overlay,
    test_list_signals_output,
    test_no_col_defaults_to_list,
    test_binary_ac_mixed_widths,
    test_partial_signal_match,
    ]

    results = []
    for t in tests:
        print()
        results.append(t())

    print()
    passed = sum(results)
    total = len(results)
    status = PASS if passed == total else FAIL
    print(f"{status}  {passed}/{total} tests passed")
    sys.exit(0 if passed == total else 1)
