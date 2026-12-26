"""Draws the report's graphs as SVG from the saved results. No plotting library needed.

Usage: python -m bench.plots
"""
import json
import math
import statistics
from html import escape
from pathlib import Path

OUT = Path("figures")
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
WIDTH, LEFT, TOP, PLOT_W, PLOT_H = 720, 70, 92, 620, 270


def text(x, y, body, size=12, color=MUTED, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(str(body))}</text>')


def line(x1, y1, x2, y2, color=GRID, width=1):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"/>'


def dot(x, y, color):  # white ring keeps overlapping points apart
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="#ffffff" stroke-width="2"/>'


def save(name, title, subtitle, body, height, legend=()):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
             f'viewBox="0 0 {WIDTH} {height}" font-family="system-ui, -apple-system, Helvetica, sans-serif">',
             f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>',
             text(20, 26, title, 16, INK, weight=600), text(20, 46, subtitle)]
    x = 20
    for label, color in legend:
        parts += [dot(x + 5, 66, color), text(x + 16, 70, label, color=INK)]
        x += 40 + 7 * len(label)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.svg").write_text("\n".join(parts + body + ["</svg>"]) + "\n")


def y_axis(top_value, step, unit=""):
    scale = lambda v: TOP + PLOT_H - PLOT_H * v / top_value
    body = []
    for i in range(int(top_value / step) + 1):
        body += [line(LEFT, scale(i * step), LEFT + PLOT_W, scale(i * step)),
                 text(LEFT - 10, scale(i * step) + 4, f"{i * step:g}{unit}", anchor="end")]
    return scale, body


def batching():
    methods = [("One at a time", "one-at-a-time", BLUE), ("Static", "static", ORANGE),
               ("Dynamic", "dynamic", AQUA), ("Continuous", "continuous", YELLOW)]
    rates = (0.5, 1.0, 2.0)
    at = lambda rate: LEFT + 40 + (rate - 0.5) / 1.5 * (PLOT_W - 90)
    charts = [("batching_throughput", "Output throughput by batching method", "tokens per second",
               lambda s: s["output_tokens_per_s"], 70, 10),
              ("batching_latency", "Slowest requests by batching method", "p95 total time, seconds",
               lambda s: s["total_s"]["p95"], 70, 10)]
    for name, title, unit, pick, top, step in charts:
        scale, body = y_axis(top, step)
        for rate in rates:
            body.append(text(at(rate), TOP + PLOT_H + 20, f"{rate:g}", anchor="middle"))
        body.append(text(LEFT + PLOT_W / 2, TOP + PLOT_H + 40, "requests per second", anchor="middle"))
        for _, key, color in methods:
            points = []
            for rate in rates:
                values = [pick(json.loads(Path(f"results/m3/{key}_rate{rate}_seed{s}.json").read_text())["summary"])
                          for s in range(5)]
                points.append((at(rate), scale(statistics.mean(values))))
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            body.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
            body += [dot(x, y, color) for x, y in points]
        save(name, title, f"Measured on an Apple M1, mean of 5 runs of 30 requests. Vertical axis: {unit}.",
             body, TOP + PLOT_H + 56, [(label, color) for label, _, color in methods])


def prefix():
    rows = json.loads(Path("results/profile/prefix.json").read_text())
    scale, body = y_axis(2000, 500)
    group = PLOT_W / len(rows)
    for i, row in enumerate(rows):
        middle = LEFT + group * (i + 0.5)
        for x, key, color in ((middle - 41, "full_ms", BLUE), (middle + 1, "cached_ms", ORANGE)):
            y, base = scale(row[key]), TOP + PLOT_H
            r = min(4, base - y)
            body.append(f'<path d="M{x:.1f},{base} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} '
                        f'H{x + 40 - r:.1f} Q{x + 40:.1f},{y:.1f} {x + 40:.1f},{y + r:.1f} V{base} Z" fill="{color}"/>')
            body.append(text(x + 20, y - 6, f"{row[key]:.0f}", color=INK, anchor="middle"))
        body.append(text(middle, TOP + PLOT_H + 20, f"{row['opening']} tokens", anchor="middle"))
    body.append(text(LEFT + PLOT_W / 2, TOP + PLOT_H + 40, "length of the shared opening", anchor="middle"))
    save("prefix_cache", "Time to first token, with and without a cached opening",
         "Measured on an idle Apple M1, median of 5. Vertical axis: milliseconds.", body, TOP + PLOT_H + 56,
         [("Read in full", BLUE), ("Cached", ORANGE)])


def routing():
    rows = json.loads(Path("results/m5/confirmation.json").read_text())
    left, right, low, high, row_h = 250, 690, -30.0, 5.0, 26
    at = lambda v: left + (v - low) / (high - low) * (right - left)
    bottom = TOP + row_h * len(rows)
    body = []
    for v in range(int(low), int(high) + 1, 5):
        body += [line(at(v), TOP - 6, at(v), bottom, MUTED if v == 0 else GRID),
                 text(at(v), bottom + 18, f"{v:+d}%" if v else "0", anchor="middle")]
    for i, row in enumerate(rows):
        tokens, openings, rate, workers, skew = row["setting"]
        ours, base = row["runs"]["cache-aware, slack 2"], row["runs"]["cache, least connections (reference)"]
        change = [100 * (a["total_p95"] / b["total_p95"] - 1) for a, b in zip(ours, base)]
        mean = statistics.mean(change)
        half = 2.262 * statistics.stdev(change) / math.sqrt(len(change))
        y = TOP + row_h * i + 10
        label = f"{tokens} tok, {openings} openings, {rate:g}/s, {workers} workers" + ("" if skew else ", equal")
        body += [text(left - 12, y + 4, label, 11, anchor="end"),
                 line(at(mean - half), y, at(mean + half), y, BLUE, 2), dot(at(mean), y, BLUE),
                 text(at(mean + half) + 6, y + 4, f"{mean:+.0f}%", 11, INK)]
    body.append(text((left + right) / 2, bottom + 38, "change in p95 total time (left of 0 is faster)",
                     anchor="middle"))
    save("routing_confirmation", "Cache-aware routing against least connections",
         "SIMULATED. Both use the same prefix caches. Mean of 10 paired runs, with 95% interval.",
         body, bottom + 54)


def bars(x, value, top_value, width, color, label):
    """One bar with a rounded top, standing on the baseline, with its value above it."""
    base = TOP + PLOT_H
    y = base - PLOT_H * value / top_value
    r = min(4, base - y)
    return [f'<path d="M{x:.1f},{base} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + width - r:.1f} '
            f'Q{x + width:.1f},{y:.1f} {x + width:.1f},{y + r:.1f} V{base} Z" fill="{color}"/>',
            text(x + width / 2, y - 6, label, color=INK, anchor="middle")]


def pairs(name, title, subtitle, groups, top_value, step, legend, footer=""):
    """Groups of two bars. `groups` is [(name, (value, label), (value, label)), ...]."""
    _, body = y_axis(top_value, step)
    group = PLOT_W / len(groups)
    for i, (group_name, *values) in enumerate(groups):
        middle = LEFT + group * (i + 0.5)
        for x, (value, label), (_, color) in zip((middle - 41, middle + 1), values, legend):
            body += bars(x, value, top_value, 40, color, label)
        body.append(text(middle, TOP + PLOT_H + 20, group_name, anchor="middle"))
    if footer:
        body.append(text(LEFT + PLOT_W / 2, TOP + PLOT_H + 40, footer, anchor="middle"))
    save(name, title, subtitle, body, TOP + PLOT_H + 56, legend)


def speculative():
    rows = json.loads(Path("results/m7/speculative.json").read_text())
    pairs("speculative", "Speculative decoding helps when the reply repeats earlier text",
          "Measured on an Apple M1 GPU, on battery, one prompt per task. Vertical axis: tokens per second.",
          [(r["task"], (r["plain_tps"], f"{r['plain_tps']:.0f}"),
            (r["speculative_tps"], f"{r['speculative_tps']:.0f}")) for r in rows],
          80, 20, [("Ordinary", BLUE), ("Speculative", ORANGE)])


def containers():
    rows = json.loads(Path("results/m7/containers.json").read_text())
    pairs("containers", "The container was slow on the Mac, not on Linux",
          "CPU only. Compare bars within one machine. Vertical axis: tokens per second.",
          [(r["machine"], (r["native_tps"], f"{r['native_tps']:g}"), (r["container_tps"], r["container_label"]))
           for r in rows], 16, 4, [("Without container", BLUE), ("In container", ORANGE)],
          "The Mac container figure comes from an earlier, shorter test.")


def quantization():
    rows = json.loads(Path("results/m7/quantize.json").read_text())
    panels = [("Weight memory, GB", "weights_gb", 1.0, "{:.2f}"),
              ("Same next word as 16-bit, %", "same_next_token", 100, "{:.0f}"),
              ("Tokens per second", "tokens_per_s", 30, "{:.0f}")]
    body = []
    for p, (heading, key, top_value, shape) in enumerate(panels):
        left = 20 + p * 232
        body += [text(left, TOP - 8, heading, color=INK), line(left, TOP + PLOT_H, left + 210, TOP + PLOT_H, MUTED)]
        for i, row in enumerate(rows):
            value = row[key] * (100 if key == "same_next_token" else 1)
            x = left + 16 + i * 66
            body += bars(x, value, top_value * 1.12, 40, BLUE, shape.format(value))
            body.append(text(x + 20, TOP + PLOT_H + 20, f"{row['bits']}-bit", anchor="middle"))
    save("quantization", "Quantization saves memory and costs speed",
         "Measured on an Apple M1 GPU, on battery. Each panel has its own scale, starting at zero.",
         body, TOP + PLOT_H + 40)


def sweep():
    rows = json.loads(Path("results/m5/sweep.json").read_text())
    names = [("openings kept per worker", [2, 4, 8, 16]), ("prompt reading cost", ["1x", "0.3x", "0.1x"]),
             ("workers", [2, 3, 5]), ("requests/sec", [1.5, 2.5, 3.5]), ("opening length", [150, 600, 1200]),
             ("number of openings", [4, 16, 64]), ("popularity skew", [0, 1, 2])]
    labels = [f"{name}: {value}" for name, values in names for value in values] + ["GPU-like setting"]
    left, right, low, high, row_h = 250, 690, -30.0, 5.0, 24
    at = lambda v: left + (v - low) / (high - low) * (right - left)
    bottom = TOP - 20 + row_h * len(rows)
    body = []
    for v in range(int(low), int(high) + 1, 5):
        body += [line(at(v), TOP - 26, at(v), bottom, MUTED if v == 0 else GRID),
                 text(at(v), bottom + 18, f"{v:+d}%" if v else "0", anchor="middle")]
    for i, (row, label) in enumerate(zip(rows, labels)):
        mean, half = (100 * x for x in row["total"])
        y = TOP - 10 + row_h * i
        body += [text(left - 12, y + 4, label, 11, anchor="end"),
                 line(at(mean - half), y, at(mean + half), y, BLUE, 2), dot(at(mean), y, BLUE),
                 text(at(max(mean + half, mean)) + 8, y + 4, f"{mean:+.0f}%", 11, INK)]
    body.append(text((left + right) / 2, bottom + 38, "change in p95 total time (left of 0 is faster)", anchor="middle"))
    save("routing_sweep", "When does cache-aware routing help?",
         "SIMULATED. Against least connections, one factor changed at a time. Mean of 10 paired runs, 95% interval.",
         body, bottom + 54)


def real_gpus():
    rows = []
    for name, file in (("short openings", "routing"), ("long openings", "routing_long")):
        runs = json.loads(Path(f"results/gpu/{file}.json").read_text())["runs"]
        for load in (0.6, 0.85):
            mine = {p: sorted((r for r in runs if r["load"] == load and r["policy"] == p), key=lambda r: r["seed"])
                    for p in ("least-connections", "cache-aware")}
            changes = [100 * (a["total_p95"] / b["total_p95"] - 1)
                       for a, b in zip(mine["cache-aware"], mine["least-connections"])]
            half = 2.776 * statistics.stdev(changes) / len(changes) ** 0.5  # 5 seeds
            rows.append((f"{name}, load {load}", statistics.mean(changes), half))
    left, right, low, high, row_h = 250, 690, -15.0, 5.0, 36
    at = lambda v: left + (v - low) / (high - low) * (right - left)
    bottom = TOP - 20 + row_h * len(rows)
    body = []
    for v in range(int(low), int(high) + 1, 5):
        body += [line(at(v), TOP - 26, at(v), bottom, MUTED if v == 0 else GRID),
                 text(at(v), bottom + 18, f"{v:+d}%" if v else "0", anchor="middle")]
    for i, (label, mean, half) in enumerate(rows):
        y = TOP - 6 + row_h * i
        body += [text(left - 12, y + 4, label, anchor="end"),
                 line(at(mean - half), y, at(mean + half), y, BLUE, 2), dot(at(mean), y, BLUE),
                 text(at(max(mean + half, mean)) + 8, y + 4, f"{mean:+.0f}%", color=INK)]
    body.append(text((left + right) / 2, bottom + 38, "change in p95 total time (left of 0 is faster)", anchor="middle"))
    save("real_gpus", "Cache-aware routing on two real GPUs",
         "MEASURED on 2 Tesla T4, against least connections. Mean of 5 paired runs, 95% interval.",
         body, bottom + 54)


if __name__ == "__main__":
    batching()
    prefix()
    routing()
    speculative()
    quantization()
    containers()
    sweep()
    real_gpus()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))
