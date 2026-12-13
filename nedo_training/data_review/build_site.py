"""Build the static site of the training-data review from the measured data.

Reads ``site/data/{assets,replay,examples,animations}.json`` and writes the HTML pages and
``site/data/review.js`` (the same data for the charts; it also works from ``file://``).
The numbers in the prose come from the data files, so a new measurement updates them.
"""

from dataclasses import asdict
import html
import json

from common import DATA, SITE
from leco._src.config import Config

A = json.loads((DATA / "assets.json").read_text())
R = json.loads((DATA / "replay.json").read_text())
X = json.loads((DATA / "examples.json").read_text())
AN = json.loads((DATA / "animations.json").read_text())
TR = json.loads((DATA / "transient.json").read_text())
CFG = A["config"]
TRAIN, PHYS, DATA_CFG = CFG["train"], CFG["physics"], CFG["data"]
EP, ST, CO, NO = R["episode"], R["stretch"], R["contact"], R["normalized"]
BODY, CLOTH, FRIC = CO["body"], CO["cloth"], CO["friction"]
GARMENT = {g["garment"]: g for g in R["garments"]}
DRESS, SCARF, SKIRT = GARMENT["dress"], GARMENT["ccraft/ben_004::scarf"], GARMENT["ccraft/cindy_020::bottom_skirt"]

PAGES = [
    ("For review", [
        ("v2.html", "New data set (v2)"),
        ("weights.html", "Weights compared"),
        ("recordings.html", "Weights side by side (videos)"),
    ]),
    ("Current data", [
        ("index.html", "Summary by category"),
        ("animations.html", "Animations of the training data"),
    ]),
    ("Details", [
        ("coverage.html", "Coverage map"),
        ("recipe.html", "How a training episode is made"),
        ("assets.html", "Assets on disk"),
        ("examples.html", "Representative examples"),
        ("contact.html", "Cloth without and with contact"),
        ("materials.html", "Stiffness, damping, friction"),
        ("deformation.html", "Stretching and heavy deformation"),
        ("other.html", "Volumetric, stitching, plasticity, manipulation"),
        ("evaluation.html", "Evaluation-only scenes and known failures"),
        ("method.html", "Method, checks and unknowns"),
    ]),
]

CHIPS = {"t": ("&#9679;", "Training"), "e": ("&#9670;", "Evaluation only"),
         "g": ("&#9650;", "Generator capability"), "m": ("&#9675;", "Missing / unknown")}


def chip(kind):
    glyph, label = CHIPS[kind]
    return f'<span class="chip {kind}"><i>{glyph}</i>{label}</span>'


def esc(value):
    return html.escape(str(value))


def ev(path):
    return f'<span class="ev">{esc(path)}</span>'


def pct(value, digits=None):
    if value is None:
        return "n/a"
    p = value * 100
    if p == 0:
        return "0%"
    if digits is None:
        digits = 2 if 99.5 <= p < 100 else 0 if p >= 10 else 1 if p >= 1 else 2 if p >= 0.01 else 3
    return f"{p:.{digits}f}%"


def num(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return f"{value:,}"
    a = abs(value)
    if a == 0:
        return "0"
    if a >= 1000:
        return f"{value:,.0f}"
    if a >= 100:
        return f"{value:.0f}"
    if a >= 10:
        return f"{value:.1f}"
    if a >= 1:
        return f"{value:.2f}"
    if a >= 0.001:
        return f"{value:.{digits}f}"
    return f"{value:.1e}"


def table(headers, rows, cls="", numeric=()):
    head = "".join(f'<th class="{"num" if i in numeric else ""}">{h}</th>' for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f'<td class="{"num" if i in numeric else ""}">{c}</td>' for i, c in enumerate(row)) + "</tr>"
                   for row in rows)
    return f'<div class="tablewrap"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def chart(spec):
    return f"<div class=\"chart\" data-spec='{esc(json.dumps(spec))}'></div>"


def tiles(items):
    return '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="label">{label}</div><div class="value">{value}</div><div class="hint">{hint}</div></div>'
        for label, value, hint in items) + "</div>"


def note(text, title="Note."):
    return f'<div class="note"><b>{title}</b> {text}</div>'


def legend():
    return ('<div class="status-legend">'
            f'<span>{chip("t")} sampled by the recipe of the shipped weight; measured here</span>'
            f'<span>{chip("e")} run with a trained weight, never trained on</span>'
            f'<span>{chip("g")} code or assets exist, but the recipe does not use them</span>'
            f'<span>{chip("m")} not found, or not verifiable here</span></div>')


def page(slug, title, body, lede=""):
    nav = ""
    for group, items in PAGES:
        nav += f"<h4>{group}</h4>"
        for href, label in items:
            nav += f'<a href="{href}" class="{"on" if href == slug else ""}">{label}</a>'
    text = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} - NeDO deformable training data</title>
<link rel="stylesheet" href="assets/style.css"></head>
<body><div class="layout">
<nav class="side"><div class="brand">NeDO deformable<br>training data review</div>
<div class="sub">Shipped weight: <code>nedo_deformable.pt</code><br>Recipe: <code>local_iso_500k.yaml</code></div>{nav}</nav>
<main><h1>{title}</h1>{f'<p class="lede">{lede}</p>' if lede else ''}
{body}
<div class="foot">Measured on 2026-12-12 from branch <code>ankac/nedo-deformable-data</code> (base <code>nedo-training</code>, commit fc37425).
Replay: {R['meta']['iterations']:,} loop iterations, {EP['count']:,} episodes, {R['physical_steps']:,} physical steps, seed {R['meta']['seed']}.
Sources and commands: <a href="method.html">Method, checks and unknowns</a>.</div>
</main></div>
<script src="data/review.js"></script><script src="assets/charts.js"></script></body></html>
"""
    (SITE / slug).write_text(text)
    print("wrote", slug, len(text))


def config_differences():
    """Keys where the training config differs from the default of the code."""
    default, rows = asdict(Config()), []
    skip = {"vto_root", "hood_root", "ccraft_root", "motion_root", "smpl_model"}
    for section in ("data", "network", "physics", "solver", "train"):
        for key, value in CFG[section].items():
            if key in skip:
                continue
            base = default[section].get(key)
            if base != value:
                rows.append((f"<code>{section}.{key}</code>", esc(json.dumps(base)), esc(json.dumps(value))))
    return rows


# ---------------------------------------------------------------------------------------------- summary
MARKS = {"yes": ("&#9679;", "In training"), "part": ("&#9680;", "Partly"), "no": ("&#9675;", "Not in training")}


def mark(kind, label=None):
    glyph, text = MARKS[kind]
    return f'<span class="chip {kind}"><i>{glyph}</i>{label or text}</span>'


def category(number, title, lines, visual="", anchor=""):
    """One card of the summary: a title, at most three short lines, one visual."""
    items = "".join(f"<li>{line}</li>" for line in lines)
    more = f'<a class="more" href="{anchor}">details</a>' if anchor else ""
    side = f'<div class="visual">{visual}</div>' if visual else ""
    return (f'<section class="cat{"" if visual else " plain"}"><div><h2>{number}. {title} {more}</h2><ul>{items}</ul></div>{side}</section>')


def clip(entry, alt):
    return (f'<video data-kind="episode" controls loop muted playsinline preload="none" poster="{entry["poster"]}" aria-label="{esc(alt)}">'
            f'<source src="{entry["video"]}" type="video/mp4"></video>')


def summary():
    videos = {g["garment"]: g for g in AN["garments"]}
    stretched = max(AN["garments"], key=lambda g: g["p99_end"])
    s = NO["membrane"]["summary"]
    scenes = {e["name"]: e["S"] for e in NO["evaluation"] if e.get("S")}
    lowest = min(e["S"] for e in NO["evaluation"] if e.get("S") and e["kind"] == "cloth benchmark sequence")
    rows = [{"label": "dlayers_00756 (benchmark)", "value": scenes["dlayers_00756"]},
            {"label": "stiffness sweep x16", "value": lowest * 16}, {"label": "stiffness sweep x40", "value": lowest * 40},
            {"label": "squishy ball 100 kPa (tet)", "value": 161},
            {"label": "nedo_tet_drop, stiff block", "value": scenes["nedo_tet_drop (stiff block)"]},
            {"label": "nedo_grasp (tet)", "value": scenes["nedo_grasp (tet cube)"]}]
    outside = [r["value"] for r in rows if r["value"] > s["p100"]]
    pins = [g["pinned"] for g in A["garments"]]
    body = tiles([
        ("Garments x body motions", f"{len(A['garments'])} x {A['totals']['motions']}", "drawn at random for each episode"),
        ("Stored cloth trajectories", "0", "the network rolls out every state itself"),
        ("Median episode", f"{EP['steps_done']['p50']:.0f} steps", f"{EP['steps_done']['p50'] / 0.3:.0f} ms; longest {EP['steps_done']['p100'] / 300:.2f} s"),
        ("Scene types", "1", "one garment on one moving human body"),
    ])
    body += '<p><a class="cta" href="animations.html">&#9654; Watch the training episodes</a></p>'
    body += category(1, "Cloth, with and without contact", [
        f"{mark('yes', 'With contact')} Every episode. The cloth touches the body in {pct(BODY['steps_with_contact'])} of the steps.",
        f"{mark('no', 'Without contact')} None. No hanging, falling or free cloth.",
    ], clip(videos["tshirt"], "One training episode of the t-shirt"), "contact.html")
    body += category(2, "Volumetric", [
        f"{mark('no')} Triangle meshes only. Tet bodies appear only in test scenes.",
    ], anchor="other.html")
    body += category(3, "Stitching and plasticity", [
        f"{mark('no')} No seams, no plastic deformation, no tearing.",
    ], anchor="other.html")
    body += category(4, "Friction and manipulation", [
        f"{mark('part', 'Friction')} Coefficient {FRIC['coefficient']['range'][0]} to {FRIC['coefficient']['range'][1]}. But the cloth slides in "
        f"{pct(FRIC['steps_median_at_limit'])} of the steps; sticking contact is rare.",
        f"{mark('no', 'Manipulation')} No grasp, pull or drag. Only {min(pins)} to {max(pins)} pinned vertices that follow the body.",
    ], chart({"type": "bars", "title": "Contact steps: sliding or sticking", "percent": True, "labelWidth": 120, "valueName": "share of the steps",
              "rows": [{"label": "mostly sliding", "value": FRIC["steps_median_at_limit"]}, {"label": "mostly sticking", "value": 1 - FRIC["steps_median_at_limit"]}]}),
        "materials.html")
    body += category(5, "Stiffness and damping", [
        f"{mark('part', 'Stiffness')} Narrow: normalized stiffness S from {num(s['p1'])} to {num(s['p99'])}. "
        f"The test scenes that fail are at {min(outside):.0f} to {max(outside):.0f}.",
        f"{mark('no', 'Damping')} None. One time step (1/300 s).",
    ], chart({"type": "range", "title": "Test scenes against the trained stiffness range", "subtitle": "Shaded: the range of S that training samples",
              "rows": rows, "xMin": 0.1, "xMax": 1000, "inLow": s["p0"], "inHigh": s["p100"],
              "bands": [{"low": s["p0"], "high": s["p100"], "label": "training", "opacity": 0.14}],
              "xLabel": "normalized stiffness S (log scale)", "labelWidth": 190}), "materials.html")
    body += category(6, "Stretching and heavy deformation", [
        f"{mark('part')} Stretch comes only from the bad fit of the skinned garment: {pct(ST['start']['edges_gt_1p1'])} of the edges start above 1.1. "
        "No designed load.",
        f"Episodes last at most {EP['steps_done']['p100'] / 300:.2f} s. Only {pct(R['overlap']['single']['near rest length: 99th percentile edge ratio below 1.05'])} of the steps are near rest.",
    ], clip(stretched, f"The most stretched recorded episode: {stretched['garment']}"), "deformation.html")
    body += category(7, "Contact", [
        f"{mark('part')} One collider: the human body. One contact radius ({PHYS['body_contact_radius'] * 1000:g} mm), one stiffness "
        f"({PHYS['body_contact_stiffness']:g} N/m).",
        "One garment per episode. No second cloth, no ground, no objects.",
    ], chart({"type": "bars", "title": "Share of the steps with active contact", "percent": True, "labelWidth": 110, "valueName": "share of the steps",
              "rows": [{"label": "body contact", "value": BODY["steps_with_contact"]}, {"label": "self-contact", "value": CLOTH["steps_with_contact"]},
                       {"label": "no contact", "value": CO["no_contact_steps"]}]}), "contact.html")
    body += """
<p class="meta">Red is stretched cloth, blue is compressed. The cloth motion in the videos is the output of the shipped network; the training set stores none.
All numbers come from a replay of the training loop. <a href="coverage.html">Details</a> &middot; <a href="proposals.html">Draft proposals</a></p>
<script src="assets/anim.js"></script>
"""
    page("index.html", "Current training set, by category", body, "What the shipped deformable NeDO weight trained on. One card per category.")


# ---------------------------------------------------------------------------------------------- overview
def overview():
    resets = A["config_check"]["log"]["last"]["resets"]
    hours = A["config_check"]["log"]["seconds"] / 3600
    body = legend()
    body += tiles([
        ("Garment templates", "15", "7 HOOD, 8 ContourCraft; one per episode"),
        ("Body motions", "55", f"VTO dress, shape 01; {A['totals']['motion_seconds']:.0f} s at 30 Hz"),
        ("Stored trajectories", "0", "every state is rolled out by the network itself"),
        ("Longest episode", "0.43 s", "128 steps of 1/300 s; median is 8 steps"),
        ("Held-out data", "none", "<code>data.split: all</code>"),
        ("Training run", f"{TRAIN['steps'] // 1000}k", f"iterations; {resets:,} episode resets, {hours:.1f} h on one L40"),
    ])
    body += f"""
<h2>What the training set is</h2>
<p>The shipped deformable weight is <code>newton_neural/_src/nedo/weights/nedo_deformable.pt</code>. It is the 500,000-step
weight of the run <code>local_iso_500k</code>. Its 24 tensors are equal to the tensors of the run file (checked,
see <a href="method.html">Method</a>).</p>
<p>The training is self-supervised. It stores no simulated trajectories and reads no reference cloth. The training set is
therefore a <b>sampling recipe</b>, not a list of files. One episode is: one garment template, one random SMPL body shape, a
short window of one body motion, one random cloth material, and one iteration budget. The cloth starts as the garment
skinned to the body, with zero velocity. The network then advances it for 4 to 128 steps of 1/300 s. The loss is the
physical objective of each step.</p>
<p>All numbers on the "Observed" pages come from three sources: the config and code in this branch, the files on disk, and a
replay of the training loop with the shipped weight frozen ({EP['count']:,} episodes, {R['physical_steps']:,} physical steps).
The replay uses the schedule values of the end of training. Proposals are on a separate page.</p>

<h2>Coverage map</h2>
<p>One row per coverage dimension. The dimensions overlap: one episode has body contact, self-contact, friction and
stretch at the same time (see the overlap table below).</p>
"""
    def cell(items):
        return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"

    rows = [
        ('<a href="contact.html#without">Cloth without contact</a>',
         cell(["None by design. Every episode has a body.",
               f"{pct(CO['no_contact_steps'])} of the measured steps have no active contact.",
               f"{pct(BODY['vertices_farther_1cm_step'])} of the vertices are more than 1 cm from the body, so parts of a garment move freely."]),
         cell(["<code>nedo_cloth_hang</code> example (pinned edge, no collider).", "Hanging-cloth parity test against VBD."]),
         cell(["Free-fall start (<code>free_fall_probability</code>): present in code, set to 0.",
               "Self-contact switch (<code>cloth_contact_probability</code>): set to 1."]),
         cell(["A scene with no body at all.", "Hanging, pinned or draped cloth as a training case."])),
        ('<a href="contact.html#body">Cloth with body contact</a>',
         cell([f"Every episode. {pct(BODY['steps_with_contact'])} of the steps have active body contact.",
               f"Median step: {pct(BODY['active_frac']['p50'])} of the vertices in the 2 mm contact band.",
               "One collider type: the SMPL body. One contact law, radius and stiffness."]),
         cell(["Five benchmark sequences (contact radius 4 to 12 mm, stiffness 1000 to 3000 N/m).",
               "Newton examples with sphere, box and ground colliders."]),
         cell(["Static-body episodes and tilt: present in code, off.", "Recorded-sequence loader (<code>cloth_transformer_root</code>): null."]),
         cell(["Colliders that are not a human body.", "Other contact radius or stiffness values.", "Two-way coupling with rigid bodies."])),
        ('<a href="contact.html#self">Cloth self-contact</a>',
         cell([f"On in every episode. {pct(CLOTH['steps_with_contact'])} of the steps have active self-contact.",
               f"Median step: {pct(CLOTH['active_frac']['p50'])} of the vertices.",
               "One garment per episode, one connected mesh."]),
         cell(["Layered outfits (tee and jacket, dress and hooded jacket) in three benchmark sequences."]),
         cell(["DAT (penetration-free step limit): present in code, off in training."]),
         cell(["Contact between two separate cloth pieces.", "Layered garments."])),
        ('<a href="other.html#volumetric">Volumetric</a>',
         cell(["None."]),
         cell(["<code>nedo_tet_drop</code>, <code>nedo_box_on_soft</code>, <code>nedo_grasp</code> examples.",
               "Studies: squishy ball, tet recovery, glass shatter, diffsim ball. All with a cloth-trained weight."]),
         cell(["The solver takes tet meshes.", "26 tet meshes on disk.",
               "A separate tet-trained network exists in another workspace. It is not shipped."]),
         cell(["Tet training in this repository."])),
        ('<a href="other.html#stitching">Stitching and plasticity</a>',
         cell(["None."]),
         cell(["Stitching: trash-bag study only.", "Plasticity: can-crush study. Fracture: tearing and glass studies.",
               "The five benchmark sequences have no stitches."]),
         cell(["<code>SewingEnergy</code> and a panel loader exist for inference."]),
         cell(["Plasticity code in this repository.", "Stitched benchmark data on this machine."])),
        ('<a href="materials.html#friction">Friction</a>',
         cell([f"Coefficient uniform in {FRIC['coefficient']['range'][0]} to {FRIC['coefficient']['range'][1]}; one value for body and cloth contact.",
               f"Sliding dominates: in {pct(FRIC['steps_median_at_limit'])} of the steps the median contact vertex is at the Coulomb limit."]),
         cell(["Benchmarks with a separate cloth friction (0.5 to 0.8).", "Examples with friction 0.5 to 1.0."]),
         cell(["<code>cloth_friction_coefficient</code> can differ from the body value."]),
         cell(["Sticking contact as a designed case.", "Cloth held only by friction."])),
        ('<a href="other.html#manipulation">Manipulation</a>',
         cell(["None. The nearest case: 0 to 98 pinned vertices per garment follow the body skeleton."]),
         cell(["<code>nedo_grasp</code> (gripper on a tet cube).", "Trash-bag and cable-hand studies."]),
         cell(["Pin targets and external forces are inputs of an episode."]),
         cell(["Grasp, pinch, pull or drag of cloth in training."])),
        ('<a href="materials.html">Stiffness and damping</a>',
         cell([f"Membrane {TRAIN['material_ranges']['tri_ke'][0]} to {TRAIN['material_ranges']['tri_ke'][1]} N/m and "
               f"{TRAIN['material_ranges']['tri_ka'][0]} to {TRAIN['material_ranges']['tri_ka'][1]} N/m, uniform.",
               "Bending 1e-6 to 0.005, log-uniform.", "No damping. One time step (1/300 s).",
               f"Normalized membrane stiffness S: {num(NO['membrane']['summary']['p1'])} to {num(NO['membrane']['summary']['p99'])} (1st to 99th percentile)."]),
         cell(["Stiffness sweep of the benchmarks (4, 16, 40 times).", "Damping benchmarks.",
               "<code>dlayers_00756</code> is outside the trained range."]),
         cell(["A wide-range, damped run exists (<code>local_iso_h3_damped_wide_500k</code>). It is not shipped."]),
         cell(["Other time steps."])),
        ('<a href="deformation.html">Stretching and heavy deformation</a>',
         cell([f"Large at the start: {pct(ST['start']['edges_gt_1p1'])} of the edges are stretched by more than 10%.",
               f"{pct(ST['step']['steps_with_any_edge_gt_4'])} of the steps have an edge stretched more than 4 times.",
               f"Almost no rest states: {pct(R['overlap']['single']['near rest length: 99th percentile edge ratio below 1.05'])} of the steps."]),
         cell(["Tet recovery study (stretch 1.5 to 10 times).", "Cloth tearing study."]),
         cell(["Tilt and free-fall starts: off."]),
         cell(["Settled or resting cloth.", "Episodes longer than 0.43 s."])),
        ('<a href="contact.html#severity">Contact frequency and severity</a>',
         cell([f"Start states penetrate the body: {pct(BODY['vertices_penetrating_start'])} of the vertices are below the surface.",
               f"After a step: {pct(BODY['vertices_penetrating_step'])}.",
               f"Deepest vertex per step: median {num(BODY['clear_min_mm']['p50'])} mm, 5th percentile {num(BODY['clear_min_mm']['p5'])} mm."]),
         cell(["Benchmark diagnostics exist in the equivariance workspace."]),
         cell(["Contact ramp: stiffness grows from 3.3 to 1000 N/m in the first 100k iterations."]),
         cell(["A target distribution for contact share or depth."])),
    ]
    body += table(["Dimension", chip("t"), chip("e"), chip("g"), chip("m")], rows, cls="matrix")

    names = R["overlap"]["names"]
    short = ["body &gt;1%", "body &gt;30%", "self &gt;1%", "self &gt;10%", "stretch &gt;1.2", "stretch &gt;1.5", "near rest",
             "below surface", "sliding", "slow", "fast"]
    rows = []
    for i, name in enumerate(names):
        cells = [esc(name), pct(R["overlap"]["single"][name])]
        for j in range(len(names)):
            cells.append("-" if i == j else pct(R["overlap"]["pairs"][i][j]))
        rows.append(cells)
    body += f"""
<h2>Overlap of the dimensions</h2>
<p>Share of the {R['physical_steps']:,} measured physical steps that show each property, and each pair of properties together.
{pct(R['overlap']['body_and_self_and_stretch'])} of the steps have body contact, self-contact and a stretch above 1.2 at the same time.</p>
{table(["Property of a physical step", "Share"] + short, rows, numeric=tuple(range(1, len(names) + 2)))}

<h2>Main observations</h2>
<ol>
<li><b>One scene type.</b> Every episode is one garment on one moving human body. There is no scene without contact, no
other collider, no second cloth piece, no tet body, no stitch and no tool or hand.</li>
<li><b>Short episodes that start far from rest.</b> The start state is the skinned garment on a random body shape. It is
stretched ({pct(ST['start']['edges_gt_1p1'])} of the edges above 1.1) and it penetrates the body
({pct(BODY['vertices_penetrating_start'])} of the vertices). The median episode has {EP['steps_done']['p50']:.0f} steps
({EP['steps_done']['p50'] / 300 * 1000:.0f} ms). The cloth does not reach rest: only {pct(R['overlap']['single']['slow cloth: RMS speed below 0.1 m/s'])} of
the steps have an RMS speed below 0.1 m/s.</li>
<li><b>Narrow material ranges, no damping, one time step.</b> The membrane stiffness spans a factor of 5. The normalized
stiffness S spans {num(NO['membrane']['summary']['p1'])} to {num(NO['membrane']['summary']['p99'])}. Several evaluation scenes
are outside it (<a href="materials.html">Stiffness, damping, friction</a>).</li>
<li><b>No held-out data.</b> The config uses all 55 motions (<code>split: all</code>). The code can split by motion
(44 / 5 / 6), but no run used it. The benchmark sequences are different data, but nobody verified that they are disjoint
from the training garments and motions.</li>
<li><b>The recipe in this branch does not run as written.</b> The data paths in <code>configs/local_iso_500k.yaml</code>
point one folder too high. The data itself is outside the repository (<a href="assets.html">Assets on disk</a>).</li>
</ol>
"""
    page("coverage.html", "Coverage map of the current training set", body,
         "What the shipped deformable weight trained on, traced from the config, the code, the files on disk and a replay of "
         "the training loop. Observed facts only. Proposals are on a separate page.")


# ---------------------------------------------------------------------------------------------- recipe
def recipe():
    m = TRAIN["material_ranges"]
    resets = A["config_check"]["log"]["resets_at"]
    body = legend() + f"""
<h2>Where the recipe is</h2>
<p>{chip("t")} The manifest of the packaged weight names its source <code>particle_local_iso_500k</code>, training step
500,000. <code>nedo_training/WEIGHTS.md</code> maps it to <code>nedo_training/configs/local_iso_500k.yaml</code>. The config
stored inside the run weight is equal to that file, except for the data paths and for keys that were added to the code
later with a default that keeps the old behaviour (<a href="method.html#checks">checks</a>).</p>

<h2>One episode, step by step</h2>
<p>Traced in <code>EpisodePool.new_episode</code> ({ev('nedo_training/leco/_src/training/pool.py:164')}) and
<code>GarmentDataset.sample</code> ({ev('nedo_training/leco/_src/data/garments.py:47')}).</p>
{table(["Step", "What is drawn", "Value in the shipped recipe", "Evidence"], [
    ["1. Horizon", "Number of physical steps of the episode, uniform over the unlocked horizons with free slots",
     "4, 8, 16, 32, 64, 128 steps at the end of training. At most 2 of the 12 slots for each of 32, 64, 128.",
     ev("pool.py:171-179") + " " + ev("local_iso_500k.yaml:92-95")],
    ["2. Time step", "30 Hz motion divided by a subdivision", "1/300 s only (<code>timestep_subdivisions: [10]</code>)", ev("pool.py:180-196") + " " + ev("local_iso_500k.yaml:77")],
    ["3. Motion", "One of the motion caches, drawn without replacement until all are used", "55 motions; all are used (<code>split: all</code>)", ev("garments.py:23-31, 48-50")],
    ["4. Garment", "Uniform over the garment templates", "15 templates", ev("garments.py:51")],
    ["5. Body shape", "10 SMPL shape coefficients, each uniform", "-3 to 3 for every coefficient", ev("garments.py:52-53") + " " + ev("local_iso_500k.yaml:21")],
    ["6. Start frame", "Uniform over the frames that leave room for the horizon; never frame 0", "<code>origin_start_probability: 0.0</code>", ev("garments.py:59-60")],
    ["7. Start state", "Garment skinned to the body pose of the start frame, plus the root translation. Velocity zero.",
     "No draping, no relaxation, no stored cloth state", ev("garments.py:67, 76")],
    ["8. Pins", "Vertices with node type 3 follow the skeleton for the whole episode", "0 to 98 vertices per garment", ev("garments.py:69-74")],
    ["9. Augmentation", "Tilt of the scene; free-fall start above the body", "Both off (probability 0)", ev("pool.py:25-54") + " " + ev("local_iso_500k.yaml:106-110")],
    ["10. Material", "Five values, one draw per episode",
     f"density {m['density'][0]} to {m['density'][1]} kg/m&sup2;; tri_ke {m['tri_ke'][0]} to {m['tri_ke'][1]} N/m; tri_ka {m['tri_ka'][0]} to {m['tri_ka'][1]} N/m; "
     f"edge_ke {m['edge_ke'][0]:g} to {m['edge_ke'][1]:g} (log-uniform); friction {m['friction_coefficient'][0]} to {m['friction_coefficient'][1]}. Others uniform. No damping.",
     ev("pool.py:209-220") + " " + ev("local_iso_500k.yaml:100-105")],
    ["11. Self-contact", "On with a probability", "Always on (<code>cloth_contact_probability: 1.0</code>)", ev("pool.py:221")],
    ["12. Iteration budget", "Network iterations per physical step, one draw per episode", "10, 20 or 30", ev("pool.py:225-228") + " " + ev("local_iso_500k.yaml:80")],
])}

<h2>How the episodes are used</h2>
<ul>
<li>The pool holds {TRAIN['environment_slots']} episodes. Each training iteration picks {TRAIN['sequence_mean_samples']} of them at random
and applies one network iteration to each ({ev('nedo_training/leco/_src/training/runner.py:88')}).</li>
<li>The loss of an iteration is the physical objective after the update: inertia, stretching, bending, gravity, body contact,
body friction, cloth contact, cloth friction ({ev('nedo_training/leco/_src/solver/energy.py:13')}).</li>
<li>After the last iteration of a physical step the state advances. The episode ends at its horizon and the slot gets a
new episode ({ev('pool.py:269')}).</li>
<li><b>Guard.</b> A step is rejected and the episode is replaced when more than {pct(TRAIN['max_bad_edge_fraction'])} of the edges are
longer than {TRAIN['max_edge_ratio']:g} times their rest length, or when a value is not finite ({ev('pool.py:251')}).</li>
<li>The history of the optimizer (last gradient, last update, step scale) carries over from one physical step to the next
inside an episode.</li>
</ul>

<h2>Schedules over the 500,000 iterations</h2>
{table(["Quantity", "Schedule", "Evidence"], [
    ["Episode horizons", "One more horizon unlocks every 5,000 iterations; at most 6 are active. Iterations 0 to 4,999: 1 step. "
     "From 25,000: 1 to 32. From 30,000: 2 to 64. From 35,000 to the end: 4 to 128. Horizons 1 and 2 are not used after iteration 35,000.",
     ev("nedo_training/leco/_src/training/schedule.py:17")],
    ["Contact stiffness", f"Body and cloth contact stiffness = 1000 N/m times a scale. The scale grows linearly from 1/300 to 1 over the first "
     f"{TRAIN['contact_ramp_steps']:,} iterations: 3.3 N/m at the start, 1000 N/m for the last 80% of the run.", ev("schedule.py:24")],
    ["Learning rate", "1e-4 to 1e-7, cosine; optimizer Muon for the matrices and AdamW for the rest", ev("local_iso_500k.yaml:88-91")],
])}
<p>The run log gives the number of episode replacements. The rate is highest in the first 50,000 iterations, where the
horizons are short.</p>
{chart({"type": "bars", "title": "Episode replacements at points of the training run",
        "subtitle": "Cumulative count from train.jsonl of the run local_iso_500k",
        "rows": [{"label": f"iteration {int(k):,}", "value": v} for k, v in resets.items() if k != "1"],
        "labelWidth": 150, "valueName": "replacements so far"})}

<h2>Fixed physics of every episode</h2>
{table(["Quantity", "Value", "Unit"], [
    ["Time step", "1/300", "s"], ["Gravity", f"{PHYS['gravity']} along -y", "m/s&sup2;"],
    ["Body contact: radius, stiffness, law", f"{PHYS['body_contact_radius']}, {PHYS['body_contact_stiffness']:g}, {PHYS['body_contact_potential']}", "m, N/m"],
    ["Cloth contact: radius, stiffness, law", f"{PHYS['cloth_contact_radius']}, {PHYS['cloth_contact_stiffness']:g}, {PHYS['cloth_contact_potential']}", "m, N/m"],
    ["Self-contact query radius", f"{CFG['solver']['collision_query_radius']}", "m"],
    ["Self-contact filter", f"pairs closer than {PHYS['topological_filter_rings']} rings on the mesh are ignored", ""],
    ["Contact buffers", f"{PHYS['vertex_contact_buffer_size']} vertex-triangle and {PHYS['edge_contact_buffer_size']} edge-edge candidates per element", ""],
    ["Friction smoothing velocity", f"{PHYS['friction_smoothing_velocity']}", "m/s"],
    ["Self-contact detection", f"{CFG['solver']['collision_detection']} (once per physical step, at the start candidate)", ""],
    ["DAT step limit", "off (<code>solver.dat: false</code>)", ""],
])}

<h2>What the replay drew</h2>
<p>{chip("t")} The replay ran the same sampler at the end-of-training schedule. It drew {EP['count']:,} episodes.</p>
<div class="cols">
{chart({"type": "bars", "title": "Episodes by horizon", "subtitle": "Number of physical steps of an episode", "path": "replay.episode.horizon",
        "labelSuffix": " steps", "labelWidth": 90, "share": True, "valueName": "share of the episodes"})}
{chart({"type": "bars", "title": "Physical steps by horizon", "subtitle": "Share of the measured steps that belong to an episode of each horizon",
        "path": "replay.episode.step_share_by_horizon", "labelSuffix": " steps", "labelWidth": 90, "percent": True, "valueName": "share of the steps"})}
</div>
<div class="cols">
{chart({"type": "bars", "title": "Episodes by iteration budget", "path": "replay.episode.iterations", "labelSuffix": " iterations",
        "labelWidth": 110, "share": True, "valueName": "share of the episodes"})}
{chart({"type": "bars", "title": "Episodes by garment", "subtitle": "Uniform draw over the 15 templates",
        "rows": [{"label": g["garment"].replace("ccraft/", "cc/"), "value": g["episodes"]} for g in R["garments"]],
        "labelWidth": 200, "share": True, "valueName": "share of the episodes"})}
</div>
<ul>
<li>Episode length: median {EP['steps_done']['p50']:.0f} steps, mean {EP['steps_done']['mean']:.1f} steps ({EP['steps_done']['mean'] / 300 * 1000:.0f} ms).</li>
<li>All {EP['motions_seen']} motions were drawn. Start frames: 1 to {EP['start_frame']['p100']:.0f}.</li>
<li>Body: {EP['gender'].get('female', 0)} female and {EP['gender'].get('male', 0)} male episodes. The gender follows the garment (11 female and 4 male templates).</li>
<li>Body shape: the length of the 10-coefficient shape vector is {num(EP['betas_norm']['p0'])} to {num(EP['betas_norm']['p100'])},
median {num(EP['betas_norm']['p50'])}. A uniform draw in a 10-dimensional box gives almost no body near the mean shape.</li>
<li>End of an episode: {EP['end'].get('completed', 0):,} reached the horizon, {EP['end'].get('bad_edges', 0)} hit the edge guard,
{EP['end'].get('rejected_nonfinite', 0)} were not finite.</li>
</ul>

<h2>Config against the default of the code</h2>
<p>The code has a default for every key. The shipped recipe changes the keys below. "Default" is what
<code>Config()</code> gives with no YAML file ({ev('nedo_training/leco/_src/config.py')}). The default recipe is therefore not the trained one.</p>
{table(["Key", "Default of the code", "Shipped recipe"], config_differences())}
"""
    page("recipe.html", "How a training episode is made", body,
         "The sampling path of the shipped recipe, traced through the code, with the values that the replay drew.")


# ---------------------------------------------------------------------------------------------- assets
def assets():
    rows = []
    for g in A["garments"]:
        t = g["template_edge_ratio"]
        rows.append([f"<code>{esc(g['name'])}</code>", g["source"], g["gender"], f"{g['vertices']:,}", f"{g['faces']:,}", g["pinned"],
                     f"{g['area_m2']:.2f}", f"{g['edge_length_m']['p50'] * 1000:.1f}",
                     f"{g['edge_length_m']['p0'] * 1000:.1f} to {g['edge_length_m']['p100'] * 1000:.1f}", g["boundary_edges"],
                     f"{t['p1']:.2f} to {t['p99']:.2f}" + (" (max %.2f)" % t["p100"] if t["p100"] > 1.2 else "")])
    motions = A["motions"]
    o = A["other_assets"]
    paths = A["config_paths_as_written"]
    body = legend() + f"""
<h2>Data roots</h2>
<p>The training data is not in the repository. On this machine it is in <code>{esc(A['datasets_root'])}</code>.</p>
{note("The data roots in <code>nedo_training/configs/local_iso_500k.yaml</code> are <code>../../../../datasets/...</code>. From "
      "<code>nedo_training/configs/</code> they resolve to <code>" + esc(paths['hood_root'].rsplit('/', 1)[0]) + "</code>, which does not exist. "
      "The same relative path was correct in the original workspace, where the config was one folder deeper. The review points the "
      "roots at the real folder. Training from this branch needs the same change.", "Path problem.")}
{table(["Config key", "Path as written resolves to", "Exists"], [[f"<code>data.{k}</code>", f"<code>{esc(v)}</code>", "yes" if A['config_paths_exist'][k] else "no"] for k, v in paths.items()])}

<h2>Garment templates</h2>
<p>{chip("t")} 15 prepared templates: <code>hood_data/leco_garments/*.pt</code> (7) and <code>ccraft_data/leco_garments/*.pt</code> (8).
Each holds the rest mesh, the node types and the skinning data. Every template is one connected mesh.</p>
{table(["Template", "Source", "Body", "Vertices", "Triangles", "Pinned", "Area [m&sup2;]", "Median edge [mm]", "Edge range [mm]", "Boundary edges", "Skinning template / rest"],
       rows, numeric=(3, 4, 5, 6, 7, 9))}
<p>"Skinning template / rest" is the edge length of the skinning template over the rest edge length, 1st to 99th percentile.
It is the stretch of the start state before any pose or body shape is applied.</p>
{note("Two templates start stretched even on the mean body. <code>tshirt_unzipped</code>: the skinning template differs from the rest "
      "mesh (edge ratio 0.64 to 1.32, up to 2.38). <code>ccraft/celina_002::top_blouse</code>: the skinning template is 11% larger than "
      "the rest mesh everywhere.", "Observed.")}
{chart({"type": "bars", "title": "Vertices of each garment template",
        "rows": [{"label": g["name"].replace("ccraft/", "cc/"), "value": g["vertices"]} for g in A["garments"]], "labelWidth": 200, "valueName": "vertices"})}

<h2>Body motions</h2>
<p>{chip("t")} 55 motion caches in <code>vto-dataset/motions_dress_shape01_30hz/</code>. Each holds the SMPL pose and the root
translation at 30 Hz. They come from the VTO dress simulations of body shape 01. Only the pose and the translation are
kept; the simulated dress of VTO is not used. Total: {A['totals']['motion_frames']:,} frames, {A['totals']['motion_seconds']:.0f} s.</p>
<ul>
<li>Length: {min(m['frames'] for m in motions)} to {max(m['frames'] for m in motions)} frames
({min(m['duration_s'] for m in motions):.1f} to {max(m['duration_s'] for m in motions):.1f} s).</li>
<li>Body surface speed on the mean body shape: mean {sum(m['body_speed_mps']['mean'] for m in motions) / len(motions):.2f} m/s over the motions;
the fastest vertex reaches {max(m['body_speed_mps']['max'] for m in motions):.1f} m/s.</li>
<li>The source is CMU motion capture converted to SMPL (VTO README). The README lists 56 sequence ids; 55 files exist for shape 01.</li>
</ul>
{chart({"type": "bars", "title": "Duration of each motion", "subtitle": "Seconds at 30 Hz; the name is the CMU subject and trial",
        "rows": [{"label": m["key"], "value": m["duration_s"], "note": f"99th percentile body speed {m['body_speed_mps']['p99']:.1f} m/s"} for m in sorted(motions, key=lambda m: -m["duration_s"])],
        "labelWidth": 80, "unit": "s", "valueName": "duration"})}

<h2>Split</h2>
<p>{chip("g")} The loader can split by motion name: 80% train, 10% validation, 10% test, with a fixed seed
({ev('nedo_training/leco/_src/data/garments.py:25-31')}). With seed {CFG['seed']} the split is {len(A['split']['train'])} / {len(A['split']['validation'])} / {len(A['split']['test'])} motions.</p>
<p>{chip("t")} The shipped recipe uses <code>split: {A['split_used']}</code>. All 55 motions are training data. No training run in the
workspaces on this machine used another value.</p>
{table(["Part", "Motions"], [[k, ", ".join(v)] for k, v in A["split"].items()])}

<h2>Body model</h2>
<p>{chip("t")} SMPL v1.1.0 (<code>SMPL_python_v.1.1.0.zip</code>), female and male, 6,890 vertices. The body is a kinematic collider. Its
shape is constant in an episode.</p>

<h2>On disk, not read by the training</h2>
{table(["Asset", "Count", "Status"], [
    ["VTO dress simulations, other body shapes", ", ".join(f"{k}: {v}" for k, v in sorted(o['vto_dress_by_shape'].items()) if k != "shape01"), chip("g")],
    ["VTO t-shirt simulations", f"{o['vto_tshirt_simulations']}", chip("g")],
    ["HOOD garment dictionary entries", f"{len(o['hood_garment_dict'])} (7 used)", chip("g")],
    ["ContourCraft garment dictionaries", f"{len(o['ccraft_smpl_dicts'])} SMPL and {len(o['ccraft_smplx_dicts'])} SMPL-X files (8 used)", chip("g")],
    ["Tet meshes (<code>gaia-tet-meshes</code>)", f"{len(o['tet_meshes'])}", chip("g")],
    ["Validation cases (<code>examples-data</code>)", f"{len(o['validation_cases'])}", chip("e")],
])}
<p>The validation cases are evaluation data. Their reference cloth is marked evaluation-only in each <code>case.json</code>.</p>
{table(["Case", "Vertices", "Pieces", "Stitches", "Attachments", "Body frames", "Duration [s]", "Reference cloth"],
       [[f"<code>{v['name']}</code>", f"{v['vertices']:,}", ", ".join(v["component_names"]), v["stitches"], v["attachments"], v["body_frames"],
         f"{v['duration_s']:.1f}", "yes" if v["has_reference"] else "no"] for v in o["validation_cases"]], numeric=(1, 3, 4, 5, 6))}

<h2>Licenses</h2>
<p>{chip("m")} This review does not assess licenses. A separate study did
(<code>AI-Docs/AI-Logs/Newton/tasks/nedo-commercial-data/report.md</code>). Its conclusion: the body model, the motions and the
garments of this recipe all need replacement for commercial use. A pilot generator for replacement data exists
(<a href="evaluation.html#generator">details</a>).</p>
"""
    page("assets.html", "Assets on disk", body, "The files that the recipe reads, measured, and the files next to them that it does not read.")


# ---------------------------------------------------------------------------------------------- examples
def examples():
    body = legend() + f"""
<p>{chip("t")} These images come from the replay of the training loop. For each garment: the first episode that the replay drew
for it. Left pair: the start state (skinned garment, zero velocity). Right pair: the state at the end of the episode, when
that episode reached its horizon. The colour is the edge length over the rest length. The body is grey.</p>
{note("The start states are not physical cloth states. They are skinned meshes on random body shapes. Red areas are stretched, blue areas "
      "are compressed. Many start states also pass through the body.", "How to read them.")}
<h2>One episode per garment</h2>
"""
    for g in X["garments"]:
        m = g["material"]
        caption = (f"<b>{esc(g['garment'])}</b>, motion {esc(g['motion'].split('--')[-1])}, {g['num_steps']} steps. "
                   f"Material: density {m['density']:.2f} kg/m&sup2;, tri_ke {m['tri_ke']:.1f}, tri_ka {m['tri_ka']:.1f}, edge_ke {m['edge_ke']:.1e}, friction {m['friction_coefficient']:.2f}. "
                   f"Start: edge ratio 1st to 99th percentile {g['start_ratio_p1']:.2f} to {g['start_ratio_p99']:.2f}, max {g['start_ratio_max']:.1f}; "
                   f"deepest vertex {g['start_clearance_min_mm']:.1f} mm from the body surface (negative is inside).")
        if g["has_end"]:
            caption += f" End: 99th percentile {g['end_ratio_p99']:.2f}, max {g['end_ratio_max']:.1f}; deepest vertex {g['end_clearance_min_mm']:.1f} mm."
        else:
            caption += " The end state was not captured (the episode was still running, or it was replaced)."
        body += f'<figure><img loading="lazy" src="{g["image"]}" alt="{esc(g["garment"])}: start state and end state"><figcaption>{caption}</figcaption></figure>'
    body += "<h2>Extreme states of the replay</h2><p>The most extreme end-of-step states among the measured physical steps.</p>"
    kinds = {"stretch": "Largest 99th percentile edge ratio", "penetration": "Deepest vertex below the body surface",
             "self_contact": "Largest share of vertices in self-contact"}
    for e in X["extremes"]:
        value = (f"{e['value']:.2f}" if e["kind"] == "stretch" else f"{e['value'] * 1000:.1f} mm" if e["kind"] == "penetration" else pct(e["value"]))
        body += (f'<figure style="max-width:640px"><img loading="lazy" src="{e["image"]}" alt="{kinds[e["kind"]]}"><figcaption><b>{kinds[e["kind"]]}: {value}.</b> '
                 f'{esc(e["garment"])}, step {e["frame"] + 1} of {e["num_steps"]}. Edge ratio 99th percentile {e["ratio_p99"]:.2f}, max {e["ratio_max"]:.1f}; '
                 f'deepest vertex {e["clearance_min_mm"]:.1f} mm.</figcaption></figure>')
    page("examples.html", "Representative examples", body, "States that the training loop produces, rendered from the replay.")


# ---------------------------------------------------------------------------------------------- animations
def video(entry, kind, alt, caption="", extra=""):
    return (f'<figure{extra}><video data-kind="{kind}" controls loop muted playsinline preload="none" poster="{entry["poster"]}" '
            f'aria-label="{esc(alt)}"><source src="{entry["video"]}" type="video/mp4"></video>'
            + (f"<figcaption>{caption}</figcaption>" if caption else "") + "</figure>")


def animations():
    cap, pool = AN["capture"], AN["pool"]
    counts = pool["horizon_counts"]
    short_share = sum(n for h, n in counts.items() if int(h) <= 16) / pool["episodes"]
    seconds = cap["pool_frames"] / 30
    body = legend() + f"""
<p>{chip("t")} The training stores no trajectories, so there is no file to play. These videos come from a second run of the same
replay as the other pages: the real training loop, the shipped weight frozen, the schedule values of the end of training, the same
seed ({cap['seed']}). This run kept the cloth and the body of every physical step. It ran {cap['iterations']:,} loop iterations and
started {cap['episodes_started']:,} episodes.</p>
{note("The cloth motion is what the <b>final</b> weight produces. There is no ground-truth cloth in the training set. "
      "The garment, the body shape, the body motion, the material and the start state are the sampled training data. "
      "They do not depend on the weight.", "What is data and what is network output.")}
<div class="card">
<p style="margin-top:0"><b>Colour.</b> The cloth colour is the edge length over the rest length: red is stretched, blue is compressed. The body is grey.</p>
<img src="img/stretch_colorbar.png" alt="Colour scale: edge length over rest length, 0.7 to 1.5" style="max-width:420px;width:100%;background:#fff;border-radius:6px">
<p><b>Time.</b> In the episode videos one video frame is one physical step of 1/300 s. At 30 frames per second they play 10 times
slower than real time. Use the buttons to change the speed of all episode videos.</p>
<div class="speed" role="group" aria-label="Playback speed of the episode videos">
<button type="button" data-rate="10">Real time</button>
<button type="button" data-rate="1" class="on">10 times slower</button>
<button type="button" data-rate="0.25">40 times slower</button>
</div>
</div>

<h2 id="pool">The episode stream of the pool</h2>
<p>{chip("t")} The training keeps {TRAIN['environment_slots']} episodes in a pool. When an episode ends, its slot gets a new episode: a new
garment, body shape, motion window and material. Each tile shows one slot from the start of the replay: its episodes, one after the
other, {cap['pool_frames']} states for each slot ({seconds:.0f} s of video).</p>
<ul>
<li>An orange frame marks the start state of a new episode. The blue bar at the bottom is the progress inside the episode.</li>
<li>The video shows {pool['episodes']} episodes. {pct(short_share)} of them have 16 steps or fewer, so a tile changes its garment and body
several times per second of video. This is the horizon mix of the recipe, not an effect of the video.</li>
</ul>
{video(pool, "episode", "Twelve pool slots, each showing its training episodes one after the other")}
{table(["Horizon [steps]", "Length of the episode [ms]", "Episodes in the video"],
       [[h, f"{int(h) / 0.3:.0f}", n] for h, n in counts.items()], numeric=(0, 1, 2))}
<p class="meta">In training the slots do not advance together: each loop iteration picks {TRAIN['sequence_mean_samples']} of the
{TRAIN['environment_slots']} slots, and one physical step needs 10, 20 or 30 iterations. The video advances every slot by one physical
step per frame. The last episode of a slot is cut where the video ends.</p>

<h2 id="garments">The longest episode of each garment</h2>
<p>{chip("t")} For each of the {len(AN['garments'])} garment templates: the longest episode of this run that reached its horizon. Left: front
view. Right: back view. Each video holds the start state for {AN['garments'][0]['hold'] / 30:.1f} s, plays the steps, and holds the end
state. The longest horizon of the recipe is {max(TRAIN['episode_horizons'])} steps, which is {max(TRAIN['episode_horizons']) / 0.3:.0f} ms.</p>
<div class="videos">
"""
    for g in AN["garments"]:
        m = g["material"]
        caption = (f"<b>{esc(g['garment'])}</b>: {g['steps']} steps ({g['seconds'] * 1000:.0f} ms), {g['iterations']} network iterations per step. "
                   f"Motion {esc(g['motion'].replace('dress_shape01_', ''))} from frame {g['start_frame']}; body shape norm {g['betas_norm']:.1f}. "
                   f"Material: density {m['density']:.2f} kg/m&sup2;, tri_ke {m['tri_ke']:.1f}, tri_ka {m['tri_ka']:.1f}, edge_ke {m['edge_ke']:.1e}, "
                   f"friction {m['friction_coefficient']:.2f}. 99th percentile edge ratio: {g['p99_start']:.2f} at the start, {g['p99_end']:.2f} at the end.")
        body += video(g, "episode", f"{g['garment']}: one training episode of {g['steps']} steps, front and back", caption)
    below = [g for g in AN["garments"] if g["steps"] < max(TRAIN["episode_horizons"])]
    body += "</div>"
    if below:
        body += ("<p class=\"meta\">No episode of the longest horizon ran to its end in this run for: "
                 + ", ".join(f"<code>{esc(g['garment'])}</code> ({g['steps']} steps)" for g in below) + ".</p>")
    row = {r["step"]: r for r in TR["rows"]}
    loss = lambda S: 1 - (1 + S) ** -0.5                 # amplitude lost per implicit Euler step when (w h)^2 = S
    plateau = [r["strain_p50"] for r in TR["rows"] if 3 <= r["step"] <= 32]
    total = sum(m["seconds"] for m in AN["motions"])
    body += f"""
<h2 id="transient">Why the first steps look strongly damped</h2>
<p>{chip("t")} In the videos the cloth snaps from the start state to a calmer shape in a few steps and does not swing back. This is real, and it
has three causes.</p>
<ol>
<li><b>The start state holds a lot of elastic energy.</b> It is the skinned garment on a random body, with zero velocity:
{pct(ST['start']['edges_gt_1p1'])} of the edges are stretched above 1.1 and {pct(ST['start']['edges_lt_0p9'])} are compressed below 0.9.</li>
<li><b>The time integrator is implicit Euler.</b> One physical step minimizes
<code>mass |x - (x_old + h v)|&sup2; / (2 h&sup2;) + elastic + gravity + contact + friction</code>, and then sets
<code>v = (x - x_old) / h</code> ({ev("solver_learned.py:96")} {ev("solver_learned.py:188")} {ev("kernels.py:49-51")}). Implicit Euler removes energy
by itself: an oscillation of angular frequency w keeps the factor 1 / sqrt(1 + (w h)&sup2;) of its amplitude per step. For mesh-scale
wrinkles (w h)&sup2; is of the order of the normalized stiffness S or more. With (w h)&sup2; = S such a wrinkle loses {pct(loss(NO['membrane']['summary']['p50']))} of its
amplitude in each step at the median S of {num(NO['membrane']['summary']['p50'])} ({pct(loss(NO['membrane']['summary']['p1']))} to {pct(loss(NO['membrane']['summary']['p99']))} over the sampled range of S).
Slow, garment-scale swings lose much less per step. The recipe has no material damping (<code>tri_kd</code> and <code>edge_kd</code> are 0), so this loss is numerical.</li>
<li><b>Contact and friction.</b> The body contact pushes the vertices that start inside the body out in the first step, and the cloth
slides on the body with a friction coefficient of {TRAIN['material_ranges']['friction_coefficient'][0]} to {TRAIN['material_ranges']['friction_coefficient'][1]}.</li>
</ol>
<p>Measured on the {TR['episodes']} recorded episodes with a horizon of {TR['min_horizon']} steps or more:</p>
{table(["After step", "Time [ms]", "Edge-strain sum, share of the start value (median)", "25th to 75th percentile", "Cloth RMS speed [m/s]", "Body RMS speed [m/s]", "Episodes"],
       [[r["step"] if r["step"] else "start", f"{r['step'] / 0.3:.1f}", pct(r["strain_p50"]), f"{pct(r['strain_p25'])} to {pct(r['strain_p75'])}",
         f"{r['cloth_speed_p50']:.2f}" if r["step"] else "0", f"{r['body_speed_p50']:.2f}" if r["step"] else "", r["episodes"]] for r in TR["rows"]],
       numeric=(0, 1, 2, 3, 4, 5, 6))}
<ul>
<li>The edge-strain sum falls to {pct(row[1]['strain_p50'])} of its start value in the first step and to {pct(row[3]['strain_p50'])} after three steps
(10 ms). From step 3 to step 32 it stays between {pct(min(plateau))} and {pct(max(plateau))}. What stays is static tension: the garment is too small
for many of the random bodies. The values at steps 64 and 128 are higher; they come from fewer, longer episodes, and I did not check the cause.</li>
<li>The lost energy does not show up as motion. The cloth speed is highest in step 1 ({row[1]['cloth_speed_p50']:.2f} m/s) and then
follows the body speed.</li>
<li>The three causes were not measured apart. The share of each one is unknown.</li>
</ul>
<p class="meta">The edge-strain sum is <code>sum((ratio - 1)&sup2; x rest length)</code> over the edges. It is a proxy of the membrane energy, not the
energy of the objective. The rows for steps 64 and 128 have fewer episodes.</p>

<h2 id="motions">The start states over the body motions</h2>
<p>{chip("t")} The {len(AN['motions'])} body motions of the training set, at their real speed (30 frames per second, {total:.0f} s in total).
The camera follows the body. Each video shows one garment skinned to one random body shape over the whole motion.</p>
{note("An episode starts at a random frame of a motion, from exactly this skinned garment with zero velocity. So each frame of these "
      "videos is a possible start state. The garment and the body shape of each video are one random draw from the ranges of the "
      "recipe; the training draws both again for every episode.", "This is not a simulation.")}
<div class="videos small">
"""
    for m in AN["motions"]:
        caption = (f"<b>{esc(m['motion'].replace('dress_shape01_', ''))}</b> {esc(m['garment'].replace('ccraft/', '').replace('::', ' '))}<br>"
                   f"{m['seconds']:.1f} s, edge ratio p99 {m['p99_median']:.2f}")
        body += video(m, "motion", f"Motion {m['motion']} with the skinned garment {m['garment']}", caption)
    body += """</div>
<p class="meta">"Edge ratio p99" is the median over the frames of the 99th percentile edge ratio of the skinned garment.</p>
<script src="assets/anim.js"></script>
"""
    page("animations.html", "Animations of the training data", body,
         "The training states in motion: the episodes as the training loop rolls them out, and the start states over the body motions.")


# ---------------------------------------------------------------------------------------------- contact
def contact():
    grows = []
    for g in R["garments"]:
        grows.append([f"<code>{esc(g['garment'])}</code>", g["episodes"], g["steps"], pct(g["body_active_median"]), pct(g["cloth_active_median"]),
                      pct(g["start_penetrating_median"]), f"{g['start_clear_min_median_mm']:.1f}", f"{g['clear_min_p5_mm']:.1f}", pct(g["penetrating_median"])])
    body = legend() + f"""
<p>All values on this page are from the replay ({R['physical_steps']:,} physical steps). A vertex is in <b>active</b> contact when the
contact force on it is not zero, that is, when it is inside the {PHYS['body_contact_radius'] * 1000:.0f} mm contact band. Body contact planes are
fixed for one physical step. Self-contact candidates are found once per step, inside {CFG['solver']['collision_query_radius'] * 1000:.0f} mm.</p>

<h2 id="without">Cloth without contact</h2>
<p>{chip("t")} There is no contact-free training case. Every episode has a body, and self-contact is always on.</p>
{tiles([
    ("Steps with no active contact", pct(CO['no_contact_steps']), f"of {R['physical_steps']:,} physical steps"),
    ("Steps with under 1% of the vertices in any contact", pct(CO['low_contact_steps']), "body and self-contact both under 1%"),
    ("Vertices more than 1 cm from the body", pct(BODY['vertices_farther_1cm_step']), "pooled over all steps"),
    ("Vertices more than 5 cm from the body", pct(BODY['vertices_farther_5cm_step']), "skirt hems, coat, scarf"),
])}
<p>Free cloth motion is present only as the loose parts of a garment. It is never the whole scene.</p>
<p>{chip("g")} <code>train.free_fall_probability</code> starts the garment at its rest shape, 1 to 3 m above the body, with no
pins ({ev('nedo_training/leco/_src/training/pool.py:45-53')}). The default of the code is 0.02. The shipped recipe sets it to 0.
<code>train.cloth_contact_probability</code> can switch self-contact off for an episode; the recipe sets it to 1.</p>
<p>{chip("e")} <code>nedo_cloth_hang</code> (a 0.64 m square, one edge pinned, no collider) and the test
<code>test_hanging_cloth_follows_the_vbd_reference</code> run the weight with no contact.</p>
<p>{chip("m")} No sampler path makes a scene with no body. Hanging cloth, a flag, or cloth that falls on nothing are not training cases.</p>

<h2 id="body">Cloth with body contact</h2>
<p>{chip("t")} The body is the SMPL mesh, moved by the motion. The cloth sees it as contact planes with a cubic penalty:
radius {PHYS['body_contact_radius'] * 1000:.0f} mm, stiffness {PHYS['body_contact_stiffness']:g} N/m at the end of training.</p>
{tiles([
    ("Steps with active body contact", pct(BODY['steps_with_contact']), ""),
    ("Vertices in body contact, median step", pct(BODY['active_frac']['p50']), f"5th to 95th percentile: {pct(BODY['active_frac']['p5'])} to {pct(BODY['active_frac']['p95'])}"),
    ("Total contact force over cloth weight", f"{BODY['force_sum_over_weight']['p50']:.1f}x", f"median step; 95th percentile {BODY['force_sum_over_weight']['p95']:.0f}x"),
    ("Largest force on one vertex", f"{BODY['force_max_N']['p50']:.2f} N", f"median step; 99th percentile {BODY['force_max_N']['p99']:.0f} N"),
])}
<p>The contact force is several times the weight of the cloth in the median step. The cloth is pressed on the body by its own
tension, because the garment is stretched over a random body shape (<a href="deformation.html">Stretching</a>).</p>
<div class="cols">
{chart({"type": "hist", "title": "Share of the vertices in active body contact, per physical step",
        "series": [{"path": "replay.contact.body.active_frac_hist"}], "xLabel": "share of the vertices of the garment", "xScale": 100, "unit": "% of vertices"})}
{chart({"type": "band", "title": "Vertices in body contact against the step index in the episode",
        "subtitle": "Median and the band from the 25th to the 75th percentile", "path": "replay.contact.body.active_by_frame",
        "percent": True, "xLabel": "physical step of the episode", "logX": True, "yMin": 0})}
</div>

<h2 id="self">Cloth self-contact</h2>
<p>{chip("t")} Self-contact uses vertex-triangle and edge-edge pairs of the same garment, radius {PHYS['cloth_contact_radius'] * 1000:.0f} mm, cubic
penalty, stiffness {PHYS['cloth_contact_stiffness']:g} N/m. Pairs closer than {PHYS['topological_filter_rings']} rings on the mesh are ignored. One pair can carry at most
{CLOTH['max_pair_load_N']:.0f} N (stiffness times radius), so self-contact is soft by construction.</p>
{tiles([
    ("Steps with active self-contact", pct(CLOTH['steps_with_contact']), ""),
    ("Vertices in self-contact, median step", pct(CLOTH['active_frac']['p50']), f"5th to 95th percentile: {pct(CLOTH['active_frac']['p5'])} to {pct(CLOTH['active_frac']['p95'])}"),
    ("Largest force on one vertex", f"{CLOTH['force_max_N']['p50']:.2f} N", f"median step; 99th percentile {CLOTH['force_max_N']['p99']:.0f} N"),
    ("Steps where a vertex carries more than one full pair load", pct(CLOTH['steps_force_above_one_pair']), "several pairs press on the same vertex"),
])}
<div class="cols">
{chart({"type": "hist", "title": "Share of the vertices in active self-contact, per physical step",
        "series": [{"path": "replay.contact.cloth.active_frac_hist"}], "xLabel": "share of the vertices of the garment", "xScale": 100, "unit": "% of vertices"})}
{chart({"type": "band", "title": "Vertices in self-contact against the step index in the episode",
        "subtitle": "Median and the band from the 25th to the 75th percentile", "path": "replay.contact.cloth.active_by_frame",
        "percent": True, "xLabel": "physical step of the episode", "logX": True, "yMin": 0})}
</div>
<p>{chip("m")} Each episode has one garment, and every garment is one connected mesh. Contact between two separate cloth pieces
and layered outfits do not occur. {chip("e")} Three of the five benchmark sequences have two layers.</p>
<p>{chip("g")} The DAT step limit, which keeps a step free of new intersections, exists in the code and is an inference
option. Training runs with <code>solver.dat: false</code>.</p>

<h2 id="severity">Contact frequency and severity</h2>
<p>{chip("t")} "Clearance" is the signed distance of a cloth vertex to the body surface. Negative means below the surface. The
contact band starts at {PHYS['body_contact_radius'] * 1000:.0f} mm.</p>
{tiles([
    ("Start states: vertices below the body surface", pct(BODY['vertices_penetrating_start']), f"deeper than 5 mm: {pct(BODY['vertices_deeper_5mm_start'])}"),
    ("After a step: vertices below the surface", pct(BODY['vertices_penetrating_step']), f"deeper than 5 mm: {pct(BODY['vertices_deeper_5mm_step'])}"),
    ("Steps with some vertex below the surface", pct(BODY['steps_with_penetration']), f"with a vertex deeper than 5 mm: {pct(BODY['steps_with_penetration_deeper_5mm'])}"),
    ("Deepest vertex of a step", f"{BODY['clear_min_mm']['p50']:.2f} mm", f"median; 5th percentile {BODY['clear_min_mm']['p5']:.1f} mm; worst {BODY['clear_min_mm']['p0']:.0f} mm"),
])}
<p>The skinned start state passes through the body: in the median episode the deepest vertex starts
{abs(BODY['start_clear_min_mm']['p50']):.1f} mm below the surface, and in 5% of the episodes more than {abs(BODY['start_clear_min_mm']['p5']):.0f} mm.
The first steps of an episode push the cloth out. The network therefore trains often on the recovery from a penetrating state.</p>
{chart({"type": "hist", "title": "Clearance of the cloth vertices to the body", "subtitle": "All vertices, at the start of the episodes and after the measured steps",
        "series": [{"name": "start state of the episodes", "path": "replay.contact.body.clear_start_hist"},
                   {"name": "after a physical step", "path": "replay.contact.body.clear_step_hist"}],
        "xLabel": "signed distance to the body surface [mm]", "xScale": 1000, "unit": "mm", "xMin": -0.02, "xMax": 0.04,
        "markers": [{"x": 0, "label": "body surface", "left": True}, {"x": PHYS['body_contact_radius'], "label": "contact band", "row": 1}]})}
<div class="cols">
{chart({"type": "band", "title": "Share of the vertices below the body surface against the step index",
        "subtitle": "Median and the band from the 25th to the 95th percentile", "path": "replay.contact.body.penetrating_by_frame",
        "percent": True, "xLabel": "physical step of the episode", "logX": True, "yMin": 0, "hiKey": "p95"})}
{chart({"type": "hist", "title": "Contact force on a vertex in body contact", "subtitle": "All vertices with a force above zero",
        "series": [{"path": "replay.contact.body.vertex_force_hist"}], "log": True, "xLabel": "force [N]", "unit": "N", "xMin": 1e-5, "xMax": 100})}
</div>

<h2>By garment</h2>
<p>Medians over the episodes and steps of each garment. "Deepest start" is the median over the episodes of the deepest
vertex at the start. "Deepest, 5th pct" is the 5th percentile over the steps of the deepest vertex after a step.</p>
{table(["Garment", "Episodes", "Steps", "Body contact", "Self-contact", "Start below surface", "Deepest start [mm]", "Deepest, 5th pct [mm]", "Below surface after step"],
       grows, numeric=(1, 2, 3, 4, 5, 6, 7, 8))}
{note(f"The dress starts with {pct(DRESS['start_penetrating_median'])} of its vertices below the body surface in the median episode (deepest vertex "
           f"{abs(DRESS['start_clear_min_median_mm']):.0f} mm). The scarf has the least body contact ({pct(SCARF['body_active_median'])}) and the most self-contact "
           f"({pct(SCARF['cloth_active_median'])}).", "Observed.")}

<h2>What is fixed</h2>
<ul>
<li>{chip("t")} One collider: the SMPL body. One contact radius (2 mm), one stiffness (1000 N/m after the ramp), one law (cubic).</li>
<li>{chip("t")} During the first {TRAIN['contact_ramp_steps']:,} iterations the contact stiffness was lower (from 3.3 N/m). The replay does not cover that phase.</li>
<li>{chip("e")} The benchmark sequences use a body contact radius of 4 to 12 mm and a stiffness of 1000 to 3000 N/m. The Newton examples use
ground, sphere and box colliders with a stiffness of 1e3 to 1e4 N/m.</li>
<li>{chip("m")} Ground planes, primitive shapes, sharp edges and moving rigid bodies are not training colliders.</li>
</ul>
"""
    page("contact.html", "Cloth without and with contact", body,
         "How often the training states have contact, how much of the cloth is in contact, and how deep it goes.")


# ---------------------------------------------------------------------------------------------- materials
def materials():
    mats = R["materials"]
    units = {"density": "kg/m&sup2;", "tri_ke": "N/m", "tri_ka": "N/m", "edge_ke": "N (energy 0.5 edge_ke L angle&sup2;)", "friction_coefficient": "-"}
    meaning = {"density": "Mass per area", "tri_ke": "Membrane shear stiffness (thickness included)", "tri_ka": "Membrane area stiffness (thickness included)",
               "edge_ke": "Bending stiffness of a hinge", "friction_coefficient": "Coulomb friction, body and cloth contact"}
    rows = [[f"<code>{k}</code>", meaning[k], f"{v['range'][0]:g} to {v['range'][1]:g}", units[k], "log-uniform" if v["log_uniform"] else "uniform",
             f"{v['range'][1] / v['range'][0]:,.0f}x", f"{num(v['summary']['p5'])} / {num(v['summary']['p50'])} / {num(v['summary']['p95'])}"] for k, v in mats.items()]
    s = NO["membrane"]["summary"]
    scenes = [e for e in NO["evaluation"] if e.get("S")]
    lowest = min(e["S"] for e in scenes if e["kind"] == "cloth benchmark sequence")
    range_rows = [{"label": e["name"], "value": e["S"], "note": e["kind"]} for e in scenes]
    for factor in (4, 16, 40):
        range_rows.append({"label": f"benchmark sweep x{factor} (softest sequence)", "value": lowest * factor,
                           "note": "membrane stiffness of the softest benchmark sequence, multiplied"})
    range_rows += [{"label": "squishy ball 10 kPa (study, runs)", "value": 16, "note": "S = 16 in the study summary; free-fall distance ratio 0.98"},
                   {"label": "squishy ball 100 kPa (study, fails)", "value": 161, "note": "S = 161 in the study summary; free-fall distance ratio 0.49"}]
    erows = [[f"<code>{e['name']}</code>", e.get("tri_ke"), e.get("tri_ka"), e.get("edge_ke"), e.get("density"),
              f"{e['friction']} / {e['cloth_friction']}" if e.get("friction") is not None else "-",
              f"{e['body_contact_radius'] * 1000:.0f} / {e['body_contact_stiffness']:.0f}" if e.get("body_contact_radius") else "-",
              e.get("iterations", "-"), f"{e['mean_edge'] * 1000:.1f}" if e.get("mean_edge") else "-", f"{e['S']:.1f}" if e.get("S") else "-"]
             for e in NO["evaluation"] if e["kind"].startswith("cloth")]
    body = legend() + f"""
<h2>Sampled material ranges</h2>
<p>{chip("t")} One draw per episode ({ev('nedo_training/leco/_src/training/pool.py:209-215')}, {ev('nedo_training/configs/local_iso_500k.yaml:100-105')}).
The last column is from the {EP['count']:,} episodes of the replay.</p>
{table(["Parameter", "Meaning", "Range", "Unit", "Distribution", "Span", "Drawn: 5th / 50th / 95th pct"], rows)}
<div class="cols">
{chart({"type": "hist", "title": "Membrane stiffness tri_ke [N/m]", "series": [{"path": "replay.materials.tri_ke.histogram"}], "xLabel": "tri_ke [N/m]", "unit": "N/m", "height": 200})}
{chart({"type": "hist", "title": "Area stiffness tri_ka [N/m]", "series": [{"path": "replay.materials.tri_ka.histogram"}], "xLabel": "tri_ka [N/m]", "unit": "N/m", "height": 200})}
{chart({"type": "hist", "title": "Bending stiffness edge_ke (log scale)", "series": [{"path": "replay.materials.edge_ke.histogram"}], "xLabel": "edge_ke", "height": 200})}
{chart({"type": "hist", "title": "Area density [kg/m^2]", "series": [{"path": "replay.materials.density.histogram"}], "xLabel": "density [kg/m^2]", "unit": "kg/m^2", "height": 200})}
</div>
<ul>
<li>The two membrane values are independent draws. Their ratio tri_ka / tri_ke goes from 0.4 to 10.</li>
<li>The membrane law is the Newton cloth model (the same parameters as <code>add_cloth_grid</code>).</li>
<li>The material is constant over the garment and over the episode. There is no spatial variation and no anisotropy.</li>
</ul>

<h2>Damping</h2>
<p>{chip("t")} None. <code>tri_kd</code> and <code>edge_kd</code> are 0 in every episode. The two damping terms of the objective are zero in
all {R['physical_steps']:,} measured steps.</p>
<p>{chip("g")} The code can sample damping: fixed ranges, or damping times (<code>train.damping_time_range</code>). Two more configs use it:
<code>local_iso_damped_500k.yaml</code> (damping times 0.3 to 10 ms; no run found) and <code>local_iso_h3_damped_wide_500k.yaml</code>
(tri_kd 1e-5 to 1, edge_kd 5e-7 to 0.5, membrane 5 to 2500 and 10 to 5000 N/m, bending up to 0.05, all log-uniform, history of 3
iterations). A 500,000-iteration run of the wide config exists in the equivariance workspace
(<code>runs/train/local_iso_h3_damped_wide_500k</code>). It is not the shipped weight. The shipped solver accepts only a history of 1
iteration ({ev('newton_neural/_src/nedo/deformable.py:36')}), so that weight cannot be loaded as it is.</p>

<h2>Normalized stiffness</h2>
<p>The time step and the mesh size change how stiff a material is for the solver. The wide config uses this number to compare
scenes: <b>S = stiffness x h&sup2; / (area density x L&sup2;)</b>, with h the time step and L the mean rest edge length.</p>
{tiles([
    ("S of the membrane, sampled", f"{num(s['p1'])} to {num(s['p99'])}", f"1st to 99th percentile; median {num(s['p50'])}"),
    ("S, extreme corners of the box", f"{num(NO['membrane']['box'][0])} to {num(NO['membrane']['box'][1])}", "softest material on the coarsest mesh to the stiffest on the finest"),
    ("S of bending", f"{num(NO['bending']['summary']['p5'])} to {num(NO['bending']['summary']['p95'])}", "edge_ke h&sup2; / (density L&sup3;), 5th to 95th percentile"),
    ("S of contact", f"{num(NO['contact']['summary']['p5'])} to {num(NO['contact']['summary']['p95'])}", "contact stiffness h&sup2; / vertex mass, 5th to 95th percentile"),
])}
<p>The contact penalty is the stiffest term of the objective: its normalized stiffness is about 100 times that of the membrane.</p>
{chart({"type": "range", "title": "Normalized stiffness S of evaluation scenes against the sampled training range",
        "subtitle": "Shaded: the range of the replay episodes (light: minimum to maximum; dark: 5th to 95th percentile). Tet rows use E h^2 / (density L^2).",
        "rows": range_rows, "xMin": 0.1, "xMax": 1000, "inLow": s["p0"], "inHigh": s["p100"],
        "bands": [{"low": s["p0"], "high": s["p100"], "label": "training", "opacity": 0.10}, {"low": s["p5"], "high": s["p95"], "label": "", "opacity": 0.14}],
        "xLabel": "S (log scale)", "labelWidth": 270})}
{chart({"type": "hist", "title": "Normalized membrane stiffness S of the replay episodes", "series": [{"path": "replay.normalized.membrane.histogram"}],
        "xLabel": "S (log scale)", "height": 210})}
<p>{chip("e")} Materials of the cloth evaluation scenes. Friction is body / cloth; contact is radius [mm] / stiffness [N/m].</p>
{table(["Scene", "tri_ke", "tri_ka", "edge_ke", "Density", "Friction", "Body contact", "Iterations", "Mean edge [mm]", "S"], erows, numeric=(1, 2, 3, 4, 7, 8, 9))}
{note("<code>dlayers_00756</code> (tri_ke 60, tri_ka 100) is outside the sampled box in raw values and at its upper edge in S. The equivariance "
      "report notes that its outcome differs from run to run. The stiffness sweeps (4, 16 and 40 times) leave the range by design. Tet "
      "bodies use another energy; their S only shows the stiffness-to-inertia ratio.", "Observed.")}

<h2>Time step and iterations</h2>
<ul>
<li>{chip("t")} One time step: 1/300 s. {chip("g")} <code>train.timestep_subdivisions</code> takes a list, so several time steps are possible. The recipe lists one.</li>
<li>{chip("t")} 10, 20 or 30 iterations per step, one value per episode. The residual at the end of a step falls with the budget: median RMS force
{R['residual']['by_iterations']['10']['p50']:.3f} N per vertex with 10 iterations, {R['residual']['by_iterations']['20']['p50']:.3f} N with 20,
{R['residual']['by_iterations']['30']['p50']:.3f} N with 30.</li>
<li>{chip("e")} The Newton examples use 1/300 s as well. The glass study used 25 microseconds; the diffsim ball 1/480 s.</li>
</ul>

<h2 id="friction">Friction</h2>
<p>{chip("t")} One coefficient per episode, uniform in {FRIC['coefficient']['range'][0]} to {FRIC['coefficient']['range'][1]}. The same value acts in body
contact and in self-contact (<code>cloth_friction_coefficient</code> is not set). The friction law is smoothed below a slip speed of
{FRIC['smoothing_velocity']} m/s.</p>
{tiles([
    ("Steps where the median contact vertex slides", pct(FRIC['steps_median_at_limit']), "friction force at the Coulomb limit"),
    ("Friction over limit, median contact vertex", f"{FRIC['body_ratio_p50']['p5']:.2f} to 1", "5th percentile to maximum over the steps"),
    ("Largest body friction force on a vertex", f"{FRIC['body_friction_max_N']['p50']:.2f} N", f"median step; 99th percentile {FRIC['body_friction_max_N']['p99']:.0f} N"),
    ("Largest cloth friction force on a vertex", f"{FRIC['cloth_friction_max_N']['p50']:.2f} N", f"median step; 99th percentile {FRIC['cloth_friction_max_N']['p99']:.0f} N"),
])}
{chart({"type": "hist", "title": "Friction coefficient of the replay episodes", "series": [{"path": "replay.materials.friction_coefficient.histogram"}],
        "xLabel": "friction coefficient", "height": 200})}
<p>The cloth moves at a median RMS speed of {ST['speed']['rms']['p50']:.2f} m/s, far above the smoothing speed. Most contacts
therefore slide. Sticking contact, where friction holds the cloth in place, is rare in the training states.</p>
<p>{chip("e")} The benchmark sequences set a cloth friction (0.5 to 0.8) that differs from the body friction (0.3 to 0.8). The grasp example uses
friction 1.0.</p>
<p>{chip("m")} No training case tests the stick limit: cloth at rest on a slope, or cloth held between two surfaces.</p>
"""
    page("materials.html", "Stiffness, damping, friction", body, "The material ranges of the recipe, with units, and how the evaluation scenes sit against them.")


# ---------------------------------------------------------------------------------------------- deformation
def deformation():
    grows = [[f"<code>{esc(g['garment'])}</code>", f"{g['start_ratio_p99_median']:.2f}", f"{g['start_ratio_max_median']:.1f}", pct(g["start_frac_gt_1p1_median"]),
              f"{g['ratio_p99_median']:.2f}", g["bad_edge_resets"]] for g in R["garments"]]
    s0, s1 = ST["start"], ST["step"]
    body = legend() + f"""
<p>"Edge ratio" is the current length of a mesh edge over its rest length. 1 is unstretched. All values are from the replay.</p>
<h2>The start state</h2>
<p>{chip("t")} An episode starts from the garment skinned to the body. The skinning moves each cloth vertex with the skeleton and the
shape of the body. It does not keep edge lengths. The body shape is random and often extreme, so the start state is stretched in
some areas and compressed in others.</p>
{tiles([
    ("Edges stretched above 1.1 at the start", pct(s0['edges_gt_1p1']), f"above 1.5: {pct(s0['edges_gt_1p5'])}; above 2: {pct(s0['edges_gt_2'])}"),
    ("Edges compressed below 0.9 at the start", pct(s0['edges_lt_0p9']), f"below 0.5: {pct(s0['edges_lt_0p5'])}"),
    ("99th percentile edge ratio of a start state", f"{s0['episode_p99']['p50']:.2f}", f"median episode; 95th percentile {s0['episode_p99']['p95']:.2f}"),
    ("Largest edge ratio of a start state", f"{s0['episode_max']['p50']:.1f}", f"median episode; 95th percentile {s0['episode_max']['p95']:.0f}"),
])}
{chart({"type": "hist", "title": "Edge ratio of all edges", "subtitle": "At the start of the episodes and after the measured physical steps",
        "series": [{"name": "start state of the episodes", "path": "replay.stretch.start_hist"}, {"name": "after a physical step", "path": "replay.stretch.step_hist"}],
        "log": True, "xLabel": "edge length / rest length (log scale)", "xMin": 0.5, "xMax": 3,
        "markers": [{"x": 1.0, "label": "rest length"}]})}

<h2>During the episode</h2>
{tiles([
    ("Edges stretched above 1.1 after a step", pct(s1['edges_gt_1p1']), f"above 1.5: {pct(s1['edges_gt_1p5'])}; above 2: {pct(s1['edges_gt_2'])}"),
    ("Steps with a 99th percentile above 1.5", pct(s1['steps_with_p99_gt_1p5']), "heavy stretch over a visible area"),
    ("Steps with some edge above 4", pct(s1['steps_with_any_edge_gt_4']), f"the guard needs {pct(TRAIN['max_bad_edge_fraction'])} of the edges above {TRAIN['max_edge_ratio']:g}"),
    ("Steps near rest length", pct(R['overlap']['single']['near rest length: 99th percentile edge ratio below 1.05']), "99th percentile below 1.05"),
])}
<p>The stretch does not relax inside an episode. The 99th percentile edge ratio stays near {ST['p99_by_frame'][0]['p50']:.2f} from the
first step to step 128. The cause is the fit, not the transient: the garment is too small for many of the random bodies, so it
stays under tension. Compression goes away fast: {pct(s0['edges_lt_0p9'])} of the edges are below 0.9 at the start and {pct(s1['edges_lt_0p9'])} after a step.</p>
<div class="cols">
{chart({"type": "band", "title": "99th percentile edge ratio against the step index in the episode",
        "subtitle": "Median and the band from the 25th to the 75th percentile", "path": "replay.stretch.p99_by_frame",
        "xLabel": "physical step of the episode", "logX": True, "yMin": 1.0, "reference": 1.0, "referenceLabel": "rest length"})}
{chart({"type": "band", "title": "Share of the edges above 1.1 against the step index",
        "subtitle": "Median and the band from the 25th to the 75th percentile", "path": "replay.stretch.frac_gt_1p1_by_frame",
        "percent": True, "xLabel": "physical step of the episode", "logX": True, "yMin": 0})}
</div>

<h2>Speed</h2>
<p>{chip("t")} The cloth starts at zero velocity on a moving body and in a state far from equilibrium. It accelerates at once.</p>
{tiles([
    ("RMS cloth speed of a step", f"{ST['speed']['rms']['p50']:.2f} m/s", f"median; 5th to 95th percentile {ST['speed']['rms']['p5']:.2f} to {ST['speed']['rms']['p95']:.1f} m/s"),
    ("Fastest cloth vertex of a step", f"{ST['speed']['max']['p50']:.1f} m/s", f"median; 99th percentile {ST['speed']['max']['p99']:.0f} m/s"),
    ("Fastest body vertex of a step", f"{ST['speed']['body_max']['p50']:.1f} m/s", f"median; 99th percentile {ST['speed']['body_max']['p99']:.1f} m/s"),
    ("Steps with an RMS speed below 0.1 m/s", pct(R['overlap']['single']['slow cloth: RMS speed below 0.1 m/s']), "slow or resting cloth"),
])}
<div class="cols">
{chart({"type": "band", "title": "RMS cloth speed against the step index in the episode", "subtitle": "Median and the band from the 25th to the 75th percentile",
        "path": "replay.stretch.speed_rms_by_frame", "xLabel": "physical step of the episode", "logX": True, "yMin": 0, "yLabel": "m/s"})}
{chart({"type": "hist", "title": "Speed of the cloth vertices", "subtitle": "All vertices, all measured steps",
        "series": [{"path": "replay.stretch.speed.hist"}], "log": True, "xLabel": "speed [m/s] (log scale)", "unit": "m/s", "xMin": 0.01, "xMax": 30})}
</div>

<h2>The guard</h2>
<p>{chip("t")} The guard replaces an episode when more than {pct(TRAIN['max_bad_edge_fraction'])} of its edges are longer than {TRAIN['max_edge_ratio']:g} times the rest
length after a step. In the replay it acted {ST['guard']['bad_edge_resets']} time in {EP['finished']:,} finished episodes, and no step was non-finite. With
the final weight the guard is almost never needed. The run log does not say why an episode was replaced, so the count during the
training itself is unknown.</p>

<h2>By garment</h2>
{table(["Garment", "Start: 99th pct edge ratio", "Start: largest edge ratio", "Start: edges above 1.1", "After a step: 99th pct", "Guard replacements"],
       grows, numeric=(1, 2, 3, 4, 5))}
{note(f"<code>ccraft/cindy_020::bottom_skirt</code> has a median largest start edge ratio of {SKIRT['start_ratio_max_median']:.0f}. A few edges of this "
           "template are stretched far by the skinning. The bottoms (<code>shorts</code>, the two pants) also start with single edges stretched 4 to 6 times.", "Observed.")}

<h2>What does not occur</h2>
<ul>
<li>{chip("m")} <b>Rest.</b> No episode starts from a relaxed drape and none runs long enough to settle. The longest episode is 0.43 s.</li>
<li>{chip("g")} <b>Static body episodes</b> (the body holds still for 3 to 5 s) exist in the code (<code>train.static_body_slots</code>,
<code>static_body_probability</code>). The recipe sets both to 0.</li>
<li>{chip("m")} <b>Sustained external load.</b> No pull, twist, wring or hang under weight. The stretch comes only from the fit of the garment.</li>
<li>{chip("e")} The tet recovery study starts from stretch factors of 1.5 to 10. The tearing study reports edge stretch of 7 to 20 times with tearing off.</li>
</ul>
"""
    page("deformation.html", "Stretching and heavy deformation", body,
         "How far the training states are from the rest shape, at the start and during an episode.")


# ---------------------------------------------------------------------------------------------- other
def other():
    body = legend() + f"""
<p>None of the four categories on this page is in the training set of the shipped weight. The page records what exists instead:
evaluation scenes, code, assets, and training runs of other networks.</p>

<h2 id="volumetric">Volumetric (tet) bodies</h2>
<p>{chip("t")} None. The objective of the training has no volume term ({ev('nedo_training/leco/_src/solver/energy.py:13')}). Every training mesh is a triangle mesh.</p>
<p>{chip("e")} The shipped solver accepts tet meshes: it builds the graph from tet edges and adds the tet force
({ev('newton_neural/_src/nedo/deformable.py:69')}, {ev('newton_neural/_src/solvers/solver_nedo.py:711')}). Three examples in this repository run the
cloth-trained weight on tets:</p>
{table(["Example", "Body", "Young's modulus [Pa]", "Density [kg/m&sup3;]", "Cell [mm]", "Contact"], [
    ["<code>nedo_tet_drop</code>", "two blocks of 343 particles", "3e4 and 6e5", "600", "25", "ground, stiffness 1e4 N/m, friction 0.6"],
    ["<code>nedo_box_on_soft</code>", "block of 10 x 10 x 4 cells under a rigid box", "5e4", "400", "20", "ground and box, stiffness 1e4 N/m, friction 0.6"],
    ["<code>nedo_grasp</code>", "cube of 216 particles", "1.5e5", "300", "20", "gripper and ground, friction 1.0"],
])}
<p>{chip("e")} Studies in other workspaces ran a cloth-trained weight on tet bodies: squishy ball, tet recovery, glass shatter, diffsim ball.
Their results are on the <a href="evaluation.html#failures">evaluation page</a>.</p>
<p>{chip("g")} A network trained on tet bodies exists in another workspace: <code>leco-tensorcore-inference/runs/tet_net</code>, 500,000 iterations.
Its sampler: gaia tet meshes scaled to 0.2 to 0.6 m; Young's modulus 3e4 to 3e6 Pa (log-uniform); Poisson's ratio 0.2 to 0.45; density 500 to
2000 kg/m&sup3;; half of the episodes with bands of two materials; scenarios pin (40%), drop (30%), moving pinned region (30%); ground penalty only,
no self-contact. It is not in this repository and it is not shipped. {len(A['other_assets']['tet_meshes'])} tet meshes are on disk in
<code>datasets/gaia-tet-meshes</code>.</p>
<p>{chip("m")} No tet training code or config is in this branch. No tet case has a self-contact or a body-contact training signal.</p>

<h2 id="stitching">Stitching</h2>
<p>{chip("t")} None. The sampler builds no seam, and the training objective has no seam term. No file under
<code>nedo_training/leco/_src/training</code> or <code>data/garments.py</code> refers to sewing.</p>
<p>{chip("g")} An inference path exists: <code>SewingEnergy</code> adds seam springs and soft attachments to the objective
({ev('nedo_training/leco/_src/solver/sewing.py:40')}), and the validation loader places the panels of a sewn garment
({ev('nedo_training/leco/_src/data/validation.py:9')}). The shipped solver has a spring force ({ev('newton_neural/_src/solvers/solver_nedo.py:719')}).</p>
<p>{chip("e")} The five benchmark sequences on this machine have <b>no stitches</b>: their geometry files have no <code>stitch_indices</code>. Their
configs set <code>sewing_stiffness: 1000</code>, which acts on nothing. They carry 4 or 8 soft attachments, and the configs set the attachment
stiffness to 0. The only local study with a seam is the trash bag (drawstring closure through <code>SewingEnergy</code>).</p>
<p>{chip("m")} Stitched example data (the CIPC cases, the stitched demos of the public NeDO release) is not on this machine.</p>

<h2 id="plasticity">Plasticity, fracture and tearing</h2>
<p>{chip("t")} None. {chip("m")} This repository has no plasticity code: a search for "plastic" in <code>nedo_training</code> and
<code>newton_neural</code> finds nothing.</p>
<p>{chip("e")} Three studies in other workspaces ran the cloth-trained weight with extra physics at inference time: can crush (shell plasticity),
cloth tearing (fracture along mesh edges), glass shatter (fracture along tet faces). None trained a network.</p>
<p>{chip("g")} A different network was trained as the stress solver of an MPM simulation with elastic and plastic materials
(<code>leco-mpm/runs/mpm_c</code>, 120,000 iterations). It is another model with another unknown. It is not a deformable-mesh weight.</p>

<h2 id="manipulation">Manipulation</h2>
<p>{chip("t")} None. No hand, gripper or tool touches the cloth. The only prescribed motion of cloth vertices is the pin: vertices with
node type 3 follow the body skeleton. Pin counts per template: {", ".join(sorted({str(g['pinned']) for g in A['garments']}, key=int))}.</p>
<p>{chip("g")} An episode takes pin targets and external forces per vertex ({ev('nedo_training/leco/_src/sim/control.py')}). A sampler could
use them for grasp points. The shipped recipe does not.</p>
<p>{chip("e")} <code>nedo_grasp</code>: a driven gripper closes on a soft tet cube and lifts it. Trash-bag study: humanoid hands grab and carry a
bag. Cable-hand study: a tendon-driven hand grasps a foam ball. All run trained weights without retraining.</p>
<p>{chip("m")} Cloth held by friction between fingers, cloth pulled at a grasp point, and cloth dragged over a surface are not training cases.</p>
"""
    page("other.html", "Volumetric, stitching, plasticity, manipulation", body,
         "Four categories with no training data in the shipped recipe, and what exists around them.")


# ---------------------------------------------------------------------------------------------- evaluation
def evaluation():
    body = legend() + f"""
<p>This page lists what the trained weights were run on, and what those runs showed. The sources are other workspaces and their
written summaries, read on 2026-12-12 without change. Paths are relative to <code>/home/horde/Code/Graphics/study</code> (S) and
<code>/home/horde/Code/AI-Docs/AI-Logs/Newton/tasks</code> (L). I checked a sample of these entries against the files; the rest is as the
summaries state it.</p>

<h2>Evaluation scenes of the cloth weight</h2>
<p>{chip("e")} Five benchmark sequences: prescribed body motion, garment and start state under <code>S/datasets/examples-data</code>. They are the main
evaluation set of the equivariance study. Materials are on the <a href="materials.html">materials page</a>.</p>
{table(["Sequence", "Garments", "Vertices", "Duration [s]", "In training?"], [
    [f"<code>{v['name']}</code>", ", ".join(v["component_names"]), f"{v['vertices']:,}", f"{v['duration_s']:.1f}",
     "No. Read only by the validation loader."] for v in A["other_assets"]["validation_cases"]], numeric=(2, 3))}
<ul>
<li>Variants on the same sequences: membrane stiffness times 4, 16 and 40; damping times 1, 3.3 and 10 ms; unit changes; repeats.</li>
<li>Results: <code>S/leco-equivariant/runs/benchmark/</code> and <code>L/leco-equivariant/report-2026-11-17.md</code>.</li>
</ul>
{note("These sequences are not a declared held-out set. The motions 05_06, 05_08 and 05_16 are not among the 55 training motions, but 05_20 "
      "(same motion-capture subject) is. Nobody compared the benchmark garments with the 15 training templates mesh by mesh. The report "
      "itself says that the choice of the five sequences is an assumption of its author.", "Held-out status.")}
<p>{chip("e")} Newton examples in this repository (<code>newton_neural/examples/</code>): <code>nedo_cloth_hang</code>, <code>nedo_cloth_sphere</code>,
<code>nedo_cloth_on_boxes</code>, <code>nedo_tet_drop</code>, <code>nedo_box_on_soft</code>, <code>nedo_grasp</code>. The cloth examples use the material at the
centre of the training box (tri_ke 10, tri_ka 20, edge_ke 0.001, density 0.2) on a regular grid.</p>

<h2>Which networks were trained on what</h2>
{table(["Capability", "Trained?", "Where"], [
    ["Cloth on a moving body (this recipe and variants)", "Yes. 17 runs, all with the same garments and motions and <code>split: all</code>.", "<code>S/leco-equivariant/runs/train/</code>"],
    ["Cloth, wide stiffness and damping", "Yes, one run of 500,000 iterations. Not shipped.", "<code>S/leco-equivariant/runs/train/local_iso_h3_damped_wide_500k</code>"],
    ["Tet bodies", "Yes, a separate network of 500,000 iterations. Not shipped.", "<code>S/leco-tensorcore-inference/runs/tet_net</code>"],
    ["MPM stress solver (elastic, plastic)", "Yes, a different model.", "<code>S/leco-mpm/runs/mpm_c</code>"],
    ["Stitching", "No.", "-"], ["Shell plasticity, fracture, tearing", "No.", "-"], ["Manipulation of deformables", "No.", "-"],
])}

<h2 id="failures">Known failures and limits</h2>
<p>{chip("e")} From the written summaries of the studies. Each line is one study run with a cloth-trained weight, unless stated.</p>
{table(["Study", "Category", "Finding", "Source"], [
    ["Squishy ball", "Volumetric, contact", "Runs at 10 kPa, fails at 100 kPa. The study names the limit: the ratio of elastic stiffness to inertia, S = E h&sup2; / (density L&sup2;). At S = 161 the ball falls only 0.49 of the free-fall distance.", "<code>L/leco-squishy-ball/summary.md</code>"],
    ["Tet recovery", "Volumetric, heavy stretch", "From a random start the solver fails in every run. It recovers a stretch of up to 3 times (armadillo) and 2 times (teapot). At rest the body drifts and the step scale goes to zero.", "<code>L/leco-tet-recovery/summary.md</code>"],
    ["Trash bag", "Stiffness, stitching, manipulation", "The bag membrane is 800 times stiffer than the training range. With the trained contact stiffness of 1000 N/m the ribbon tears away at the handles; 20,000 N/m or more is needed.", "<code>L/leco-trash-bag/report-2026-11-19.md</code>"],
    ["Trash bag, H1 carry", "Manipulation", "The carry fails: the bag is flung up after 17 to 19 s.", "<code>L/leco-trash-bag/report-2026-11-20-h1.md</code>"],
    ["Cloth tearing", "Fracture, heavy stretch", "All runs complete. With tearing off, edges stretch 7 to 20 times and the pull scene stops.", "<code>L/leco-cloth-tearing/summary.md</code>"],
    ["Can crush", "Plasticity, stiffness", "One of two plastic runs failed. With the trained start step scale of 1e-4 m the can collapses in the first frames. Not converged.", "<code>L/vbd-can-crush/summary.md</code>"],
    ["Glass shatter", "Volumetric, fracture", "Real glass does not move at 1/300 s (S = 4e7). The material used is 175 times softer. Up to 7.7% of the boundary edges pass through each other.", "<code>L/leco-glass-shatter/summary.md</code>"],
    ["Diffsim ball", "Volumetric", "The float32 step scale collapses in 3 of 5 runs at 10 kPa and in 4 of 5 at 100 kPa.", "<code>L/leco-diffsim-ball/summary.md</code>"],
    ["Cable hand", "Manipulation, friction", "23 demos: 7 replicated, 8 partly, 8 not yet. No-slip friction drives fail.", "<code>L/leco-cable-hand/summary.md</code>"],
    ["Equivariance benchmark", "Cloth, stiffness", "<code>dlayers_00756</code>: the outcome is random (no pinch in 7 of 24 runs). At membrane times 4 the shipped weight destroys the garments on this sequence. At times 40 the solve is not converged in 53 to 100% of the steps.", "<code>L/leco-equivariant/report-2026-11-17.md</code>"],
    ["Local-frame review", "Cloth, small meshes, rest", "The frame fit loses rotation on small meshes (1 mm edges). An idle history overflows the step scale after a few fully pinned steps.", "<code>S/leco-local-frame-review-astra/review.md</code>"],
    ["Why it works", "Stiffness", "Slow above a condition number of about 1,000 (stiff material, stiff joints). The step scale is an unbounded integrator: it runs away or dies.", "<code>L/leco-why-it-works/summary.md</code>"],
])}
<p>The failures group around four things that the training set does not contain: stiffness above the sampled range, rest states,
energies other than the cloth membrane and bending, and contact stiffness other than 1000 N/m.</p>

<h2 id="generator">Generator capability near this work</h2>
<p>{chip("g")} A pilot data generator exists in <code>S/nedo-generator-pilot-work</code> (not a git repository; part of the commercial-data study). It
replaces the three inputs of the recipe: motion from a motion model (MotionBricks on SOMA), bodies from the Anny identity model,
garments cut from the body surface or made with GarmentCode sewing patterns. State on 2026-12-12, as its own files report it:</p>
<ul>
<li>Motion set v1: 168 clips, 1,639 s, 32 bodies. Rollouts with a public checkpoint: 130 clean, 10 marginal, 28 failed. Most failures: a
skirt pinched between the thighs of a heavy body.</li>
<li>Motion set v2: 260 clips, 2,191 s, 40 bodies. The rollouts stopped when the disk was full.</li>
<li>The v1 set covers 57% of the joint-angle cells that the 55 training motions cover.</li>
<li>GarmentCode drapes did not reach acceptable quality; the body-surface garments are the default of the pilot.</li>
<li>The pilot samples no material. It ran inference only. It has no adapter to the training loader.</li>
</ul>
<p>None of this data was used to train the shipped weight.</p>
"""
    page("evaluation.html", "Evaluation-only scenes and known failures", body,
         "What the trained weights were run on outside their training distribution, and what was written down about the results.")


# ---------------------------------------------------------------------------------------------- method
def method():
    c, w = A["config_check"], A["weight_check"]
    diffs = [d for d in c["differences"] if not d["key"].startswith("data.")]
    body = f"""
<h2>Sources</h2>
{table(["Source", "What it gives", "Where"], [
    ["Recipe", "Config values and the sampling code", "<code>nedo_training/configs/local_iso_500k.yaml</code>, <code>nedo_training/leco/_src/</code> (this branch)"],
    ["Assets", "Garment templates, motion caches, body model", f"<code>{esc(A['datasets_root'])}</code>"],
    ["Training run", "Weights, stored config, training log", f"<code>{esc(c['path'].rsplit('/', 1)[0])}</code> (read only)"],
    ["Replay", "Distributions of episodes, contact, stretch, friction", "<code>nedo_training/data_review/measure_replay.py</code>"],
    ["Other workspaces", "Evaluation scenes, failure notes, other trained networks", "read only; listed on the evaluation page"],
])}

<h2 id="checks">Checks</h2>
<ul>
<li><b>The packaged weight is the run weight.</b> <code>nedo_deformable.pt</code> has {w['packaged_tensors']} tensors.
{w['tensors_with_equal_values']} of {w['tensors_with_same_name_and_shape']} are bit-equal to <code>weights_500000.pt</code> of the run.</li>
<li><b>The config of this branch is the config of the run.</b> The config stored in the run weight differs from the YAML of this branch only in
the five data paths and in {len(diffs)} keys that the run file does not have: {", ".join(f"<code>{d['key']}</code>" for d in diffs)}. Their defaults keep the
old behaviour. I checked the material sampling in the code of the training date (commit 0861874 of the equivariance workspace): bending
log-uniform, the other four uniform, as now.</li>
<li><b>The sampling code is unchanged.</b> The package in this branch differs from the equivariance workspace in two network files only
(<code>nn/features.py</code>, <code>nn/network.py</code>). The data, pool, solver and energy files are identical.</li>
<li><b>The run finished.</b> The log ends at iteration {c['log']['last']['step']:,} with contact scale {c['log']['last']['contact_scale']}, {c['log']['last']['resets']:,} episode replacements,
{c['log']['seconds'] / 3600:.2f} h.</li>
</ul>

<h2>The replay</h2>
<p>The training stores no states, so the distributions had to be measured again. The replay runs the real loop: the real
<code>EpisodePool</code> and <code>TrainingBatch</code>, with the shipped weight loaded and no optimizer step. It uses the schedule values of
iteration 500,000: contact scale 1, horizons 4 to 128. It measures each episode at its start and each physical step at its end.</p>
<ul>
<li>Size: {R['meta']['iterations']:,} loop iterations, {EP['count']:,} episodes, {R['physical_steps']:,} physical steps, {EP['seconds_simulated']:.0f} s of simulated time, seed {R['meta']['seed']}.</li>
<li>Per step: the objective terms and the per-vertex force of each term at the accepted end state; a new signed-distance query to the body;
edge ratios; speeds.</li>
<li>The 500,000 training iterations made about 12 times as many physical steps as the replay (estimate from the rate of the replay; the early
phase had shorter episodes, so the true number is higher).</li>
</ul>
{note("The replay shows the states that the <b>final</b> weight visits. During training the weight was worse, the contact was softer for the "
      "first 100,000 iterations, and the horizons were shorter for the first 35,000. The start states and the sampled values do not depend "
      "on the weight. The end-of-step values (contact share, stretch after a step, speed) do.", "Limit of the replay.")}

<h2>Unknown or not verified</h2>
<ul>
<li>{chip("m")} Why episodes were replaced during the training run (guard, non-finite value, or horizon). The log has only the total.</li>
<li>{chip("m")} The distribution of the first 100,000 iterations (soft contact, short horizons). It can be replayed with an early weight; I did not do it.</li>
<li>{chip("m")} Whether the benchmark garments and motions are disjoint from the training set (<a href="evaluation.html">evaluation page</a>).</li>
<li>{chip("m")} The motion count: 55 files on disk and in the manifest; the README of the public release says 56.</li>
<li>{chip("m")} Whether the public release weights were trained with exactly this recipe. This review covers the weight in this repository.</li>
<li>{chip("m")} <code>nedo_training/README.md</code> names files that are not in this branch (<code>config.yaml</code>, <code>environment.yml</code>,
<code>examples/</code>, <code>benchmarks/</code>, <code>tests/</code>).</li>
</ul>

<h2>Reproduce</h2>
<pre>cd nedo_training/data_review
PY=/home/horde/Code/Graphics/study/leco-equivariant/.venv/bin/python   # an environment with torch, warp, smplx
export PYTHONPATH=..                                                  # the leco package of this branch
$PY measure_assets.py                                                 # CPU, about 1 minute
CUDA_VISIBLE_DEVICES=0 $PY measure_replay.py --iterations 40000       # one GPU, about 7 minutes
$PY aggregate.py
CUDA_VISIBLE_DEVICES=0 $PY render_examples.py
CUDA_VISIBLE_DEVICES=0 $PY capture_animations.py                      # one GPU; records the rollouts for the videos
CUDA_VISIBLE_DEVICES=0 $PY render_animations.py                       # needs ffmpeg with libx264 (NEDO_FFMPEG)
$PY measure_transient.py                                              # stretch and speed against the step index
$PY build_site.py
python3 serve.py                                                      # http://127.0.0.1:8765/, with byte ranges for the videos</pre>
<p>The raw replay output is in <code>nedo_training/data_review/raw/</code> (not tracked: <code>*.npz</code> is ignored by git).</p>
"""
    page("method.html", "Method, checks and unknowns", body, "Where each number comes from, what was verified, and what is still unknown.")


# ---------------------------------------------------------------------------------------------- proposals
def proposals():
    s = NO["membrane"]["summary"]
    body = f"""
<div class="proposal"><b>Everything on this page is a proposal.</b> Nothing here was measured as a property of the current training set, and
nothing was changed. No dataset, config or training run was touched. The numbers are starting points for the discussion with Anka; each one
needs her decision.</div>

<h2>How to judge coverage: three kinds of criteria</h2>
<ol>
<li><b>Distribution criteria.</b> A property of the sampled training states, measured by the same replay as this review. Example: "at least 10% of
the physical steps have no contact". They are cheap, and they can gate a recipe before any training.</li>
<li><b>Outcome criteria.</b> A property of a rollout of the trained weight on a fixed evaluation scene. The training has no ground truth, so the
reference is a converged solve of the same objective (many VBD or Newton iterations from the same state).</li>
<li><b>Regression cases.</b> A known failure, turned into a fixed scene with a pass or fail rule.</li>
</ol>
<p>Proposed outcome metrics, the same for every category:</p>
{table(["Metric", "Definition", "Why"], [
    ["Unconverged-step share", "Share of the physical steps where the residual force RMS after the iteration budget is more than 10 times the residual of the converged reference solve", "The equivariance report already uses this idea (53 to 100% at membrane times 40)"],
    ["Objective gap", "(objective after the budget - objective of the reference) / |objective of the reference|, median and 95th percentile", "Direct measure of what the network is trained to do"],
    ["Trajectory error", "RMS vertex distance to a VBD reference rollout after a fixed time, in units of the mean edge length", "Catches drift that a per-step metric hides"],
    ["Stability", "Share of the rollouts with a non-finite value or with more than 5% of the edges above 4 times the rest length", "The guard of the training, used as a test"],
    ["Penetration", "Share of the vertices below the collider surface, and deeper than half the contact radius", "Measured in this review for the training states"],
    ["Rest drift", "RMS speed after the scene should be at rest", "No rest state is in the current data"],
    ["Repeatability", "Spread of the outcome over 10 runs of the same scene", "<code>dlayers_00756</code> is random today"],
])}

<h2>Held-out splits</h2>
{table(["Axis", "Proposal", "State today"], [
    ["Motion", "Use the split that the loader already has: <code>data.split: train</code> for training (44 motions), <code>validation</code> (5) and <code>test</code> (6) for evaluation. Check that no motion-capture subject is on both sides; today the split is by trial name.", "<code>split: all</code>"],
    ["Garment", "Hold out 3 of the 15 templates, one per type: a top, a bottom and a long garment (for example <code>longsleeve</code>, <code>ccraft/aaron_022::bottom_pants</code>, <code>dress</code>).", "All 15 in training"],
    ["Body shape", "Train on shape vectors inside a radius; test on a shell outside it. Also test the mean body, which the uniform box almost never draws.", "Uniform box, no hold-out"],
    ["Material", "Hold out interior cells of the material box (interpolation) and a band outside each bound (extrapolation, for example a factor of 2 in S).", "No hold-out"],
    ["Scene type", "Declare the five benchmark sequences and the Newton examples as the held-out scene set. Verify once that their garments and motions are not in training.", "Used for evaluation, never declared or verified"],
    ["Seed", "Fix 10 seeds per evaluation scene and report the spread.", "1 to 24 runs, not uniform"],
])}

<h2>Per category</h2>
{table(["Category", "Gap today (observed)", "Proposed distribution criterion", "Proposed outcome criterion", "Regression cases"], [
    ["Cloth without contact", f"No contact-free scene. {pct(CO['no_contact_steps'])} of the steps have no contact.",
     "At least 10% of the episodes have no collider: hanging with pins, free fall, cloth moved by its pins.",
     "Hanging cloth against VBD: trajectory error below 1 mean edge length after 5 s. Rest drift below 1 mm/s after 5 s.",
     "<code>nedo_cloth_hang</code>; fully pinned cloth for 100 steps (step-scale overflow in the local-frame review)."],
    ["Cloth with contact", "One collider (SMPL body), one radius (2 mm), one stiffness (1000 N/m).",
     "Colliders other than a body in at least 20% of the episodes (plane, sphere, box, capsule, a sharp edge). Contact radius 2 to 12 mm and contact stiffness 1e3 to 5e4 N/m sampled. Two cloth pieces in at least 10%.",
     "On the five held-out sequences: unconverged-step share below 5%; vertices deeper than half the radius below 0.1%.",
     "<code>dlayers_00756</code> pinch (random today); the skirt pinched between thighs from the generator pilot (28 of 168 rollouts failed)."],
    ["Volumetric", "No tet in training. A separate tet network exists.",
     "Decision first: one weight for cloth and tets, or two. If one: tets in a fixed share of the episodes, S from 1 to 200, with ground and self-contact.",
     "Free-fall distance within 5% of the reference (0.49 today at S = 161). Stretch recovery from 2 and 3 times without the guard.",
     "Squishy ball at 100 kPa; tet recovery from a random start; <code>nedo_tet_drop</code> stiff block; <code>nedo_grasp</code>."],
    ["Stitching and plasticity", "No seam and no plastic term in training. No stitched data on this machine.",
     "Stitching: seams active in at least 20% of the episodes, on garments made of panels. Plasticity: decide if it is in scope at all.",
     "Seam gap: 99th percentile below 1 mm after a drape of 2 s. If plasticity is in scope: final height of the crushed can within 5% of a VBD reference.",
     "Trash-bag drawstring; a two-panel sewn tube; the can crush at the 417 microsecond step."],
    ["Friction and manipulation", f"Sliding in {pct(FRIC['steps_median_at_limit'])} of the steps. One coefficient for body and cloth. No grasp.",
     "At least 20% of the contact steps with the median contact vertex below the Coulomb limit (sticking). Separate body and cloth coefficients. Pin or grasp-driven cloth in at least 10% of the episodes.",
     "Slope test: the cloth slides if and only if tan(angle) is above the coefficient, within 10%. Grasp-lift success in 9 of 10 seeds.",
     "Trash-bag handle pull at the trained contact stiffness; H1 carry; cable-hand no-slip drive."],
    ["Stiffness and damping", f"S from {num(s['p1'])} to {num(s['p99'])}. No damping. One time step.",
     "S log-uniform over a range that contains every evaluation scene with a margin of 2 (about 0.1 to 500 for cloth). Damping time sampled. Two or three time steps.",
     "Stiffness sweep on the held-out sequences (1, 4, 16, 40 times): unconverged-step share below 5% for every S inside the trained range.",
     "<code>dlayers_00756</code> at membrane times 4 (destroys the garments today); the sweep at times 40."],
    ["Stretching and heavy deformation", f"Start states are stretched ({pct(ST['start']['edges_gt_1p1'])} of the edges above 1.1). Rest states: {pct(R['overlap']['single']['near rest length: 99th percentile edge ratio below 1.05'])} of the steps.",
     "At least 20% of the steps near rest length (99th percentile below 1.05). At least 5% above 1.5 from a designed load, not from the skinning. Episodes of 2 s or more in a fixed share.",
     "Recovery from a uniform stretch of 2 and 3 times to within 2% of the rest length. Rest drift below 1 mm/s.",
     f"Tet recovery (2 to 3 times today); tearing scene with tearing off (7 to 20 times); the skirt template with a start edge ratio of {SKIRT['start_ratio_max_median']:.0f}."],
    ["Contact frequency and severity", f"Body contact in {pct(BODY['steps_with_contact'])} of the steps. Start states penetrate ({pct(BODY['vertices_penetrating_start'])} of the vertices).",
     "A stated target histogram for the share of vertices in contact: at least 10% of the steps with none, at least 10% above 30%. Start states with no vertex deeper than the contact radius, or a stated share of penetrating starts as its own recovery case.",
     "Recovery: from a start with 5% of the vertices below the surface to below 0.1% within 10 steps.",
     f"Dress start state ({pct(DRESS['start_penetrating_median'])} below the surface, {abs(DRESS['start_clear_min_median_mm']):.0f} mm deep in the median episode)."],
], cls="matrix")}

<h2>Questions for Anka</h2>
<ol>
<li><b>Scope.</b> Is the target one deformable weight for cloth, tets and stitched garments, or one weight per family? This decides most of the volumetric and stitching rows.</li>
<li><b>Start states.</b> Are the stretched and penetrating skinned starts wanted (they teach recovery), or are they an accident of the recipe? The rest-state and severity criteria depend on it.</li>
<li><b>Data source.</b> The commercial-data study says the current body, motions and garments need replacement. Should the criteria be written for the current assets, for the generator pilot, or for both?</li>
<li><b>Solver constraint.</b> The shipped solver loads only a history of 1 iteration. The existing wide-range run uses 3. Is a solver change in scope, or must a wider recipe keep the history at 1?</li>
<li><b>Reference solver.</b> Is a converged VBD solve of the same objective acceptable as the reference for the outcome metrics?</li>
<li><b>Thresholds.</b> The percentages above are first guesses. Which of them matter enough to gate a training run?</li>
</ol>
"""
    page("proposals.html", "Proposals for discussion", body,
         "Draft criteria, held-out splits and regression cases for each category. Separate from the observed data. Waiting for Anka's input.")


# ---------------------------------------------------------------------------------------------- data set v2
def v2():
    """The new data set, for review: videos of every category and the numbers of the baseline weight."""
    runs = {name: json.loads((DATA / f"v2_{name}.json").read_text())["episodes"] for name in ("body", "unit", "old")
            if (DATA / f"v2_{name}.json").exists()}
    unit, body_run, old = runs.get("unit", []), runs.get("body", []), runs.get("old", [])
    summary = json.loads((DATA / "v2_summary.json").read_text())

    def pick(entries, count, key):
        """A varied choice: one entry of each kind first, then the rest in order."""
        seen, first, rest = set(), [], []
        for entry in sorted(entries, key=lambda e: e["end"] != "completed"):   # finished episodes first
            if "video" not in entry or entry["steps"] < 16:                    # too short to watch
                continue
            (rest if key(entry) in seen else first).append(entry)
            seen.add(key(entry))
        return (first + rest)[:count]

    def grid(entries):
        figures = "".join(video(e, "episode", e["label"],
                                f"{esc(e['label'])}<br><span class=\"meta\">S {e['S']:.2g} &middot; 1/{round(1 / e['dt'])} s &middot; "
                                f"{e['vertices']:,} vertices{'' if e['end'] == 'completed' else ' &middot; baseline diverged'}</span>")
                          for e in entries)
        return f'<div class="videos mid">{figures}</div>'

    families = {name: [e for e in unit if e["family"] == name] for name in ("drop", "clamp", "push", "solid")}
    grippers = sorted({g for e in unit for g in e.get("grippers", [])})
    measured = [r for r in summary["baseline"] if r["label"].startswith("v2")]
    scenes = sum(r["episodes"] for r in measured)
    done = sum(r["finished"] * r["episodes"] for r in measured) / max(scenes, 1)
    body = tiles([
        ("Categories", "2", "cloth on body; deformable unit tests"),
        ("Unit-test scene types", "4", "drop, clamp, push, solid; every scene is random"),
        ("Grippers and hands", str(summary["grippers"]), "they hold by contact and friction; no pins"),
        ("Tet meshes", f"{summary['tet_meshes']} + random", "Gaia meshes and random blocks"),
        ("Stiffness S", "0.1 to 1000", "log-uniform, cloth and solids"),
        ("Baseline finishes", pct(done), f"of {scenes} scenes; the rest diverge"),
    ])
    body += f"""
<p class="meta">The motion in the videos is the output of the shipped weight (<code>local_iso_500k</code>). It was not trained on this data.
Nothing is trained yet. Red is stretched, blue is compressed. Orange parts move; grey-blue parts are fixed.</p>
<div class="speed" role="group" aria-label="Playback speed of the episode videos">
<button type="button" data-rate="1" class="on">1 step per frame</button><button type="button" data-rate="0.5">half speed</button>
<button type="button" data-rate="2">2 times faster</button></div>

<h2>1 &middot; Cloth on body</h2>
<p>The 15 garments on the 55 body motions, as before. New: wide stiffness, damping in half of the episodes, three time steps,
separate cloth-cloth friction.</p>
{grid(pick(body_run, 8, lambda e: e["label"]))}

<h2>2 &middot; Deformable unit tests</h2>
<p>Random cloth pieces and tet solids in one scene. They collide with each other, with the ground and with moving parts.</p>
<h3>Drop, stack, slide</h3>
<p>One to three cloth pieces on ground, table, ramp, sphere or capsule. Flat, rolled, wrinkled or pre-stretched starts.</p>
{grid(pick(families["drop"], 12, lambda e: e["label"]))}
<h3>Clamp: stretch, compress, twist, shear, shake</h3>
<p>Plates, rods or grippers squeeze a cloth piece or a solid bar. They hold by friction only, so the object can slip.</p>
{grid(pick(families["clamp"], 16, lambda e: e["label"]))}
<h3>Push: wipe, poke, twist</h3>
<p>Kinematic pushers press on cloth that lies on a support and drag it by friction.</p>
{grid(pick(families["push"], 8, lambda e: e["label"]))}
<h3>Solids: fall, stack, push, squeeze</h3>
<p>One to three tet solids, with or without a cloth piece under or over them.</p>
{grid(pick(families["solid"], 12, lambda e: e["label"]))}

<h2>Random assets</h2>
<div class="grid2">
<figure><img src="img/v2_pieces.png" alt="Ten random cloth pieces with irregular triangles of varying size">
<figcaption>Cloth pieces: random outline, irregular triangles, density varies inside a piece.</figcaption></figure>
<figure><img src="img/v2_grippers.png" alt="The nine gripper and hand assets">
<figcaption>{summary['grippers']} grippers and hands: {esc(', '.join(summary['gripper_names']))}.</figcaption></figure>
</div>

<h2>What is sampled</h2>
{table(["Quantity", "Range", "Rule"], [[esc(a), esc(b), esc(c)] for a, b, c in summary["sampling"]])}

<h2>Baseline on this data</h2>
<p>The metric is the implicit Euler residual of each step, in edge lengths (the move that the residual force gives a free vertex in one step).
There is no pass line. A new variant is compared with these numbers.</p>
{chart({"type": "bars", "title": "Residual of the shipped weight, median vertex, median step", "labelWidth": 190, "valueName": "residual [edge lengths]",
        "rows": [{"label": r["label"], "value": r["relative"]} for r in summary["baseline"]]})}
{table(["Data", "Episodes", "Finished", "Residual, median vertex", "Residual, 95th percentile vertex"],
       [[esc(r["label"]), r["episodes"], pct(r["finished"]), f"{r['relative']:.4f}", f"{r['relative95']:.3f}"] for r in summary["baseline"]], numeric=(1, 2, 3, 4))}

<h2>Not built yet</h2>
<ul>{''.join(f"<li>{esc(item)}</li>" for item in summary["missing"])}</ul>
<script src="assets/anim.js"></script>
"""
    page("v2.html", "Deformable data set v2, for review", body,
         "Built on 2026-12-13 from the decisions of the design discussion. Recipe: configs/deformable_v2.yaml.")


def weights():
    """Several weights on the same scenes: finished share and residual, by category."""
    path = DATA / "v2_weights.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    columns, rows = data["weights"], data["rows"]

    def bars(value_of, text_of, best):
        """One row per category, one bar per weight; the bar length is relative to the largest value of the row."""
        lines = []
        for row in rows:
            values = [value_of(row["weights"][c["key"]]) for c in columns]
            known = [v for v in values if v is not None]
            top, good = max(known, default=1) or 1, (best(known) if known else None)
            cells = "".join(
                '<td class="barcell">&ndash;</td>' if v is None else
                f'<td class="barcell{" best" if v == good else ""}"><span class="bar" style="width:{max(v / top, 0.01) * 100:.1f}%"></span>'
                f'<span class="number">{text_of(v)}</span></td>' for v in values)
            lines.append(f"<tr><td>{esc(row['label'])}</td><td class=\"num\">{row['episodes']}</td><td class=\"num\">{row['paired']}</td>{cells}</tr>")
        head = "".join(f"<th>{esc(c['label'])}</th>" for c in columns)
        return ('<div class="tablewrap"><table class="bartable"><thead><tr><th>Data</th><th class="num">Scenes</th>'
                f'<th class="num">Paired</th>{head}</tr></thead><tbody>{"".join(lines)}</tbody></table></div>')

    conclusions = json.loads((DATA / "v2_weights_notes.json").read_text()) if (DATA / "v2_weights_notes.json").exists() else []
    body = f"""
<ul class="conclusions">{''.join(f"<li>{item}</li>" for item in conclusions)}</ul>
<h2>Residual (lower is better)</h2>
<p>Implicit Euler residual of each step, median vertex, median step, median scene. It is the distance that the residual force moves
a free vertex in one step, divided by the mean edge length. Compared on the <b>paired</b> scenes: those that every weight finished.
The bold cell is the lowest of its row.</p>
{bars(lambda w: w["relative"], lambda v: f"{v:.4f}", min)}
<h2>Residual against the shipped weight, scene by scene</h2>
<p>Geometric mean over the paired scenes of (residual of the weight / residual of the shipped weight), and in how many scenes
the weight is lower. Below 1 is better than shipped.</p>
{table(["Data", "Paired"] + [esc(c["label"]) for c in columns[1:]],
       [[esc(row["label"]), row["paired"]] + [
           "&ndash;" if row["weights"][c["key"]]["log_ratio"] is None else
           f"{10 ** row['weights'][c['key']]['log_ratio']:.2f} &times; &nbsp; <span class=\"meta\">lower in {row['weights'][c['key']]['wins']} of {row['paired']}</span>"
           for c in columns[1:]] for row in rows], numeric=(1,))}
<h2>Residual, 95th percentile vertex (lower is better)</h2>
{bars(lambda w: w["relative95"], lambda v: f"{v:.3f}", min)}
<h2>Finished scenes (higher is better)</h2>
<p>Share of the scenes that reach step 128. The others diverge: more than 5% of the edges stretch past 4 times their rest length.</p>
{bars(lambda w: w["finished"], lambda v: f"{v:.0%}", max)}
<h2>The weights</h2>
{table(["Weight", "What differs"], [[f"<code>{esc(c['label'])}</code>", esc(c["note"])] for c in columns])}
<p class="meta">All four were trained on the current data (old recipe). None was trained on v2: no damping, no tet solids, no unit tests.
Every weight runs the same scenes ({'checked' if data['same_scenes'] else 'NOT the same: check failed'}): the first scenes drawn from seed 20261213,
128 steps each, closed loop.</p>
"""
    page("weights.html", "Weights compared on the same scenes", body,
         "Run on 2026-12-13. Three new weights from leco-equivariant against the shipped weight. No pass line: only better or worse.")


def recordings():
    """Videos of the same scenes for every weight: one row per scene, one column per weight."""
    path = DATA / "v2_weights.json"
    if not path.exists():
        return
    columns = json.loads(path.read_text())["weights"]
    runs = {}
    for name in ("old", "body", "unit"):
        for c in columns:
            file = DATA / f"v2_{name}__{c['key']}.json"
            if file.exists():
                runs[name, c["key"]] = {e["id"]: e for e in json.loads(file.read_text())["episodes"]}
    columns = [c for c in columns if all((name, c["key"]) in runs for name in ("old", "body", "unit"))]
    columns.sort(key=lambda c: c["key"] != "h3_logmag")                    # the logmag weight first
    if not columns:
        return

    def rows(name, family=None):
        first = runs[name, columns[0]["key"]]
        html = ""
        for key, entry in first.items():
            entries = [runs[name, c["key"]].get(key) for c in columns]
            if "video" not in entry or (family and entry["family"] != family) or any(e is None or "video" not in e for e in entries):
                continue
            cells = ""
            for c, e in zip(columns, entries):
                end = "finished" if e["end"] == "completed" else f"<b>diverged at step {e['steps']}</b>"
                residual = "" if e["relative_p50"] is None else f" &middot; residual {e['relative_p50']:.4f}"
                cells += video(e, "episode", f"{c['label']}: {e['label']}", f"<b>{esc(c['label'])}</b><br><span class=\"meta\">{end}{residual}</span>")
            html += (f'<h4>{esc(entry["label"])} <span class="meta">&middot; S {entry["S"]:.2g} &middot; 1/{round(1 / entry["dt"])} s &middot; '
                     f'{entry["vertices"]:,} vertices{" &middot; damped" if entry["damped"] else ""}</span></h4>'
                     f'<div class="videos four">{cells}</div>')
        return html

    body = f"""
<p class="meta">One row is one scene. One column is one weight. All start from the same state. Red is stretched, blue is compressed.
A video stops where its weight diverged. The residual is the median over the steps the weight ran (lower is better).</p>
<div class="speed" role="group" aria-label="Playback speed of the episode videos">
<button type="button" data-rate="1" class="on">1 step per frame</button><button type="button" data-rate="0.5">half speed</button>
<button type="button" data-rate="2">2 times faster</button></div>
<h2>Current data (old recipe)</h2>
{rows("old")}
<h2>v2: cloth on body</h2>
{rows("body")}
<h2>v2: drop, stack, slide</h2>
{rows("unit", "drop")}
<h2>v2: clamp</h2>
{rows("unit", "clamp")}
<h2>v2: push</h2>
{rows("unit", "push")}
<h2>v2: solids</h2>
{rows("unit", "solid")}
<script src="assets/anim.js"></script>
"""
    page("recordings.html", "Weights side by side", body,
         "Recorded on 2026-12-13. Scenes from the fixed evaluation sets; chosen to show both agreement and divergence.")


def main():
    (DATA / "review.js").write_text("window.REVIEW = " + json.dumps({"assets": {"garments": A["garments"], "motions": A["motions"]}, "replay": R}) + ";\n")
    for build in (v2, weights, recordings, summary, overview, animations, recipe, assets, examples, contact, materials, deformation, other, evaluation, method):
        build()


if __name__ == "__main__":
    main()
