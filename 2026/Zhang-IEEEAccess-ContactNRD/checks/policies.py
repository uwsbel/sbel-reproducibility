"""Sec. VII (policies in the source simulator): Table 5 (tab:pusht), Table 6 (tab:g1) and the numbers in the text.

Push-T (Sec. VII-A): the released sealed Chrono test and validation scores (so101_push_rl/results/), the eval id
lists and task-table sidecar (rl_inputs/), and the run files of the released policies (policy/, release_manifest.json).
G1 (Sec. VII-B): the final-test records (g1_footstep_rl/results/test/: rows, steps and NRD rows of s1, s2 and H-FS),
the released development records (results/dev/), the run files and checkpoints of the released policies, the H-FS
tuning table and the course definitions of the evaluation code (github uwsbel/NeDM, src/nedm/g1_footstep_rl/
footsteps_task.py). Every value is recomputed from per-goal, per-course or per-step rows where such rows exist.
"""
import ast
import collections
import math
import pickle
import re
import zipfile
from statistics import NormalDist

import numpy as np

from checks.common import eq, load_json, num, path

PT = "so101_push_rl/"
G1 = "g1_footstep_rl/"
TEST = G1 + "results/test/"
DEV = G1 + "results/dev/"
TASK_PY = "github/uwsbel/NeDM/src/nedm/g1_footstep_rl/footsteps_task.py"
CELLS = ("F1", "F2", "MP", "MN", "ES")
FLAT, PLANK = ("F1", "F2"), ("MP", "MN", "ES")
POL = {"s1": "FS_cmd_s1", "s2": "FS_cmd_s2", "hfs": "HFS"}
GPU = {"mi3001x": "MI300X", "mi3501x": "MI350X"}       # cluster partition -> GPU of the training job


# ---- helpers -----------------------------------------------------------------------------------------------------
def wilson(k, n):
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def ranks(x):
    x = np.asarray(x, np.float64)
    r = np.empty(len(x))
    r[np.argsort(x, kind="mergesort")] = np.arange(len(x), dtype=np.float64)
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    return float("nan") if rx.std() == 0 or ry.std() == 0 else float(np.corrcoef(rx, ry)[0, 1])


def hms_hours(s):
    h, m, sec = (int(v) for v in s.split(":"))
    return h + m / 60 + sec / 3600


def pt_shapes(p):
    """Tensor shapes of a torch checkpoint (zip + pickle) without torch: a restricted unpickler that builds no objects
    except plain containers and records only the size of each tensor."""
    class Shape(tuple):
        pass

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name.startswith("_rebuild_tensor"):
                return lambda storage, offset, size, *a, **k: Shape(size)
            if (mod, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            return lambda *a, **k: None

        def persistent_load(self, pid):
            return None

    with zipfile.ZipFile(p) as z:
        obj = U(z.open(next(n for n in z.namelist() if n.endswith("data.pkl")))).load()
    return {k: tuple(v) for k, v in obj["model_state_dict"].items() if isinstance(v, Shape)}


def module_constants(p):
    """Module-level constants of a Python source file (literals, tuples, dicts, dict(...) calls), without importing it."""
    names = {}

    def ev(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, (ast.Tuple, ast.List)):
            return tuple(ev(e) for e in n.elts)
        if isinstance(n, ast.Dict):
            return {ev(k): ev(v) for k, v in zip(n.keys, n.values)}
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "dict" and not n.args:
            return {k.arg: ev(k.value) for k in n.keywords}
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.Name) and n.id in names:
            return names[n.id]
        raise ValueError(ast.dump(n))

    for node in ast.parse(p.read_text()).body:
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            try:
                v = ev(node.value)
            except (ValueError, TypeError):
                continue
            if isinstance(t, ast.Name):
                names[t.id] = v
            elif isinstance(t, ast.Tuple) and isinstance(v, tuple) and len(v) == len(t.elts):
                names.update({e.id: x for e, x in zip(t.elts, v) if isinstance(e, ast.Name)})
    return names


def only(values):
    """The single value of a collection, or the sorted values as text when they differ (then the row fails)."""
    v = sorted(set(values))
    return v[0] if len(v) == 1 else str(v)


def rng(cid, where, printed_lo, printed_hi, values, scale=1.0):
    """A printed range 'lo-hi' against min and max of the recomputed values."""
    return [num(cid + ".lo", where + " (low end)", printed_lo, min(values), scale),
            num(cid + ".hi", where + " (high end)", printed_hi, max(values), scale)]


# ---- push-T (Sec. VII-A, Table 5) ----------------------------------------------------------------------------------
def pusht(d):
    out = []
    W = "Sec. VII-A text"
    T5 = "Table 5 (tab:pusht)"
    score = load_json(d, PT + "results/test_M6_C1f_D2f/score.json")
    ids = load_json(d, PT + "rl_inputs/tasks/eval_ids_test.json")
    ids_val = load_json(d, PT + "rl_inputs/tasks/eval_ids_val.json")
    tasks = load_json(d, PT + "rl_inputs/tasks/rot_tasks_rl_test_rt.json")
    env = load_json(d, PT + "policy/c1f_selected/env_cfg.json")
    ctrl = env["decoder"]["ctrl"]
    levels = {c: set(v["untrained"]) for c, v in ids["levels"].items()}
    five = [c for c in ids["levels"] if c not in ids["stretch"]]          # goal types of the test id list, not stretch
    per = {}                                   # (arm, class) -> rows
    for r in score["per_task"]:
        for c, lv in levels.items():
            if r["level"] in lv:
                per.setdefault((r["arm"], c), []).append(r)
    k = {key: sum(bool(r["success"]["10/3"]) for r in rows) for key, rows in per.items()}
    n = {key: len(rows) for key, rows in per.items()}

    # Table 5 cells
    printed = {"C1f": dict(ST="184/192", LT1="165/192", LT2="107/128", SR="120/128", LR="118/144", CB="46/128"),
               "D2f": dict(ST="178/192", LT1="168/192", LT2="112/128", SR="114/128", LR="132/144", CB="39/128")}
    names = dict(ST="Small translation", LT1="Large translation 1", LT2="Large translation 2", SR="Small rotation",
                 LR="Large rotation", CB="Combined, never trained")
    for arm, cells in printed.items():
        for c, s in cells.items():
            out.append(eq(f"pusht.{arm}.{c}", f"{T5}, {names[c]}, {arm}", s, f"{k[(arm, c)]}/{n[(arm, c)]}"))
    tot = {arm: (sum(k[(arm, c)] for c in five), sum(n[(arm, c)] for c in five)) for arm in ("C1f", "D2f")}
    for arm, s, lo, hi in (("C1f", "694/784", "86.1", "90.6"), ("D2f", "704/784", "87.5", "91.7")):
        out.append(eq(f"pusht.{arm}.five", f"{T5}, five trained types, {arm}", s, f"{tot[arm][0]}/{tot[arm][1]}"))
        a, b = wilson(*tot[arm])
        out += rng(f"pusht.{arm}.wilson", f"{T5}, five trained types, {arm}, Wilson 95% (%)", lo, hi, [a, b], 100)
    # goal column: design ranges of the task-table families (rl_inputs sidecar); task time = horizon x 20 ms
    fam = tasks["families"]
    for c, lo, hi, t in (("ST", "10", "30", "6"), ("LT1", "40", "60", "6"), ("LT2", "60", "100", "8")):
        out += rng(f"pusht.goal.{c}", f"{T5}, {names[c]}, goal (mm)", lo, hi, fam[c]["disp_mm"])
        out.append(num(f"pusht.time.{c}", f"{T5}, {names[c]}, task time (s)", t, fam[c]["horizon"] * ctrl))
    out += rng("pusht.goal.SR", f"{T5}, {names['SR']}, goal (deg)", "10", "25", fam["SR"]["abs_dyaw_deg"])
    out.append(num("pusht.time.SR", f"{T5}, {names['SR']}, task time (s)", "6", fam["SR"]["horizon"] * ctrl))
    lr = per[("C1f", "LR")]
    out += rng("pusht.goal.LR.deg", f"{T5}, {names['LR']}, goal +-50 deg (|turn| of all 144 goals)", "50", "50",
               [abs(r["goal_dyaw_deg"]) for r in lr])
    out.append(num("pusht.goal.LR.inplace", f"{T5}, {names['LR']}, in place (largest goal shift, mm)", "0",
                   max(r["goal_disp_mm"] for r in lr)))
    out.append(num("pusht.time.LR", f"{T5}, {names['LR']}, task time (s)", "6", max(r["H"] for r in lr) * ctrl))
    out += rng("pusht.goal.CB.mm", f"{T5}, {names['CB']}, goal (mm)", "40", "80", fam["CB"]["disp_mm"])
    out += rng("pusht.goal.CB.deg", f"{T5}, {names['CB']}, goal (deg)", "20", "45", fam["CB"]["abs_dyaw_deg"])
    out.append(num("pusht.time.CB", f"{T5}, {names['CB']}, task time (s)", "8", fam["CB"]["horizon"] * ctrl))

    # text: outcome and results
    out.append(eq("pusht.txt.694", f"{W}, outcome: 694 of 784 goals", "694/784", f"{tot['C1f'][0]}/{tot['C1f'][1]}"))
    out.append(eq("pusht.txt.46", f"{W}, outcome: 46 of 128 combined goals", "46/128",
                  f"{k[('C1f', 'CB')]}/{n[('C1f', 'CB')]}"))
    out.append(num("pusht.txt.885", f"{W}, results: C1f reaches 88.5% (five types)", "88.5", tot["C1f"][0] / tot["C1f"][1], 100))
    rate = {c: k[("C1f", c)] / n[("C1f", c)] for c in five}
    out.append(num("pusht.txt.82", f"{W}, results: 82% for in-place turns (lowest type)", "82", min(rate.values()), 100))
    out.append(eq("pusht.txt.82.type", f"{W}, results: lowest type = in-place turns", "LR", min(rate, key=rate.get)))
    out.append(num("pusht.txt.96", f"{W}, results: 96% for small translations (highest type)", "96", max(rate.values()), 100))
    out.append(eq("pusht.txt.96.type", f"{W}, results: highest type = small translations", "ST", max(rate, key=rate.get)))
    med_p = [float(np.median([r["pos_mm"] for r in per[("C1f", c)]])) for c in five]
    med_y = [float(np.median([r["yaw_deg"] for r in per[("C1f", c)]])) for c in five]
    out += rng("pusht.txt.medpos", f"{W}, results: median final error per goal type (mm)", "3.0", "5.4", med_p)
    out += rng("pusht.txt.medyaw", f"{W}, results: median final error per goal type (deg)", "0.6", "1.2", med_y)
    out.append(num("pusht.txt.36", f"{W}, results: combined goals 36%", "36", k[("C1f", "CB")] / n[("C1f", "CB")], 100))
    out.append(eq("pusht.txt.704", f"{W}, results: D2f 704 of 784", "704/784", f"{tot['D2f'][0]}/{tot['D2f'][1]}"))
    out.append(eq("pusht.txt.39", f"{W}, results: D2f 39 of 128", "39/128", f"{k[('D2f', 'CB')]}/{n[('D2f', 'CB')]}"))
    out.append(eq("pusht.txt.132v118", f"{W}, results: in-place turns 132 against 118 of 144", "132/118/144",
                  f"{k[('D2f', 'LR')]}/{k[('C1f', 'LR')]}/{n[('C1f', 'LR')]}"))
    out.append(eq("pusht.txt.178v184", f"{W}, results: small translations 178 against 184 of 192", "178/184/192",
                  f"{k[('D2f', 'ST')]}/{k[('C1f', 'ST')]}/{n[('C1f', 'ST')]}"))

    # selection and test rule
    out.append(eq("pusht.sel.928", f"{W}, selection: 928 validation goals", "928", len(ids_val["all_ids"])))
    val = load_json(d, PT + "results/val_C1f_D1_D2/score.json")
    five_val = [c for c in ids_val["levels"] if c not in ids_val["stretch"]]
    trained = set().union(*(set(ids_val["levels"][c]["trained"]) for c in five_val))
    for arm, s in (("C1f", "256/272"), ("D2f", "247/272")):
        rows = [r for r in val["per_task"] if r["arm"] == arm and r["level"] in trained]
        out.append(eq(f"pusht.sel.{arm}", f"{W}, selection: {arm} on trained-start validation rows, five types", s,
                      f"{sum(bool(r['success']['10/3']) for r in rows)}/{len(rows)}"))
    out.append(eq("pusht.sel.five", f"{W}, selection: over five goal types (validation id list)", "5", len(five_val)))
    out.append(eq("pusht.test.912", f"{W}, test set: 912 goals", "912", len(ids["all_ids"])))
    pos_tol, yaw_tol = (float(x) for x in score["settings"]["primary"].split("/"))
    out.append(num("pusht.rule.10mm", f"{W}, goal reached within 10 mm", "10", pos_tol))
    out.append(num("pusht.rule.3deg", f"{W}, goal reached within 3 deg", "3", yaw_tol))
    out.append(num("pusht.rule.rest", f"{W}, at rest for 0.1 s (settle steps x 20 ms)", "0.1",
                   score["settings"]["settle_steps"] * ctrl))

    # task and training
    tc = load_json(d, PT + "policy/c1f_selected/train_cfg.json")
    b1 = load_json(d, PT + "policy/b1f_fresh_stage12/done.json")
    c1 = load_json(d, PT + "policy/c1f_selected/done.json")
    d2 = load_json(d, PT + "policy/d2f_runner_up/done.json")
    cur = load_json(d, PT + "policy/b1f_fresh_stage12/curriculum.json")
    man = load_json(d, PT + "release_manifest.json")
    starts = load_json(d, PT + "rl_inputs/provenance/starts_manifest_all.json")
    out.append(num("pusht.trn.decision", f"{W}, a decision every 0.1 s", "0.1", env["decoder"]["decision_steps"] * ctrl))
    out.append(num("pusht.trn.ctrl", f"{W}, joint commands every 20 ms", "20", ctrl, 1000))
    out.append(eq("pusht.trn.envs", f"{W}, 16,384 NRD environments", "16,384", env["num_envs"]))
    out.append(eq("pusht.trn.48", f"{W}, 48 decisions per update", "48", tc["num_steps_per_env"]))
    out.append(eq("pusht.trn.13", f"{W}, curriculum of 13 stages", "13", len(b1["stage_ends"])))
    out.append(eq("pusht.trn.400", f"{W}, 400 updates (13 stages)", "400", b1["iteration"]))
    tols = [s["env"]["success"]["pos_tol"] for s in cur["stages"]]
    out.append(num("pusht.trn.tol25", f"{W}, position tolerance from 25 mm", "25", tols[0], 1000))
    out.append(num("pusht.trn.tol10", f"{W}, ... to 10 mm", "10", tols[-1], 1000))
    out.append(eq("pusht.trn.250", f"{W}, continuation of 250 updates", "250", c1["iteration"]))
    out.append(eq("pusht.trn.150", f"{W}, continuation repeats the last stage for 150 updates", "150",
                  c1["stage_ends"][0]["iteration"]))
    out.append(eq("pusht.trn.2048", f"{W}, all 2,048 training starts", "2,048", starts["outputs"]["rl_train"]["starts"]))
    its = sorted({h["iteration"] for h in b1["history"] + c1["history"]})
    out.append(eq("pusht.trn.every25", f"{W}, NRD validation every 25 updates", "25", only(int(x) for x in np.diff(its))))
    pol = man["provenance"]["policies"]
    jobs = [re.search(r"\((\S+), [^,]+, (\d+:\d+:\d+)\)", pol[p]["job"]).groups() for p in ("b1f_fresh_stage12", "c1f_selected")]
    out.append(num("pusht.trn.hours", f"{W}, training took 4.0 h (wall_s at the last update of B1 and C1)", "4.0",
                   (b1["history"][-1]["wall_s"] + c1["history"][-1]["wall_s"]) / 3600))
    out.append(eq("pusht.trn.gpu", f"{W}, on one AMD MI350X GPU", "MI350X", "/".join(sorted({GPU[p] for p, _ in jobs}))))
    out.append(eq("pusht.sel.d2f150", f"{W}, D2f: 150 more updates", "150", d2["iteration"]))
    decisions = b1["transitions"] + c1["transitions"]
    out.append(num("pusht.txt.2.56", f"{W}, 2.56 billion NRD steps (decisions x 5 steps of 20 ms)", "2.56",
                   decisions * env["decoder"]["decision_steps"], 1e-9))
    out.append(num("pusht.txt.51", f"{W}, 51 million simulated seconds", "51", decisions * env["decoder"]["decision_steps"] * ctrl, 1e-6))
    return out


# ---- G1 (Sec. VII-B, Table 6) --------------------------------------------------------------------------------------
def g1(d):
    out = []
    T6 = "Table 6 (tab:g1)"
    W = "Sec. VII-B text"
    R = {p: [r for r in load_json(d, f"{TEST}{n}_test/rows.json") if r.get("outcome") != "no_plan"] for p, n in POL.items()}
    S = {p: load_json(d, f"{TEST}{n}_test/steps.json") for p, n in POL.items()}
    NR = {p: load_json(d, f"{TEST}{POL[p]}_test/nrd_rows.json") for p in ("s1", "s2")}
    NS = {p: load_json(d, f"{TEST}{POL[p]}_test/nrd_steps.json") for p in ("s1", "s2")}
    meta = load_json(d, f"{TEST}FS_cmd_s1_test/meta.json")

    def cell(p, lv):
        return [r for r in R[p] if r["level"] == lv]

    def errs(p, lv):
        keys = {(r["level"], r["seed"]) for r in cell(p, lv)}
        return np.asarray([s["e"] for s in S[p] if (s["level"], s["seed"]) in keys], np.float64)

    def rate(rows, key):
        return sum(bool(r[key]) for r in rows) / len(rows)

    # Table 6
    printed = {
        "F1": ("100.0 / 98.4 / 23.4", "100.0 / 98.4 / 23.4", "99.8 / 100.0 / 41.0", "0 / 0 / 0"),
        "F2": ("93.8 / 96.9 / 14.1", "93.8 / 96.9 / 14.1", "98.8 / 99.0 / 43.4", "0 / 0 / 0"),
        "MP": ("100.0 / 95.3 / 0.0", "100.0 / 79.7 / 0.0", "99.8 / 98.8 / 25.8", "0 / 0 / 29"),
        "MN": ("100.0 / 98.4 / 0.0", "100.0 / 85.9 / 0.0", "99.8 / 98.6 / 24.7", "0 / 0 / 26"),
        "ES": ("100.0 / 98.4 / 0.0", "100.0 / 89.1 / 0.0", "100.0 / 98.9 / 19.4", "0 / 0 / 33")}
    cols = ("Completion (%)", "Clean compl. (%)", "Within 5 cm (%)", "Falls")
    for lv, vals in printed.items():
        for col, s in zip(cols, vals):
            for p, v in zip(("s1", "s2", "hfs"), (x.strip() for x in s.split("/"))):
                w, cid = f"{T6}, {lv}, {col}, {p}", f"g1.tab.{lv}.{col.split()[0]}.{p}"
                if col.startswith("Completion"):
                    out.append(num(cid, w, v, rate(cell(p, lv), "completed"), 100))
                elif col.startswith("Clean"):
                    out.append(num(cid, w, v, rate(cell(p, lv), "clean_completion"), 100))
                elif col.startswith("Within"):
                    out.append(num(cid, w, v, float((errs(p, lv) <= 0.05).mean()), 100))
                else:
                    out.append(eq(cid, w, v, sum(bool(r["fell"]) for r in cell(p, lv))))
    for p, c, cl, f in zip(("s1", "s2", "hfs"), ("98.8", "97.5", "7.5"), ("98.8", "90.0", "7.5"), ("0", "0", "88")):
        out.append(num(f"g1.tab.all.compl.{p}", f"{T6}, All 320, Completion (%), {p}", c, rate(R[p], "completed"), 100))
        out.append(num(f"g1.tab.all.clean.{p}", f"{T6}, All 320, Clean compl. (%), {p}", cl, rate(R[p], "clean_completion"), 100))
        out.append(eq(f"g1.tab.all.falls.{p}", f"{T6}, All 320, Falls, {p}", f, sum(bool(r["fell"]) for r in R[p])))
    out.append(eq("g1.tab.n", f"{T6}, caption: 64 final-test courses per cell", "64",
                  only(len(cell(p, lv)) for p in R for lv in CELLS)))
    hb = {(r["level"], r["seed"]): r for r in R["hfs"]}
    pvals, base_only = [], 0
    for p in ("s1", "s2"):
        for lv in CELLS:
            pr = [(bool(r["completed"]), bool(hb[(r["level"], r["seed"])]["completed"])) for r in cell(p, lv)]
            b, c = sum(a and not x for a, x in pr), sum(x and not a for a, x in pr)
            pvals.append(mcnemar_exact(b, c))
            base_only += c
    pmax = max(pvals) * 1e15   # the caption gives an upper bound: the smallest one-decimal bound at or above the largest p
    out.append({"id": "g1.tab.mcnemar", "where": f"{T6}, caption: McNemar p <= 7.2e-15 (upper bound of the largest p of "
                "10 policy-cell pairs, x1e15)", "printed": "7.2", "recomputed": f"{pmax:.3f}",
                "ok": 7.1 < pmax <= 7.2})

    # Outcome and results text
    for p, s in (("s1", "316"), ("s2", "312"), ("hfs", "24")):
        out.append(eq(f"g1.txt.done.{p}", f"{W}, outcome: {s} of 320 courses ({p})", f"{s}/320",
                      f"{sum(bool(r['completed']) for r in R[p])}/{len(R[p])}"))
    for p, s in (("s1", "98.8"), ("s2", "97.5"), ("hfs", "7.5")):
        out.append(num(f"g1.txt.rate.{p}", f"{W}, results: final-test completion {p} (%)", s, rate(R[p], "completed"), 100))
    for p, s in (("s1", "97.5"), ("s2", "98.4"), ("hfs", "8.8")):
        rows = [r for r in load_json(d, f"{DEV}{POL[p]}_dev/rows.json") if r.get("outcome") != "no_plan"]
        out.append(num(f"g1.txt.dev.{p}", f"{W}, results: development completion {p} (%)", s, rate(rows, "completed"), 100))
    out.append(eq("g1.txt.hfs_only", f"{W}, results: H-FS completes no course that a policy fails", "0", base_only))
    for lv, s in (("F1", "30"), ("F2", "32")):
        out.append(eq(f"g1.txt.wrongfoot.{lv}", f"{W}, results: H-FS wrong foot on {lv} (of 64)", s,
                      sum(r["outcome"] == "fail_wrong_foot" for r in cell("hfs", lv))))
    falls = [sum(bool(r["fell"]) for r in cell("hfs", lv)) for lv in PLANK]
    out += rng("g1.txt.hfsfalls", f"{W}, results: H-FS falls on planks, 26-33 of 64 per cell", "26", "33", falls)
    out.append(eq("g1.txt.nofall", f"{W}, results: the policies do not fall", "0",
                  sum(bool(r["fell"]) for p in ("s1", "s2") for r in R[p])))
    pc = [(p, lv) for p in ("s1", "s2") for lv in CELLS]
    out += rng("g1.txt.err50", f"{W}, results: footprint error median (cm)", "1.3", "2.2",
               [np.percentile(errs(p, lv), 50) for p, lv in pc], 100)
    out += rng("g1.txt.err95", f"{W}, results: footprint error p95 (cm)", "3.0", "4.3",
               [np.percentile(errs(p, lv), 95) for p, lv in pc], 100)

    def p95(p, lv, key):
        return float(np.percentile([r[key] for r in cell(p, lv) if r.get(key) is not None], 95))

    out.append(num("g1.txt.pelvis", f"{W}, results: pelvis within 6.4 cm of the line (largest p95)", "6.4",
                   max(p95(p, lv, "max_abs_l") for p, lv in pc), 100))
    out += rng("g1.txt.head.flat", f"{W}, results: largest heading error p95, flat (deg)", "8.6", "11.2",
               [p95(p, lv, "max_abs_dpsi_deg") for p in ("s1", "s2") for lv in FLAT])
    out += rng("g1.txt.head.plank", f"{W}, results: largest heading error p95, planks (deg)", "13.5", "14.9",
               [p95(p, lv, "max_abs_dpsi_deg") for p in ("s1", "s2") for lv in PLANK])
    out += rng("g1.txt.clean.s2", f"{W}, results: clean completion on planks, s2 (%)", "79.7", "89.1",
               [rate(cell("s2", lv), "clean_completion") for lv in PLANK], 100)
    out.append(num("g1.txt.clean.s1", f"{W}, results: clean completion on planks, s1 (%, lowest cell)", "100",
                   min(rate(cell("s1", lv), "clean_completion") for lv in PLANK), 100))

    # NRD as a judge
    mem = sorted({r["member"] for p in NR for r in NR[p]})
    out.append(eq("g1.nrd.members", f"{W}, NRD as a judge: inside each NRD seed (2 members)", "2", len(mem)))

    def nrd_cell(p, m, lv):
        by = {(r["level"], r["seed"]): r for r in R[p]}
        nr = [r for r in NR[p] if r["member"] == m and r["level"] == lv]
        return nr, [by[(r["level"], r["seed"])] for r in nr]

    agree = []
    for p in ("s1", "s2"):
        for m in mem:
            for lv in FLAT:
                nr, mj = nrd_cell(p, m, lv)
                agree.append(np.mean([bool(a["completed"]) == bool(b["completed"]) for a, b in zip(mj, nr)]))
    out += rng("g1.nrd.flat", f"{W}, NRD as a judge: flat floors, same outcome as MuJoCo (%)", "89", "100", agree, 100)
    nrd_pl = [rate(nrd_cell(p, m, lv)[0], "completed") for p in ("s1", "s2") for m in mem for lv in PLANK]
    mj_pl = [rate(cell(p, lv), "completed") for p in ("s1", "s2") for lv in PLANK]
    out += rng("g1.nrd.plank", f"{W}, NRD as a judge: planks, NRD completion (%)", "42", "73", nrd_pl, 100)
    out += rng("g1.nrd.plank_mj", f"{W}, NRD as a judge: planks, MuJoCo completion (%)", "95", "100", mj_pl, 100)
    other = [r["outcome"] for p in NR for r in NR[p] if r["level"] in PLANK and r["outcome"] not in ("completed", "fail_support")]
    out.append(eq("g1.nrd.support", f"{W}, NRD as a judge: plank failures other than the support rule", "0", len(other)))
    e_nrd, e_mj = [], []
    for p in ("s1", "s2"):
        st = {(s["level"], s["seed"], s["target"]): s["e"] for s in S[p]}
        for m in mem:
            pairs = np.asarray([(st[k], s["e"]) for s in NS[p] if s["member"] == m
                                for k in [(s["level"], s["seed"], s["target"])] if k in st])
            e_mj.append(np.percentile(pairs[:, 0], 95))
            e_nrd.append(np.percentile(pairs[:, 1], 95))
    out += rng("g1.nrd.err.nrd", f"{W}, NRD as a judge: footprint error p95 in the NRD (cm)", "3.1", "3.5", e_nrd, 100)
    out += rng("g1.nrd.err.mj", f"{W}, NRD as a judge: footprint error p95 in MuJoCo (cm)", "3.5", "3.9", e_mj, 100)
    # Spearman over the (policy, cell) pairs as eval_footsteps_mujoco.py scatter: both members pooled per cell,
    # cells in the order (s1, s2) x sorted levels, bootstrap with numpy default_rng(0), 1000 draws
    xs, ys = [], []
    for p in ("s1", "s2"):
        by = {(r["level"], r["seed"]): r for r in R[p]}
        for lv in sorted({r["level"] for r in NR[p]}):
            nr = [r for r in NR[p] if r["level"] == lv and (r["level"], r["seed"]) in by]
            xs.append(np.mean([bool(by[(r["level"], r["seed"])]["completed"]) for r in nr]))
            ys.append(np.mean([bool(r["completed"]) for r in nr]))
    x, y = np.array(xs), np.array(ys)
    out.append(eq("g1.nrd.pairs", f"{W}, NRD as a judge: ten pairs of policy and cell", "10", len(x)))
    out.append(num("g1.nrd.spearman", f"{W}, NRD as a judge: rank correlation NRD vs MuJoCo completion", "0.01", spearman(x, y)))
    g = np.random.default_rng(0)
    boot = [spearman(x[i], y[i]) for i in (g.integers(0, len(x), len(x)) for _ in range(1000))]
    boot = [b for b in boot if math.isfinite(b)]
    out.append(num("g1.nrd.ci.lo", f"{W}, NRD as a judge: bootstrap 95% interval (low end)", "-0.65", np.percentile(boot, 2.5)))
    out.append(num("g1.nrd.ci.hi", f"{W}, NRD as a judge: bootstrap 95% interval (high end)", "0.71", np.percentile(boot, 97.5)))
    sc = [c for c in load_json(d, f"{DEV}scatter_dev/scatter.json")["cells"] if c["key"] == "completed"]
    out.append(num("g1.nrd.dev", f"{W}, NRD as a judge: rank correlation on the development courses", "-0.42",
                   spearman([c["mujoco"] for c in sc], [c["nrd"] for c in sc])))

    # task, training and evaluation setup
    fs = module_constants(path(d, TASK_PY))
    lev = fs["LEVELS_FS"]
    for p in ("s1", "s2"):
        e = load_json(d, f"{G1}policy/fs_cmd_{p}/env_cfg.json")
        out.append(eq(f"g1.set.envs.{p}", f"{W}, training: 16,384 NRD environments ({p})", "16,384", e["num_envs"]))
    e = load_json(d, f"{G1}policy/fs_cmd_s1/env_cfg.json")
    a = e["action"]
    out.append(num("g1.set.ctrl", f"{W}, task: command every 20 ms", "20", fs["CONTROL_S"], 1000))
    out += rng("g1.set.vx", f"{W}, task: forward speed (m/s)", "-0.5", "1.2", a["vx"])
    out += rng("g1.set.vy", f"{W}, task: sideways speed +-0.5 (m/s)", "-0.5", "0.5", a["vy"])
    out += rng("g1.set.wz", f"{W}, task: turn rate +-0.8 (rad/s)", "-0.8", "0.8", a["wz"])
    out.append(num("g1.set.height", f"{W}, task: height command 0.74 m", "0.74", a["height"]))
    out.append(eq("g1.set.next4", f"{W}, task: next four footprints in the observation", "4", e["obs"]["n_targets"]))
    for p in ("s1", "s2"):
        sh = pt_shapes(path(d, f"{G1}policy/fs_cmd_{p}/policy.pt"))
        out.append(eq(f"g1.set.obs.{p}", f"{W}, task: it observes 163 values ({p} checkpoint)", "163", sh["actor.0.weight"][1]))
        for net in ("actor", "critic"):
            hidden = [sh[f"{net}.{i}.weight"][0] for i in (0, 2, 4)]
            out.append(eq(f"g1.set.mlp.{net}.{p}", f"{W}, task: {net} MLP 512-256-128 ({p} checkpoint)", "512-256-128",
                          "-".join(str(h) for h in hidden)))
    ru = e["rules"]
    out.append(num("g1.set.margin", f"{W}, task: plank shrunk by a 2 cm margin", "2", ru["edge_margin"], 100))
    out.append(eq("g1.set.twostate", f"{W}, task: in two consecutive states", "2", 2 if ru["two_state"] else 1))
    out.append(num("g1.set.legs", f"{W}, task: legs not closer than 4 mm", "4", ru["legs_min_dist"], 1000))
    out.append(num("g1.set.joint", f"{W}, task: joint range of the NRD data + 0.05 rad", "0.05", ru["joint_range"]["margin"]))
    out.append(eq("g1.set.seeds", f"{W}, task: one of the two NRD seeds per episode", "2", len(e["members"])))
    cur = load_json(d, f"{G1}policy/fs_cmd_s1/curriculum.json")
    out.append(eq("g1.set.stages", f"{W}, training: curriculum of six stages", "6", len(cur["stages"])))
    trained_lv = {lv for s in cur["stages"] for lv in s["levels"]}
    out.append(num("g1.set.gap13", f"{W}, training: plank gaps of up to 13 cm (training levels)", "13",
                   max(lev[lv]["G"][1] for lv in trained_lv if "G" in lev[lv]), 100))
    gm = load_json(d, G1 + "release_manifest.json")["provenance"]["policies"]
    for p, steps, hours, gpu in (("s1", "1.25", "4.2", "MI300X"), ("s2", "1.32", "3.1", "MI350X")):
        q = gm[f"fs_cmd_{p}"]
        tc = load_json(d, f"{G1}policy/fs_cmd_{p}/train_cfg.json")
        ec = load_json(d, f"{G1}policy/fs_cmd_{p}/env_cfg.json")
        out.append(num(f"g1.set.steps.{p}", f"{W}, training: {p} {steps} billion steps (updates x envs x 32)", steps,
                       q["updates"] * ec["num_envs"] * tc["num_steps_per_env"], 1e-9))
        out.append(num(f"g1.set.hours.{p}", f"{W}, training: {p} in {hours} h (sum of its jobs)", hours,
                       sum(hms_hours(j["elapsed"]) for j in q["jobs"])))
        out.append(eq(f"g1.set.gpu.{p}", f"{W}, training: {p} on AMD {gpu}", gpu,
                      "/".join(sorted({GPU[j["partition"]] for j in q["jobs"]}))))
    out.append(eq("g1.ev.cells", f"{W}, evaluation: five cells", "5", len({r["level"] for r in R["s1"]})))
    t0, t1 = fs["SEEDS"]["test"]
    out.append(eq("g1.ev.64", f"{W}, evaluation: 64 final-test courses per cell (seed range)", "64", t1 - t0))
    out.append(num("g1.ev.F2L", f"{W}, evaluation: F2 step lengths up to 0.34 m", "0.34", lev["F2"]["L"][1]))
    for lv in ("MP", "MN"):
        out.append(eq(f"g1.ev.planks.{lv}", f"{W}, evaluation: {lv} courses of eight planks (rows)", "8",
                      only(r["n_planks"] for p in R for r in cell(p, lv))))
        out += rng(f"g1.ev.gap.{lv}", f"{W}, evaluation: {lv} gaps of 3-13 cm", "3", "13", lev[lv]["G"], 100)
    for lv, s in (("MP", "2"), ("MN", "0.5")):
        out += rng(f"g1.ev.width.{lv}", f"{W}, evaluation: {lv} planks {s} m wide (2 x half width, rows)", s, s,
                   [2 * r["half_width"] for p in R for r in cell(p, lv)])
    out += rng("g1.ev.cliff", f"{W}, evaluation: ES ends 2-4 cm before the edge", "2", "4", fs["CLIFF"], 100)
    dv0, dv1 = fs["SEEDS"]["dev"]
    out.append(eq("g1.ev.dev64", f"{W}, evaluation: 64 development courses per cell", "64", dv1 - dv0))
    out.append(eq("g1.ev.devseeds", f"{W}, evaluation: development seeds differ from the final-test seeds", "0",
                  len(set(range(dv0, dv1)) & set(range(t0, t1)))))
    stand = R["s1"][0]["hand_over_step"] * fs["CONTROL_S"]
    out.append(num("g1.ev.stand", f"{W}, evaluation: the robot stands for 1 s", "1", stand))
    out.append(num("g1.ev.12s", f"{W}, evaluation: the controller then has 12 s", "12", meta["episode_s"] - stand))
    sc_ = meta["env_cfg"]["score"]
    out.append(num("g1.ev.15cm", f"{W}, evaluation: no step more than 15 cm off", "15", sc_["tol_fail"], 100))
    out.append(num("g1.ev.still", f"{W}, evaluation: stop course, stand still for 0.5 s", "0.5", sc_["stop_still_s"]))
    out.append(eq("g1.ev.restep", f"{W}, evaluation: more than three corrective steps", "3", sc_["restep_budget"]))
    out.append(num("g1.ev.stall", f"{W}, evaluation: 1.5 s without a new footprint", "1.5", sc_["stall_s"]))
    tune = load_json(d, G1 + "results/hfs_tuning/tune.json")
    out.append(eq("g1.ev.hfs4", f"{W}, evaluation: H-FS has four parameters", "4", len(tune["grid"])))
    out.append(eq("g1.ev.hfs36", f"{W}, evaluation: tuned over 36 settings", "36", len(tune["table"])))
    return out


def run(data_dir):
    return pusht(data_dir) + g1(data_dir)
