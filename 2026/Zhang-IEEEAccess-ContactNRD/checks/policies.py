"""Sec. VII (policies in the source simulator): Table 4 (tab:pusht), Table 5 (tab:g1) and the numbers in the text.

Push-T (Sec. VII-A): the released sealed Chrono test and validation scores (so101_push_rl/results/), the eval id
lists and task-table sidecar (rl_inputs/), and the run files of the selected policy (policy/). The training time, GPU
and step counts of the push-T and G1 PPO runs are in Table 8 (module discussion).
G1 (Sec. VII-B): the final-test records (g1_footstep_rl/results/test/: rows and steps of s1, s2 and H-FS), the
released development records (results/dev/), the run files and checkpoints of the released policies, the H-FS tuning
table and the course definitions of the evaluation code (github uwsbel/NeDM, src/nedm/g1_footstep_rl/
footsteps_task.py). The paper gives the policy as the mean of the two PPO seeds s1 and s2: each Table 5 value and each
percentile statistic of a cell is the mean of the two per-seed values (completion and clean completion have 64
courses per seed and cell, so the mean is also the pooled rate); the McNemar tests stay per seed. The intro and the
conclusion repeat the push-T and G1 headline numbers. Every value is recomputed from per-goal, per-course or per-step
rows where such rows exist.
"""
import ast
import collections
import math
import pickle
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
SEEDS = ("s1", "s2")                                   # the two PPO seeds of the G1 footstep policy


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


# ---- push-T (Sec. VII-A, Table 4) ----------------------------------------------------------------------------------
def pusht(d):
    out = []
    W = "Sec. VII-A text"
    T4 = "Table 4 (tab:pusht)"
    score = load_json(d, PT + "results/test_M6_C1f_D2f/score.json")
    ids = load_json(d, PT + "rl_inputs/tasks/eval_ids_test.json")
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

    # Table 4 cells: the selected policy (C1f = policy/c1f_selected)
    printed = dict(ST="184/192", LT1="165/192", LT2="107/128", SR="120/128", LR="118/144")
    names = dict(ST="Small translation", LT1="Large translation 1", LT2="Large translation 2", SR="Small rotation",
                 LR="Large rotation", CB="combined type")
    for c, s in printed.items():
        out.append(eq(f"pusht.C1f.{c}", f"{T4}, {names[c]}, reached", s, f"{k[('C1f', c)]}/{n[('C1f', c)]}"))
    tot = (sum(k[("C1f", c)] for c in five), sum(n[("C1f", c)] for c in five))
    out.append(eq("pusht.C1f.five", f"{T4}, five trained types, reached", "694/784", f"{tot[0]}/{tot[1]}"))
    out += rng("pusht.C1f.wilson", f"{T4}, five trained types, Wilson 95% (%)", "86.1", "90.6", wilson(*tot), 100)
    # goal column: design ranges of the task-table families (rl_inputs sidecar); task time = horizon x 20 ms
    fam = tasks["families"]
    for c, lo, hi, t in (("ST", "10", "30", "6"), ("LT1", "40", "60", "6"), ("LT2", "60", "100", "8")):
        out += rng(f"pusht.goal.{c}", f"{T4}, {names[c]}, goal (mm)", lo, hi, fam[c]["disp_mm"])
        out.append(num(f"pusht.time.{c}", f"{T4}, {names[c]}, task time (s)", t, fam[c]["horizon"] * ctrl))
    out += rng("pusht.goal.SR", f"{T4}, {names['SR']}, goal (deg)", "10", "25", fam["SR"]["abs_dyaw_deg"])
    out.append(num("pusht.time.SR", f"{T4}, {names['SR']}, task time (s)", "6", fam["SR"]["horizon"] * ctrl))
    lr = per[("C1f", "LR")]
    out += rng("pusht.goal.LR.deg", f"{T4}, {names['LR']}, goal +-50 deg (|turn| of all 144 goals)", "50", "50",
               [abs(r["goal_dyaw_deg"]) for r in lr])
    out.append(num("pusht.goal.LR.inplace", f"{T4}, {names['LR']}, in place (largest goal shift, mm)", "0",
                   max(r["goal_disp_mm"] for r in lr)))
    out.append(num("pusht.time.LR", f"{T4}, {names['LR']}, task time (s)", "6", max(r["H"] for r in lr) * ctrl))

    # text: outcome (the combined type is defined in the text) and results
    out.append(eq("pusht.txt.694", f"{W}, outcome: 694 of 784 goals of the five trained types", "694/784",
                  f"{tot[0]}/{tot[1]}"))
    out.append(eq("pusht.txt.46", f"{W}, outcome: 46 of 128 goals of the combined type", "46/128",
                  f"{k[('C1f', 'CB')]}/{n[('C1f', 'CB')]}"))
    out += rng("pusht.goal.CB.mm", f"{W}, outcome: combined type, translation of 40-80 mm", "40", "80", fam["CB"]["disp_mm"])
    out += rng("pusht.goal.CB.deg", f"{W}, outcome: combined type, rotation of +-20-45 deg", "20", "45",
               fam["CB"]["abs_dyaw_deg"])
    out.append(num("pusht.time.CB", f"{W}, outcome: combined type, in 8 s (task time)", "8", fam["CB"]["horizon"] * ctrl))
    out.append(num("pusht.txt.885", f"{W}, results: 88.5% of the goals (five trained types)", "88.5", tot[0] / tot[1], 100))
    rate = {c: k[("C1f", c)] / n[("C1f", c)] for c in five}
    out.append(num("pusht.txt.82", f"{W}, results: 82% for large rotations in place (lowest type)", "82",
                   min(rate.values()), 100))
    out.append(eq("pusht.txt.82.type", f"{W}, results: lowest type = large rotations in place", "LR", min(rate, key=rate.get)))
    out.append(num("pusht.txt.96", f"{W}, results: 96% for small translations (highest type)", "96", max(rate.values()), 100))
    out.append(eq("pusht.txt.96.type", f"{W}, results: highest type = small translations", "ST", max(rate, key=rate.get)))
    med_p = [float(np.median([r["pos_mm"] for r in per[("C1f", c)]])) for c in five]
    med_y = [float(np.median([r["yaw_deg"] for r in per[("C1f", c)]])) for c in five]
    out += rng("pusht.txt.medpos", f"{W}, results: median final error per goal type (mm)", "3.0", "5.4", med_p)
    out += rng("pusht.txt.medyaw", f"{W}, results: median final error per goal type (deg)", "0.6", "1.2", med_y)
    out.append(num("pusht.txt.36", f"{W}, results: 36% of the combined goals", "36", k[("C1f", "CB")] / n[("C1f", "CB")], 100))
    for where in ("Sec. I introduction", "Sec. X conclusion"):
        out.append(eq(f"pusht.head.694.{where.split()[1]}", f"{where}: 694 of 784 goals of the trained types", "694/784",
                      f"{tot[0]}/{tot[1]}"))
    out.append(eq("pusht.head.46.I", "Sec. I introduction: 46 of 128 goals of the combined type", "46/128",
                  f"{k[('C1f', 'CB')]}/{n[('C1f', 'CB')]}"))

    # selection and test rule
    ids_val = load_json(d, PT + "rl_inputs/tasks/eval_ids_val.json")
    val = load_json(d, PT + "results/val_C1f_D1_D2/score.json")
    five_val = [c for c in ids_val["levels"] if c not in ids_val["stretch"]]
    trained = set().union(*(set(ids_val["levels"][c]["trained"]) for c in five_val))
    vk = collections.Counter(r["arm"] for r in val["per_task"] if r["level"] in trained and r["success"]["10/3"])
    best = [a for a in sorted(vk) if vk[a] == max(vk.values())]
    out.append(eq("pusht.sel.rule", f"{W}, selection: the rule selected this policy (most successes on the trained-start "
                  f"validation goals of the five types; candidates {', '.join(sorted(vk))})", "C1f", "/".join(best)))
    out.append(eq("pusht.test.912", f"{W}, test set: 912 goals", "912", len(ids["all_ids"])))
    out.append(eq("pusht.test.784", f"{W}, test set: 784 of the five trained types", "784", tot[1]))
    out.append(eq("pusht.test.128", f"{W}, test set: 128 of the combined type", "128", n[("C1f", "CB")]))
    pos_tol, yaw_tol = (float(x) for x in score["settings"]["primary"].split("/"))
    out.append(num("pusht.rule.10mm", f"{W}, goal reached within 10 mm", "10", pos_tol))
    out.append(num("pusht.rule.3deg", f"{W}, goal reached within 3 deg", "3", yaw_tol))
    out.append(num("pusht.rule.rest", f"{W}, at rest for 0.1 s (settle steps x 20 ms)", "0.1",
                   score["settings"]["settle_steps"] * ctrl))

    # task and training
    tc = load_json(d, PT + "policy/c1f_selected/train_cfg.json")
    b1 = load_json(d, PT + "policy/b1f_fresh_stage12/done.json")
    c1 = load_json(d, PT + "policy/c1f_selected/done.json")
    cur = load_json(d, PT + "policy/b1f_fresh_stage12/curriculum.json")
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
    return out


# ---- G1 (Sec. VII-B, Table 5) --------------------------------------------------------------------------------------
def g1(d):
    out = []
    T5 = "Table 5 (tab:g1)"
    W = "Sec. VII-B text"
    PW = "policy (mean of s1 and s2)"
    R = {p: [r for r in load_json(d, f"{TEST}{n}_test/rows.json") if r.get("outcome") != "no_plan"] for p, n in POL.items()}
    S = {p: load_json(d, f"{TEST}{n}_test/steps.json") for p, n in POL.items()}
    meta = load_json(d, f"{TEST}FS_cmd_s1_test/meta.json")

    def cell(p, lv):
        return [r for r in R[p] if r["level"] == lv]

    def errs(p, lv):
        keys = {(r["level"], r["seed"]) for r in cell(p, lv)}
        return np.asarray([s["e"] for s in S[p] if (s["level"], s["seed"]) in keys], np.float64)

    def rate(rows, key):
        return sum(bool(r[key]) for r in rows) / len(rows)

    def pol(f):
        """The policy value of the paper: the mean of the values of the two PPO seeds."""
        return float(np.mean([f(p) for p in SEEDS]))

    # Table 5: policy (mean of the two seeds) / H-FS
    metric = {"Completion (%)": lambda p, lv: 100 * rate(cell(p, lv), "completed"),
              "Clean (%)": lambda p, lv: 100 * rate(cell(p, lv), "clean_completion"),
              "Within 5 cm (%)": lambda p, lv: 100 * float((errs(p, lv) <= 0.05).mean()),
              "Falls": lambda p, lv: sum(bool(r["fell"]) for r in cell(p, lv))}
    printed = {
        "F1": ("99.2 / 23.4", "99.2 / 23.4", "99.9 / 41.0", "0 / 0"),
        "F2": ("95.3 / 14.1", "95.3 / 14.1", "98.9 / 43.4", "0 / 0"),
        "MP": ("97.7 / 0.0", "89.8 / 0.0", "99.3 / 25.8", "0 / 29"),
        "MN": ("99.2 / 0.0", "93.0 / 0.0", "99.2 / 24.7", "0 / 26"),
        "ES": ("99.2 / 0.0", "94.5 / 0.0", "99.4 / 19.4", "0 / 33")}
    for lv, vals in printed.items():
        for (col, f), s in zip(metric.items(), vals):
            vp, vh = (x.strip() for x in s.split("/"))
            cid = f"g1.tab.{lv}.{col.split()[0]}"
            if col == "Falls":
                out.append(eq(cid + ".pol", f"{T5}, {lv}, {col}, {PW}", vp, pol(lambda p: f(p, lv))))
                out.append(eq(cid + ".hfs", f"{T5}, {lv}, {col}, H-FS", vh, f("hfs", lv)))
            else:
                out.append(num(cid + ".pol", f"{T5}, {lv}, {col}, {PW}", vp, pol(lambda p: f(p, lv))))
                out.append(num(cid + ".hfs", f"{T5}, {lv}, {col}, H-FS", vh, f("hfs", lv)))
    for cid, key, col, vp, vh in (("compl", "completed", "Completion (%)", "98.1", "7.5"),
                                  ("clean", "clean_completion", "Clean (%)", "94.4", "7.5")):
        out.append(num(f"g1.tab.all.{cid}.pol", f"{T5}, All 320, {col}, {PW}", vp, pol(lambda p: rate(R[p], key)), 100))
        out.append(num(f"g1.tab.all.{cid}.hfs", f"{T5}, All 320, {col}, H-FS", vh, rate(R["hfs"], key), 100))
    out.append(eq("g1.tab.all.falls.pol", f"{T5}, All 320, Falls, {PW}", "0", pol(lambda p: sum(bool(r["fell"]) for r in R[p]))))
    out.append(eq("g1.tab.all.falls.hfs", f"{T5}, All 320, Falls, H-FS", "88", sum(bool(r["fell"]) for r in R["hfs"])))
    out.append(eq("g1.tab.n", f"{T5}, caption: 64 final-test courses per cell", "64",
                  only(len(cell(p, lv)) for p in R for lv in CELLS)))
    out.append(eq("g1.tab.320", f"{T5}, row 'All 320' (and Table 1 (tab:cases), G1 row: 320 courses)", "320",
                  only(len(R[p]) for p in R)))
    hb = {(r["level"], r["seed"]): r for r in R["hfs"]}
    pvals, base_only = [], 0
    for p in SEEDS:
        for lv in CELLS:
            pr = [(bool(r["completed"]), bool(hb[(r["level"], r["seed"])]["completed"])) for r in cell(p, lv)]
            b, c = sum(a and not x for a, x in pr), sum(x and not a for a, x in pr)
            pvals.append(mcnemar_exact(b, c))
            base_only += c
    pmax = max(pvals) * 1e15   # the caption gives an upper bound: the smallest one-decimal bound at or above the largest p
    out.append({"id": "g1.tab.mcnemar", "where": f"{T5}, caption: McNemar p <= 7.2e-15 for each seed against H-FS in "
                "every cell (upper bound of the largest p of the 10 seed-cell pairs, x1e15)", "printed": "7.2",
                "recomputed": f"{pmax:.3f}", "ok": 7.1 < pmax <= 7.2})

    # Outcome and results text (and the same numbers in the introduction and the conclusion)
    compl = pol(lambda p: rate(R[p], "completed"))
    for where in (f"{W}, outcome", "Sec. I introduction", "Sec. X conclusion ('on average')"):
        out.append(num(f"g1.txt.rate.pol.{where.split()[1].rstrip(',')}", f"{where}: 98.1% of 320 final-test courses "
                       "(mean of two PPO seeds)", "98.1", compl, 100))
    for where in (f"{W}, outcome", "Sec. I introduction"):
        out.append(num(f"g1.txt.rate.hfs.{where.split()[1].rstrip(',')}", f"{where}: 7.5% for H-FS", "7.5",
                       rate(R["hfs"], "completed"), 100))
    dev = {p: [r for r in load_json(d, f"{DEV}{POL[p]}_dev/rows.json") if r.get("outcome") != "no_plan"] for p in POL}
    out.append(num("g1.txt.dev.pol", f"{W}, results: development completion, {PW} (%)", "98.0",
                   pol(lambda p: rate(dev[p], "completed")), 100))
    out.append(num("g1.txt.dev.hfs", f"{W}, results: development completion, H-FS (%)", "8.8", rate(dev["hfs"], "completed"), 100))
    out.append(eq("g1.txt.hfs_only", f"{W}, results: H-FS completes no course that the policy fails (either seed)", "0",
                  base_only))
    for lv, s in (("F1", "30"), ("F2", "32")):
        out.append(eq(f"g1.txt.wrongfoot.{lv}", f"{W}, results: H-FS wrong foot on {lv} (of 64)", s,
                      sum(r["outcome"] == "fail_wrong_foot" for r in cell("hfs", lv))))
    falls = [sum(bool(r["fell"]) for r in cell("hfs", lv)) for lv in PLANK]
    out += rng("g1.txt.hfsfalls", f"{W}, results: H-FS falls on planks, 26-33 of 64 per cell", "26", "33", falls)
    out.append(eq("g1.txt.nofall", f"{W}, results: the policy does not fall (either seed)", "0",
                  sum(bool(r["fell"]) for p in SEEDS for r in R[p])))

    def p95(p, lv, key):
        return float(np.percentile([r[key] for r in cell(p, lv) if r.get(key) is not None], 95))

    # percentile statistics: per cell, the mean of the per-seed values; the text gives the range over the cells
    out += rng("g1.txt.err50", f"{W}, results: footprint error median (cm; per cell, mean of s1 and s2)", "1.3", "2.0",
               [pol(lambda p: np.percentile(errs(p, lv), 50)) for lv in CELLS], 100)
    out += rng("g1.txt.err95", f"{W}, results: footprint error p95 (cm; per cell, mean of s1 and s2)", "3.0", "3.9",
               [pol(lambda p: np.percentile(errs(p, lv), 95)) for lv in CELLS], 100)
    out.append(num("g1.txt.pelvis", f"{W}, results: pelvis within 6.4 cm of the line (largest p95; per cell, mean of s1 "
                   "and s2)", "6.4", max(pol(lambda p: p95(p, lv, "max_abs_l")) for lv in CELLS), 100))
    out += rng("g1.txt.head.flat", f"{W}, results: largest heading error p95, flat (deg; per cell, mean of s1 and s2)",
               "8.7", "11.0", [pol(lambda p: p95(p, lv, "max_abs_dpsi_deg")) for lv in FLAT])
    out += rng("g1.txt.head.plank", f"{W}, results: largest heading error p95, planks (deg; per cell, mean of s1 and s2)",
               "14.2", "14.4", [pol(lambda p: p95(p, lv, "max_abs_dpsi_deg")) for lv in PLANK])

    # task, training and evaluation setup
    fs = module_constants(path(d, TASK_PY))
    lev = fs["LEVELS_FS"]
    for p in SEEDS:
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
    for p in SEEDS:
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
    out.append(eq("g1.set.seeds", f"{W}, task: each episode runs in one of the two G1 NRDs", "2", len(e["members"])))
    cur = load_json(d, f"{G1}policy/fs_cmd_s1/curriculum.json")
    out.append(eq("g1.set.stages", f"{W}, training: curriculum of six stages", "6", len(cur["stages"])))
    trained_lv = {lv for s in cur["stages"] for lv in s["levels"]}
    out.append(num("g1.set.gap13", f"{W}, training: plank gaps of up to 13 cm (training levels)", "13",
                   max(lev[lv]["G"][1] for lv in trained_lv if "G" in lev[lv]), 100))
    out.append(eq("g1.ev.cells", f"{W}, evaluation: five cells", "5", len({r["level"] for r in R["s1"]})))
    t0, t1 = fs["SEEDS"]["test"]
    out.append(eq("g1.ev.64", f"{W}, evaluation: 64 final-test courses per cell (seed range)", "64", t1 - t0))
    out.append(num("g1.ev.F2L", f"{W}, evaluation: F2 step lengths up to 0.34 m", "0.34", lev["F2"]["L"][1]))
    for lv in ("MP", "MN"):
        out.append(eq(f"g1.ev.planks.{lv}", f"{W}, evaluation: {lv} courses of eight planks (rows)", "8",
                      only(r["n_planks"] for p in R for r in cell(p, lv))))
        out += rng(f"g1.ev.gap.{lv}", f"{W}, evaluation: {lv} gaps of 3-13 cm", "3", "13", lev[lv]["G"], 100)
        # footprints on planks 1-8 (0 and 9 are the start and end platforms) of the courses that the policy completed
        done = {p: {r["seed"] for r in cell(p, lv) if r["completed"]} for p in SEEDS}
        per_plank = collections.Counter((p, s["seed"], s["plank"]) for p in SEEDS for s in S[p] if s["level"] == lv
                                        and 1 <= s["plank"] <= 8 and s["seed"] in done[p])
        out += rng(f"g1.ev.k.{lv}", f"{W}, evaluation: {lv}, one to three footprints on each plank (steps of completed "
                   "courses)", "1", "3", list(per_plank.values()))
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
