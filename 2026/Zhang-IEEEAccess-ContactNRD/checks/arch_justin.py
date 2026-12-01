"""Architecture study, ball / pool / push-T / G1 (Sec. VI, Table 3, Fig. 2 (a)-(d), Appendix A).

Sources (repo paths of the Hugging Face dataset uwsbel/NeDM):
  contact_nrd/arch_ablation/          the 3M, 1T, 1M runs and the error-against-horizon files (rev 3d6517d8)
  contact_nrd/g1_locomotion/models/   training record of the released G1 3T (rev cba82611)
  so101_push_rl/nrd/rot_sc8_s61/      the push-T 3T (the model used for PPO, rev 5ea250d5)
  contact_nrd/arch_rescore/           local rescoring of the release: per-shot pool rollouts and per-episode
                                      G1 whole-episode errors (rev 8eaa4e05, tag nrd-access-2026)

Every value is recomputed from these records with numpy and the standard library. Checkpoints are read with a
restricted unpickler (no torch): the push-T 3T only for its stored per-episode validation errors, the 3M and 1T
of contact_nrd/arch_ablation only for the names and shapes of their tensors (trunk blocks, widths, linear path).
"""
import collections
import json
import pickle
import re
import zipfile

import numpy as np

from .common import eq, load_json, num, path

A = "contact_nrd/arch_ablation"
R = "contact_nrd/arch_rescore"
T3 = "Table 3 (tab:architecture)"
F2 = "Fig. 2 (fig:architecture) caption"
VA, VB, VC, VE, VF = (f"Sec. VI-{s} text" for s in "ABCEF")
APP = "Appendix A text"
LAB = ["3T", "3M", "1T", "1M"]
CASES = ["bouncing_ball", "pool", "so101_push_t", "g1_locomotion"]


def horizon(d, case):
    return load_json(d, f"{A}/{case}/horizon_errors.json")


def hkeys(h):
    """Curve keys of the table column of each label (3T: seed 61 where there are two seeds)."""
    return {lab: next(k for k in h["models"] if k.startswith(lab.lower()) and not k.endswith("seed62"))
            for lab in LAB}


def at(h, key, t, stat="median"):
    """Position error (m) of model `key` at rollout time t (curves start at one model step)."""
    i = int(round(t / h["dt"])) - 1
    return h["models"][key]["pos_m"][stat][i]


def rest_time(h):
    """Last model step strictly before the earliest contact of the test set (s)."""
    first = min(c["min"] for c in h["contacts_s"].values())
    return (int(np.ceil(first / h["dt"] - 1e-9)) - 1) * h["dt"]


def run_dir(case, lab):
    return f"{A}/{case}/runs/{case}_{lab.lower()}_s61"


def metrics(d, case, lab):
    with open(path(d, run_dir(case, lab) + "/metrics.jsonl")) as f:
        return [json.loads(line) for line in f if line.strip()]


def best_check(rows):
    """The check of the stored checkpoint: the last check marked best."""
    return [r for r in rows if r.get("kind") == "check" and r.get("best")][-1]


def cfg_text(d, case, lab):
    return path(d, run_dir(case, lab) + "/cfg.yaml").read_text()


def stage_updates(d, case, lab):
    """Updates of each training stage in cfg.yaml (stages list of the trainer)."""
    return [int(x) for x in re.findall(r"^    updates: (\d+)$", cfg_text(d, case, lab), re.M)]


class _Stub:
    def __init__(self, *a, **k):
        pass


class _Reader(pickle.Unpickler):
    """Reads the Python part of a torch checkpoint; tensors become their shapes. Only these globals are allowed."""
    ALLOWED = {("collections", "OrderedDict"): collections.OrderedDict,
               ("torch._utils", "_rebuild_tensor_v2"): lambda storage, offset, size, *a, **k: tuple(size),
               ("torch.torch_version", "TorchVersion"): str}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return self.ALLOWED[(module, name)]
        if module == "torch" and name.endswith("Storage"):
            return _Stub
        raise pickle.UnpicklingError(f"not allowed: {module}.{name}")

    def persistent_load(self, pid):
        return None


def torch_dict(p):
    with zipfile.ZipFile(p) as z:
        name = next(n for n in z.namelist() if n.endswith("/data.pkl"))
        with z.open(name) as f:
            return _Reader(f).load()


def shapes(d, case, lab):
    """{tensor name: shape} of the state dict of a released variant checkpoint."""
    return torch_dict(path(d, f"{A}/{case}/checkpoints/{case}_{lab.lower()}_s61.pt"))["state_dict"]


def order(values):
    return " < ".join(sorted(values, key=values.get))


def run(data_dir):
    d = data_dir
    rows = []
    H = {c: horizon(d, c) for c in CASES[:3]}
    K = {c: hkeys(H[c]) for c in CASES[:3]}
    mm = 1e3

    # ---------------- Table 3: ball, pool, push-T (median / p95 at the target time) ----------------
    table_t = {"bouncing_ball": 1.7, "pool": 2.0, "so101_push_t": 4.0}
    printed = {"bouncing_ball": ["0.90 / 2.09", "1.77 / 4.46", "7.37 / 18.12", "8.83 / 23.20"],
               "pool": ["0.69 / 2.41", "1.20 / 4.15", "3.11 / 9.44", "5.37 / 15.40"],
               "so101_push_t": ["0.44 / 2.35", "4.68 / 42.62", "1.09 / 3.04", "1.06 / 3.08"]}
    name = {"bouncing_ball": "ball, position at 1.7 s", "pool": "pool, ball B at 2 s", "so101_push_t": "push-T, T at 4 s"}
    for c, count in [("bouncing_ball", "1,800"), ("pool", "4,800"), ("so101_push_t", "1,000")]:
        h = H[c]
        rows.append(eq(f"{c}_shots", f"{T3}, {name[c]}: test episodes", count, h["shots"]))
        for lab, p in zip(LAB, printed[c]):
            pm, pp = p.split(" / ")
            k = K[c][lab]
            rows.append(num(f"{c}_{lab}_med", f"{T3}, {name[c]}, {lab}, median (mm)", pm, at(h, k, table_t[c]), mm))
            rows.append(num(f"{c}_{lab}_p95", f"{T3}, {name[c]}, {lab}, p95 (mm)", pp, at(h, k, table_t[c], "p95"), mm))

    # rest rows (median at the last model step before the earliest contact)
    for c, t_p, printed_r, what in [("pool", "0.20", ["0.0004", "0.0004", "0.05", "0.39"], "pool, ball B at rest"),
                                    ("so101_push_t", "0.72", ["0.0013", "0.0023", "0.07", "0.30"], "push-T, T at rest")]:
        h = H[c]
        t0 = rest_time(h)
        rows.append(num(f"{c}_rest_t", f"{T3}, {what}: time of the last model step before the earliest contact (s)",
                        t_p, t0))
        for lab, p in zip(LAB, printed_r):
            rows.append(num(f"{c}_rest_{lab}", f"{T3}, {what}, {lab}, median (mm)", p, at(h, K[c][lab], t0), mm))

    # pool: share of shots shifted toward the coming impact side (per-shot rollouts of the local rescoring)
    z = np.load(path(d, f"{R}/ballpool/out/pool_rollouts_local.npz"), allow_pickle=False)
    gt = z["GT"].astype(np.float64)
    b = gt[:, :, 1, :]                                     # ball B, [shots, steps, xyz]
    n = b.shape[0]
    idx = np.arange(n)
    first = np.any(b != b[:, :1], axis=-1).argmax(axis=1)  # first step at which recorded B moves
    s0 = int(first.min()) - 1                              # last step before the earliest contact
    side = b[idx, np.minimum(first + 3, b.shape[1] - 1), 1] - b[:, 0, 1]   # recorded departure side (y)
    pool = {"3T": "3T s61", "3M": "3M", "1T": "1T", "1M": "1M"}
    share, shift, signs = {}, {}, {}
    for lab, key in pool.items():
        dy = z[key].astype(np.float64)[:, s0, 1, 1] - b[:, 0, 1]
        share[lab] = 100 * np.mean(np.sign(dy) == np.sign(side))
        shift[lab] = mm * np.median(np.abs(dy))
        signs[lab] = len(set(np.sign(dy).tolist()))
    for lab, p in zip(LAB, ["50", "50", "84", "83"]):
        rows.append(num(f"pool_share_{lab}", f"{T3}, pool, shots shifted toward the impact side at 0.20 s, {lab} (%)",
                        p, share[lab]))
    for lab in ["3T", "3M"]:
        rows.append(eq(f"pool_onesign_{lab}", f"{T3} note b, pool, {lab}: drift has one sign in all shots",
                       "one sign", "one sign" if signs[lab] == 1 else f"{signs[lab]} signs"))
    per_side = {int((side > 0).sum()), int((side < 0).sum())}
    rows.append(eq("pool_per_side", f"{T3} note b: test shots to each side", "2,400",
                   per_side.pop() if len(per_side) == 1 else str(sorted(per_side))))

    # ---------------- G1 ----------------
    g3 = load_json(d, f"{A}/g1_locomotion/other_results/test_scores_g1_locomotion_3t_s61.json")
    stat = "windows/1.0/robot/pos_m/p95"
    rep = g3["released_3t_seed61"]["motion_report"]
    scale = {t["stat"]: (t["scale"], t["weight"]) for t in rep["score_terms"]}
    g1 = {"3T": rep["score_terms"][[t["stat"] for t in rep["score_terms"]].index(stat)]["value"],
          "3T s62": next(t["value"] for t in g3["released_3t_seed62"]["motion_report"]["score_terms"]
                         if t["stat"] == stat)}
    test_motion = {"3T": g3["released_3t_seed61"]["motion_score"]}
    for lab in ["3M", "1T", "1M"]:
        r = next(iter(load_json(d, f"{A}/g1_locomotion/test_scores_g1_locomotion_{lab.lower()}_s61.json")["runs"].values()))
        g1[lab] = r["motion_terms"][stat] * scale[stat][0]             # stored as value / scale
        test_motion[lab] = r["motion_score"]
    rows.append(eq("g1_episodes", f"{T3}, G1: all test episodes", "3,608", rep["episodes"]))
    for lab, p in zip(LAB, ["61.8", "101.1", "38.7", "47.8"]):
        rows.append(num(f"g1_1s_{lab}", f"{T3}, G1, root position, 1 s windows, p95, {lab} (mm)", p, g1[lab], mm))

    zg = np.load(path(d, f"{R}/pusht_g1/out/horizon_g1.npz"), allow_pickle=False)
    hs = zg["horizons_s"]
    fams = [str(f) for f in zg["families"]]
    task = [fams.index("nominal"), fams.index("difficult")]
    gk = {"3T": "3t_seed61", "3T s62": "3t_seed62", "3M": "3m_seed61", "1T": "1t_seed61", "1M": "1m_seed61"}
    curve, n_full, n_task = {}, set(), set()
    for lab, k in gk.items():
        fam, full = zg[f"{k}/family"], zg[f"{k}/full"].astype(bool)
        sel = full & np.isin(fam, task)
        n_full.add(int(sel.sum()))
        n_task.add(int(np.isin(fam, task).sum()))
        curve[lab] = np.median(zg[f"{k}/pos_m"][sel], axis=0)
    ti = {t: int(np.argmin(np.abs(hs - t))) for t in (0.2, 1.0, 2.0, 5.0, 10.0)}
    full_len = sorted({float(zg["length_s"][i]) for i in task})
    n_full = n_full.pop() if len(n_full) == 1 else str(sorted(n_full))
    n_task = n_task.pop() if len(n_task) == 1 else str(sorted(n_task))
    rows.append(eq("g1_full_n", f"{T3}, G1 whole-episode rollouts: full-length task episodes", "1,929", n_full))
    for lab, p in zip(LAB, ["90.5", "243.0", "60.2", "72.3"]):
        rows.append(num(f"g1_10s_{lab}", f"{T3}, G1, whole-episode root position after 10 s, median, {lab} (mm)",
                        p, curve[lab][ti[10.0]], mm))

    # caption: 3T seed 62
    for c, p in [("bouncing_ball", "0.90 / 2.09"), ("pool", "0.64 / 2.52")]:
        pm, pp = p.split(" / ")
        rows.append(num(f"{c}_s62_med", f"{T3} caption, 3T seed 62, {c}, median (mm)", pm,
                        at(H[c], "3t_seed62", table_t[c]), mm))
        rows.append(num(f"{c}_s62_p95", f"{T3} caption, 3T seed 62, {c}, p95 (mm)", pp,
                        at(H[c], "3t_seed62", table_t[c], "p95"), mm))
    rows.append(num("g1_1s_s62", f"{T3} caption, 3T seed 62, G1 after 1 s (mm)", "63.3", g1["3T s62"], mm))
    rows.append(num("g1_10s_s62", f"{T3} caption, 3T seed 62, G1 after 10 s (mm)", "92.3", curve["3T s62"][ti[10.0]], mm))

    # ---------------- Fig. 2 caption, panels (a)-(d) ----------------
    cb = H["bouncing_ball"]["contacts_s"]
    for cid, p, v in [("floor_min", "0.082", cb["pair0"]["min"]), ("floor_max", "0.095", cb["pair0"]["max"]),
                      ("wall_min", "0.76", cb["pair1"]["min"]), ("wall_max", "1.44", cb["pair1"]["max"])]:
        rows.append(num(f"fig_a_{cid}", f"{F2} (a): ball {cid.replace('_', ' ')} contact start (s)", p, v))
    hp = H["so101_push_t"]
    rows.append(eq("fig_c_contact_n", f"{F2} (c): episodes with a recorded arm-T contact", "824", hp["contacts_s"]["pair0"]["shots"]))
    rows.append(eq("fig_c_episodes", f"{F2} (c): test episodes", "1,000", hp["shots"]))
    med3 = np.array(hp["models"][K["so101_push_t"]["3T"]]["pos_m"]["median"])
    jump = int(np.argmax(med3[1:] / med3[:-1])) + 1                  # largest step-up of the 3T median curve
    rows.append(num("fig_c_step", f"{F2} (c): time at which the median error steps (3T, largest step-up) (s)",
                    "1.54", (jump + 1) * hp["dt"]))
    rows.append(eq("fig_d_full", f"{F2} (d): full-length task episodes", "1,929", n_full))
    rows.append(eq("fig_d_task", f"{F2} (d): task episodes", "2,000", n_task))
    rows.append(num("fig_d_len", f"{F2} (d): full length of a task episode (s)", "10", full_len[0] if len(full_len) == 1 else -1))

    # ---------------- Sec. VI-A: matching and training length ----------------
    hg = horizon(d, "g1_locomotion")
    allh = dict(H, g1_locomotion=hg)
    p3, worst = {}, 0.0
    for c in CASES:
        runs = allh[c]["runs"]
        ref = next(r["parameters"] for k, r in runs.items() if r["arch"] == "3t")
        p3[c] = ref
        for r in runs.values():
            if r["arch"] != "3t":
                worst = max(worst, abs(r["parameters"] / ref - 1))
    rows.append(num("params_3t_min", f"{VA}: 3T parameters, smallest (ball, pool, push-T, G1) (M)", "2.40", min(p3.values()), 1e-6))
    rows.append(num("params_3t_max", f"{VA}: 3T parameters, largest (ball, pool, push-T, G1) (M)", "2.53", max(p3.values()), 1e-6))
    rows.append(eq("params_within", f"{VA}: 3M, 1T, 1M of ball, pool, push-T, G1 against their 3T",
                   "within 1%", "within 1%" if worst <= 0.01 else f"{100 * worst:.2f}%"))
    for c in CASES:
        tot, stages = {}, {}
        for lab in ["3M", "1T", "1M"]:
            u = stage_updates(d, c, lab)
            tot[lab] = sum(u)
            stages[lab] = sum(1 for x in u if x > 0)
            done = [r for r in metrics(d, c, lab) if r.get("kind") == "stage" and r.get("done")]
            if len(done) != len(u):                                    # a stage that did not finish
                tot[lab] = f"{tot[lab]} planned, {len(done)} of {len(u)} stages done"
        v = set(tot.values())
        rows.append(eq(f"updates_{c}", f"{VA}: training updates of the 3M, 1T, 1M, {c}", "150,000",
                       v.pop() if len(v) == 1 else str(tot)))
        rows.append(eq(f"stages_{c}", f"{VA}: training stages with updates, {c}", "3M two, one-network one",
                       f"3M {['zero', 'one', 'two', 'three'][stages['3M']]}, one-network "
                       f"{'one' if stages['1T'] == stages['1M'] == 1 else (stages['1T'], stages['1M'])}"))
    rc3 = load_json(d, "contact_nrd/g1_locomotion/models/seed61_training/run_config.json")["config"]
    rows.append(eq("updates_3t_run", f"{VA}: length of one 3T run (released G1 3T, seed 61: collision + cotrain "
                   "updates)", "150,000", rc3["collision"]["updates"] + rc3["cotrain"]["updates"]))
    short = {"bouncing_ball": "ball", "pool": "pool", "so101_push_t": "push-T", "g1_locomotion": "G1"}
    two = [short[c] for c in CASES if sum(1 for k in allh[c]["models"] if k.startswith("3t")) == 2]
    one = all(sum(1 for k in allh[c]["models"] if k.startswith(lab.lower())) == 1
              for c in CASES for lab in ["3M", "1T", "1M"])
    rows.append(eq("seeds", f"{VA}: training seeds (ball, pool, push-T, G1): systems whose 3T has two; 3M, 1T, 1M",
                   "3T two in ball, pool, G1; others one",
                   f"3T two in {', '.join(two)}; others {'one' if one else 'not one'}"))

    # trunk shapes and linear paths, from the tensor shapes of the released checkpoints
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight"]
    trunk3m, layers1t, lin1t = set(), set(), set()
    for c in CASES:
        sd = shapes(d, c, "3M")
        for net in ("core", "collision", "contact"):
            pre = f"net.{net}.trunk.blocks."
            blocks = {k[len(pre):].split(".")[0] for k in sd if k.startswith(pre)}
            width = {sd[k][0] for k in sd if k.startswith(pre) and k.endswith(".ln.weight")}
            width.add(sd[f"net.{net}.trunk.inp.weight"][0])
            trunk3m.add((len(blocks), tuple(sorted(width))))
        sd = shapes(d, c, "1T")
        layers1t.add(len({k.split(".")[2] for k in sd if k.startswith("backbone.blocks.")}))
        lin1t.add(any(k == "lin" or k.endswith(".lin") for k in sd))
    n_b, w_b = next(iter(trunk3m))
    rows.append(eq("trunk_3m", f"{VA}: 3M, each MLP trunk (core, collision, contact; ball, pool, push-T, G1)",
                   "two blocks of width 256",
                   f"{words[n_b]} blocks of width {w_b[0]}" if len(trunk3m) == 1 and len(w_b) == 1
                   else str(sorted(trunk3m))))
    rows.append(eq("layers_1t", f"{VA}: 1T, Transformer layers (ball, pool, push-T, G1)", "six layers",
                   f"{words[layers1t.pop()]} layers" if len(layers1t) == 1 else str(sorted(layers1t))))
    lin1m = {bool(load_json(d, run_dir(c, "1M") + "/manifest.json")["sizes"].get("linear")) for c in CASES}
    rows.append(eq("note_a_marks", f"{T3} note a marks (ball, pool, push-T, G1 rows): linear path in the 1M, "
                   "none in the 1T", "1M yes, 1T no",
                   f"1M {'yes' if lin1m == {True} else lin1m}, 1T {'no' if lin1t == {False} else lin1t}"))

    # ---------------- Sec. VI-B text ----------------
    hpool = H["pool"]
    rows.append(num("txt_pool_rest_t", f"{VB}: pool, last model step before the earliest contact (s)", "0.20", rest_time(hpool)))
    for lab, p in [("3T", "0.0004"), ("3M", "0.0004"), ("1T", "0.05"), ("1M", "0.39")]:
        rows.append(num(f"txt_pool_rest_{lab}", f"{VB}: pool, ball B at 0.20 s, median, {lab} (mm)", p,
                        at(hpool, K["pool"][lab], rest_time(hpool)), mm))
    rows.append(num("txt_pool_share_1T", f"{VB}: pool, share toward the impact side, 1T (%)", "84", share["1T"]))
    rows.append(num("txt_pool_share_1M", f"{VB}: pool, share toward the impact side, 1M (%)", "83", share["1M"]))
    rows.append(eq("txt_pool_shots", f"{VB}: pool shots", "4,800", n))
    rows.append(num("txt_pool_share_3", f"{VB}: pool, share for the three-network models (3T and 3M; %)", "50",
                    share["3T"] if abs(share["3T"] - share["3M"]) < 1e-9 else -1))
    rows.append(eq("txt_pool_per_side", f"{VB}: pool shots to each side", "2,400",
                   int((side > 0).sum()) if (side > 0).sum() == (side < 0).sum() else -1))
    rows.append(num("txt_pool_shift_1T", f"{VB}: pool, sideways shift at 0.20 s, median, 1T (mm)", "0.04", shift["1T"]))
    rows.append(num("txt_pool_shift_1M", f"{VB}: pool, sideways shift at 0.20 s, median, 1M (mm)", "0.18", shift["1M"]))
    rows.append(num("txt_pool_s0", f"{VB}: pool, the same step from the per-shot rollouts (s)", "0.20",
                    s0 * float(z["dt"])))
    hpt = H["so101_push_t"]
    rows.append(num("txt_pusht_rest_t", f"{VB}: push-T, last model step before the earliest arm-T contact (s)", "0.72",
                    rest_time(hpt)))
    rows.append(eq("txt_pusht_episodes", f"{VB}: push-T test episodes", "1,000", hpt["shots"]))
    for lab, p in [("3T", "0.0013"), ("3M", "0.0023"), ("1T", "0.07"), ("1M", "0.30")]:
        rows.append(num(f"txt_pusht_rest_{lab}", f"{VB}: push-T, T at 0.72 s, median, {lab} (mm)", p,
                        at(hpt, K["so101_push_t"][lab], rest_time(hpt)), mm))

    # ---------------- Sec. VI-C text ----------------
    val = {c: {lab: (at(H[c], K[c][lab], table_t[c]), at(H[c], K[c][lab], table_t[c], "p95")) for lab in LAB}
           for c in table_t}
    for c in table_t:
        for j, s in enumerate(["median", "p95"]):
            o = sorted(LAB, key=lambda lab: val[c][lab][j])
            rows.append(eq(f"rank1_{c}_{s}", f"{VC} (and Sec. VI intro): lowest {s} error, {c}", "3T", o[0]))
            if c != "so101_push_t":
                rows.append(eq(f"rank2_{c}_{s}", f"{VC}: second lowest {s} error, {c}", "3M", o[1]))
    for cid, p, c, lab, j in [("ball_3T", "0.90", "bouncing_ball", "3T", 0), ("ball_1T", "7.37", "bouncing_ball", "1T", 0),
                              ("ball_3M", "1.77", "bouncing_ball", "3M", 0), ("ball_1M", "8.83", "bouncing_ball", "1M", 0),
                              ("pool_3T", "0.69", "pool", "3T", 0), ("pool_1T", "3.11", "pool", "1T", 0),
                              ("pool_3M", "1.20", "pool", "3M", 0), ("pool_1M", "5.37", "pool", "1M", 0)]:
        rows.append(num(f"txt_{cid}", f"{VC}: {c}, median, {lab} (mm)", p, val[c][lab][j], mm))
    rows.append(num("txt_pool_3T_s62", f"{VC}: pool, median, 3T second seed (mm)", "0.64",
                    at(H["pool"], "3t_seed62", 2.0), mm))
    pt = val["so101_push_t"]
    r_med = sorted(pt[lab][0] / pt["3T"][0] for lab in ["1T", "1M"])
    r_p95 = {lab: pt[lab][1] / pt["3T"][1] for lab in ["1T", "1M"]}
    rows.append(num("txt_pusht_ratio_med_lo", f"{VC}: push-T, one-network median / 3T median, lower", "2.4", r_med[0]))
    rows.append(num("txt_pusht_ratio_med_hi", f"{VC}: push-T, one-network median / 3T median, higher", "2.5", r_med[1]))
    rows.append(num("txt_pusht_1M_med", f"{VC}: push-T, median, 1M (lower end of 1.06-1.09; mm)", "1.06", pt["1M"][0], mm))
    rows.append(num("txt_pusht_1T_med", f"{VC}: push-T, median, 1T (upper end of 1.06-1.09; mm)", "1.09", pt["1T"][0], mm))
    rows.append(num("txt_pusht_3T_med", f"{VC}: push-T, median, 3T (mm)", "0.44", pt["3T"][0], mm))
    for lab in ["1T", "1M"]:
        rows.append(num(f"txt_pusht_ratio_p95_{lab}", f"{VC}: push-T, p95 / 3T p95, {lab}", "1.3", r_p95[lab]))
    rows.append(num("txt_pusht_1T_p95", f"{VC}: push-T, p95, 1T (lower end of 3.04-3.08; mm)", "3.04", pt["1T"][1], mm))
    rows.append(num("txt_pusht_1M_p95", f"{VC}: push-T, p95, 1M (upper end of 3.04-3.08; mm)", "3.08", pt["1M"][1], mm))
    rows.append(num("txt_pusht_3T_p95", f"{VC}: push-T, p95, 3T (mm)", "2.35", pt["3T"][1], mm))
    for j, s in enumerate(["median", "p95"]):
        rows.append(eq(f"txt_pusht_largest_{s}", f"{VC}: push-T, largest {s} error of the four", "3M",
                       max(LAB, key=lambda lab: pt[lab][j])))
    rows.append(num("txt_pusht_3M_med", f"{VC}: push-T, median, 3M (mm)", "4.68", pt["3M"][0], mm))
    rows.append(num("txt_pusht_3M_p95", f"{VC}: push-T, p95, 3M (mm)", "42.62", pt["3M"][1], mm))

    # ---------------- Sec. VI-E text (G1) ----------------
    rows.append(eq("txt_g1_episodes", f"{VE}: G1, all test episodes", "3,608", rep["episodes"]))
    rows.append(eq("txt_g1_task", f"{VE}: G1 task episodes (Table 2 set)", "2,000",
                   int(rep["families"]["nominal"]["episodes"] + rep["families"]["difficult"]["episodes"])))
    for lab, p in [("3T", "61.8"), ("3T s62", "63.3"), ("1T", "38.7"), ("1M", "47.8")]:
        rows.append(num(f"txt_g1_1s_{lab.replace(' ', '_')}", f"{VE}: G1, p95 root error after 1 s, {lab} (mm)", p, g1[lab], mm))
    rows.append(eq("txt_g1_lowest_1s", f"{VE} (and Sec. VI intro): G1, lowest 1 s p95 of the four", "1T",
                   min(LAB, key=lambda lab: g1[lab])))
    rows.append(eq("txt_g1_lowest_10s", f"{VE} (and Sec. VI intro): G1, lowest whole-episode median after 10 s", "1T",
                   min(LAB, key=lambda lab: curve[lab][ti[10.0]])))
    lo = np.minimum(curve["3T"], curve["3T s62"])
    after = hs >= 0.2 - 1e-9
    rows.append(num("txt_g1_1T_excess", f"{VE}: G1, 1T median above the lower 3T seed from 0.2 s on, at most (%)", "3",
                    100 * (np.max(curve["1T"][after] / lo[after]) - 1)))
    below = curve["1T"] < lo
    j = len(below)
    while j > 0 and below[j - 1]:
        j -= 1
    rows.append(num("txt_g1_1T_below", f"{VE}: G1, 1T below both 3T seeds at every horizon from (s)", "0.76",
                    hs[j] if j < len(hs) else -1))
    for t, p in [(2.0, "0.55"), (5.0, "0.59"), (10.0, "0.67")]:
        rows.append(num(f"txt_g1_ratio_{t:g}", f"{VE}: G1, 1T / 3T whole-episode median after {t:g} s", p,
                        curve["1T"][ti[t]] / curve["3T"][ti[t]]))
    rows.append(num("txt_g1_10s_1T", f"{VE}: G1, whole-episode median after 10 s, 1T (mm)", "60.2", curve["1T"][ti[10.0]], mm))
    rows.append(num("txt_g1_10s_3T", f"{VE}: G1, whole-episode median after 10 s, 3T (mm)", "90.5", curve["3T"][ti[10.0]], mm))

    # ---------------- Sec. VI-F text (trunk ratios, 3M / 3T) ----------------
    for cid, p, v in [("ball", "1.97", val["bouncing_ball"]["3M"][0] / val["bouncing_ball"]["3T"][0]),
                      ("pool", "1.74", val["pool"]["3M"][0] / val["pool"]["3T"][0]),
                      ("pusht_med", "10.6", pt["3M"][0] / pt["3T"][0]),
                      ("pusht_p95", "18.1", pt["3M"][1] / pt["3T"][1]),
                      ("g1_1s_p95", "1.6", g1["3M"] / g1["3T"]),
                      ("g1_whole_1s", "4.4", curve["3M"][ti[1.0]] / curve["3T"][ti[1.0]]),
                      ("g1_whole_5s", "2.8", curve["3M"][ti[5.0]] / curve["3T"][ti[5.0]]),
                      ("g1_whole_10s", "2.7", curve["3M"][ti[10.0]] / curve["3T"][ti[10.0]])]:
        rows.append(num(f"trunk_{cid}", f"{VF}: 3M / 3T, {cid.replace('_', ' ')}", p, v))

    # ---------------- Appendix A ----------------
    rc = load_json(d, "so101_push_rl/nrd/rot_sc8_s61/run_config.json")
    rows.append(eq("app_pusht_train", f"{APP}: push-T training episodes of the 3T data set", "144,112", rc["training_episodes"]))
    frac = {load_json(d, run_dir(c, lab) + "/manifest.json").get("contact_frac") for c in CASES for lab in ["1T", "1M"]}
    rows.append(eq("app_contact_half", f"{APP}: contact steps in each one-step batch (single loss)", "half",
                   "half" if frac == {0.5} else str(frac)))
    pv = {}
    for lab in ["1T", "1M", "3M"]:
        bc = best_check(metrics(d, "so101_push_t", lab))
        pv[lab] = (bc["target_pos_median_mm"], bc["target_pos_p95_mm"])
    ck = {int(m) for lab in ["1T", "1M", "3M"]
          for m in re.findall(r"check_episodes: (\d+)", cfg_text(d, "so101_push_t", lab))}
    rows.append(eq("app_pusht_val_n", f"{APP}: push-T validation episodes, 1T, 1M, 3M", "1,500",
                   ck.pop() if len(ck) == 1 else str(sorted(ck))))
    for lab, p in [("1T", "25.8"), ("1M", "27.3"), ("3M", "61.9")]:
        rows.append(num(f"app_pusht_val_p95_{lab}", f"{APP}: push-T validation p95 at 4 s, {lab} (mm)", p, pv[lab][1]))
    v3 = torch_dict(path(d, "so101_push_rl/nrd/rot_sc8_s61/best.pt"))["validation"]
    e3 = np.array([e["target_pos_m"] for e in v3["per_episode"]], dtype=np.float64)
    rows.append(num("app_pusht_val_p95_3T", f"{APP}: push-T validation p95 at 4 s, 3T (mm)", "37.7", np.percentile(e3, 95), mm))
    rows.append(eq("app_pusht_val_n_3T", f"{APP}: push-T validation episodes, 3T", "2,500", len(e3)))
    for lab, p in [("1T", "2.10"), ("1M", "2.06"), ("3M", "6.77")]:
        rows.append(num(f"app_pusht_val_med_{lab}", f"{APP}: push-T validation median at 4 s, {lab} (mm)", p, pv[lab][0]))
    rows.append(num("app_pusht_val_med_3T", f"{APP}: push-T validation median at 4 s, 3T (mm)", "1.53", np.median(e3), mm))
    val_p95 = {**{lab: pv[lab][1] for lab in pv}, "3T": 1e3 * np.percentile(e3, 95)}
    test_p95 = {lab: pt[lab][1] for lab in LAB}
    rows.append(eq("app_pusht_order", f"{APP}: push-T, order of the p95 errors at 4 s, validation against test",
                   "differs", "differs" if order(val_p95) != order(test_p95) else "same"))
    # G1: validation scores of the stored checkpoints (score without contact-event terms, the test scores' terms)
    cpl = load_json(d, "contact_nrd/g1_locomotion/models/seed61_training/complete.json")
    vm = {"3T": sum(w * cpl["score_terms"][k] / s for k, (s, w) in scale.items())}
    for lab in ["3M", "1T", "1M"]:
        terms = best_check(metrics(d, "g1_locomotion", lab))["terms"]
        vm[lab] = sum(w * terms[k] / s for k, (s, w) in scale.items())
    rows.append(eq("app_g1_order", f"{APP}: G1, order of the validation scores of the stored checkpoints against the test scores",
                   "same order", "same order" if order(vm) == order(test_motion) else f"{order(vm)} vs {order(test_motion)}"))
    return rows
