"""Architecture study, Go2 on sand: Table tab:architecture (Go2 rows and note d), the Go2 simulation rows and note c
of Table tab:architecture-policies, Fig. fig:architecture (f), and the Go2 values of Secs. VI-A, VI-E, VI-F.

Records (HF dataset uwsbel/NeDM):
  go2_sand_finetune/arch_ablation/...                      the Go2 architecture study (rev 8eaa4e05; see its README.md)
  go2_sand_finetune/nrd/gates/candidate_runs/FRESH-b/...   released gate record of the 3T seed-62 NRD (ee97b73e)
  go2_sand_finetune/nrd/fresh_b/export/...loader.pt        released 3T seed-62 NRD (ee97b73e), read without torch
  go2_sand_finetune/policy/v2n_s81/deploy/.../policy.onnx  released V2n s81 policy (ee97b73e), only hashed (note c)

3T = FRESH-a..d (training seeds 61-64), 3M / 1T / 1M = go2_<arch>_s61..s64. Policies: abl3tctl (3T row), abl3m, abl1t,
abl1m, abl1tc / abl1mc (one network with a contact-label head), abl3t (note c: the set with the released policy).
"""
import collections
import hashlib
import math
import pickle
import zipfile

import numpy as np

from .common import eq, load_json, num, path

A = "go2_sand_finetune/arch_ablation"
FRESHB_GATE = "go2_sand_finetune/nrd/gates/candidate_runs/FRESH-b/gate_results.json"
FRESHB_LOADER = "go2_sand_finetune/nrd/fresh_b/export/nrd_v3_FRESH-b_loader.pt"
FRESHB_COMPLETE = "go2_sand_finetune/nrd/fresh_b/complete.json"
RELEASED_POLICY = "go2_sand_finetune/policy/v2n_s81/deploy/legged_rl_deploy_package/policy.onnx"   # released V2n s81

ARCHS = ("3T", "3M", "1T", "1M")
SEEDS = (61, 62, 63, 64)
NRD = {"3T": [f"FRESH-{x}" for x in "abcd"], **{a: [f"go2_{a.lower()}_s{s}" for s in SEEDS] for a in ARCHS[1:]}}
POLICY = {"3T": "abl3tctl", "3M": "abl3m", "1T": "abl1t", "1M": "abl1m"}       # Table tab:architecture-policies rows
PPO_SEEDS = (81, 82, 83)
REALISTIC = {("medium", "flat"), ("medium", "relief"), ("firm", "relief")}   # medium flat, medium/firm uneven
EARLY = ("fell", "left_bed", "diverged")

T5 = "Table 3 (tab:architecture), Go2"
T6 = "Table 4 (tab:architecture-policies), Go2"
FIGF = "Fig. 2 (fig:architecture) (f)"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def claim(cid, where, ok, detail):
    """A worded claim checked from the records: printed 'yes', recomputed 'yes'/'no' plus the numbers behind it."""
    r = eq(cid, where, "yes", "yes" if ok else "no")
    r["recomputed"] = f"{r['recomputed']} ({detail})"
    return r


# ---------------------------------------------------------------------------------------------- torch-free reader
class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        pass


class _Tensor:
    def __init__(self, size):
        self.size = tuple(size)


def _rebuild_tensor(storage, offset, size, *rest):
    return _Tensor(size)


class _LoaderPickle(pickle.Unpickler):
    """Reads a torch zip checkpoint without torch: tensors become shapes, every other class a stub (no code runs)."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_tensor
        return _Stub

    def persistent_load(self, pid):
        return None


def read_loader(p):
    with zipfile.ZipFile(p) as z:
        name = next(n for n in z.namelist() if n.endswith("/data.pkl"))
        with z.open(name) as f:
            return _LoaderPickle(f).load()


def loader_parameters(p):
    """nn.Parameter count of a Go2 NRD loader: the entries of the three networks' state dicts, without the
    normalisation buffers (*_mean, *_std) and the top-level system buffers (masks, quaternion, pair geometry)."""
    obj = read_loader(p)
    sd = obj["model_state_dict"]
    return sum(math.prod(t.size) for k, t in sd.items()
               if "." in k and not k.rsplit(".", 1)[1].endswith(("_mean", "_std"))), obj.get("update")


# ---------------------------------------------------------------------------------------------- checks
def run(data_dir):
    rows = []
    d = data_dir

    # ---- open-loop horizon records: Table tab:architecture Go2 rows, note d, Fig. (f), Sec. VI-E/F text
    h = load_json(d, f"{A}/horizon4s/horizon4s_errors.json")
    times = np.array(h["time_s"])
    i02, i2 = int(np.argmin(np.abs(times - 0.2))), int(np.argmin(np.abs(times - 2.0)))
    assert abs(times[i02] - 0.2) < 1e-9 and abs(times[i2] - 2.0) < 1e-9
    lat = {lab: h["models"][lab]["domains"]["lat_val"] for a in ARCHS for lab in NRD[a]}
    windows = {v["windows"] for v in lat.values()} | {c for v in lat.values() for c in v["position_xy_m"]["count"]}
    rows.append(eq("go2.windows", f"{T5} row header: validation windows", "245", windows.pop() if len(windows) == 1 else -1))
    rows.append(eq("go2.fig_f.windows", f"{FIGF} caption: validation windows of lateral holds", "245",
                   lat["FRESH-b"]["windows"]))
    per_arch = collections.Counter(m["arch"] for m in h["models"].values())
    rows.append(eq("go2.seeds", f"{T5} note d / Sec. VI-A: training seeds per variant", "4",
                   min(per_arch[a.lower()] for a in ARCHS)))
    med = {a: 1e3 * np.array([lat[n]["position_xy_m"]["median"] for n in NRD[a]]) for a in ARCHS}  # [seed, step] mm
    printed = {i02: ("0.2 s", ["4.8", "4.7", "4.2", "4.1"], [("4.5", "5.2"), ("4.4", "5.2"), ("4.1", "4.5"), ("3.9", "4.4")]),
               i2: ("2 s", ["89.9", "85.6", "134.8", "125.1"],
                    [("85.1", "97.0"), ("75.2", "98.6"), ("119.0", "164.4"), ("114.0", "146.4")])}
    mean = {}
    for i, (t, cells, ranges) in printed.items():
        for a, p, (lo, hi) in zip(ARCHS, cells, ranges):
            mean[(a, i)] = med[a][:, i].mean()
            rows.append(num(f"go2.pos_{t.replace(' ', '')}.{a}", f"{T5}, base position after {t}, median (mean of 4 seeds), {a}", p,
                            mean[(a, i)]))
            rows.append(num(f"go2.range_{t.replace(' ', '')}.{a}.lo", f"{T5} note d, range after {t}, {a}, low", lo, med[a][:, i].min()))
            rows.append(num(f"go2.range_{t.replace(' ', '')}.{a}.hi", f"{T5} note d, range after {t}, {a}, high", hi, med[a][:, i].max()))
    one = lambda i: [mean[("1T", i)], mean[("1M", i)]]
    three = lambda i: [mean[("3T", i)], mean[("3M", i)]]
    for i, t, (p1lo, p1hi), (p3lo, p3hi) in ((i02, "0.2 s", ("4.1", "4.2"), ("4.7", "4.8")),
                                            (i2, "2 s", ("125", "135"), ("86", "90"))):
        W = f"Sec. VI-E text, Go2 median error after {t}"
        rows.append(num(f"go2.text_{t.replace(' ', '')}.one.lo", f"{W}, one-network models, low", p1lo, min(one(i))))
        rows.append(num(f"go2.text_{t.replace(' ', '')}.one.hi", f"{W}, one-network models, high", p1hi, max(one(i))))
        rows.append(num(f"go2.text_{t.replace(' ', '')}.three.lo", f"{W}, three-network models, low", p3lo, min(three(i))))
        rows.append(num(f"go2.text_{t.replace(' ', '')}.three.hi", f"{W}, three-network models, high", p3hi, max(three(i))))
    flip = max(one(i02)) < min(three(i02)) and min(one(i2)) > max(three(i2))
    rows.append(claim("go2.order_flip", "Secs. VI intro / VI-E: order of the Go2 variants depends on the horizon",
                      flip, f"0.2 s one {max(one(i02)):.2f} < three {min(three(i02)):.2f} mm; "
                            f"2 s one {min(one(i2)):.1f} > three {max(three(i2)):.1f} mm"))
    rng = {a: (med[a][:, i02].min(), med[a][:, i02].max()) for a in ARCHS}
    overlap = any(rng[o][1] >= rng[t][0] and rng[t][1] >= rng[o][0] for o in ("1T", "1M") for t in ("3T", "3M"))
    rows.append(claim("go2.ranges_overlap", "Sec. VI-E text: 0.2 s seed ranges partly overlap", overlap,
                      ", ".join(f"{a} {lo:.2f}-{hi:.2f}" for a, (lo, hi) in rng.items())))
    rows.append(num("go2.trunk_ratio", "Sec. VI-F text: 3M / 3T median error after 2 s", "0.95",
                    mean[("3M", i2)] / mean[("3T", i2)]))
    div2 = max(lat[n]["diverged_windows_by_step"][i2] + lat[n]["nonfinite_windows_by_step"][i2] for n in lat)
    rows.append(eq("go2.fig_f.diverged", f"{FIGF} caption: diverged rollouts at 2 s ('none'), any of 16 NRDs", "0", div2))

    # ---- NRD gate records: stalled 4 s windows, seed pick on the validation windows
    g = {n: load_json(d, f"{A}/gates/{n}/gate_results.json") for a in ARCHS for n in NRD[a]}
    stalled = lambda n, split: g[n][split]["4s"]["teacher_recorded_noise"]["all"]["stalled"]
    share = {a: np.mean([stalled(n, "g2_test")["pred"] for n in NRD[a]]) for a in ARCHS}
    rows.append(num("go2.stalled.lo", "Sec. VI-E text: NRD share of stalled windows, mean of 4 seeds, lowest variant",
                    "25", min(share.values()), scale=100))
    rows.append(num("go2.stalled.hi", "Sec. VI-E text: NRD share of stalled windows, mean of 4 seeds, highest variant",
                    "29", max(share.values()), scale=100))
    chrono = load_json(d, FRESHB_GATE)["g2_test"]["4s"]["teacher_recorded_noise"]["all"]["stalled"]
    rows.append(num("go2.stalled.chrono", "Sec. VI-E text: Chrono share of stalled windows (released FRESH-b gate)",
                    "54.2", chrono["true"], scale=100))
    rows.append(eq("go2.stalled.same_windows", "Sec. VI-E text: variant gate runs use the released Chrono windows "
                   "(Chrono share equal in all 16 records)", "yes",
                   "yes" if all(abs(stalled(n, "g2_test")["true"] - chrono["true"]) < 1e-12 for n in g) else "no"))
    cands = load_json(d, f"{A}/selection_suite/candidates_abl.json")["candidates"]
    for a in ARCHS:
        gaps = {n: stalled(n, "g2_val")["abs_gap"] for n in NRD[a]}
        pick = min(gaps, key=gaps.get)
        used = {c["nrd_sha256"] for c in cands if c["name"].rsplit("_s", 1)[0] == POLICY[a]}
        rows.append(claim(f"go2.nrd_pick.{a}", f"Sec. VI-E text: {a} policies use the seed with the smallest "
                                               "validation stalled-share gap", used == {g[pick]["checkpoint_sha256"]},
                          f"{pick}, gap {gaps[pick]:.3f}; others " + ", ".join(f"{v:.3f}" for n, v in gaps.items() if n != pick)))

    # ---- foot-contact flag agreement of the policy NRDs (seed 62), lateral-hold validation windows, 1 s
    fa = {a: load_json(d, f"{A}/gates/flag_agreement/{NRD[a][1]}.json")["sets"]["crm_lateral"]["all"]["1s"]["agreement"]
          for a in ARCHS}
    for a, p, what in (("1T", "0.86", "foot rule"), ("1M", "0.86", "foot rule"), ("3T", "0.96", "collision network"),
                       ("3M", "0.96", "collision network")):
        rows.append(num(f"go2.flag_agreement.{a}", f"Sec. VI-E text: foot-flag agreement, {a} ({what})", p, fa[a]))

    # ---- Chrono CRM selection suite (aggregate of the 1,584 episodes)
    agg = load_json(d, f"{A}/selection_suite/aggregate_ablsel1.json")
    cells, e1 = {}, {}
    for k, v in agg["cells"].items():
        cl, ax, soil, bed, role, plan, cmd = k.split("|")
        if ax == "matched":
            cells[(soil, bed, role, plan, cmd)] = v
    for k, v in agg["e1"].items():
        cl, ax, soil, bed, role, plan = k.split("|")
        if ax == "matched":
            e1[(soil, bed, role, plan)] = v

    def episodes(role, realistic):
        return [v for (s, b, r, p, c), v in cells.items() if r == role and (not realistic or (s, b) in REALISTIC)]

    def early(roles, realistic):
        c = collections.Counter(v["reason"] for r in roles for v in episodes(r, realistic))
        return c["fell"] + c["left_bed"] + c["diverged"], c["fell"], c["left_bed"]

    def ratio(role):
        """Stuck-time ratio = realistic E1 sum of the policy / that of the same-job base policy (stuck_fp_s)."""
        num_, den = 0.0, 0.0
        for (s, b) in REALISTIC:
            for plan in sorted({k[3] for k in e1}):
                x, t = e1.get((s, b, role, plan)), e1.get((s, b, "teacher", plan))
                if x is not None and t is not None:
                    num_ += x["stuck_fp_s"]
                    den += t["stuck_fp_s"]
        return num_ / den

    roles = lambda arm: [f"{arm}_s{s}" for s in PPO_SEEDS]
    n_real, n_all = len(episodes("teacher", True)), len(episodes("teacher", False))
    rows.append(eq("go2.suite.n_all", "Sec. VI-E text: selection-suite episodes per policy", "72", n_all))
    rows.append(eq("go2.suite.n_real", "Sec. VI-E text: realistic episodes per policy", "48", n_real))
    rows.append(eq("go2.suite.commands", "Sec. VI-E text: commands per cell", "8",
                   len({k[4] for k in cells if (k[0], k[1]) in REALISTIC})))
    rows.append(eq("go2.suite.repeats", "Sec. VI-E text: repeats of the realistic cells", "2",
                   len({k[3] for k in cells if (k[0], k[1]) in REALISTIC})))
    rows.append(eq("go2.suite.of144", f"{T6} column 'Early, of 144'", "144", 3 * n_real))
    rows.append(eq("go2.suite.of216", f"{T6} column 'Early, of 216'", "216", 3 * n_all))
    r2 = {(k[0], k[1]) for k in cells if k[3] == "r2"}      # the plan that repeats only the realistic cells
    rows.append(claim("go2.suite.realistic_cells", "Sec. VI-E text: three realistic cells (medium flat, medium uneven, "
                      "firm uneven) = the cells of the repeat plan r2", r2 == REALISTIC,
                      ", ".join(f"{s} {b}" for s, b in sorted(r2))))
    seeds = {}
    for r in agg["roles"]:
        if r != "teacher":
            arm_, s_ = r.rsplit("_s", 1)
            seeds.setdefault(arm_, set()).add(int(s_))
    rows.append(eq("go2.suite.seeds", "Sec. VI-E text: PPO seeds 81-83 of every variant", "81--83",
                   "81--83" if all(seeds.get(a) == set(PPO_SEEDS) and all(len(episodes(r, False)) == n_all for r in roles(a))
                                   for a in POLICY.values()) else f"{ {a: sorted(seeds.get(a, ())) for a in POLICY.values()} }"))
    # Table 4 caption: the rest of a hold counts as stuck after a fall, not after an exit from the bed (stuck_fp_s).
    # Tested on the blocks whose early ends are all falls or all exits; blocks with both are not tested.
    reasons = collections.defaultdict(collections.Counter)
    for k, v in agg["cells"].items():
        cl, ax, soil, bed, role, plan, cmd = k.split("|")
        reasons[(cl, ax, soil, bed, role, plan)][v["reason"]] += 1
    n_fall = n_exit = n_bad = 0
    for k, v in agg["e1"].items():
        rc = reasons[tuple(k.split("|"))]
        extra, missing = v["stuck_fp_s"] - v["stuck_s"], v["planned_window_s"] - v["window_s"]
        if rc["fell"] and not rc["left_bed"]:
            n_fall += 1
            n_bad += abs(extra - missing) > 1e-6
        elif rc["left_bed"] and not rc["fell"]:
            n_exit += 1
            n_bad += abs(extra) > 1e-6 or missing <= 0
    rows.append(claim("go2.suite.stuck_rule", f"{T6} caption: rest of a hold counts as stuck after a fall, not after "
                      "an exit from the bed", n_bad == 0 and n_fall > 0 and n_exit > 0,
                      f"{n_fall} fall-only and {n_exit} exit-only blocks, {n_bad} inconsistent"))
    fmt = lambda t: f"{t[0]} ({t[1]}+{t[2]})"
    table = {"3T": ("10 (10+0)", "28 (26+2)", ("0.25", "0.22", "0.28"), "0.885"),
             "3M": ("13 (6+7)", "22 (11+11)", ("0.28", "0.27", "0.30"), "0.914"),
             "1T": ("40 (31+9)", "75 (65+10)", ("0.40", "0.35", "0.48"), "0.926"),
             "1M": ("24 (10+14)", "58 (35+23)", ("0.27", "0.24", "0.31"), "0.943")}
    rig = load_json(d, f"{A}/selection_suite/rigid_results_ablsel1.json")["per_role"]
    rigid = lambda arm: np.mean([rig[r]["loss_mean"] / rig["teacher"]["loss_mean"] for r in roles(arm)])
    stuck = {}
    for a, (pr, pa, (pm, plo, phi), prig) in table.items():
        arm = POLICY[a]
        sc = [ratio(r) for r in roles(arm)]
        stuck[a] = sc
        rows.append(eq(f"go2.early_real.{a}", f"{T6}, {a}, early ends of 144 realistic (falls+exits)", pr,
                       fmt(early(roles(arm), True))))
        rows.append(eq(f"go2.early_all.{a}", f"{T6}, {a}, early ends of 216 (falls+exits)", pa, fmt(early(roles(arm), False))))
        rows.append(num(f"go2.stuck.{a}.mean", f"{T6}, {a}, stuck-time ratio, mean", pm, np.mean(sc)))
        rows.append(num(f"go2.stuck.{a}.lo", f"{T6}, {a}, stuck-time ratio, range low", plo, min(sc)))
        rows.append(num(f"go2.stuck.{a}.hi", f"{T6}, {a}, stuck-time ratio, range high", phi, max(sc)))
        rows.append(num(f"go2.rigid.{a}", f"{T6}, {a}, rigid tracking-loss ratio (MuJoCo, mean of 3)", prig, rigid(arm)))
    # note c: the set with the released policy, base policy
    sc3 = [ratio(r) for r in roles("abl3t")]
    rows.append(eq("go2.notec.early_real", f"{T6} note c: early ends of 144", "7 (6+1)", fmt(early(roles("abl3t"), True))))
    rows.append(eq("go2.notec.early_all", f"{T6} note c: early ends of 216", "25 (21+4)", fmt(early(roles("abl3t"), False))))
    rows.append(num("go2.notec.stuck.mean", f"{T6} note c: stuck-time ratio, mean", "0.24", np.mean(sc3)))
    rows.append(num("go2.notec.stuck.lo", f"{T6} note c: stuck-time ratio, range low", "0.21", min(sc3)))
    rows.append(num("go2.notec.stuck.hi", f"{T6} note c: stuck-time ratio, range high", "0.29", max(sc3)))
    rows.append(num("go2.notec.rigid", f"{T6} note c: rigid tracking-loss ratio", "0.887", rigid("abl3t")))
    rows.append(num("go2.notec.released", f"{T6} note c: stuck-time ratio of the released policy (V2n s81)", "0.21",
                    ratio("abl3t_s81")))
    cand = {c["name"]: c for c in cands}
    rel_onnx, rel_nrd = sha256_file(path(d, RELEASED_POLICY)), sha256_file(path(d, FRESHB_LOADER))
    rows.append(claim("go2.notec.set", f"{T6} note c: the set contains the released policy (abl3t_s81), in the same 3T "
                      "NRD as the 3T row (released FRESH-b)",
                      cand["abl3t_s81"]["expect_sha256"] == rel_onnx
                      and all(cand[r]["nrd_sha256"] == rel_nrd for r in roles("abl3t") + roles(POLICY["3T"])),
                      f"released ONNX {rel_onnx[:8]}, abl3t_s81 {cand['abl3t_s81']['expect_sha256'][:8]}; NRD {rel_nrd[:8]}"))
    b = early(["teacher"], True)
    rows.append(eq("go2.notec.base_real", f"{T6} note c: base policy early ends, realistic", "2", b[0]))
    rows.append(eq("go2.notec.base_real_n", f"{T6} note c: base policy realistic episodes", "48", n_real))
    rows.append(eq("go2.notec.base_all", f"{T6} note c: base policy early ends, all cells", "8", early(["teacher"], False)[0]))
    rows.append(eq("go2.notec.base_all_n", f"{T6} note c: base policy episodes, all cells", "72", n_all))
    # Sec. VI-E text values that repeat the table, and the worded comparisons
    for a, p in (("1T", "0.40"), ("3T", "0.25"), ("3M", "0.28"), ("1M", "0.27")):
        rows.append(num(f"go2.text.stuck.{a}", f"Sec. VI-E text: stuck-time ratio {a}", p, np.mean(stuck[a])))
    rng3 = (min(stuck["3T"]), max(stuck["3T"]))
    disjoint = lambda a: max(stuck[a]) < rng3[0] or min(stuck[a]) > rng3[1]
    rows.append(claim("go2.text.only_1t_differs", "Sec. VI-E text: only the 1T stuck-time ratio range is apart from the 3T's",
                      disjoint("1T") and not disjoint("3M") and not disjoint("1M"),
                      ", ".join(f"{a} {min(v):.3f}-{max(v):.3f}" for a, v in stuck.items())))
    for a, real, p in (("1T", True, "40"), ("1M", True, "24"), ("3T", True, "10"), ("3M", True, "13"),
                       ("1T", False, "75"), ("1M", False, "58"), ("3T", False, "28"), ("3M", False, "22")):
        rows.append(eq(f"go2.text.early.{a}.{'real' if real else 'all'}",
                       f"Sec. VI-E text: {a} early ends of {'144 realistic' if real else '216 (all cells)'}", p,
                       early(roles(POLICY[a]), real)[0]))
    for a, p in (("1T", "falls"), ("1M", "exits")):
        t, f, x = early(roles(POLICY[a]), True)
        rows.append(eq(f"go2.text.mode.{a}", f"Sec. VI-E text: {a} early ends mostly through", p,
                       "falls" if f > x else "exits" if x > f else "tie"))
    for arm, p in (("abl1tc", "39"), ("abl1mc", "46")):
        rows.append(eq(f"go2.text.contact_head.{arm}", f"Sec. VI-E text: early ends of 144, one network + contact head "
                                                       f"({arm[3:5].upper()})", p, early(roles(arm), True)[0]))
    for a, p in (("3T", "4"), ("3M", "1"), ("1T", "16"), ("1M", "10")):
        rows.append(eq(f"go2.text.s81.{a}", f"Sec. VI-E robot paragraph: seed-81 {a} early ends of 48 realistic", p,
                       early([f"{POLICY[a]}_s81"], True)[0]))
    falls = sum(v["falls"] for r, v in rig.items() if r != "teacher")
    rows.append(eq("go2.text.rigid_falls", "Sec. VI-E text: falls on rigid ground in MuJoCo, all 21 policies", "0", falls))

    # ---- Sec. VI-A: parameter counts (3T from the released loader, read without torch; variants from their runs)
    n3t, upd = loader_parameters(path(d, FRESHB_LOADER))
    rows.append(claim("go2.params.3t_range", "Sec. VI-A text: 3T has 2.40-2.53 M parameters (Go2 3T inside)",
                      2.40e6 <= n3t <= 2.53e6, f"{n3t:,}"))
    for a in ARCHS[1:]:
        ns = {load_json(d, f"{A}/nrd/{n}/complete.json")["lineage"]["parameters"] for n in NRD[a]}
        n = ns.pop() if len(ns) == 1 else float("nan")
        rows.append(claim(f"go2.params.{a}", f"Sec. VI-A text: Go2 {a} within 1 % of the 3T", abs(n / n3t - 1) < 0.01,
                          f"{n:,} vs {n3t:,}: {100 * (n / n3t - 1):+.2f} %"))
    # Sec. VI-A: 3M trunks (two blocks of width 256; policy NRD s62 loader, the other seeds have the same arch_config)
    # and 1T (six layers, eight heads; run records of the four seeds)
    sd = read_loader(path(d, f"{A}/nrd/go2_3m_s62/go2_3m_s62_loader.pt"))["model_state_dict"]
    shape = {}
    for net in ("core", "collision", "contact"):
        blocks = {k.split(".")[3] for k in sd if k.startswith(f"{net}.trunk.blocks.")}
        widths = {sd[f"{net}.trunk.blocks.{b}.ln.weight"].size[0] for b in blocks} | {sd[f"{net}.trunk.inp.weight"].size[0]}
        shape[net] = (len(blocks), widths)
    same_cfg = len({str(load_json(d, f"{A}/nrd/{n}/complete.json")["lineage"]["arch_config"]) for n in NRD["3M"]}) == 1
    rows.append(claim("go2.shape.3M", "Sec. VI-A text: Go2 3M, each MLP trunk has two blocks of width 256",
                      same_cfg and all(nb == 2 and w == {256} for nb, w in shape.values()),
                      "; ".join(f"{k} {nb} blocks, width {sorted(w)}" for k, (nb, w) in shape.items())))
    cfg = [load_json(d, f"{A}/nrd/{n}/complete.json")["lineage"]["arch_config"] for n in NRD["1T"]]
    rows.append(claim("go2.shape.1T", "Sec. VI-A text: Go2 1T, causal Transformer with six layers and eight heads",
                      all(c["trunk"] == "transformer" and c["layers"] == 6 and c["heads"] == 8 for c in cfg),
                      ", ".join(f"{c['layers']} layers / {c['heads']} heads" for c in cfg)))
    # Appendix A: Go2 checkpoints are the last checkpoint of each run (3M / 1T / 1M; the 3T loader is read above)
    for a in ARCHS[1:]:
        ok, ups = True, set()
        for n in NRD[a]:
            c, e = load_json(d, f"{A}/nrd/{n}/complete.json"), load_json(d, f"{A}/nrd/{n}/export.json")
            ok &= c["complete"] and e["source_sha256"] == c["checkpoint_sha256"]
            ok &= e["export_sha256"] == h["models"][n]["checkpoint_sha256"] == g[n]["checkpoint_sha256"]  # evaluated loader
            ups.add(c["update"])
        rows.append(claim(f"go2.last_checkpoint.{a}", f"Appendix A: Go2 {a} loaders come from the last checkpoint of "
                                                      "each run", ok and len(ups) == 1, f"update {sorted(ups)}"))
    c = load_json(d, FRESHB_COMPLETE)
    rows.append(claim("go2.last_checkpoint.3T", "Appendix A: Go2 3T (released FRESH-b) loader is the last update",
                      c["complete"] and upd == c["update"] and h["models"]["FRESH-b"]["checkpoint_sha256"] == rel_nrd,
                      f"loader update {upd}, run ended at {c['update']}"))
    # 3T seeds 61, 63, 64: the gate record names the update stored in the evaluated loader (same SHA-256 as Table 3's)
    ok, det = True, []
    for n in ("FRESH-a", "FRESH-c", "FRESH-d"):
        c = load_json(d, f"{A}/nrd/fresh_{n[-1]}/complete.json")
        ok &= c["complete"] and g[n]["update"] == c["update"] and g[n]["checkpoint_sha256"] == h["models"][n]["checkpoint_sha256"]
        det.append(f"{n} loader {g[n]['update']} / run {c['update']}")
    rows.append(claim("go2.last_checkpoint.3T_other", "Appendix A: Go2 3T seeds 61, 63, 64 loaders are the last update",
                      ok, ", ".join(det)))
    return rows
