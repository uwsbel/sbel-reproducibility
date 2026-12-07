"""Architecture study, Go2 on sand: Table tab:architecture (Go2 rows and note d), the Chrono column of the Go2 block
of Table tab:architecture-policies, Fig. fig:architecture (f), and the Go2 values of Secs. VI-A, VI-E, VI-F and App. A.

Records (HF dataset uwsbel/NeDM):
  go2_sand_finetune/arch_ablation/...                      the Go2 architecture study (rev ad2172e1; see its README.md)
  go2_sand_finetune/nrd/gates/candidate_runs/FRESH-b/...   released gate record of the 3T seed-62 NRD (ee97b73e)
  go2_sand_finetune/nrd/fresh_b/export/...loader.pt        released 3T seed-62 NRD (ee97b73e), read without torch
  go2_sand_finetune/arch_ablation/code/go2nrd_abl-go2-arch_564680b.tar.gz
                                                           gate spec, windows and gate code of the 16 gate records
                                                           (read with tarfile; nothing is extracted or run)

3T = FRESH-a..d (training seeds 61-64), 3M / 1T / 1M = go2_<arch>_s61..s64. Policies of Table tab:architecture-policies:
abl3tctl (3T row; abl3tctl_s81 is the released policy), abl3m, abl1t, abl1m, three PPO runs (seeds 81-83) each.
"""
import collections
import hashlib
import json
import math
import pickle
import tarfile
import zipfile

import numpy as np

from .common import eq, load_json, num, path
from .go2 import stall_definition

A = "go2_sand_finetune/arch_ablation"
FRESHB_GATE = "go2_sand_finetune/nrd/gates/candidate_runs/FRESH-b/gate_results.json"
FRESHB_LOADER = "go2_sand_finetune/nrd/fresh_b/export/nrd_v3_FRESH-b_loader.pt"
FRESHB_COMPLETE = "go2_sand_finetune/nrd/fresh_b/complete.json"
ARCH_TAR = f"{A}/code/go2nrd_abl-go2-arch_564680b.tar.gz"
ARCH_M = "go2nrd_abl-go2-arch_564680b/arch_ablation/gates/"
ARCH_GATE = {"gatelib.py": "gatelib.py", "common.py": "diag/common.py", "open_loop.py": "diag/open_loop.py",
             "gates_v1.json": "gates_v1.json", "windows_v1.json": "windows_v1.json"}

ARCHS = ("3T", "3M", "1T", "1M")
SEEDS = (61, 62, 63, 64)
NRD = {"3T": [f"FRESH-{x}" for x in "abcd"], **{a: [f"go2_{a.lower()}_s{s}" for s in SEEDS] for a in ARCHS[1:]}}
POLICY = {"3T": "abl3tctl", "3M": "abl3m", "1T": "abl1t", "1M": "abl1m"}       # Table tab:architecture-policies rows
PPO_SEEDS = (81, 82, 83)
REALISTIC = {("medium", "flat"), ("medium", "relief"), ("firm", "relief")}   # medium flat, medium/firm uneven

T5 = "Table 2 (tab:architecture), Go2"
T6 = "Table 3 (tab:architecture-policies), Go2, Chrono CRM"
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
    for where in (f"{T5} note d and Sec. VI-E: mean of four training seeds", "Sec. VI-A: each Go2 variant has four "
                  "training seeds", f"{FIGF} caption: mean of four training seeds"):
        rows.append(eq("go2.seeds", where, "4", min(per_arch[a.lower()] for a in ARCHS)))
    med = {a: 1e3 * np.array([lat[n]["position_xy_m"]["median"] for n in NRD[a]]) for a in ARCHS}  # [seed, step] mm
    printed = {i02: ("0.2 s", ["4.8", "4.7", "4.2", "4.1"]), i2: ("2 s", ["89.9", "85.6", "134.8", "125.1"])}
    mean = {}
    for i, (t, cells) in printed.items():
        for a, p in zip(ARCHS, cells):
            mean[(a, i)] = med[a][:, i].mean()
            rows.append(num(f"go2.pos_{t.replace(' ', '')}.{a}", f"{T5}, base position after {t}, median (mean of 4 seeds), {a}", p,
                            mean[(a, i)]))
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
    for where in ("Sec. VI-E text", "Sec. I introduction", "Sec. X conclusion"):
        rows.append(claim("go2.order_flip", f"{where}: order of the Go2 variants changes with the rollout horizon",
                          flip, f"0.2 s one {max(one(i02)):.2f} < three {min(three(i02)):.2f} mm; "
                                f"2 s one {min(one(i2)):.1f} > three {max(three(i2)):.1f} mm"))
    rows.append(num("go2.trunk_ratio", "Sec. VI-F text: 3M / 3T median error after 2 s", "0.95",
                    mean[("3M", i2)] / mean[("3T", i2)]))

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
        rows.append(claim(f"go2.nrd_pick.{a}", f"Sec. VI-E text: {a} PPO runs in the one NRD of the four with the "
                                               "smallest validation stalled-share gap", used == {g[pick]["checkpoint_sha256"]},
                          f"{pick}, gap {gaps[pick]:.3f}; others " + ", ".join(f"{v:.3f}" for n, v in gaps.items() if n != pick)))

    # ---- the rule behind the 'stalled' field of the 16 records: gate spec, frozen windows and gate code (archive)
    with tarfile.open(path(d, ARCH_TAR), "r:gz") as t:
        b = {k: t.extractfile(ARCH_M + v).read() for k, v in ARCH_GATE.items()}
    sha = {k: hashlib.sha256(v).hexdigest() for k, v in b.items()}
    ok = all(g[n]["gates_sha256"] == sha["gates_v1.json"] and g[n]["windows_sha256"] == sha["windows_v1.json"]
             and all(g[n]["code_sha256"][k] == sha[k] for k in ("gatelib.py", "common.py", "open_loop.py")) for n in g)
    rows.append(claim("go2.stall.code", "Sec. VI-E text: the 16 gate records name the gate spec, windows and gate "
                      "code of the archive (stalled field)", ok, ", ".join(f"{k} {v[:8]}" for k, v in sha.items())))
    s = stall_definition(json.loads(b["gates_v1.json"]))
    W = "Sec. VI-E text, stalled 4 s window as defined in Sec. V-C"
    rows += [num("go2.stall.window_s", f"{W}: window length (s)", "4", s["window_s"]),
             num("go2.stall.lat_min", f"{W}: lateral command at least 0.3 m/s", "0.3", s["lat_min"]),
             num("go2.stall.tol", f"{W}: command within 0.1 of its window mean", "0.1", s["tol"]),
             num("go2.stall.lead_s", f"{W}: 1 s before the window", "1", s["lead_s"]),
             num("go2.stall.threshold", f"{W}: below 20% of the commanded lateral speed", "20", s["stall"], 100)]
    win = json.loads(b["windows_v1.json"])
    rows.append(eq("go2.stall.val_windows", "Sec. VI-E text: NRD pick on the 245 validation windows (frozen list, "
                   "and n of g2_val in all 16 records)", "245",
                   len(win["g2_val"]["4s"]) if all(g[n]["g2_val"]["4s"]["teacher_recorded_noise"]["all"]["n"]
                                                   == len(win["g2_val"]["4s"]) for n in g) else -1))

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
    n_real = len(episodes("teacher", True))
    rows.append(eq("go2.suite.n_real", "Sec. VI-E text: 48 episodes per policy on the three realistic cells", "48", n_real))
    rows.append(eq("go2.suite.commands", "Sec. VI-E text: eight commands per cell", "8",
                   len({k[4] for k in cells if (k[0], k[1]) in REALISTIC})))
    rows.append(eq("go2.suite.repeats", "Sec. VI-E text: two repeats of the realistic cells", "2",
                   len({k[3] for k in cells if (k[0], k[1]) in REALISTIC})))
    r2 = {(k[0], k[1]) for k in cells if k[3] == "r2"}      # the plan that repeats only the realistic cells
    rows.append(claim("go2.suite.realistic_cells", "Sec. VI-E text: three realistic cells (medium flat, medium uneven, "
                      "firm uneven) = the cells of the repeat plan r2", r2 == REALISTIC,
                      ", ".join(f"{s} {b}" for s, b in sorted(r2))))
    seeds = {}
    for r in agg["roles"]:
        if r != "teacher":
            arm_, s_ = r.rsplit("_s", 1)
            seeds.setdefault(arm_, set()).add(int(s_))
    for where in ("Sec. VI-E text: three PPO fine-tuning runs of every variant",
                  f"{T6} caption: mean [range] of three PPO runs"):
        rows.append(eq("go2.suite.runs", where, "3",
                       min(len(seeds.get(a, ())) for a in POLICY.values())
                       if all(seeds.get(a) == set(PPO_SEEDS) and all(len(episodes(r, True)) == n_real for r in roles(a))
                              for a in POLICY.values()) else f"{ {a: sorted(seeds.get(a, ())) for a in POLICY.values()} }"))
    # Sec. VI-E: the rest of a hold counts as stuck after a fall, not after an exit from the bed (stuck_fp_s).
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
    rows.append(claim("go2.suite.stuck_rule", "Sec. VI-E text: here the rest of a hold counts as stuck after a fall but "
                      "not after an exit from the sand bed", n_bad == 0 and n_fall > 0 and n_exit > 0,
                      f"{n_fall} fall-only and {n_exit} exit-only blocks, {n_bad} inconsistent"))
    table = {"3T": ("0.25", "0.22", "0.28"), "3M": ("0.28", "0.27", "0.30"), "1T": ("0.40", "0.35", "0.48"),
             "1M": ("0.27", "0.24", "0.31")}
    stuck = {}
    for a, (pm, plo, phi) in table.items():
        sc = [ratio(r) for r in roles(POLICY[a])]
        stuck[a] = sc
        rows.append(num(f"go2.stuck.{a}.mean", f"{T6}, {a}, stuck-time ratio, mean", pm, np.mean(sc)))
        rows.append(num(f"go2.stuck.{a}.lo", f"{T6}, {a}, stuck-time ratio, range low", plo, min(sc)))
        rows.append(num(f"go2.stuck.{a}.hi", f"{T6}, {a}, stuck-time ratio, range high", phi, max(sc)))
    rows.append(num("go2.stuck.base", f"{T6}, base, stuck-time ratio", "1", ratio("teacher")))
    # Sec. VI-E text: the worded comparisons
    rng3 = (min(stuck["3T"]), max(stuck["3T"]))
    disjoint = lambda a: max(stuck[a]) < rng3[0] or min(stuck[a]) > rng3[1]
    rows.append(claim("go2.text.only_1t_differs", "Sec. VI-E text: only the range of the 1T does not overlap that of the 3T",
                      disjoint("1T") and not disjoint("3M") and not disjoint("1M"),
                      ", ".join(f"{a} {min(v):.3f}-{max(v):.3f}" for a, v in stuck.items())))
    m = {a: np.mean(v) for a, v in stuck.items()}
    rows.append(claim("go2.text.1m_close", "Sec. VI-E robot paragraph: in Chrono, the 1M had a stuck-time ratio close "
                      "to those of the three-network policies (between the 3T and 3M means)",
                      min(m["3T"], m["3M"]) <= m["1M"] <= max(m["3T"], m["3M"]),
                      ", ".join(f"{a} {v:.3f}" for a, v in m.items())))
    rig = load_json(d, f"{A}/selection_suite/rigid_results_ablsel1.json")["per_role"]
    falls = sum(rig[r]["falls"] for a in ARCHS for r in roles(POLICY[a]))
    rows.append(eq("go2.text.rigid_falls", "Sec. VI-E text: on rigid ground in MuJoCo, no policy fell (the 12 policies "
                   "of Table 3)", "0", falls))
    rel_nrd = sha256_file(path(d, FRESHB_LOADER))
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
    rows.append(eq("go2.shape.3M", "Sec. VI-A text: Go2 3M, two-block residual MLP of width 256 in place of each "
                   "Transformer encoder (core, collision, contact)", "two blocks of width 256",
                   "two blocks of width 256" if same_cfg and all(nb == 2 and w == {256} for nb, w in shape.values())
                   else f"same arch_config in the four seeds: {same_cfg}; "
                   + "; ".join(f"{k} {nb} blocks, width {sorted(w)}" for k, (nb, w) in shape.items())))
    cfg =[load_json(d, f"{A}/nrd/{n}/complete.json")["lineage"]["arch_config"] for n in NRD["1T"]]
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
    # 3T seeds 61, 63, 64: the gate record names the update stored in the evaluated loader (same SHA-256 as Table 2's)
    ok, det = True, []
    for n in ("FRESH-a", "FRESH-c", "FRESH-d"):
        c = load_json(d, f"{A}/nrd/fresh_{n[-1]}/complete.json")
        ok &= c["complete"] and g[n]["update"] == c["update"] and g[n]["checkpoint_sha256"] == h["models"][n]["checkpoint_sha256"]
        det.append(f"{n} loader {g[n]['update']} / run {c['update']}")
    rows.append(claim("go2.last_checkpoint.3T_other", "Appendix A: Go2 3T seeds 61, 63, 64 loaders are the last update",
                      ok, ", ".join(det)))
    return rows
