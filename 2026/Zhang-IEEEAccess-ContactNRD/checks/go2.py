"""Go2 on sand: printed values recomputed from the released records.

Scope: Sec. VIII-B (results_hardware.tex, Go2 subsection) with Table tab:go2 and the captions of Figs. fig:go2 and
fig:go2-real; Appendix B (app:sel-go2, app:sel-tracker); the Go2 text of Sec. V-C; the Go2 row of Table tab:cases;
the robot block of Table tab:architecture-policies and the robot paragraph of Sec. VI-E; and the robot crossing times
in the abstract, the introduction, the conclusion and the Fig. 1 label.

Records (HF uwsbel/NeDM, go2_sand_finetune/):
  arch_ablation/heldout_suite/   held-out Chrono suite run 'ablq3t' of the released policy (abl3tctl_s81 = 3T, PPO
                                 seed 81): decision_ablq3t.json, episodes_ablq3t.json, RELEASE.json, logs/
  eval/eval_suite_v2/suite_v2.json   held-out suite design (commands, repeats, thresholds, uneven-bed recipe)
  arch_ablation/selection_suite/ MuJoCo rigid check (rigid_results_ablsel1.json), candidates_abl.json
  arch_ablation/ppo/             PPO run of the released policy (3T, seed 81): config.json
  nrd/gates/, nrd/reports/ NRD acceptance gate (gate_results.json, gate_verdict.json of four seeds, waiver, frozen
                           windows windows_v1.json)
  code/study_scripts_lateral_stuck_20261108.tar.gz   gate spec and gate code of the stalled-window rule (read with
                           tarfile; nothing is extracted or run)
  data/lateral_crm_v2_test_hip/unified_data.npz       the 60 test episodes of the gate (stalled-window rebuild)
  nrd/fresh_b/, data/      NRD run records, split manifest, plan statistics, system.json
  eval/mechanism/          failure mechanism
  robot_20261211/          robot test of 2026-12-11 (tracker CSVs, processing script, processed outputs, session.json)
GitHub harryzhang1018/legged_rl_deploy @ 4797c1b0: deploy ONNX and config.yaml of the five robot policies.
"""
import csv
import datetime
import hashlib
import importlib.util
import json
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from .common import eq, load_json, num, path

G = "go2_sand_finetune/"
ROBOT = G + "robot_20261211/"
HO = G + "arch_ablation/heldout_suite/"
DEPLOY = "github/harryzhang1018/legged_rl_deploy/policies/go2/"
PACKAGES = {"Base": "unitree_rl_mjlab", "1M": "nrd_finetune_lateral_arch1m_seed81",
            "1T": "nrd_finetune_lateral_arch1t_seed81", "3M": "nrd_finetune_lateral_arch3m_seed81",
            "3T": "nrd_finetune_lateral_arch3t_seed81"}
FT = ("1M", "1T", "3M", "3T")                     # fine-tuned robot policies
REL = "abl3tctl_s81"                               # the released policy: 3T, first PPO run (seed 81)
PPO_RUNS = {"3T": "go2ppo_3t_ctl_s81", "3M": "go2ppo_3m_s81", "1T": "go2ppo_1t_s81", "1M": "go2ppo_1m_s81"}
REAL = (("medium", "flat"), ("medium", "relief"), ("firm", "relief"))
CELL = {("medium", "flat"): "medium flat", ("medium", "relief"): "medium uneven", ("firm", "relief"): "firm uneven"}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def near(cid, where, printed, value, step):
    """'near X': the recomputed value rounded to the nearest `step` equals X."""
    r = round(value / step) * step
    return {"id": cid, "where": where, "printed": printed, "recomputed": f"{value:.1f} (nearest {step:g}: {r:g})",
            "ok": float(printed) == r}


def claim(cid, where, ok, detail):
    """A worded claim checked from the records: printed 'yes', recomputed 'yes'/'no' plus the numbers behind it."""
    r = eq(cid, where, "yes", "yes" if ok else "no")
    r["recomputed"] = f"{r['recomputed']} ({detail})"
    return r


def released_onnx(d):
    return next(r["onnx_sha256"] for r in load_json(d, HO + "RELEASE.json")["released"] if r["name"] == REL)


# ----------------------------------------------------------------------------------------- held-out Chrono suite
def heldout(d):
    rows = []
    dec = load_json(d, HO + "decision_ablq3t.json")
    eps = load_json(d, HO + "episodes_ablq3t.json")["episodes"]
    suite = load_json(d, G + "eval/eval_suite_v2/suite_v2.json")
    B, P = dec["blocks"], dec["planned_e1_s"]
    T, W = "Table 7 (tab:go2)", "Sec. VIII-B held-out text"

    def blk(role, cell, r):
        return B[f"r{r}|{role}|{cell[0]}|{cell[1]}"]

    sha = _sha(path(d, G + "eval/eval_suite_v2/suite_v2.json"))
    rows.append(claim("heldout.suite_file", f"{W}: the run used the suite of suite_v2.json (SHA-256 in the decision "
                      "and episode records)", dec["suite_sha256"] == sha and {e["record_suite_sha256"] for e in eps} == {sha},
                      f"suite_v2.json {sha[:8]}, decision {dec['suite_sha256'][:8]}"))
    printed = {("medium", "flat"): ("120.2", "14.8", "0.12"), ("medium", "relief"): ("130.7", "45.3", "0.35"),
               ("firm", "relief"): ("96.9", "13.8", "0.14")}
    for c in REAL:
        b = statistics.fmean(blk("teacher", c, r)["e1"] for r in range(3))
        f = statistics.fmean(blk(REL, c, r)["e1"] for r in range(3))
        pb, pf, pr = printed[c]
        rows += [num(f"heldout.{c[0]}_{c[1]}.base", f"{T}, {CELL[c]}, base (s)", pb, b),
                 num(f"heldout.{c[0]}_{c[1]}.ft", f"{T}, {CELL[c]}, fine-tuned (s)", pf, f),
                 num(f"heldout.{c[0]}_{c[1]}.ratio", f"{T}, {CELL[c]}, ratio", pr, f / b)]
    pairs = [(blk("teacher", c, r), blk(REL, c, r)) for c in REAL for r in range(3)]
    ratio = sum(f["e1"] for _, f in pairs) / sum(b["e1"] for b, _ in pairs)
    better = sum(f["e1"] < b["e1"] for b, f in pairs)
    for where in (f"{T}, realistic cells", f"{W} (0.213 of the base value)", "Sec. I introduction (0.213)"):
        rows.append(num("heldout.ratio_realistic", where, "0.213", ratio))
    rows += [eq("heldout.blocks_better.text", f"{W}, less stuck time in each of the nine realistic blocks", 9, better),
             eq("heldout.blocks_total", "Fig. 4 (fig:go2) caption (b), nine realistic blocks", 9, len(pairs))]
    plus = sum(f["e1_plus"] for _, f in pairs) / sum(b["e1_plus"] for b, _ in pairs)
    minus = sum(f["e1_minus"] for _, f in pairs) / sum(b["e1_minus"] for b, _ in pairs)
    rows += [num("heldout.ratio_plus_y", f"{W}, ratio toward +y", "0.30", plus),
             num("heldout.ratio_minus_y", f"{W}, ratio toward -y", "0.12", minus)]
    # lateral progress per unit command, from the segments of the episode records (realistic cells)
    prim = [e for e in eps if (e["soil"], e["bed"]) in REAL]
    prog = {}
    for role, pp, pm in (("teacher", "0.17", "0.20"), (REL, "0.68", "0.94")):
        acc = {1: [0.0, 0.0], -1: [0.0, 0.0]}
        for e in prim:
            if e["role"] != role:
                continue
            for s in e.get("segments") or []:
                if s["axis"] == "lateral":
                    acc[int(s["sign"])][0] += s["progress_m"]
                    acc[int(s["sign"])][1] += s["commanded_m"]
        prog[role] = (acc[1][0] / acc[1][1], acc[-1][0] / acc[-1][1])
        lab = "base" if role == "teacher" else "fine-tuned"
        rows += [num(f"heldout.progress_plus.{role}", f"{T}, progress/command +y, {lab}", pp, prog[role][0]),
                 num(f"heldout.progress_minus.{role}", f"{T}, progress/command -y, {lab}", pm, prog[role][1])]
    # soft stress cells: wrong-way segments toward -y and early stops
    soft = [e for e in eps if e["soil"] == "soft"]
    for role, pw in (("teacher", 0), (REL, 4)):
        segs = [s for e in soft if e["role"] == role for s in e["segments"] if s["axis"] == "lateral" and s["sign"] < 0]
        ww = sum(bool(s["wrong_way"]) for s in segs)
        lab = "base" if role == "teacher" else "fine-tuned"
        rows.append(eq(f"heldout.wrong_way_soft_minus.{role}", f"{T}, wrong-way segments, soft -y, {lab}", pw, ww))
        if role == REL:
            rows += [eq("heldout.wrong_way_soft_minus.segments", f"{T}, wrong-way segments (of 16)", 16, len(segs)),
                     eq("heldout.wrong_way_soft_minus.text", f"{W}, wrong way in 4 of 16 segments toward -y", 4, ww),
                     eq("heldout.wrong_way_soft_minus.text_n", f"{W}, of 16 segments toward -y", 16, len(segs))]
    early = {r: sum(e["early_termination"] for e in soft if e["role"] == r) for r in ("teacher", REL)}
    nsoft = sum(e["role"] == REL for e in soft)
    rows += [eq("heldout.soft_early.ft", f"{W}, stopped early in 15 of 32 (fine-tuned)", 15, early[REL]),
             eq("heldout.soft_early.n", f"{W}, of 32 soft episodes", 32, nsoft),
             eq("heldout.soft_early.base", f"{W}, base policy 16", 16, early["teacher"])]
    # power and action rate, means over the realistic episodes
    pw = {r: statistics.fmean(e["mech_power_w"] for e in prim if e["role"] == r) for r in ("teacher", REL)}
    ar = {r: statistics.fmean(e["action_rate_rms"] for e in prim if e["role"] == r) for r in ("teacher", REL)}
    for where in (f"{T}, power (relative)", f"{W}, cost limit exceeded (1.64, power)"):
        rows.append(num("heldout.power_ratio", where, "1.64", pw[REL] / pw["teacher"]))
    for where in (f"{T}, action rate (relative)", f"{W}, cost limit exceeded (1.44, action rate)"):
        rows.append(num("heldout.action_rate_ratio", where, "1.44", ar[REL] / ar["teacher"]))
    rows += [num("heldout.power_base", f"{T}, power, base (relative)", "1.00", pw["teacher"] / pw["teacher"]),
             num("heldout.action_rate_base", f"{T}, action rate, base (relative)", "1.00", ar["teacher"] / ar["teacher"])]
    # falls in the realistic cells
    n_ft = sum(e["role"] == REL for e in prim)
    falls = [e for e in prim if e["role"] == REL and e["fell"]]
    by_cell = [sum((e["soil"], e["bed"]) == c for e in falls) for c in (("medium", "relief"), ("firm", "relief"))]
    rows += [eq("heldout.falls_ft", f"{W}, fell in 6 of the 72 realistic episodes", 6, len(falls)),
             eq("heldout.episodes_ft", f"{W}, of the 72 realistic episodes", 72, n_ft),
             eq("heldout.falls_cell", f"{W}, five on medium uneven sand and one on firm uneven sand", "5,1",
                ",".join(str(n) for n in by_cell)),
             claim("heldout.falls_uneven", f"{W}, all six falls occurred on the uneven beds",
                   all(e["bed"] == "relief" for e in falls), ", ".join(sorted(CELL[(e['soil'], e['bed'])] for e in falls))),
             eq("heldout.falls_base", f"{W}, base policy fell in none", 0,
                sum(bool(e["fell"]) for e in prim if e["role"] == "teacher")),
             eq("heldout.flat_episodes", f"{W}, medium flat sand: 24 episodes of the released policy", 24,
                sum(e["role"] == REL and (e["soil"], e["bed"]) == ("medium", "flat") for e in prim)),
             eq("heldout.flat_falls", f"{W}, on medium flat sand the released policy fell in none of its episodes", 0,
                sum((e["soil"], e["bed"]) == ("medium", "flat") for e in falls))]
    # uneven beds: berms across the path and mounds and dips (suite_v2.json relief recipe)
    rec = suite["beds"]["relief"]["recipe"]
    bumps = rec["mound_height_m"] + rec["dip_height_m"]
    rows += [num("suite.berm_lo", f"{W}, berms 3-5 cm high (low end)", "3", min(rec["berm_heights_m"]), 100),
             num("suite.berm_hi", f"{W}, berms 3-5 cm high (high end)", "5", max(rec["berm_heights_m"]), 100),
             num("suite.berm_every", f"{W}, berms every 1.1 m", "1.1", rec["berm_every_m"]),
             num("suite.bump_lo", f"{W}, mounds and dips of 2-4 cm (low end)", "2", min(bumps), 100),
             num("suite.bump_hi", f"{W}, mounds and dips of 2-4 cm (high end)", "4", max(bumps), 100)]
    # gates and verdict
    g = dec["gates"][REL]
    th = suite["thresholds"]
    rows += [eq("heldout.G1", f"{W}, stuck-time gate passed", True, bool(g["G1"].get("pass", g["G1"]["ratio"] <= th["G1"]["ratio_max"]))),
             eq("heldout.failed_gates", f"{W}, the gate on wrong-way motion on soft sand (G2) and the gate on early stops "
                "(G3) failed; cost limit (S1) exceeded", "G2,G3,S1", ",".join(g["failed_gates"])),
             eq("heldout.verdict", f"{W}, suite does not confirm the policy", "NOT_CONFIRMED", g["verdict"]),
             num("heldout.cost_limit", f"{W}, cost limit 1.25", "1.25", th["S1"]["power_ratio_max"]),
             num("heldout.cost_limit_ar", f"{W}, cost limit 1.25 (action rate)", "1.25", th["S1"]["action_rate_ratio_max"])]
    # suite design
    e1_cases = [k for k, v in suite["commands"].items() if k in suite["endpoints"]["E1"]]
    lat = [abs(s[3]) for k in e1_cases for s in suite["commands"][k]["segments"]]
    flat_cases = [c for c in suite["cases"] if c["bed_kind"] == "flat"]
    planned = sum(s["planned_window_s"] for c in flat_cases if c["scoring"].get("e1")
                  for s in c["scoring"]["segments"])
    rows += [eq("suite.lateral_commands", f"{W}, seven lateral commands", 7, len(e1_cases)),
             num("suite.lat_min", f"{W}, lateral commands 0.35-0.45 m/s (low end)", "0.35", min(lat)),
             num("suite.lat_max", f"{W}, lateral commands 0.35-0.45 m/s (high end)", "0.45", max(lat)),
             num("suite.fwd", f"{W}, forward reference at 0.35 m/s", "0.35", suite["commands"]["fwd_p035"]["segments"][0][2]),
             eq("suite.commands", f"{W}, eight commands", 8, len(suite["commands"])),
             eq("suite.repeats", f"{W}, three repeats", 3, len(suite["cohorts"]["primary"]["repeats"])),
             eq("suite.cells", f"{W}, three realistic cells", 3, len(suite["cohorts"]["primary"]["cells"])),
             eq("suite.episodes", f"{W}, 72 episodes per policy (3 x 8 x 3)", 72,
                len(suite["cohorts"]["primary"]["cells"]) * len(suite["commands"]) * len(suite["cohorts"]["primary"]["repeats"])),
             eq("suite.repeats.caption", f"{T} caption, mean over three repeats", 3, len({k.split('|')[0] for k in B}))]
    shifts = sorted(suite["repeats"][r]["loop_cnt0"] * suite["evaluator"]["protocol"]["ll_dt"] * 1000
                    for r in suite["cohorts"]["primary"]["repeats"])
    for p, v in zip(("0", "5", "15"), shifts):
        rows.append(num(f"suite.phase_shift_{p}ms", f"{W}, repeats shift the policy phase by 0, 5, and 15 ms", p, v))
    rows += [num("suite.stuck_threshold", f"{W}, lateral speed below 40% of the command", "40", 100 * th["stuck_ratio"]),
             num("suite.window", f"{W}, 1 s windows", "1", th["window_s"])]
    for where in (f"{T} caption, 136 s of planned lateral time", "Fig. 4 (fig:go2) caption (b), 136 s"):
        rows.append(num("suite.planned_s", where, "136", planned))
    rows.append(num("suite.planned_s.decision", f"{T} caption, 136 s (decision record)", "136", P))
    return rows


# ------------------------------------------------------------------------------------- NRD gate and NRD facts
def nrd(d):
    rows = []
    gr = load_json(d, G + "nrd/gates/candidate_runs/FRESH-b/gate_results.json")
    s = gr["g2_test"]["4s"]["teacher_recorded_noise"]["all"]["stalled"]
    V = "Sec. V-C 'Go2 on sand' text"
    rows += [num("gate.stalled_nrd", f"{V}, stalled 4 s windows, NRD (%)", "33.2", s["pred"], 100),
             num("gate.stalled_chrono", f"{V}, stalled 4 s windows, Chrono (%)", "54.2", s["true"], 100),
             num("gate.stalled_chrono.arch", "Sec. VI-E 'Go2 on sand' text, 54.2% in Chrono", "54.2", s["true"], 100)]
    splits = load_json(d, G + "data/splits/splits_lateral_v2.json")
    test = splits["heldout_test"]["crm_lat_v2_test_hip"]["source"]
    rows += [eq("gate.episodes", f"{V}, 60 lateral episodes of its acceptance gate", 60, test["raw_manifest_entries"]),
             num("gate.hours", "Table 1 (tab:cases), Go2 row, lateral gate set 0.27 h", "0.27", test["summary"]["hours"])]
    # gate limit, four seeds, rigid rules
    A = "App. B-B (app:sel-go2)"
    R = "Sec. VIII-B 'The NRD'"
    v = {k: load_json(d, p) for k, p in (("a", G + "nrd/gates/candidate_runs/FRESH-a/gate_verdict.json"),
                                          ("b", G + "nrd/gates/candidate_runs/FRESH-b/gate_verdict.json"),
                                          ("c", G + "nrd/reports/replicate/gate_runs/FRESH-c/gate_verdict.json"),
                                          ("d", G + "nrd/reports/replicate/gate_runs/FRESH-d/gate_verdict.json"))}
    rows += [num("gate.gap", f"{A}, gap 0.210", "0.210", s["abs_gap"]),
             num("gate.gap.verdict", f"{A}, gap 0.210 (verdict record)", "0.210", v["b"]["primary"]["new"]),
             num("gate.limit", f"{A}, limit 0.239", "0.239", v["b"]["primary"]["threshold"]),
             eq("gate.seeds_passing", f"{R}, passed the rule on the share of stalled 4 s windows, the only one of four "
                "training seeds of the same recipe to do so", 1,
                sum(x["primary"]["status"] == "pass" for x in v.values())),
             eq("gate.seeds", f"{R}, four training seeds of the same recipe", 4, len(v)),
             eq("gate.passing_seed_is_fresh_b", f"{R}, the seed that met it is the released NRD", "pass",
                v["b"]["primary"]["status"])]
    rules = {r["id"]: r for r in v["b"]["rules"]}
    vel, rp = rules["G1.rigid.velocity_body_rmse_mps"], rules["G1.rigid.roll_pitch_rmse_rad"]
    failed_g1 = [r for r in v["b"]["rules"] if r["gate"] == "G1" and r["status"] == "fail"]
    rows += [eq("gate.rigid_rules_missed", f"{A} and {R}, missed two rigid-ground accuracy rules", 2, len(failed_g1)),
             num("gate.vel", f"{A}, velocity error 0.0468 m/s", "0.0468", vel["new"]),
             num("gate.vel_limit", f"{A}, against 0.0444 m/s", "0.0444", vel["threshold"]),
             num("gate.rp", f"{A}, roll and pitch error 0.0248 rad", "0.0248", rp["new"]),
             num("gate.rp_limit", f"{A}, against 0.0241 rad", "0.0241", rp["threshold"])]
    waiver = load_json(d, G + "nrd/gates/waiver_v1.json")
    rows.append(eq("gate.waiver", f"{A} and {R}, used under a written waiver (waiver names the FRESH-b loader)",
                   True, "501c9b8d" in waiver["nrd"] and gr["checkpoint_sha256"].startswith("501c9b8d")))
    # NRD falls in the 4 s rollouts of the part of the gate that ranks policies (G5), and over-estimate of the PPO gains
    g5 = gr["g5"]
    soils = [s for s, v in g5.items() if isinstance(v, dict) and isinstance(v.get("teacher"), dict)]   # 3 soils
    pols = sorted(set.intersection(*(set(g5[s]) for s in soils)))
    ns = {g5[s][p]["n"] for s in soils for p in pols}
    falls = {(s, p): g5[s][p]["falls"] * g5[s][p]["n"] for s in soils for p in pols}  # share x rollouts = count
    whole = all(abs(v - round(v)) < 1e-6 for v in falls.values())
    fell = sorted(f"{p} on {s}" for (s, p), v in falls.items() if round(v))
    H = "Sec. VIII-B held-out text, NRD, the part of its acceptance gate that ranks policies (G5 records)"
    rows += [eq("gate.g5_others", f"{H}: the base policy and ten other PPO fine-tunes", 10,
                len(pols) - 1 if "teacher" in pols else f"no base policy in {pols}"),
             eq("gate.g5_n", f"{H}: 384 NRD rollouts on each soil", 384, ns.pop() if len(ns) == 1 else str(sorted(ns))),
             eq("gate.g5_soils", f"{H}: three soils", 3, len(soils)),
             eq("gate.g5_rollouts", f"{H}: 12,672 rollouts", "12,672", sum(g5[s][p]["n"] for s in soils for p in pols)),
             eq("gate.g5_falls", f"{H}: only one of these rollouts ended in a fall", 1,
                round(sum(falls.values())) if whole else f"{sum(falls.values())} (not whole counts)"),
             eq("gate.g5_fall_where", f"{H}: the fall was by the base policy on soft soil", "teacher on soft",
                ", ".join(fell))]
    cells = g5["physics"]["cells"]
    bias = [c["nrd_gain"][p] - c["chrono_gain"][p] for c in cells.values() for p in c["nrd_gain"]]
    bias_soft = [c["nrd_gain"][p] - c["chrono_gain"][p] for k, c in cells.items() if k.startswith("soft")
                 for p in c["nrd_gain"]]
    L = "Sec. VIII-B, last paragraph"
    rows += [eq("gate.gain_policies", "Sec. VIII-B falls paragraph and last paragraph: ten other PPO fine-tunes of the "
                "base policy, run in the NRD and in Chrono CRM (G5 records)", 10,
                len({p for c in cells.values() for p in c["nrd_gain"]})),
             num("gate.gain_bias", f"{L}, NRD overestimated their gains in lateral progress per unit command by 0.28 "
                 "on average", "0.28", statistics.fmean(bias)),
             num("gate.gain_bias_soft", f"{L}, by 0.49 on soft sand", "0.49", statistics.fmean(bias_soft))]
    # NRD training run
    comp = load_json(d, G + "nrd/fresh_b/complete.json")
    lin = load_json(d, G + "nrd/fresh_b/lineage.json")
    sched = re.findall(r"[A-C]\((\d+)\)", lin["run_config"]["schedule"])
    rows += [eq("nrd.three_transformers", f"{R}, three Transformer networks trained from random weights", True,
                gr["lineage"]["architecture"] == "core_collision_contact_three_transformers" and gr["lineage"]["mode"] == "fresh"),
             eq("nrd.updates", f"{R}, 13,500 updates", "13,500", comp["update"]),
             eq("nrd.schedule_total", f"{R}, 13,500 updates (schedule)", "13,500", sum(int(x) for x in sched)),
             eq("nrd.last_updates", f"{R}, the last 1,500 updates (stages B + C)", "1,500", sum(int(x) for x in sched[1:])),
             eq("nrd.lean_stall_terms", f"{R}, the last 1,500 updates add loss terms on lean and on stalls", True,
                lin["run_config"]["short"]["lean_weight"] > 0 and lin["run_config"]["short"]["stall_weight"] > 0)]
    plan = load_json(d, G + "data/reports/lateral_v2/plan_stats_v2.json")
    lift = plan["lateral_stuck_20261108_crm_v2"]["stats"]["v2_episodes"]          # the training plan, not _test
    rows += [eq("nrd.lift", f"{R}, 144 of 384 with an injected higher swing lift", 144, lift["lift_episodes"]),
             eq("nrd.lateral_eps", f"{R}, 144 of 384 with an injected higher swing lift (total)", 384,
                lift["lateral_episodes"])]
    # Table tab:cases, Go2 row
    sysj = load_json(d, G + "data/lateral_crm_v2_test_hip/system.json")
    C = "Table 1 (tab:cases), Go2 row"
    hrs = splits["counts"][lin["budget"]][lin["arm"]]["train"]
    rows += [eq("cases.state", f"{C}, robot state 37", 37, sysj["bodies"][0]["state_dim"]),
             eq("cases.ground_code", f"{C}, 3-value ground code", 3, len(sysj["ground_feature_names"])),
             eq("cases.pairs", f"{C}, four foot-ground pairs", 4, len(sysj["pairs"])),
             eq("cases.actions", f"{C}, 12 joint targets", 12, sysj["bodies"][0]["action_dim"]),
             num("cases.hours_rigid", f"{C}, training pieces, rigid 2.68 h", "2.68", hrs["rigid"]["hours"]),
             num("cases.hours_crm", f"{C}, training pieces, CRM 2.68 h", "2.68", hrs["crm"]["hours"]),
             num("cases.hours_lateral", f"{C}, training pieces, CRM lateral holds 1.99 h", "1.99",
                 hrs["crm_lat_v2_hip"]["hours"] + hrs["crm_lat_v2_cuda"]["hours"]),
             num("cases.hours_total", f"{C}, training pieces 7.34 h", "7.34", sum(x["hours"] for x in hrs.values()))]
    return rows


# --------------------------------------------------------------------------- stalled 4 s window (Sec. V-C): the rule
GATE_RECORD = G + "nrd/gates/candidate_runs/FRESH-b/gate_results.json"
STUDY_TAR = G + "code/study_scripts_lateral_stuck_20261108.tar.gz"
STUDY_M = "study_scripts_lateral_stuck_20261108/studies/lateral_stuck_20261108/"
GATE_CODE = {"gatelib.py": "nrd_v3/gates/gatelib.py", "common.py": "diag/nrd_lateral_fidelity/common.py",
             "open_loop.py": "diag/nrd_lateral_fidelity/open_loop.py"}


def tar_members(p, names):
    """{name: bytes} of archive members; read only, nothing is extracted or run."""
    with tarfile.open(p, "r:gz") as t:
        return {n: t.extractfile(n).read() for n in names}


def stall_definition(spec):
    """Constants of the stalled-window rule in the registered gate spec gates_v1.json (definitions, primary rule)."""
    c, r = spec["definitions"]["command"], spec["definitions"]["ratio"]
    p1 = next(x for x in spec["rules"] if x["id"] == spec["primary_rule"])
    f = lambda pat, s: float(re.search(pat, s).group(1))                       # noqa: E731
    return {"lat_min": f(r"window-mean \|vy\| >= ([0-9.]+) and >= \|vx\|", c),
            "tol": f(r"within ([0-9.]+) of the window mean", c),
            "lead_s": f(r"of the ([0-9.]+) s lead-in", c),
            "stall": f(r"stalled: ratio < ([0-9.]+)", r),
            "window_s": f(r"^g2_test\.([0-9]+)s\.", p1["path"]),
            "quantity": p1["path"]}


def stall_rule(d):
    """Sec. V-C definition of a stalled 4 s window, from the registered gate spec and the gate code that the
    released gate record names (study archive, read with tarfile)."""
    rows = []
    V = "Sec. V-C 'Go2 on sand', stalled 4 s window"
    gr = load_json(d, GATE_RECORD)
    names = {**{k: STUDY_M + v for k, v in GATE_CODE.items()}, "gates_v1.json": STUDY_M + "nrd_v3/gates/gates_v1.json"}
    b = tar_members(path(d, STUDY_TAR), names.values())
    sha = {k: hashlib.sha256(b[v]).hexdigest() for k, v in names.items()}
    rows.append(claim("stall.spec_of_record", f"{V}: rule = registered gate spec named by the gate record",
                      sha["gates_v1.json"] == gr["gates_sha256"], f"gates_v1.json {sha['gates_v1.json'][:8]}"))
    rows.append(claim("stall.code_of_record", f"{V}: the archive holds the gate code that wrote the record's "
                      "'stalled' field", all(sha[k] == gr["code_sha256"][k] for k in GATE_CODE),
                      ", ".join(f"{k} {sha[k][:8]}" for k in GATE_CODE)))
    s = stall_definition(json.loads(b[names["gates_v1.json"]]))
    rows += [eq("stall.quantity", f"{V}: the printed shares are the primary gate quantity (base policy in closed "
                "loop)", "g2_test.4s.teacher_recorded_noise.all.stalled.abs_gap", s["quantity"]),
             num("stall.window_s", f"{V}: window length (s)", "4", s["window_s"]),
             num("stall.lat_min", f"{V}: mean commanded lateral speed at least 0.3 m/s (and at least the forward "
                 "speed)", "0.3", s["lat_min"]),
             num("stall.tol", f"{V}: each command part within 0.1 m/s (0.1 rad/s) of its window mean", "0.1", s["tol"]),
             num("stall.lead_s", f"{V}: over the window and the 1 s before it", "1", s["lead_s"]),
             num("stall.threshold", f"{V}: stalled below 20% of the commanded lateral speed", "20", s["stall"], 100)]
    return rows


def stall_windows(d):
    """Sec. V-C: the printed rule, applied to the released test export, selects the frozen gate windows and gives the
    Chrono share of stalled windows of the gate record (numpy only; the NRD share needs smoke/go2)."""
    V = "Sec. V-C 'Go2 on sand'"
    with np.load(path(d, G + "data/lateral_crm_v2_test_hip/unified_data.npz"), allow_pickle=False) as z:
        cmd, L, fam, act, rob, par = (z[k] for k in ("command", "lengths", "family", "action", "robot",
                                                     "parent_episode_id"))
    idx = load_json(d, G + "data/splits/splits_lateral_v2.json")["heldout_test"]["crm_lat_v2_test_hip"]["indices"]
    frozen = {(w["row"], w["start_record"]) for w in load_json(d, G + "nrd/gates/windows_v1.json")["g2_test"]["4s"]}
    chrono = load_json(d, GATE_RECORD)["g2_test"]["4s"]["teacher_recorded_noise"]["all"]["stalled"]["true"]
    H, lead = 400, 100                       # records of 10 ms: 4 s window, 1 s lead-in; control steps of 20 ms
    win = {}
    for e in map(int, idx):
        if int(fam[e]) in (2, 3):            # probe families (gatelib.PROBE_FAMILIES; none in the test rows)
            continue
        c = cmd[e].astype(np.float64)
        for r in range(110, int(L[e]) - H, 50):          # starts of gatelib.lateral_windows: 1.1 s + 0.5 s j
            ctrl, ld = r + 2 * np.arange(H // 2), r - lead + 2 * np.arange(lead // 2)
            m = c[ctrl].mean(0)
            if abs(m[1]) < 0.3 or abs(m[1]) < abs(m[0]) or (np.abs(c[np.r_[ld, ctrl]] - m).max(0) > 0.1).any() \
                    or not np.isfinite(act[e, ctrl]).all():
                continue
            st = rob[e, r + 2 * np.arange(H // 2 + 1)].astype(np.float64)
            q = st[:, 3:7]                                 # w, x, y, z
            yaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))[:-1]
            v = np.diff(st[:, :2], axis=0) / 0.02
            vy = -np.sin(yaw) * v[:, 0] + np.cos(yaw) * v[:, 1]      # heading-frame lateral speed of the base
            win[(e, r)] = (int(par[e]), (vy * (1.0 if m[1] >= 0 else -1.0)).mean() / abs(m[1]))
    share = np.mean([x < 0.2 for _, x in win.values()])
    return [eq("stall.rebuilt.windows", f"{V}: 262 settled lateral 4 s windows", "262", len(win)),
            eq("stall.rebuilt.parents", f"{V}: from 30 of the 60 episodes", "30", len({p for p, _ in win.values()})),
            claim("stall.rebuilt.frozen", f"{V}: the printed rule selects exactly the frozen gate windows",
                  set(win) == frozen, f"{len(set(win) & frozen)} of {len(frozen)} frozen windows, "
                                      f"{len(set(win) - frozen)} extra"),
            num("stall.rebuilt.chrono", f"{V}: stalled in 54.2% of the windows in Chrono (ratio < 0.2)", "54.2", share,
                100),
            claim("stall.rebuilt.record", f"{V}: equal to the Chrono share of the gate record", share == chrono,
                  f"{share:.6f} vs {chrono:.6f}")]


# --------------------------------------------------------------------------------- PPO recipe and released policy
def policy(d):
    rows = []
    P = G + "arch_ablation/ppo/"
    cfg = load_json(d, P + PPO_RUNS["3T"] + "/config.json")
    F = "Sec. VIII-B 'Fine-tuning'"
    starts = cfg["env"]["start"]["groups"]["share"]
    rows += [num("ppo.stuck_starts", f"{F}, 30% of the NRD episodes with the CRM ground code start from recorded Chrono "
                 "states in which the base policy was stuck", "30", 100 * (starts["stuck"] + starts["stuck_drag"])),
             num("ppo.soft_starts", f"{F}, 15% from soft-soil states", "15", 100 * starts["soft"]),
             eq("ppo.anchor", f"{F}, weakened anchor for lateral commands", True,
                cfg["rewards"]["anchor"]["command_scale"]["lateral"] < cfg["rewards"]["anchor"]["command_scale"]["other"]),
             eq("ppo.gait_terms", f"{F}, swing, foot-drag and lateral-shortfall terms", True,
                all(k in cfg["rewards"]["gait_terms"] for k in ("swing_peak", "foot_drag", "lateral_shortfall")))]
    # the released policy (Sec. VIII-B 'Fine-tuning', App. B-B)
    A = "App. B-B (app:sel-go2)"
    rel = released_onnx(d)
    cand = {c["name"]: c for c in load_json(d, G + "arch_ablation/selection_suite/candidates_abl.json")["candidates"]}
    runs3t = sorted((c["ppo_seed"], n) for n, c in cand.items() if c.get("arch") == "3t_ctl")
    freshb = load_json(d, G + "nrd/gates/candidate_runs/FRESH-b/gate_results.json")["checkpoint_sha256"]
    rows.append(claim("rel.first_3t_run", f"{F} and {A}, the released policy is the first of the three PPO runs of the "
                      "3T, in the released NRD", len(runs3t) == 3 and runs3t[0][1] == REL and cand[REL]["expect_sha256"] == rel
                      and all(cand[n]["nrd_sha256"] == freshb for _, n in runs3t) and cfg["seed"] == runs3t[0][0],
                      f"3T runs {', '.join(f'{n} (seed {s})' for s, n in runs3t)}; released ONNX {rel[:8]}; NRD {freshb[:8]}"))
    # fixed as the released policy before its held-out results were known; ran the held-out suite once
    entry = next(r for r in load_json(d, HO + "RELEASE.json")["released"] if r["name"] == REL)
    fixed = datetime.datetime.fromisoformat(entry["released_at"])
    tz = fixed.tzinfo                                      # sacct times: cluster local time (the -06:00 of the logs)
    ends = [datetime.datetime.fromisoformat(l.split("|")[7]).replace(tzinfo=tz)
            for l in path(d, HO + "logs/sacct_ablq3t.txt").read_text().splitlines() if l.strip()]
    rows.append(claim("rel.fixed_before_results", f"{A}, fixed as the released policy before its held-out results "
                      "were known (RELEASE.json released_at before the end of the first held-out job)", fixed < min(ends),
                      f"released_at {entry['released_at']}, first job end {min(ends).isoformat()}"))
    eps = [e for e in load_json(d, HO + "episodes_ablq3t.json")["episodes"] if e["role"] == REL]
    keys = [(e["plan"], e["soil"], e["bed"], e["command"]) for e in eps]
    rows.append(claim("rel.ran_once", f"{A}, it ran the held-out suite once (one tag, one episode per plan, cell and "
                      "command)", len(keys) == len(set(keys)) and len({e["tag"] for e in eps}) == 1
                      and {e["model_sha256"] for e in eps} == {rel},
                      f"{len(keys)} episodes, tags {sorted({e['tag'] for e in eps})}"))
    # rigid-ground check of the released policy
    W = "Sec. VIII-B held-out text, rigid ground in MuJoCo"
    rig = load_json(d, G + "arch_ablation/selection_suite/rigid_results_ablsel1.json")
    p = rig["pairs"][REL]
    rows += [eq("rigid.paths", f"{W}, 120 development paths", 120, rig["per_role"][REL]["observed"]),
             eq("rigid.paths_planned", f"{W}, 120 development paths (planned)", 120, p["tracking"]["planned_comparisons"]),
             num("rigid.ratio", f"{W}, 0.859 of the base policy's tracking loss", "0.859", p["tracking"]["ratio"]),
             num("rigid.ci_lo", f"{W}, 95% interval 0.838", "0.838", p["tracking"]["fixed_look"]["ratio_ci"][0]),
             num("rigid.ci_hi", f"{W}, 95% interval 0.880", "0.880", p["tracking"]["fixed_look"]["ratio_ci"][1]),
             eq("rigid.falls", f"{W}, no fall", 0, rig["per_role"][REL]["falls"]),
             num("rigid.power", f"{W}, 1.21 times the power", "1.21", p["extra_metrics"]["extra/mech_power_w"]["ratio"]),
             eq("rigid.onnx", f"{W}: the rigid check ran the released ONNX", True,
                rig["roles"][REL]["onnx_sha256"] == rel)]
    return rows


# ------------------------------------------------------------------------------------------ failure mechanism
def mechanism(d):
    rows = []
    M = "Sec. VIII-B 'The failure'"
    res = load_json(d, G + "eval/mechanism/results.json")
    eps = load_json(d, G + "eval/mechanism/data/episodes.json")["rows"]
    # sand: teacher, medium sand, +y 0.3 m/s (Table B1 of eval/mechanism/TABLES.txt, recomputed from the episode rows;
    # lead = feet on the commanded side, LF and LR = indices 0 and 1, as in eval/mechanism/scripts/summarize.py)
    rs = [r for r in eps if r["policy"] == "teacher" and r["soil"] == "medium" and not r["forward"]
          and abs(r["speed"] - 0.3) < 0.05 and r["sign"] == 1.0]

    def lt(key, scale=1.0):
        lead = [statistics.fmean([x for x in r[key][:2] if x is not None]) * scale for r in rs if r.get(key)]
        trail = [statistics.fmean([x for x in r[key][2:] if x is not None]) * scale for r in rs if r.get(key)]
        return statistics.fmean(lead), statistics.fmean(trail)

    hz_sand = lt("step_hz")
    # rigid ground (MuJoCo traces are not in the release): column 'teacher (rigid)' of Table B1 in TABLES.txt
    txt = path(d, G + "eval/mechanism/TABLES.txt").read_text()
    b1 = txt.split("**Table B1.")[1].split("**Table")[0]

    def rigid(label):
        line = next(l for l in b1.splitlines() if l.startswith(f"| {label} |"))
        return [float(x) for x in line.strip("|").split("|")[6].split("/")]

    hz_rigid = rigid("step frequency per foot (Hz)")
    hz = list(hz_sand) + hz_rigid
    rows += [num("mech.step_hz_lo", f"{M}, step rate 1.67-1.68 Hz on rigid ground and on sand (low end)", "1.67", min(hz)),
             num("mech.step_hz_hi", f"{M}, step rate 1.67-1.68 Hz (high end)", "1.68", max(hz)),
             num("mech.reach_sand", f"{M}, leading feet travel 1.8 cm per step on medium sand at 0.3 m/s", "1.8",
                 lt("step_reach_u", 100)[0]),
             num("mech.reach_rigid", f"{M}, against 10.2 cm on rigid ground", "10.2",
                 rigid("lateral foot travel per step, lead / trail (cm)")[0])]
    ds = res["direction_speed"]["medium"]["teacher"]["+y0.3"]
    rows += [num("mech.reach_sand.ds", f"{M}, leading feet 1.8 cm (direction_speed record)", "1.8", ds["reach_lead_cm"])]
    return rows


# ---------------------------------------------------------------------------------------------- robot test
def robot(d):
    rows = []
    trk = sorted(path(d, ROBOT + "tracker").glob("*.csv"))
    proc = path(d, ROBOT + "processed")
    script = path(d, ROBOT + "go2_real_traverse.py")
    session = load_json(d, ROBOT + "session.json")
    sync = json.loads((proc / "video_sync.json").read_text())
    pols = ("base", "1m", "1t", "3m", "3t")
    lab_of = dict(zip(pols, PACKAGES))
    # (0) the processing script, run on the tracker files, writes the released files of processed/ bit for bit.
    #     The script stops at a frame with a tracking fault, so a complete run also shows that no frame has one.
    made = ["summary.json", "traverses.csv"] + [f"{p}_timeseries.csv" for p in pols]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-I", str(script), "--data", str(trk[0].parent), "--out", tmp], check=True,
                       capture_output=True)
        same = sum((Path(tmp) / n).read_bytes() == (proc / n).read_bytes() for n in made)
    rows.append(eq("robot.reprocess", "Sec. VIII-B robot test and App. B-C (app:sel-tracker): go2_real_traverse.py on the "
                   "tracker files finds no frame with a tracking fault and reproduces processed/ (files identical)", 7, same))
    tv = list(csv.DictReader(open(proc / "traverses.csv")))
    summ = json.loads((proc / "summary.json").read_text())
    lo, hi = summ["band_cm"]
    key = f"time_{lo:.0f}_{hi:.0f}_s"
    length = (hi - lo) / 100.0                                   # m
    cmd = session["command"]["lateral_mps"]                      # m/s

    def times(lab, sign, k=key):
        return [float(r[k]) for r in tv if r["policy"] == lab and r["direction"] == sign]

    T = {lab: {s: times(lab, s) for s in ("+y", "-y")} for lab in PACKAGES}
    every = {lab: T[lab]["+y"] + T[lab]["-y"] for lab in PACKAGES}
    med = {lab: {s: statistics.median(T[lab][s]) for s in ("+y", "-y")} for lab in PACKAGES}
    ft = [v for x in FT for v in every[x]]
    three_left = [v for x in ("3M", "3T") for v in T[x]["+y"]]
    one_left = [v for x in ("1M", "1T") for v in T[x]["+y"]]
    ft_right = [v for x in FT for v in T[x]["-y"]]

    # crossing times of all traverses, wherever printed
    for where in ("Abstract", "Sec. I introduction", "Fig. 1 (fig:method) label", "Sec. X conclusion", "Sec. VIII-B 'Outcome'"):
        cmd_where = "Table 3 (tab:architecture-policies) caption" if where.startswith("Fig. 1") else where
        rows += [num("robot.band_m", f"{where}, 1.2 m", "1.2", length),
                 num("robot.command", f"{cmd_where}, lateral command 0.5 m/s (session.json)", "0.5", cmd),
                 num("robot.ft_lo", f"{where}, fine-tuned policies 2.4-5.3 s (low end)", "2.4", min(ft)),
                 num("robot.ft_hi", f"{where}, fine-tuned policies 2.4-5.3 s (high end)", "5.3", max(ft)),
                 num("robot.base_lo", f"{where}, base policy 5.8-7.2 s (low end)", "5.8", min(every["Base"])),
                 num("robot.base_hi", f"{where}, base policy 5.8-7.2 s (high end)", "7.2", max(every["Base"]))]
    O = "Sec. VIII-B 'Outcome'"
    for lab in PACKAGES:
        rows += [eq(f"robot.traverses.{lab}", f"{O}, {lab}: five scored traverses", 5, len(every[lab])),
                 eq(f"robot.left.{lab}", f"{O}, {lab}: three to its left", 3, len(T[lab]["+y"])),
                 eq(f"robot.right.{lab}", f"{O}, {lab}: two to its right", 2, len(T[lab]["-y"]))]
    rows += [eq("robot.ft_traverses", f"{O}, 20 traverses of the four fine-tuned policies", 20, len(ft)),
             num("robot.at_command", f"{O}, the crossing takes 2.4 s at the commanded speed", "2.4", length / cmd),
             claim("robot.all_faster", f"{O} and Sec. I contributions: every crossing of a fine-tuned policy was faster "
                   "than every crossing of the base policy", max(ft) < min(every["Base"]),
                   f"slowest fine-tuned {max(ft):.2f} s, fastest base {min(every['Base']):.2f} s"),
             num("robot.released_lo", f"{O}, the released policy took 2.6-3.6 s (low end)", "2.6", min(every["3T"])),
             num("robot.released_hi", f"{O}, the released policy took 2.6-3.6 s (high end)", "3.6", max(every["3T"])),
             eq("robot.ft_crossings", "Sec. I contributions, faster than the base policy in all 20 of their crossings", 20,
                len(ft))]
    R = "Sec. VIII-B robot text"
    for where in (R,):
        rows += [num("robot.three_left_lo", f"{where}, three-network policies toward +y 2.7-3.9 s (low end)", "2.7", min(three_left)),
                 num("robot.three_left_hi", f"{where}, three-network policies toward +y 2.7-3.9 s (high end)", "3.9", max(three_left)),
                 num("robot.one_left_lo", f"{where}, one-network policies toward +y 3.8-5.3 s (low end)", "3.8", min(one_left)),
                 num("robot.one_left_hi", f"{where}, one-network policies toward +y 3.8-5.3 s (high end)", "5.3", max(one_left)),
                 num("robot.right_lo", f"{where}, fine-tuned policies toward -y 2.4-2.8 s (low end)", "2.4", min(ft_right)),
                 num("robot.right_hi", f"{where}, fine-tuned policies toward -y 2.4-2.8 s (high end)", "2.8", max(ft_right))]

    def speed(v):                                                # mean speed in the band over the commanded speed
        return length / v / cmd

    rows += [num("robot.base_left_lo", f"{R}, base policy toward +y 6.1-6.8 s (low end)", "6.1", min(T["Base"]["+y"])),
             num("robot.base_left_hi", f"{R}, base policy toward +y 6.1-6.8 s (high end)", "6.8", max(T["Base"]["+y"])),
             num("robot.base_right_lo", f"{R}, base policy toward -y 5.8-7.2 s (low end)", "5.8", min(T["Base"]["-y"])),
             num("robot.base_right_hi", f"{R}, base policy toward -y 5.8-7.2 s (high end)", "7.2", max(T["Base"]["-y"])),
             num("robot.base_speed_lo", f"{R}, base policy at 0.33-0.41 of the commanded speed (low end)", "0.33",
                 speed(max(every["Base"]))),
             num("robot.base_speed_hi", f"{R}, base policy at 0.33-0.41 of the commanded speed (high end)", "0.41",
                 speed(min(every["Base"]))),
             num("robot.right_speed_lo", f"{R}, fine-tuned policies toward -y at 0.85-1.02 of the commanded speed (low end)",
                 "0.85", speed(max(ft_right))),
             num("robot.right_speed_hi", f"{R}, fine-tuned policies toward -y at 0.85-1.02 of the commanded speed (high "
                 "end)", "1.02", speed(min(ft_right))),
             num("robot.ratio_left_lo", f"{R}, medians 0.43-0.76 times that of the base policy toward +y (low end)", "0.43",
                 min(med[x]["+y"] for x in FT) / med["Base"]["+y"]),
             num("robot.ratio_left_hi", f"{R}, medians 0.43-0.76 times that of the base policy toward +y (high end)", "0.76",
                 max(med[x]["+y"] for x in FT) / med["Base"]["+y"]),
             num("robot.ratio_right_lo", f"{R}, medians 0.37-0.40 times that of the base policy toward -y (low end)", "0.37",
                 min(med[x]["-y"] for x in FT) / med["Base"]["-y"]),
             num("robot.ratio_right_hi", f"{R}, medians 0.37-0.40 times that of the base policy toward -y (high end)", "0.40",
                 max(med[x]["-y"] for x in FT) / med["Base"]["-y"]),
             num("robot.base_median_left", f"{R}, base policy medians 6.6 and 6.5 s (toward +y)", "6.6", med["Base"]["+y"]),
             num("robot.base_median_right", f"{R}, base policy medians 6.6 and 6.5 s (toward -y)", "6.5", med["Base"]["-y"]),
             num("robot.one_dir.1T", f"{R}, one-network policies 1.8 and 2.1 times as long toward +y as toward -y (1T)",
                 "1.8", med["1T"]["+y"] / med["1T"]["-y"]),
             num("robot.one_dir.1M", f"{R}, one-network policies 1.8 and 2.1 times as long toward +y as toward -y (1M)",
                 "2.1", med["1M"]["+y"] / med["1M"]["-y"]),
             num("robot.three_dir.3T", f"{R}, three-network policies 1.1 times as long toward +y as toward -y (3T)", "1.1",
                 med["3T"]["+y"] / med["3T"]["-y"]),
             num("robot.three_dir.3M", f"{R}, three-network policies 1.1 times as long toward +y as toward -y (3M)", "1.1",
                 med["3M"]["+y"] / med["3M"]["-y"])]
    # five crossings and the four reversals between them: total time, lateral path, time of the crossings alone
    first5, path5, sum5 = {}, {}, {}
    for lab, pol in zip(PACKAGES, pols):
        tr = [r for r in tv if r["policy"] == lab]
        t0, t1 = float(tr[0]["t_start_s"]), float(tr[4]["t_end_s"])
        ts = list(csv.DictReader(open(proc / f"{pol}_timeseries.csv")))
        ys = np.array([float(r["y_smooth_cm"]) for r in ts if t0 <= float(r["t_s"]) <= t1])
        first5[lab], path5[lab] = t1 - t0, float(np.abs(np.diff(ys)).sum()) / 100.0
        sum5[lab] = sum(float(r[key]) for r in tr[:5])
    for where in (R, "Sec. I introduction", "Sec. VI-E robot paragraph", "Sec. X conclusion"):
        for lab, printed in (("Base", "49"), ("1M", "28"), ("1T", "28"), ("3M", "21"), ("3T", "21")):
            rows.append(num(f"robot.first5.{lab}", f"{where}, five crossings and the four reversals between them (from the "
                            f"start of the first crossing to the end of the fifth), {lab} {printed} s", printed, first5[lab]))
    rows += [claim("robot.first5_order", f"{R}: the total time gives the same order as the medians toward +y "
                   "(three-network policies, then one-network policies, then the base policy)",
                   max(first5["3M"], first5["3T"]) < min(first5["1M"], first5["1T"])
                   and max(first5["1M"], first5["1T"]) < first5["Base"]
                   and max(med["3M"]["+y"], med["3T"]["+y"]) < min(med["1M"]["+y"], med["1T"]["+y"])
                   and max(med["1M"]["+y"], med["1T"]["+y"]) < med["Base"]["+y"],
                   ", ".join(f"{lab} {first5[lab]:.2f} s" for lab in ("3M", "3T", "1M", "1T", "Base"))),
             num("robot.path5_lo", f"{R}, lateral path of each run over this time 7.6-8.1 m (displacement after the "
                 "0.6 s moving average, App. B-C; low end)", "7.6", min(path5.values())),
             num("robot.path5_hi", f"{R}, lateral path of each run over this time 7.6-8.1 m (displacement after the "
                 "0.6 s moving average, App. B-C; high end)", "8.1", max(path5.values()))]
    for lab, printed in (("3T", "14.3"), ("3M", "14.9"), ("1T", "18.6"), ("1M", "19.8"), ("Base", "32.5")):
        rows.append(num(f"robot.sum5.{lab}", f"{R}, the five crossings alone, {lab} {printed} s", printed, sum5[lab]))
    # the run: number and length of the traverses, band
    n_tr = [sum(r["policy"] == lab for r in tv) for lab in PACKAGES]
    tp = {lab: summ["policies"][lab]["turning_points_cm"] for lab in PACKAGES}
    dirs = {lab: [r["direction"] for r in tv if r["policy"] == lab] for lab in PACKAGES}
    lengths = [abs(b - a) / 100.0 for lab in PACKAGES for a, b in zip([0.0] + tp[lab][:-1], tp[lab])]
    for where in (R, "Sec. IX-D limits"):
        rows += [eq("robot.traverses_min", f"{where}, five scored traverses per policy (fewest)", 5, min(n_tr)),
                 eq("robot.traverses_max", f"{where}, five scored traverses per policy (most)", 5, max(n_tr))]
    sixth = [lab for lab in PACKAGES if summ["policies"][lab]["not_scored"]]
    rows += [eq("robot.scored", f"{R}, all 25 scored traverses are shown in Fig. 5", 25, len(tv)),
             claim("robot.first_five", f"{R} and App. B-C: the first five traverses of each run are scored, three toward +y "
                   "and two toward -y", all(dirs[lab] == ["+y", "-y", "+y", "-y", "+y"] for lab in PACKAGES)
                   and all([int(r["traverse"]) for r in tv if r["policy"] == lab] == [1, 2, 3, 4, 5] for lab in PACKAGES),
                   "traverses 1 to 5 of each run"),
             eq("robot.sixth", "App. B-C (app:sel-tracker), the runs of the 1M and the 3T continued with a sixth traverse, "
                "which is not scored (summary.json, not_scored)", "1M,3T", ",".join(sixth)),
             eq("robot.sixth_n", "App. B-C (app:sel-tracker), one traverse not scored in each of these two runs", "6,6",
                ",".join(str(x["traverse"]) for lab in sixth for x in summ["policies"][lab]["not_scored"]))]
    start = np.array([summ["policies"][lab]["start_xz_cm"] for lab in PACKAGES])
    apart = max(float(np.linalg.norm(a - b)) for a in start for b in start)
    off = max(abs(v) for lab in PACKAGES for v in summ["policies"][lab]["perp_range_cm"])
    rows += [num("robot.traverse_length_lo", f"{R}, each such walk of 1.5-1.7 m (distance between turning points, low end)",
                 "1.5", min(lengths)),
             num("robot.traverse_length_hi", f"{R}, each such walk of 1.5-1.7 m (distance between turning points, high end)",
                 "1.7", max(lengths)),
             claim("robot.same_start", f"{R}: the five runs started at the same place, within 5 cm (standing positions)",
                   apart <= 5.0, f"largest distance between two standing positions {apart:.1f} cm"),
             near("robot.track_line", f"{R}, the tracker stayed within about 10 cm of the straight line of the track "
                  "(largest offset across the common direction, cm, whole runs)", "10", off, 1.0)]
    for where in (R, "Fig. 5 (fig:go2-real) caption", "Table 3 (tab:architecture-policies) head and caption",
                  "App. B-C (app:sel-tracker)"):
        rows += [eq("robot.band_lo", f"{where}, band starts at 20 cm", 20, lo),
                 eq("robot.band_hi", f"{where}, band ends at 140 cm", 140, hi)]
    rows.append(num("robot.fig5.at_command", "Fig. 5 (fig:go2-real) caption, 2.4 s at the commanded speed", "2.4",
                    length / cmd))
    # Table tab:architecture-policies, Go2 robot block: the crossing times of the five scored traverses, in run order
    TA = "Table 3 (tab:architecture-policies), Go2, real robot"
    printed = {"3T": (("2.8", "3.6", "2.7"), ("2.6", "2.6")), "3M": (("3.0", "2.8", "3.9"), ("2.7", "2.5")),
               "1T": (("5.0", "3.8", "4.6"), ("2.8", "2.4")), "1M": (("5.3", "5.0", "4.7"), ("2.4", "2.4")),
               "Base": (("6.8", "6.6", "6.1"), ("7.2", "5.8"))}
    for lab, (left, right) in printed.items():
        rows += [eq(f"robot.n_left.{lab}", f"{TA} caption, {lab}, traverses toward +y", 3, len(T[lab]["+y"])),
                 eq(f"robot.n_right.{lab}", f"{TA} caption, {lab}, traverses toward -y", 2, len(T[lab]["-y"]))]
        for s, cells in (("+y", left), ("-y", right)):
            for k, (pr, v) in enumerate(zip(cells, T[lab][s])):
                rows.append(num(f"robot.time.{lab}.{s}.{k + 1}", f"{TA}, {lab}, toward {s}, crossing {k + 1} in run order "
                                "(s)", pr, v))
    V = "Sec. VI-E robot paragraph"
    for where in (V, R):
        rows += [num("robot.med_left.3T", f"{where}, three-network medians toward +y 2.8 and 3.0 s (3T)", "2.8", med["3T"]["+y"]),
                 num("robot.med_left.3M", f"{where}, three-network medians toward +y 2.8 and 3.0 s (3M)", "3.0", med["3M"]["+y"]),
                 num("robot.med_left.1T", f"{where}, one-network medians toward +y 4.6 and 5.0 s (1T)", "4.6", med["1T"]["+y"]),
                 num("robot.med_left.1M", f"{where}, one-network medians toward +y 4.6 and 5.0 s (1M)", "5.0", med["1M"]["+y"])]
    rows += [num("robot.vi.right_lo", f"{V}, toward -y the four policies crossed in 2.4-2.8 s (low end)", "2.4", min(ft_right)),
             num("robot.vi.right_hi", f"{V}, toward -y the four policies crossed in 2.4-2.8 s (high end)", "2.8", max(ft_right)),
             num("robot.vi.band_m", f"{V}, the 1.2 m band", "1.2", length),
             num("robot.vi.at_command", f"{V}, 2.4 s at the commanded speed", "2.4", length / cmd),
             num("robot.vi.1m_left_lo", f"{V}, the three crossings of the 1M toward +y 4.7-5.3 s (low end)", "4.7",
                 min(T["1M"]["+y"])),
             num("robot.vi.1m_left_hi", f"{V}, the three crossings of the 1M toward +y 4.7-5.3 s (high end)", "5.3",
                 max(T["1M"]["+y"])),
             num("robot.vi.three_left_lo", f"{V}, the six crossings of the three-network policies toward +y 2.7-3.9 s (low "
                 "end)", "2.7", min(three_left)),
             num("robot.vi.three_left_hi", f"{V}, the six crossings of the three-network policies toward +y 2.7-3.9 s (high "
                 "end)", "3.9", max(three_left)),
             eq("robot.vi.three_left_n", f"{V}, six crossings of the three-network policies toward +y", 6, len(three_left)),
             claim("robot.1m_slower", f"{V}: on the robot the three crossings of the 1M toward +y were all slower than the "
                   "six of the three-network policies", len(T["1M"]["+y"]) == 3 and min(T["1M"]["+y"]) > max(three_left),
                   f"fastest 1M {min(T['1M']['+y']):.2f} s, slowest three-network {max(three_left):.2f} s")]
    # Fig. go2 (c): frames of the traverse toward +y with the median crossing time, of the base and the 3T policy
    FC = "Fig. 4 (fig:go2) (c)"
    labels = {"Base": (("0.0", "0.20"), ("2.8", "0.65"), ("6.6", "1.40")), "3T": (("0.0", "0.20"), ("2.8", "1.40"))}
    lab_err = []                                                 # rounding of the printed time labels (s)
    for lab, pol in (("Base", "base"), ("3T", "3t")):
        fr = [f for f in session["figure_frames"]["frames"] if f["policy"] == lab]
        row = next(r for r in tv if r["policy"] == lab and int(r["traverse"]) == fr[0]["traverse"])
        ts = list(csv.DictReader(open(proc / f"{pol}_timeseries.csv")))
        tt, yy = [float(r["t_s"]) for r in ts], [float(r["y_smooth_cm"]) for r in ts]
        rows += [claim(f"robot.fig4c.{lab}.median", f"{FC}: the {lab} frames are of its traverse toward +y with the median "
                       "crossing time", row["direction"] == "+y" and float(row[key]) == med[lab]["+y"],
                       f"traverse {row['traverse']}, {float(row[key]):.2f} s"),
                 eq(f"robot.fig4c.{lab}.frames", f"{FC}: number of {lab} frames", len(labels[lab]), len(fr)),
                 num(f"robot.fig4c.{lab}.cross", f"{FC}: the last {lab} frame is at the end of the crossing "
                     f"({labels[lab][-1][0]} s)", labels[lab][-1][0], float(row[key]))]
        for f, (t_lab, y_lab) in zip(fr, labels[lab]):
            tq = float(row["t_start_s"]) + f["t_after_start_s"]
            lab_err.append(abs(f["t_after_start_s"] - float(t_lab)))
            rows += [num(f"robot.fig4c.{lab}.{t_lab}.t", f"{FC} label, {lab}, time from the start of the crossing (s)", t_lab,
                         f["t_after_start_s"]),
                     num(f"robot.fig4c.{lab}.{t_lab}.y", f"{FC} label, {lab} at {t_lab} s, displacement (m)", y_lab,
                         float(np.interp(tq, tt, yy)), 0.01),
                     claim(f"robot.fig4c.{lab}.{t_lab}.frame", f"{FC}: the {lab} frame at {t_lab} s is the video frame of "
                           "that tracker time (video time + offset)",
                           abs(f["video_time_s"] + sync[pol]["offset_s"] - tq) <= 0.002
                           and abs(f["tracker_time_s"] - tq) <= 0.002, f"video {f['video_time_s']:.3f} s")]
    mid = next(f for f in session["figure_frames"]["frames"] if f["policy"] == "Base" and 0 < f["t_after_start_s"] < med["Base"]["+y"])
    half_frame = max(0.5 * sync[pol]["video_duration_s"] / sync[pol]["frames"] for pol in ("base", "3t"))
    off_err = max(abs(t["offset_s"] - sync[pol]["offset_s"]) for pol in ("base", "3t") for t in sync[pol]["offset_by_traverse"])
    rows += [num("robot.fig4c.end", f"{FC} caption: the crossing ends at 1.40 m", "1.40", hi, 0.01),
             num("robot.fig4c.start", f"{FC} caption: the crossing starts at the pass through 0.20 m", "0.20", lo, 0.01),
             claim("robot.fig4c.middle", f"{FC} caption: the middle frame of the base policy is at the crossing time of "
                   "the released policy", abs(mid["t_after_start_s"] - med["3T"]["+y"]) <= 0.001,
                   f"frame at {mid['t_after_start_s']:.3f} s, 3T crossing {med['3T']['+y']:.3f} s"),
             claim("robot.fig4c.aligned", f"{FC} caption and App. B-C: a frame and its label agree to within 0.1 s (rounding "
                   "of the label + half a video frame + largest difference between the offset fitted on a single traverse "
                   "and the run offset, base and 3T runs)", max(lab_err) + half_frame + off_err <= 0.1,
                   f"{max(lab_err):.3f} + {half_frame:.3f} + {off_err:.3f} = {max(lab_err) + half_frame + off_err:.3f} s")]
    # Appendix: tracker, band rule, smoothing, second band, order and length of the session, video alignment
    A = "App. B-C (app:sel-tracker)"
    far = [p for lab in PACKAGES for p, s in zip(tp[lab], dirs[lab]) if s == "+y"]
    near_end = [p for lab in PACKAGES for p, s in zip(tp[lab], dirs[lab]) if s == "-y"]

    def rule(a, b):
        return a - max(near_end) >= 10 and min(far) - b >= 10

    rows.append(claim("robot.band_rule", f"{A}: 20-140 cm is the widest band, in steps of 10 cm, whose two ends are 10 cm or "
                      "more from every turning point", rule(lo, hi) and not rule(lo - 10, hi) and not rule(lo, hi + 10),
                      f"turning points: near end at most {max(near_end):.1f} cm, far end at least {min(far):.1f} cm"))
    spec = importlib.util.spec_from_file_location("go2_real_traverse", script)
    g = importlib.util.module_from_spec(spec)
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # write nothing into the data folder
    spec.loader.exec_module(g)
    sys.dont_write_bytecode = keep
    vary = 0.0
    for pol in pols:
        ts = list(csv.DictReader(open(proc / f"{pol}_timeseries.csv")))
        t, y = np.array([float(r["t_s"]) for r in ts]), np.array([float(r["y_lateral_cm"]) for r in ts])
        a = np.array([[e - s for _, s, e in g.traverses(t, y if w == 0 else g.smooth(y, w / 10), lo, hi)[:g.N_SCORED]]
                      for w in range(11)])
        vary = max(vary, float((a.max(axis=0) - a.min(axis=0)).max()))
    rows.append(claim("robot.smoothing_range", f"{A}: with moving averages of 0 to 1.0 s, the crossing time of each "
                      "traverse varies by 0.12 s at most", vary <= 0.12, f"largest variation {vary:.3f} s"))
    m2 = {lab: statistics.median(times(lab, "+y", "time_10_150_s")) for lab in PACKAGES}
    ft2 = [v for x in FT for s in ("+y", "-y") for v in times(x, s, "time_10_150_s")]
    base2 = times("Base", "+y", "time_10_150_s") + times("Base", "-y", "time_10_150_s")
    rows.append(claim("robot.band_10_150", f"{A}: with the 10-150 cm band, the medians toward +y keep their order, and every "
                      "crossing of a fine-tuned policy remains faster than every crossing of the base policy",
                      sorted(PACKAGES, key=m2.get) == sorted(PACKAGES, key=lambda x: med[x]["+y"]) and max(ft2) < min(base2),
                      f"order {', '.join(sorted(PACKAGES, key=m2.get))}; slowest fine-tuned {max(ft2):.2f} s, fastest base "
                      f"{min(base2):.2f} s"))
    names = [p.name for p in trk]
    t_start = {n: sum(int(x) * k for x, k in zip(n[-12:-4].split("_"), (3600, 60, 1))) for n in names}
    order = sorted(names, key=t_start.get)
    dur, rate = {}, []
    for p in trk:
        ts = [float(l.split(",", 1)[0]) for l in p.read_text().splitlines()[1:] if l]
        dur[p.name] = ts[-1]
        rate.append(1 / statistics.median(b - a for a, b in zip(ts, ts[1:])))
    span = t_start[order[-1]] + dur[order[-1]] - t_start[order[0]]
    offs = max(s["offset_by_traverse_range_s"][1] - s["offset_by_traverse_range_s"][0] for s in sync.values())
    rows += [eq("robot.order", f"{A}, order base, 1M, 1T, 3M, 3T", "Base,1M,1T,3M,3T",
                ",".join(lab_of[n[:2] if n[:2] in lab_of else "base"] for n in order)),
             num("robot.session_min", f"{A}, the five runs were recorded in about 16 min", "16", span / 60),
             num("robot.rate", f"{A}, 60 Hz", "60", statistics.median(rate)),
             eq("robot.base_station", f"{A}, seen by one base station (trackingRef devices in the files)", 1,
                len({c.split("_")[0] for p in trk for c in p.read_text().split("\n", 1)[0].split(",") if c.startswith("trackingRef")})),
             num("robot.smoothing", f"{A}, 0.6 s moving average (SMOOTH_S of go2_real_traverse.py)", "0.6",
                 float(re.search(r"(?m)^SMOOTH_S = ([0-9.]+)", script.read_text()).group(1))),
             num("robot.smoothing_frames", f"{A}, 36 frames (0.6 s at the frame rate)", "36",
                 float(re.search(r"(?m)^SMOOTH_S = ([0-9.]+)", script.read_text()).group(1)) * statistics.median(rate)),
             num("robot.axis_spread", f"{A}, the main directions of the five runs differ by 2.6 deg at most", "2.6",
                 max(summ["policies"][lab]["axis_deg"] for lab in PACKAGES)
                 - min(summ["policies"][lab]["axis_deg"] for lab in PACKAGES)),
             eq("robot.videos", f"{A}, a video of each run is aligned with the tracker data", 5, len(sync)),
             claim("robot.video_offsets", f"{A}: the time offsets fitted on the single traverses of a run agree to within "
                   "0.04 s", offs <= 0.04, f"largest range in a run {offs:.3f} s")]
    # deployment stack: limit of the lateral command, policy identity
    lim = []
    for lab, pk in PACKAGES.items():
        y = path(d, DEPLOY + pk + "/velocity/config.yaml").read_text().split("base_velocity:")[1]   # command clip
        mx = re.search(r"(?m)^\s+max:\s*\[([^\]]+)\]", y).group(1).split(",")                      # [vx, vy, wz]
        mn = re.search(r"(?m)^\s+min:\s*\[([^\]]+)\]", y).group(1).split(",")
        lim.append((float(mn[1]), float(mx[1])))
    rows.append(claim("robot.stack_limit", f"{R}: the lateral command of 0.5 m/s is the limit of the stack (config.yaml of "
                      "each of the five packages)", len(lim) == 5 and all(a == -cmd and b == cmd for a, b in lim),
                      "lateral clip " + "; ".join(sorted({f"{a:g} to {b:g} m/s" for a, b in lim}))))
    rel = released_onnx(d)
    runs = {r["label"]: r for r in session["runs"]}
    cands = load_json(d, G + "arch_ablation/selection_suite/candidates_abl.json")["candidates"]
    arch = {"1M": "1m", "1T": "1t", "3M": "3m", "3T": "3t_ctl"}
    first_run = {x: min((c["ppo_seed"], c["expect_sha256"]) for c in cands if c.get("arch") == arch[x]) for x in FT}
    ident = all(_sha(path(d, DEPLOY + PACKAGES[lab] + "/velocity/policy.onnx")) == runs[lab]["policy"]["deploy_onnx"]["sha256"]
                for lab in PACKAGES)
    rows += [eq("robot.onnx_match", f"{R}, the ONNX of each run (session.json) is the file at the pinned deploy commit",
                True, ident),
             eq("robot.3t_released", f"{R}, Fig. 4 caption (c) and Fig. 1 caption: the 3T robot policy is the released "
                "policy", True, runs["3T"]["policy"]["deploy_onnx"]["sha256"] == rel),
             eq("robot.seed81", f"{R}, one fine-tuned policy of each variant from its first PPO run (seed 81): the ONNX of "
                "each run is that of the run with the lowest PPO seed of its variant (candidates_abl.json)", True,
                all(first_run[x][0] == 81 and first_run[x][1] == runs[x]["policy"]["deploy_onnx"]["sha256"] for x in FT)),
             eq("robot.tracker_files", f"{R}, session.json names the five tracker files with their SHA-256", True,
                all(_sha(path(d, ROBOT + runs[lab]["tracker_file"])) == runs[lab]["tracker_sha256"] for lab in PACKAGES))]
    return rows


def run(data_dir):
    d = Path(data_dir)
    return heldout(d) + nrd(d) + stall_rule(d) + stall_windows(d) + policy(d) + mechanism(d) + robot(d)
