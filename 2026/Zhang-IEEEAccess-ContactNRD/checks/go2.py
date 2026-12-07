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
  robot_20261124/          robot session of 2026-11-24 (tracker CSVs, processing script, processed outputs, session.json)
GitHub harryzhang1018/legged_rl_deploy @ 4797c1b0: deploy ONNX and config.yaml of the five robot policies.
"""
import csv
import datetime
import hashlib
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
ROBOT = G + "robot_20261124/"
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
                sum(bool(e["fell"]) for e in prim if e["role"] == "teacher"))]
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


# --------------------------------------------------------------------------------------------- robot session
def robot(d):
    rows = []
    trk = sorted(path(d, ROBOT + "tracker").glob("*.csv"))
    proc = path(d, ROBOT + "processed")
    script = path(d, ROBOT + "go2_real_lateral.py")
    session = load_json(d, ROBOT + "session.json")
    # (0) the processing script, run on the tracker files, gives the released processed/ files bit for bit
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-I", str(script), "--data", str(trk[0].parent), "--out", tmp], check=True,
                       capture_output=True)
        same = sum((Path(tmp) / p.name).read_bytes() == p.read_bytes() for p in proc.iterdir())
    rows.append(eq("robot.reprocess", "App. B-C (app:sel-tracker): go2_real_lateral.py on the tracker files reproduces "
                   "processed/ (files identical)", 7, same))
    ex = list(csv.DictReader(open(proc / "excursions.csv")))
    summ = json.loads((proc / "summary.json").read_text())

    def f(e, k):
        return float(e[k]) if e[k] not in ("", "None") else None

    def holds(lab):
        return [e for e in ex if e["policy"] == lab]

    scored = {lab: [f(e, "out_10_80_fill_time_s") for e in holds(lab) if e["scored"] == "True"] for lab in PACKAGES}
    med = {lab: statistics.median(v) for lab, v in scored.items()}
    crossed = {lab: [e for e in holds(lab) if f(e, "out_10_80_fill_time_s") is not None] for lab in PACKAGES}
    band = summ["bands_cm"][0]
    ft_lo, ft_hi = min(med[x] for x in FT), max(med[x] for x in FT)
    ft_max_obs = max(max(f(e, "out_10_80_fill_time_s"), f(e, "out_10_80_time_hi_s")) for x in FT for e in crossed[x])
    base_min = min(min(f(e, "out_10_80_fill_time_s"), f(e, "out_10_80_time_lo_s")) for e in crossed["Base"])

    # robot crossing numbers wherever printed
    places = {
        "Abstract": ("70", "2.0", "4.3", "8.9", None, None),
        "Sec. I introduction": ("70", "2.0", "4.3", "8.9", None, None),
        "Fig. 1 (fig:method) label": ("70", "2.0", "4.3", "8.9", None, None),
        "Sec. X conclusion": ("70", "2.0", "4.3", "8.9", None, None),
        "Sec. VIII-B 'Outcome'": ("70", "2.0", "4.3", "8.9", "5.2", "8.6"),
    }
    for where, (cm, lo, hi, base, mx, mn) in places.items():
        if cm:
            rows.append(num("robot.band_cm", f"{where}, 70 cm", cm, band[1] - band[0]))
        if lo:
            rows += [num("robot.ft_median_lo", f"{where}, fine-tuned medians 2.0-4.3 s (low end)", lo, ft_lo),
                     num("robot.ft_median_hi", f"{where}, fine-tuned medians 2.0-4.3 s (high end)", hi, ft_hi),
                     num("robot.base_median", f"{where}, base 8.9 s", base, med["Base"])]
        if mx:
            rows += [num("robot.ft_max_observed", f"{where}, every observed fine-tuned crossing at most 5.2 s", mx, ft_max_obs),
                     num("robot.base_min", f"{where}, every base crossing at least 8.6 s", mn, base_min)]
    rows.append(num("robot.band_cm", "Sec. VIII-B robot test, 70 cm", "70", band[1] - band[0]))
    rows.append(eq("robot.all_faster", "Sec. VIII-B 'Outcome' and Sec. I contributions: the fine-tuned policies "
                   "crossed faster than the base policy in every observed hold", True, ft_max_obs < base_min))
    three_fastest = max(med["3T"], med["3M"]) < min(med["1T"], med["1M"])
    rows.append(claim("robot.three_fastest", "Sec. VI-E robot paragraph: the policies from the three-network NRDs had "
                      "shorter crossing times (Table 3)", three_fastest, ", ".join(f"{x} {med[x]:.2f} s" for x in FT)))
    # Table tab:architecture-policies, Go2 robot block
    TA = "Table 3 (tab:architecture-policies), Go2, real robot"
    printed = {"3T": (2, "2.5", "2.3", "2.6", "0.27"), "3M": (2, "2.0", "1.9", "2.0", "0.22"),
               "1T": (3, "4.3", "4.2", "4.8", "0.48"), "1M": (3, "4.3", "4.3", "4.6", "0.49"),
               "Base": (3, "8.9", "8.6", "9.1", "1")}
    for lab, (n, m, lo, hi, r) in printed.items():
        rows += [eq(f"robot.scored.{lab}", f"{TA} caption, {lab}, scored holds", n, len(scored[lab])),
                 num(f"robot.median.{lab}", f"{TA}, {lab}, median (s)", m, med[lab]),
                 num(f"robot.min.{lab}", f"{TA}, {lab}, range low (s)", lo, min(scored[lab])),
                 num(f"robot.max.{lab}", f"{TA}, {lab}, range high (s)", hi, max(scored[lab])),
                 num(f"robot.ratio.{lab}", f"{TA}, {lab}, ratio to base", r, med[lab] / med["Base"])]
    # Sec. VIII-B robot text and Fig. go2-real caption
    R, FR = "Sec. VIII-B robot text", "Fig. 5 (fig:go2-real) caption"
    base = holds("Base")
    stop = {x: next(e for e in holds(x) if e["stop_test"] == "True") for x in ("3M", "3T")}
    gap = {x: [e for e in holds(x) if e["scored"] == "True" and e["out_10_80_exact"] == "False"] for x in ("3M", "3T")}
    lost3t = [e for e in holds("3T") if f(e, "out_10_80_fill_time_s") is None]
    shown = {lab: sum(e["shown"] == "True" for e in holds(lab)) for lab in PACKAGES}
    unshown = [e for x in FT for e in crossed[x] if e["shown"] != "True"]
    rows += [num("robot.base_lo", f"{R}, base 8.6-9.1 s (low end)", "8.6", min(scored["Base"])),
             num("robot.base_hi", f"{R}, base 8.6-9.1 s (high end)", "9.1", max(scored["Base"])),
             num("robot.ft_scored_max", f"{R}, fine-tuned at most 4.8 s in every scored hold", "4.8",
                 max(v for x in FT for v in scored[x])),
             num("robot.ratio_lo", f"{R}, medians 0.22-0.49 times that of the base policy (low end)", "0.22",
                 min(med[x] for x in FT) / med["Base"]),
             num("robot.ratio_hi", f"{R}, medians 0.22-0.49 (high end)", "0.49", max(med[x] for x in FT) / med["Base"]),
             eq("robot.unshown", f"{R}, four tracked crossings of fine-tuned policies not shown", 4, len(unshown)),
             num("robot.unshown_max", f"{R}, the four not shown agree, at most 5.2 s each", "5.2",
                 max(max(f(e, "out_10_80_fill_time_s"), f(e, "out_10_80_time_hi_s")) for e in unshown)),
             eq("robot.half", f"{R}, stop holds less than half the time of the fastest base hold", True,
                max(f(e, "out_10_80_fill_time_s") for e in stop.values()) < min(scored["Base"]) / 2),
             num("robot.ret_base_lo", f"{R}, return 2.3-2.6 s, base (low end)", "2.3",
                 min(f(e, "ret_10_80_time_s") for e in base if e["ret_10_80_exact"] == "True")),
             num("robot.ret_base_hi", f"{R}, return, base (high end)", "2.6",
                 max(f(e, "ret_10_80_time_s") for e in base if e["ret_10_80_exact"] == "True")),
             num("robot.ret_ft_lo", f"{R}, return 1.2-2.3 s where tracked, fine-tuned (low end)", "1.2",
                 min(f(e, "ret_10_80_time_s") for x in FT for e in holds(x) if e["ret_10_80_exact"] == "True")),
             num("robot.ret_ft_hi", f"{R}, return, fine-tuned (high end)", "2.3",
                 max(f(e, "ret_10_80_time_s") for x in FT for e in holds(x) if e["ret_10_80_exact"] == "True")),
             eq("robot.ret_faster", f"{R}, every policy returned faster than it went out", True,
                all(f(e, "ret_10_80_time_s") < f(e, "out_10_80_fill_time_s") for e in ex
                    if e["ret_10_80_exact"] == "True" and f(e, "out_10_80_fill_time_s") is not None)),
             eq("robot.holds_min", f"{R} and held-out text, three to five holds per run (low end)", 3,
                min(len(holds(x)) for x in PACKAGES)),
             eq("robot.holds_max", f"{R} and held-out text, three to five holds per run (high end)", 5,
                max(len(holds(x)) for x in PACKAGES)),
             num("robot.peak_lo", f"{R}, 0.8-1.3 m in each tracked hold (low end)", "0.8",
                 min(f(e, "peak_valid_cm") for x in PACKAGES for e in crossed[x]), 0.01),
             num("robot.peak_hi", f"{R}, 0.8-1.3 m (high end)", "1.3",
                 max(f(e, "peak_valid_cm") for x in PACKAGES for e in crossed[x]), 0.01),
             eq("robot.band_lo", f"{R} and App. B-C, band starts at 10 cm", 10, band[0]),
             eq("robot.band_hi", f"{R} and App. B-C, band ends at 80 cm", 80, band[1])]
    for where in (FR, "App. B-C (app:sel-tracker)"):
        rows.append(num("robot.gap_fill", f"{where}, gaps of up to 2.5 s bridged", "2.5", summ["gap_fill_s"]))
    rows.append(eq("robot.lost3t", f"{R}, tracker lost two of the five 3T holds before 80 cm", 2, len(lost3t)))
    rows.append(eq("robot.holds3t", f"{R}, of the five 3T holds", 5, len(holds("3T"))))
    rows += [num("robot.stop3m", f"{R}, commanded stop and restart, 3M 4.0 s", "4.0", f(stop["3M"], "out_10_80_fill_time_s")),
             num("robot.stop3t", f"{R}, commanded stop and restart, 3T 3.9 s", "3.9", f(stop["3T"], "out_10_80_fill_time_s"))]
    rows += [eq("robot.stop_hold_3m", f"{R}, the third left hold of 3M has the commanded stop", 3,
                int(stop["3M"]["excursion"])),
             eq("robot.stop_hold_3t", f"{R}, the third left hold of 3T has the commanded stop", 3,
                int(stop["3T"]["excursion"])),
             eq("robot.shown", f"{FR}, three left holds of each run", "3,3,3,3,3", ",".join(str(shown[x]) for x in PACKAGES)),
             eq("robot.gap_holds", f"{FR}, in one scored hold each of 3M and 3T a band end fell in a gap", "1,1",
                f"{len(gap['3M'])},{len(gap['3T'])}"),
             num("robot.gap3m_lo", f"{FR}, bounds 2.0-3.4 s (3M, low)", "2.0", f(gap["3M"][0], "out_10_80_time_lo_s")),
             num("robot.gap3m_hi", f"{FR}, bounds 2.0-3.4 s (3M, high)", "3.4", f(gap["3M"][0], "out_10_80_time_hi_s")),
             num("robot.gap3t_lo", f"{FR}, bounds 1.9-2.5 s (3T, low)", "1.9", f(gap["3T"][0], "out_10_80_time_lo_s")),
             num("robot.gap3t_hi", f"{FR}, bounds 1.9-2.5 s (3T, high)", "2.5", f(gap["3T"][0], "out_10_80_time_hi_s"))]
    # where the operator stopped the robot in the stop holds: median displacement over the tracked samples of the
    # band crossing whose 1 s lateral speed is at most 5 cm/s (the stop plateau), to the nearest cm
    for lab, printed_cm in (("3M", "54"), ("3T", "40")):
        e = stop[lab]
        t0, t1 = f(e, "out_10_80_t0_s"), f(e, "out_10_80_t0_s") + f(e, "out_10_80_fill_time_s")
        ts = list(csv.DictReader(open(proc / f"{lab.lower()}_timeseries.csv")))
        ys = [float(r["y_smooth_valid_cm"]) for r in ts if r["valid"] == "1" and t0 <= float(r["t_s"]) <= t1
              and r["v_lateral_1s_cms"] != "nan" and abs(float(r["v_lateral_1s_cms"])) <= 5]
        rows.append(near(f"robot.stop_pos.{lab}", f"{R}, stop near {printed_cm} cm ({lab})", printed_cm,
                         statistics.median(ys), 1))
    # session: order, length, tracker rate, joystick limit, policy identity
    names = [p.name for p in trk]
    t_start = {n: sum(int(x) * k for x, k in zip(n[-12:-4].split("_"), (3600, 60, 1))) for n in names}
    order = sorted(names, key=t_start.get)
    lab_of = {"base": "Base", "1m": "1M", "1t": "1T", "3m": "3M", "3t": "3T"}
    dur = {}
    rate = []
    for p in trk:
        ts = [float(l.split(",", 1)[0]) for l in p.read_text().splitlines()[1:] if l]
        dur[p.name] = ts[-1]
        rate.append(1 / statistics.median(b - a for a, b in zip(ts, ts[1:])))
    span = t_start[order[-1]] + dur[order[-1]] - t_start[order[0]]
    rows += [eq("robot.order", f"{R}, order base, 1M, 1T, 3M, 3T", "Base,1M,1T,3M,3T",
                ",".join(lab_of[n[:2] if n[:2] in lab_of else "base"] for n in order)),
             num("robot.session_min", f"{R}, one session of about 6 min", "6", span / 60),
             num("robot.rate", "App. B-C, 60 Hz", "60", statistics.median(rate)),
             eq("robot.base_station", "App. B-C, seen by one base station (trackingRef devices in the files)", 1,
                len({c.split("_")[0] for p in trk for c in p.read_text().split("\n", 1)[0].split(",") if c.startswith("trackingRef")})),
             num("robot.smoothing", "App. B-C (app:sel-tracker), 0.6 s moving average (go2_real_lateral.py valid_smooth)", "0.6",
                 float(re.search(r"def valid_smooth\(y, valid, width=([0-9.]+)\)", script.read_text()).group(1)))]
    lim = []
    for lab, pk in PACKAGES.items():
        y = path(d, DEPLOY + pk + "/velocity/config.yaml").read_text().split("base_velocity:")[1]   # command clip
        mx = re.search(r"(?m)^\s+max:\s*\[([^\]]+)\]", y).group(1).split(",")                      # [vx, vy, wz]
        mn = re.search(r"(?m)^\s+min:\s*\[([^\]]+)\]", y).group(1).split(",")
        lim.append((float(mn[1]), float(mx[1])))
    rows.append(num("robot.joystick", f"{R}, the stack limits the lateral command to 0.5 m/s", "0.5",
                    max(max(abs(a), abs(b)) for a, b in lim)))
    rel = released_onnx(d)
    runs = {r["label"]: r for r in session["runs"]}
    ident = all(_sha(path(d, DEPLOY + PACKAGES[lab] + "/velocity/policy.onnx")) == runs[lab]["policy"]["deploy_onnx"]["sha256"]
                for lab in PACKAGES)
    rows += [eq("robot.onnx_match", f"{R}, the ONNX of each run (session.json) is the file at the pinned deploy commit",
                True, ident),
             eq("robot.3t_released", f"{R}, Fig. 4 caption (c) and Fig. 1 caption: the 3T robot policy is the released "
                "policy", True, runs["3T"]["policy"]["deploy_onnx"]["sha256"] == rel),
             eq("robot.seed81", f"{R}, one fine-tuned policy of each variant from its first PPO run (seed 81)", True,
                all(PACKAGES[x].endswith("_seed81") for x in FT))]
    # Fig. go2 (c): the frames are of base hold 2 and 3T hold 4 (session.json, figure_frames); each label prints the
    # time from the start of the hold and the tracker displacement (y_filled_cm, linear interpolation) in m
    FC = "Fig. 4 (fig:go2) (c) frame label"
    for lab, hold, labels, t_cross in (("Base", 2, (("0.0", "0.10"), ("2.6", "0.46"), ("8.9", "0.80")), "8.9"),
                                       ("3T", 4, (("0.0", "0.10"), ("2.6", "0.81")), "2.6")):
        e = next(e for e in holds(lab) if int(e["excursion"]) == hold)
        ts = list(csv.DictReader(open(proc / f"{lab.lower()}_timeseries.csv")))
        for t_lab, y_lab in labels:
            tq = f(e, "t_start_s") + float(t_lab)
            k = next(i for i, r in enumerate(ts) if float(r["t_s"]) >= tq)
            (ta, ya), (tb, yb) = [(float(ts[i]["t_s"]), float(ts[i]["y_filled_cm"])) for i in (k - 1, k)]
            y = ya + (yb - ya) * (tq - ta) / (tb - ta)
            rows.append(num(f"robot.fig4c.{lab}.{t_lab}", f"{FC}, {lab} hold {hold} at {t_lab} s, displacement (m)",
                            y_lab, y, 0.01))
        rows.append(num(f"robot.fig4c.{lab}.cross", f"{FC}, {lab} hold {hold}: the last frame ({t_cross} s) is its "
                        "crossing time", t_cross, f(e, "out_10_80_fill_time_s")))
    return rows


def run(data_dir):
    d = Path(data_dir)
    return heldout(d) + nrd(d) + stall_rule(d) + stall_windows(d) + policy(d) + mechanism(d) + robot(d)
