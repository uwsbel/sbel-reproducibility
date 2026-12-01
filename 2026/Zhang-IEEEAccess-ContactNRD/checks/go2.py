"""Go2 on sand: printed values recomputed from the released records.

Scope: Sec. VIII-B (results_hardware.tex, Go2 subsection) with Table tab:go2 and the captions of Figs. fig:go2 and
fig:go2-real; Appendix B (app:sel-go2, app:sel-tracker); the Go2 rows of Tables tab:dynamics and tab:cases and their
text; the robot block of Table tab:architecture-policies and the robot paragraph of Sec. VI; and the robot crossing
times in the abstract, the introduction, the conclusion, the discussion and the Fig. 1 label.

Records (HF uwsbel/NeDM, go2_sand_finetune/):
  eval/eval_suite_v2/      held-out Chrono suite (suite_v2.json, results/decision_q1.json, results/episodes_q1.json)
  eval/selection/          selection rules v1-v3 and their results
  nrd/gates/, nrd/reports/ NRD acceptance gate (gate_results.json, gate_verdict.json of four seeds, waiver)
  nrd/fresh_b/, policy/v2n_s81/run/, data/   NRD and PPO run records, split manifest, plan statistics, system.json
  eval/mechanism/, eval/rigid_check/          failure mechanism, rigid-ground and C++ deploy checks
  robot_20261124/          robot session of 2026-11-24 (tracker CSVs, processing script, processed outputs, session.json)
GitHub harryzhang1018/legged_rl_deploy @ 4797c1b0: deploy ONNX and config.yaml of the five robot policies.
"""
import csv
import hashlib
import json
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from .common import eq, load_json, num, path

G = "go2_sand_finetune/"
ROBOT = G + "robot_20261124/"
DEPLOY = "github/harryzhang1018/legged_rl_deploy/policies/go2/"
PACKAGES = {"Base": "unitree_rl_mjlab", "1M": "nrd_finetune_lateral_arch1m_seed81",
            "1T": "nrd_finetune_lateral_arch1t_seed81", "3M": "nrd_finetune_lateral_arch3m_seed81",
            "3T": "nrd_finetune_lateral_arch3t_seed81"}
FT = ("1M", "1T", "3M", "3T")                     # fine-tuned robot policies
REAL = (("medium", "flat"), ("medium", "relief"), ("firm", "relief"))
CELL = {("medium", "flat"): "medium flat", ("medium", "relief"): "medium uneven", ("firm", "relief"): "firm uneven"}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def near(cid, where, printed, value, step):
    """'near X': the recomputed value rounded to the nearest `step` equals X."""
    r = round(value / step) * step
    return {"id": cid, "where": where, "printed": printed, "recomputed": f"{value:.1f} (nearest {step:g}: {r:g})",
            "ok": float(printed) == r}


# ----------------------------------------------------------------------------------------- held-out Chrono suite
def heldout(d):
    rows = []
    dec = load_json(d, G + "eval/eval_suite_v2/results/decision_q1.json")
    eps = load_json(d, G + "eval/eval_suite_v2/results/episodes_q1.json")["episodes"]
    suite = load_json(d, G + "eval/eval_suite_v2/suite_v2.json")
    B, P = dec["blocks"], dec["planned_e1_s"]
    T, W = "Table 8 (tab:go2)", "Sec. VIII-B held-out text"

    def blk(role, cell, r):
        return B[f"r{r}|{role}|{cell[0]}|{cell[1]}"]

    printed = {("medium", "flat"): ("120.2", "12.9", "0.11"), ("medium", "relief"): ("130.7", "45.9", "0.35"),
               ("firm", "relief"): ("94.9", "15.1", "0.16")}
    for c in REAL:
        b = statistics.fmean(blk("teacher", c, r)["e1"] for r in range(3))
        f = statistics.fmean(blk("V2n_s81", c, r)["e1"] for r in range(3))
        pb, pf, pr = printed[c]
        rows += [num(f"heldout.{c[0]}_{c[1]}.base", f"{T}, {CELL[c]}, base (s)", pb, b),
                 num(f"heldout.{c[0]}_{c[1]}.ft", f"{T}, {CELL[c]}, fine-tuned (s)", pf, f),
                 num(f"heldout.{c[0]}_{c[1]}.ratio", f"{T}, {CELL[c]}, ratio", pr, f / b)]
    pairs = [(blk("teacher", c, r), blk("V2n_s81", c, r)) for c in REAL for r in range(3)]
    ratio = sum(f["e1"] for _, f in pairs) / sum(b["e1"] for b, _ in pairs)
    better = sum(f["e1"] < b["e1"] for b, f in pairs)
    for where in (f"{T}, realistic cells", f"{W} (0.214 of the base value)", "Sec. I introduction (0.214)"):
        rows.append(num("heldout.ratio_realistic", where, "0.214", ratio))
    rows += [eq("heldout.blocks_better", f"{T}, 9 of 9 blocks better", 9, better),
             eq("heldout.blocks_total", f"{T}, 9 of 9 blocks (total)", 9, len(pairs)),
             eq("heldout.blocks_better.text", f"{W}, less stuck time in each of the nine blocks", 9, better)]
    plus = sum(f["e1_plus"] for _, f in pairs) / sum(b["e1_plus"] for b, _ in pairs)
    minus = sum(f["e1_minus"] for _, f in pairs) / sum(b["e1_minus"] for b, _ in pairs)
    rows += [num("heldout.ratio_plus_y", f"{W}, ratio toward +y", "0.31", plus),
             num("heldout.ratio_minus_y", f"{W}, ratio toward -y", "0.11", minus)]
    # lateral progress per unit command, from the segments of the episode records (realistic cells)
    prim = [e for e in eps if (e["soil"], e["bed"]) in REAL]
    for role, pp, pm in (("teacher", "0.17", "0.21"), ("V2n_s81", "0.67", "0.94")):
        acc = {1: [0.0, 0.0], -1: [0.0, 0.0]}
        for e in prim:
            if e["role"] != role:
                continue
            for s in e.get("segments") or []:
                if s["axis"] == "lateral":
                    acc[int(s["sign"])][0] += s["progress_m"]
                    acc[int(s["sign"])][1] += s["commanded_m"]
        lab = "base" if role == "teacher" else "fine-tuned"
        rows += [num(f"heldout.progress_plus.{role}", f"{T}, progress/command +y, {lab}", pp, acc[1][0] / acc[1][1]),
                 num(f"heldout.progress_minus.{role}", f"{T}, progress/command -y, {lab}", pm, acc[-1][0] / acc[-1][1]),
                 num(f"heldout.progress_plus.{role}.text", f"{W}, progress/command, {lab} (+y end of the range)", pp,
                     acc[1][0] / acc[1][1]),
                 num(f"heldout.progress_minus.{role}.text", f"{W}, progress/command, {lab} (-y end of the range)", pm,
                     acc[-1][0] / acc[-1][1])]
    # soft stress cells: wrong-way segments toward -y and early stops
    soft = [e for e in eps if e["soil"] == "soft"]
    for role, pw in (("teacher", 0), ("V2n_s81", 8)):
        segs = [s for e in soft if e["role"] == role for s in e["segments"] if s["axis"] == "lateral" and s["sign"] < 0]
        ww = sum(bool(s["wrong_way"]) for s in segs)
        lab = "base" if role == "teacher" else "fine-tuned"
        rows.append(eq(f"heldout.wrong_way_soft_minus.{role}", f"{T}, wrong-way segments, soft -y, {lab}", pw, ww))
        if role == "V2n_s81":
            rows += [eq("heldout.wrong_way_soft_minus.segments", f"{T}, wrong-way segments (of 16)", 16, len(segs)),
                     eq("heldout.wrong_way_soft_minus.text", f"{W}, wrong way in 8 of 16 segments toward -y", 8, ww)]
    early = {r: sum(e["early_termination"] for e in soft if e["role"] == r) for r in ("teacher", "V2n_s81")}
    nsoft = sum(e["role"] == "V2n_s81" for e in soft)
    rows += [eq("heldout.soft_early.ft", f"{W}, stopped early in 21 of 32 (fine-tuned)", 21, early["V2n_s81"]),
             eq("heldout.soft_early.n", f"{W}, of 32 soft episodes", 32, nsoft),
             eq("heldout.soft_early.base", f"{W}, base policy 16", 16, early["teacher"])]
    # power and action rate, means over the realistic episodes
    pw = {r: statistics.fmean(e["mech_power_w"] for e in prim if e["role"] == r) for r in ("teacher", "V2n_s81")}
    ar = {r: statistics.fmean(e["action_rate_rms"] for e in prim if e["role"] == r) for r in ("teacher", "V2n_s81")}
    for where in (f"{T}, power (relative)", f"{W}, power 1.66 times"):
        rows.append(num("heldout.power_ratio", where, "1.66", pw["V2n_s81"] / pw["teacher"]))
    for where in (f"{T}, action rate (relative)", f"{W}, action rate 1.46 times"):
        rows.append(num("heldout.action_rate_ratio", where, "1.46", ar["V2n_s81"] / ar["teacher"]))
    rows += [num("heldout.power_base", f"{T}, power, base (relative)", "1.00", pw["teacher"] / pw["teacher"]),
             num("heldout.action_rate_base", f"{T}, action rate, base (relative)", "1.00", ar["teacher"] / ar["teacher"])]
    # falls in the realistic cells
    n_ft = sum(e["role"] == "V2n_s81" for e in prim)
    falls = [e for e in prim if e["role"] == "V2n_s81" and e["fell"]]
    rows += [eq("heldout.falls_ft", f"{W}, fell in 5 of the 72 realistic episodes", 5, len(falls)),
             eq("heldout.episodes_ft", f"{W}, of the 72 realistic episodes", 72, n_ft),
             eq("heldout.falls_cell", f"{W}, all falls on medium uneven sand", "medium uneven",
                "/".join(sorted({CELL[(e['soil'], e['bed'])] for e in falls}))),
             eq("heldout.falls_base", f"{W}, base policy fell in none", 0,
                sum(bool(e["fell"]) for e in prim if e["role"] == "teacher"))]
    # gates and verdict
    g = dec["gates"]["V2n_s81"]
    th = suite["thresholds"]
    rows += [eq("heldout.G1", f"{W}, stuck-time gate passed", True, bool(g["G1"].get("pass", g["G1"]["ratio"] <= th["G1"]["ratio_max"]))),
             eq("heldout.failed_gates", f"{W}, wrong-way (G2) and early-termination (G3) gates failed, cost limit (S1) exceeded",
                "G2,G3,S1", ",".join(g["failed_gates"])),
             eq("heldout.verdict", f"{W}, suite does not confirm the policy", "NOT_CONFIRMED", g["verdict"]),
             num("heldout.cost_limit", f"{W}, cost limit 1.25", "1.25", th["S1"]["power_ratio_max"]),
             num("heldout.cost_limit_ar", f"{W}, cost limit 1.25 (action rate)", "1.25", th["S1"]["action_rate_ratio_max"])]
    # base stuck share of the planned lateral time
    rows.append(num("heldout.base_stuck_share", "Sec. VIII-B 'The failure', base stuck for 0.848 of the planned lateral time",
                    "0.848", sum(b["e1"] for b, _ in pairs) / (len(pairs) * P)))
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
                len(suite["cohorts"]["primary"]["cells"]) * len(suite["commands"]) * len(suite["cohorts"]["primary"]["repeats"]))]
    shifts = sorted(suite["repeats"][r]["loop_cnt0"] * suite["evaluator"]["protocol"]["ll_dt"] * 1000
                    for r in suite["cohorts"]["primary"]["repeats"])
    for p, v in zip(("0", "5", "15"), shifts):
        rows.append(num(f"suite.phase_shift_{p}ms", f"{W}, repeats shift the policy phase by 0, 5, and 15 ms", p, v))
    rows += [num("suite.stuck_threshold", f"{W}, lateral speed below 40% of the command", "40", 100 * th["stuck_ratio"]),
             num("suite.window", f"{W}, 1 s windows", "1", th["window_s"])]
    for where in (f"{W}, 136 s of lateral time", f"{T} caption, 136 s of planned lateral time",
                  "Fig. 4 (fig:go2) caption (b), 136 s"):
        rows.append(num("suite.planned_s", where, "136", planned))
    rows.append(num("suite.planned_s.decision", f"{T} caption, 136 s (decision record)", "136", P))
    return rows


# ------------------------------------------------------------------------------------- NRD gate and NRD facts
def nrd(d):
    rows = []
    gr = load_json(d, G + "nrd/gates/candidate_runs/FRESH-b/gate_results.json")
    s = gr["g2_test"]["4s"]["teacher_recorded_noise"]["all"]["stalled"]
    D = "Table 2 (tab:dynamics), Go2 row"
    for where in (D, "Sec. V 'Go2 on sand' text"):
        rows += [num("gate.stalled_nrd", f"{where}, stalled 4 s windows, NRD (%)", "33.2", s["pred"], 100),
                 num("gate.stalled_chrono", f"{where}, stalled 4 s windows, Chrono (%)", "54.2", s["true"], 100)]
    rows.append(num("gate.stalled_chrono.arch", "Sec. VI 'Go2 on sand' text, 54.2% in Chrono", "54.2", s["true"], 100))
    splits = load_json(d, G + "data/splits/splits_lateral_v2.json")
    test = splits["heldout_test"]["crm_lat_v2_test_hip"]["source"]
    for where in (f"{D}, 60 lateral gate episodes", "Sec. V text, 60 lateral episodes of its acceptance gate",
                  "Sec. VIII-B 'The NRD', 60 lateral episodes", "App. B sel-go2, 60 lateral episodes",
                  "Sec. IV-B text, the 60 Go2 lateral episodes"):
        rows.append(eq("gate.episodes", where, 60, test["raw_manifest_entries"]))
    rows.append(num("gate.hours", "Table 1 (tab:cases), Go2 row, lateral gate set 0.27 h", "0.27", test["summary"]["hours"]))
    # gate limit, four seeds, rigid rules
    A = "App. B (app:sel-go2)"
    v = {k: load_json(d, p) for k, p in (("a", G + "nrd/gates/candidate_runs/FRESH-a/gate_verdict.json"),
                                          ("b", G + "nrd/gates/candidate_runs/FRESH-b/gate_verdict.json"),
                                          ("c", G + "nrd/reports/replicate/gate_runs/FRESH-c/gate_verdict.json"),
                                          ("d", G + "nrd/reports/replicate/gate_runs/FRESH-d/gate_verdict.json"))}
    rows += [num("gate.gap", f"{A}, gap 0.210", "0.210", s["abs_gap"]),
             num("gate.gap.verdict", f"{A}, gap 0.210 (verdict record)", "0.210", v["b"]["primary"]["new"]),
             num("gate.limit", f"{A}, limit 0.239", "0.239", v["b"]["primary"]["threshold"]),
             eq("gate.seeds_passing", f"{A} and Sec. VIII-B, only one of four seeds met the limit", 1,
                sum(x["primary"]["status"] == "pass" for x in v.values())),
             eq("gate.seeds", f"{A}, four training seeds", 4, len(v)),
             eq("gate.passing_seed_is_fresh_b", f"{A}, the seed that met it is the released NRD", "pass",
                v["b"]["primary"]["status"]),
             num("gate.mean_gap", f"{A}, mean gap 0.290", "0.290", statistics.fmean(x["primary"]["new"] for x in v.values()))]
    rules = {r["id"]: r for r in v["b"]["rules"]}
    vel, rp = rules["G1.rigid.velocity_body_rmse_mps"], rules["G1.rigid.roll_pitch_rmse_rad"]
    failed_g1 = [r for r in v["b"]["rules"] if r["gate"] == "G1" and r["status"] == "fail"]
    rows += [eq("gate.rigid_rules_missed", f"{A} and Sec. VIII-B, missed two rigid-ground accuracy rules", 2, len(failed_g1)),
             num("gate.vel", f"{A}, velocity error 0.0468 m/s", "0.0468", vel["new"]),
             num("gate.vel_limit", f"{A}, against 0.0444 m/s", "0.0444", vel["threshold"]),
             num("gate.rp", f"{A}, roll and pitch error 0.0248 rad", "0.0248", rp["new"]),
             num("gate.rp_limit", f"{A}, against 0.0241 rad", "0.0241", rp["threshold"])]
    waiver = load_json(d, G + "nrd/gates/waiver_v1.json")
    rows.append(eq("gate.waiver", f"{A} and Sec. VIII-B, used under a written waiver (waiver names the FRESH-b loader)",
                   True, "501c9b8d" in waiver["nrd"] and gr["checkpoint_sha256"].startswith("501c9b8d")))
    # NRD fall share of 4 s rollouts (G5 loop of the gate) and over-estimate of the PPO gains
    g5 = gr["g5"]
    falls = [g5[soil][p]["falls"] for soil in ("soft", "medium", "firm") for p in g5[soil]]
    H = "Sec. VIII-B held-out text, NRD: 0.0-0.3% of 4 s rollouts end in a fall"
    rows += [num("gate.g5_falls_min", f"{H} (low end)", "0.0", min(falls), 100),
             num("gate.g5_falls_max", f"{H} (high end; FRESH-b G5 records)", "0.3", max(falls), 100)]
    cells = g5["physics"]["cells"]
    bias = [c["nrd_gain"][p] - c["chrono_gain"][p] for c in cells.values() for p in c["nrd_gain"]]
    bias_soft = [c["nrd_gain"][p] - c["chrono_gain"][p] for k, c in cells.items() if k.startswith("soft")
                 for p in c["nrd_gain"]]
    rows += [num("gate.gain_bias", "Sec. VIII-B, NRD overestimated the gains of the PPO runs in lateral progress per unit "
                 "command by 0.28 on average", "0.28",
                 statistics.fmean(bias)),
             num("gate.gain_bias_soft", "Sec. VIII-B, by 0.49 on soft sand", "0.49", statistics.fmean(bias_soft))]
    # NRD training run
    comp = load_json(d, G + "nrd/fresh_b/complete.json")
    lin = load_json(d, G + "nrd/fresh_b/lineage.json")
    gpu = load_json(d, G + "nrd/fresh_b/gpu_preflight_509956.json")
    sched = re.findall(r"[A-C]\((\d+)\)", lin["run_config"]["schedule"])
    R = "Sec. VIII-B 'The NRD'"
    rows += [eq("nrd.three_transformers", f"{R}, three Transformer networks trained from random weights", True,
                gr["lineage"]["architecture"] == "core_collision_contact_three_transformers" and gr["lineage"]["mode"] == "fresh"),
             eq("nrd.updates", f"{R}, 13,500 updates", "13,500", comp["update"]),
             num("nrd.hours", f"{R}, 2.4 h", "2.4", comp["elapsed_total_s"] / 3600),
             eq("nrd.gpu", f"{R}, one AMD MI350X", "AMD MI350X", " ".join(w for w in gpu["device"].split() if w != "Instinct")),
             eq("nrd.schedule_total", f"{R}, 13,500 updates (schedule)", "13,500", sum(int(x) for x in sched)),
             eq("nrd.last_updates", f"{R}, the last 1,500 updates (stages B + C)", "1,500", sum(int(x) for x in sched[1:])),
             eq("nrd.lean_stall_terms", f"{R}, additional lean and stall terms", True,
                lin["run_config"]["short"]["lean_weight"] > 0 and lin["run_config"]["short"]["stall_weight"] > 0)]
    plan = load_json(d, G + "data/reports/lateral_v2/plan_stats_v2.json")
    lift = plan["lateral_stuck_20261108_crm_v2"]["stats"]["v2_episodes"]          # the training plan, not _test
    for where in (f"{R}, 144 of 384 with an injected higher swing lift", "Sec. IV 'Go2 on sand', 144 of the 384"):
        rows += [eq("nrd.lift", where, 144, lift["lift_episodes"]), eq("nrd.lateral_eps", where + " (total)", 384,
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


# --------------------------------------------------------------------------------- PPO recipe and selection
def policy(d):
    rows = []
    cfg = load_json(d, G + "policy/v2n_s81/run/config.json")
    F = "Sec. VIII-B 'Fine-tuning'"
    starts = cfg["env"]["start"]["groups"]["share"]
    mix = cfg["env"]["commands"]["lateral_mix"]
    rows += [eq("ppo.freeze_normalizers", f"{F}, normalizers stayed frozen", True, cfg["runner"]["freeze_normalizers"]),
             eq("ppo.critic_only", f"{F}, the first 25 iterations trained only the critic", 25, cfg["runner"]["warmup_iterations"]),
             num("ppo.std_cap", f"{F}, action standard deviation capped at 0.2", "0.2", cfg["ppo"]["std_max"]),
             num("ppo.lateral", f"{F}, 50% lateral commands", "50", 100 * mix["lateral"]),
             num("ppo.diagonal", f"{F}, 15% diagonal commands", "15", 100 * mix["diagonal"]),
             num("ppo.stuck_starts", f"{F}, 30% of the CRM episodes from stuck states", "30",
                 100 * (starts["stuck"] + starts["stuck_drag"])),
             num("ppo.soft_starts", f"{F}, 15% from soft-soil states", "15", 100 * starts["soft"]),
             eq("ppo.anchor", f"{F}, weakened anchor for lateral commands", True,
                cfg["rewards"]["anchor"]["command_scale"]["lateral"] < cfg["rewards"]["anchor"]["command_scale"]["other"]),
             eq("ppo.gait_terms", f"{F}, swing, foot-drag and lateral-shortfall terms", True,
                all(k in cfg["rewards"]["gait_terms"] for k in ("swing_peak", "foot_drag", "lateral_shortfall"))),
             eq("ppo.iterations", f"{F}, 300 iterations", 300, cfg["runner"]["max_iterations"]),
             eq("ppo.envs", f"{F}, 1,024 NRD environments", "1,024", cfg["env"]["num_envs"])]
    sacct = path(d, G + "policy/v2n_s81/run/sacct_114010.txt").read_text()
    h, m, s = re.search(r"\|(\d\d):(\d\d):(\d\d)\|COMPLETED", sacct).groups()
    out = path(d, G + "policy/v2n_s81/run/lsp-ppo-nrdv3_114010.out").read_text()
    rows += [num("ppo.minutes", f"{F}, took 10 min", "10", (int(h) * 3600 + int(m) * 60 + int(s)) / 60),
             eq("ppo.gpu", f"{F}, one NVIDIA RTX A4500", True, "NVIDIA RTX A4500" in out)]
    # selection (Appendix B)
    A = "App. B (app:sel-go2)"
    sel = load_json(d, G + "eval/selection/selection_v1_result.json")
    rel = load_json(d, G + "eval/eval_suite_v2/RELEASE.json")
    cand = sel["candidates"]
    new = sorted((c["score"], k) for k, c in cand.items() if c.get("arm") == "new_FRESHb" and c.get("score") is not None)
    rows += [eq("sel.pool", f"{A}, 21 PPO runs", 21, len(cand)),
             eq("sel.released", f"{A}, four sent to the held-out suite", 4, len(rel["released"])),
             eq("sel.released_picks", f"{A}, the four are the picks of the registered rule", True,
                sorted(r["name"] for r in rel["released"]) == sorted(x for v in sel["picks"].values() if isinstance(v, list) for x in v)),
             eq("sel.best", f"{A}, the released policy had the lowest ratio of the runs in this NRD", "V2n_s81", new[0][1]),
             num("sel.score", f"{A}, 0.221", "0.221", new[0][0]),
             num("sel.next1", f"{A}, the next two scored 0.233", "0.233", new[1][0]),
             num("sel.next2", f"{A}, and 0.235", "0.235", new[2][0])]
    v2 = load_json(d, G + "eval/selection/phase4/selection_v2_result.json")
    v3 = load_json(d, G + "eval/selection/phase5/selection_v3_result.json")
    rows.append(eq("sel.later_rules", f"{A}, later rules did not select it", True,
                   "V2n_s81" not in v2["picks"] and "V2n_s81" not in v3["picks"]))
    # rigid-ground and C++ deploy checks of the released policy
    W = "Sec. VIII-B held-out text, rigid ground in MuJoCo"
    rig = load_json(d, G + "eval/rigid_check/results_p2nrd.json")["rigid"]
    p = rig["policies"]["V2n_s81"]
    rows += [eq("rigid.paths", f"{W}, 120 development paths", 120, rig["planned"]),
             num("rigid.ratio", f"{W}, 0.854 of the base policy's tracking loss", "0.854", p["ratio"]),
             num("rigid.ci_lo", f"{W}, 95% interval 0.836", "0.836", p["ratio_ci95"][0]),
             num("rigid.ci_hi", f"{W}, 95% interval 0.874", "0.874", p["ratio_ci95"][1]),
             eq("rigid.falls", f"{W}, no fall", 0, p["falls"]),
             num("rigid.power", f"{W}, 1.22 times the power", "1.22", p["power"]["ratio"])]
    dep = load_json(d, G + "eval/rigid_check/deploy_results_sel1.json")
    runs = dep["runs"]["V2n_s81"]
    ok = [k for k, r in runs.items() if r["metrics"]["completed"] and not r["metrics"]["fell"]]
    rows += [eq("deploy.profiles", "Sec. VIII-B, two command profiles without a fall through the C++ stack", 2, len(ok)),
             eq("deploy.onnx", "Sec. VIII-B, C++ check of the released ONNX", True,
                dep["packages"]["V2n_s81"]["onnx_sha256"] == next(r["onnx_sha256"] for r in rel["released"] if r["name"] == "V2n_s81"))]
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
                 rigid("lateral foot travel per step, lead / trail (cm)")[0]),
             num("mech.revisit", f"{M}, 81% of the steps land within 5 cm of the previous footprint", "81",
                 lt("revisit_share")[0], 100),
             num("mech.persist", f"{M}, 95% of the steps that land in a footprint are followed by another",
                 "95", res["persistence"]["teacher_0.3"]["p_revisit_after_revisit"], 100)]
    ds = res["direction_speed"]["medium"]["teacher"]["+y0.3"]
    rows += [num("mech.ratio_early", f"{M}, speed/command 0.48 in the first 2 s", "0.48", ds["ratio_early"]),
             num("mech.ratio_late", f"{M}, 0.08 after 6 s", "0.08", ds["ratio_late"]),
             num("mech.reach_sand.ds", f"{M}, leading feet 1.8 cm (direction_speed record)", "1.8", ds["reach_lead_cm"])]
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
    rows.append(eq("robot.reprocess", "App. B (app:sel-tracker): go2_real_lateral.py on the tracker files reproduces "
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
    observed = {lab: [f(e, "out_10_80_fill_time_s") for e in crossed[lab] if e["stop_test"] != "True"] for lab in PACKAGES}
    band = summ["bands_cm"][0]
    ft_lo, ft_hi = min(med[x] for x in FT), max(med[x] for x in FT)
    ft_max_obs = max(max(f(e, "out_10_80_fill_time_s"), f(e, "out_10_80_time_hi_s")) for x in FT for e in crossed[x])
    base_min = min(min(f(e, "out_10_80_fill_time_s"), f(e, "out_10_80_time_lo_s")) for e in crossed["Base"])

    # robot crossing numbers wherever printed
    places = {
        "Abstract": ("70", "2.0", "4.3", "8.9", None, None),
        "Sec. I introduction": ("70", "2.0", "4.3", "8.9", None, None),
        "Fig. 1 (fig:method) label": ("70", "2.0", "4.3", "8.9", None, None),
        "Sec. X conclusion": ("70", "2.0", "4.3", "8.9", "5.2", "8.6"),
        "Sec. VIII-B 'Outcome'": ("70", "2.0", "4.3", "8.9", "5.2", "8.6"),
        "Sec. VIII-B robot text": (None, None, None, None, "5.2", "8.6"),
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
    for where in ("Sec. VIII-B robot test", "Sec. VI 'Go2 policies' robot paragraph", "Sec. IX discussion"):
        rows.append(num("robot.band_cm", f"{where}, 70 cm", "70", band[1] - band[0]))
    C10 = "Sec. X conclusion, three-network medians of 2.0 and 2.5 s against 4.3 s"
    rows += [num("robot.concl.3m", f"{C10} (3M)", "2.0", med["3M"]), num("robot.concl.3t", f"{C10} (3T)", "2.5", med["3T"]),
             num("robot.concl.1t", f"{C10} (1T)", "4.3", med["1T"]), num("robot.concl.1m", f"{C10} (1M)", "4.3", med["1M"])]
    # Table tab:architecture-policies, robot block (note d)
    TA = "Table 4 (tab:architecture-policies), real robot"
    printed = {"3T": (2, "2.5", "2.3", "2.6", "0.27"), "3M": (2, "2.0", "1.9", "2.0", "0.22"),
               "1T": (3, "4.3", "4.2", "4.8", "0.48"), "1M": (3, "4.3", "4.3", "4.6", "0.49"),
               "Base": (3, "8.9", "8.6", "9.1", "1")}
    for lab, (n, m, lo, hi, r) in printed.items():
        rows += [eq(f"robot.scored.{lab}", f"{TA}, {lab}, scored holds", n, len(scored[lab])),
                 num(f"robot.median.{lab}", f"{TA}, {lab}, median (s)", m, med[lab]),
                 num(f"robot.min.{lab}", f"{TA}, {lab}, range low (s)", lo, min(scored[lab])),
                 num(f"robot.max.{lab}", f"{TA}, {lab}, range high (s)", hi, max(scored[lab])),
                 num(f"robot.ratio.{lab}", f"{TA}, {lab}, ratio to base", r, med[lab] / med["Base"])]
    allobs = {lab: statistics.median(v) for lab, v in observed.items()}
    rows += [num("robot.allobs_change", f"{TA} note d, medians change by at most 0.13 s over all observed holds", "0.13",
                 max(abs(allobs[x] - med[x]) for x in PACKAGES)),
             num("robot.allobs_1m", f"{TA} note d, 1M: 4.5 s", "4.5", allobs["1M"]),
             num("robot.allobs_1m_ratio", f"{TA} note d, ratio 0.50", "0.50", allobs["1M"] / allobs["Base"])]
    # Sec. VI robot paragraph
    S6 = "Sec. VI 'Go2 policies' robot paragraph"
    three = [e for x in ("3M", "3T") for e in holds(x) if e["scored"] == "True"]
    rows += [num("robot.s6.3t", f"{S6}, 2.5 s (3T)", "2.5", med["3T"]), num("robot.s6.3m", f"{S6}, 2.0 s (3M)", "2.0", med["3M"]),
             num("robot.s6.1t", f"{S6}, 4.3 s (1T)", "4.3", med["1T"]), num("robot.s6.1m", f"{S6}, 4.3 s (1M)", "4.3", med["1M"]),
             num("robot.s6.base", f"{S6}, 8.9 s (base)", "8.9", med["Base"]),
             num("robot.s6.three_max", f"{S6}, every scored hold of the three-network policies at most 2.6 s", "2.6",
                 max(f(e, "out_10_80_fill_time_s") for e in three)),
             num("robot.s6.three_bound", f"{S6}, 3.4 s at the upper bound of one hold with a tracker gap", "3.4",
                 max(f(e, "out_10_80_time_hi_s") for e in three)),
             num("robot.s6.one_min", f"{S6}, every observed hold of the one-network policies at least 3.6 s", "3.6",
                 min(f(e, "out_10_80_time_lo_s") for x in ("1M", "1T") for e in crossed[x])),
             eq("robot.s6.all_faster", f"{S6} and Sec. IX discussion, all four faster than the base policy in every observed hold",
                True, ft_max_obs < base_min)]
    # Sec. VIII-B robot text and Fig. go2-real caption
    R, FR = "Sec. VIII-B robot text", "Fig. 5 (fig:go2-real) caption"
    base = holds("Base")
    stop = {x: next(e for e in holds(x) if e["stop_test"] == "True") for x in ("3M", "3T")}
    gap = {x: [e for e in holds(x) if e["scored"] == "True" and e["out_10_80_exact"] == "False"] for x in ("3M", "3T")}
    lost3t = [e for e in holds("3T") if f(e, "out_10_80_fill_time_s") is None]
    shown = {lab: sum(e["shown"] == "True" for e in holds(lab)) for lab in PACKAGES}
    rows += [num("robot.base_lo", f"{R}, base 8.6-9.1 s (low end)", "8.6", min(scored["Base"])),
             num("robot.base_hi", f"{R}, base 8.6-9.1 s (high end)", "9.1", max(scored["Base"])),
             num("robot.first40_lo", f"{R}, base crossed the first 40 cm in 2.3-3.2 s (low end)", "2.3",
                 min(f(e, "out_10_50_time_s") for e in base)),
             num("robot.first40_hi", f"{R}, first 40 cm (high end)", "3.2", max(f(e, "out_10_50_time_s") for e in base)),
             num("robot.last30_lo", f"{R}, the last 30 cm in 5.4-6.8 s (low end)", "5.4", min(f(e, "out_50_80_time_s") for e in base)),
             num("robot.last30_hi", f"{R}, last 30 cm (high end)", "6.8", max(f(e, "out_50_80_time_s") for e in base)),
             num("robot.ft_scored_max", f"{R}, fine-tuned at most 4.8 s in every scored hold", "4.8",
                 max(v for x in FT for v in scored[x])),
             num("robot.ratio_lo", f"{R}, medians 0.22-0.49 times that of the base policy (low end)", "0.22",
                 min(med[x] for x in FT) / med["Base"]),
             num("robot.ratio_hi", f"{R}, medians 0.22-0.49 (high end)", "0.49", max(med[x] for x in FT) / med["Base"]),
             num("robot.r.3m", f"{R}, 2.0 s (3M)", "2.0", med["3M"]), num("robot.r.3t", f"{R}, 2.5 s (3T)", "2.5", med["3T"]),
             num("robot.r.1t1m", f"{R}, 4.3 s (1T)", "4.3", med["1T"]), num("robot.r.1m", f"{R}, 4.3 s (1M)", "4.3", med["1M"]),
             eq("robot.unshown", f"{R}, four tracked crossings of fine-tuned policies not shown", 4,
                sum(1 for x in FT for e in crossed[x] if e["shown"] != "True")),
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
             eq("robot.holds_min", f"{R}, three to five holds per run (low end)", 3, min(len(holds(x)) for x in PACKAGES)),
             eq("robot.holds_max", f"{R}, three to five holds per run (high end)", 5, max(len(holds(x)) for x in PACKAGES)),
             num("robot.peak_lo", f"{R}, 0.8-1.3 m in each tracked hold (low end)", "0.8",
                 min(f(e, "peak_valid_cm") for x in PACKAGES for e in crossed[x]), 0.01),
             num("robot.peak_hi", f"{R}, 0.8-1.3 m (high end)", "1.3",
                 max(f(e, "peak_valid_cm") for x in PACKAGES for e in crossed[x]), 0.01),
             eq("robot.band_lo", f"{R} and App. B, band starts at 10 cm", 10, band[0]),
             eq("robot.band_hi", f"{R} and App. B, band ends at 80 cm", 80, band[1])]
    for where in (R, FR, "App. B (app:sel-tracker)"):
        rows.append(num("robot.gap_fill", f"{where}, gaps of up to 2.5 s bridged", "2.5", summ["gap_fill_s"]))
    for where in (FR, R):
        rows += [eq("robot.lost3t", f"{where}, tracker lost two of the five 3T holds before 80 cm", 2, len(lost3t)),
                 eq("robot.holds3t", f"{where}, of the five 3T holds", 5, len(holds("3T"))),
                 num("robot.stop3m", f"{where}, commanded stop and restart, 3M 4.0 s", "4.0", f(stop["3M"], "out_10_80_fill_time_s")),
                 num("robot.stop3t", f"{where}, commanded stop and restart, 3T 3.9 s", "3.9", f(stop["3T"], "out_10_80_fill_time_s"))]
    rows += [eq("robot.stop_hold_3m", f"{FR} and {R}, hold 3 of 3M has the commanded stop", 3, int(stop["3M"]["excursion"])),
             eq("robot.stop_hold_3t", f"{FR} and {R}, hold 3 of 3T has the commanded stop", 3, int(stop["3T"]["excursion"])),
             eq("robot.shown", f"{FR}, three left holds of each run", "3,3,3,3,3", ",".join(str(shown[x]) for x in PACKAGES)),
             eq("robot.gap_holds", f"{FR}, in one scored hold each of 3M and 3T a band end fell in a gap", "1,1",
                f"{len(gap['3M'])},{len(gap['3T'])}"),
             num("robot.gap3m_lo", f"{FR}, bounds 2.0-3.4 s (3M, low)", "2.0", f(gap["3M"][0], "out_10_80_time_lo_s")),
             num("robot.gap3m_hi", f"{FR}, bounds 2.0-3.4 s (3M, high)", "3.4", f(gap["3M"][0], "out_10_80_time_hi_s")),
             num("robot.gap3t_lo", f"{FR}, bounds 1.9-2.5 s (3T, low)", "1.9", f(gap["3T"][0], "out_10_80_time_lo_s")),
             num("robot.gap3t_hi", f"{FR}, bounds 1.9-2.5 s (3T, high)", "2.5", f(gap["3T"][0], "out_10_80_time_hi_s")),
             eq("robot.scored_counts", f"{FR}, three scored holds for base, 1M and 1T, two for 3M and 3T", "3,3,3,2,2",
                ",".join(str(len(scored[x])) for x in ("Base", "1M", "1T", "3M", "3T")))]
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
             num("robot.rate", f"{R} and App. B, 60 Hz", "60", statistics.median(rate)),
             eq("robot.base_station", f"{R} and App. B, seen by one base station (trackingRef devices in the files)", 1,
                len({c.split("_")[0] for p in trk for c in p.read_text().split("\n", 1)[0].split(",") if c.startswith("trackingRef")})),
             num("robot.smoothing", "App. B (app:sel-tracker), 0.6 s moving average (go2_real_lateral.py valid_smooth)", "0.6",
                 float(re.search(r"def valid_smooth\(y, valid, width=([0-9.]+)\)", script.read_text()).group(1)))]
    lim = []
    for lab, pk in PACKAGES.items():
        y = path(d, DEPLOY + pk + "/velocity/config.yaml").read_text().split("base_velocity:")[1]   # command clip
        mx = re.search(r"(?m)^\s+max:\s*\[([^\]]+)\]", y).group(1).split(",")                      # [vx, vy, wz]
        mn = re.search(r"(?m)^\s+min:\s*\[([^\]]+)\]", y).group(1).split(",")
        lim.append((float(mn[1]), float(mx[1])))
    rows.append(num("robot.joystick", f"{R}, the stack limits the lateral command to 0.5 m/s", "0.5",
                    max(max(abs(a), abs(b)) for a, b in lim)))
    rel = load_json(d, G + "eval/eval_suite_v2/RELEASE.json")
    released = next(r["onnx_sha256"] for r in rel["released"] if r["name"] == "V2n_s81")
    runs = {r["label"]: r for r in session["runs"]}
    ident = all(_sha(path(d, DEPLOY + PACKAGES[lab] + "/velocity/policy.onnx")) == runs[lab]["policy"]["deploy_onnx"]["sha256"]
                for lab in PACKAGES)
    rows += [eq("robot.onnx_match", f"{R}, the ONNX of each run (session.json) is the file at the pinned deploy commit",
                True, ident),
             eq("robot.3t_not_released", f"{R} and Sec. VIII-B held-out text, the 3T robot policy differs from the released policy",
                True, runs["3T"]["policy"]["deploy_onnx"]["sha256"] != released),
             eq("robot.seed81", f"{R} and Fig. 5 caption, PPO seed-81 policies", True,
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
    return heldout(d) + nrd(d) + policy(d) + mechanism(d) + robot(d)
