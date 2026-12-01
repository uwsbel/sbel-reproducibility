"""SO101 pick-and-place: Table tab:pickplace, Sec. VIII-A text (results_hardware.tex), Appendix B (app:sel-arm),
Fig. fig:pickplace (c) legend and caption, and the pick-and-place rows of Tables tab:dynamics and tab:cases (with
their text in Secs. IV and V).

Records: HF dataset uwsbel/NeDM, folder so101_pick_place/, data revision dcb873bc, code overlay revision 6039542e
(files/pickplace.json). Python stdlib and numpy only. Also: the six robot session logs of the stress test
(robot/logs/<session>/session.json: logged image size, recount of the placements) and the run configs of the two
NRDs (nrd/<model>/run_config.json: state history, Sec. IV-B).

Not checked here (see the README): the 24,576 episodes that the first PPO teacher generated (they are only in the
833 MB teacher/t1_expert_data/, 3 files of 8,192 episodes), and the 30 mm size of the real cube (no robot record
holds it; the 30 mm of Sec. IV-A is the simulated cube and is checked).
"""
import io
import json
import math
import re
import tarfile

import numpy as np

from checks.common import eq, load_json, num, path

P = "so101_pick_place/"
T_PP = "Table tab:pickplace"
S_HW = "Sec. VIII-A text (results_hardware.tex)"
APP = "Appendix B (app:sel-arm)"
T_DYN = "Table tab:dynamics, SO101 pick-and-place"
T_CASES = "Table tab:cases, SO101 pick-and-place"
S_CASES = "Sec. IV-A text (study_cases.tex)"
S_DYN = "Sec. V text (results_dynamics.tex, Pick-and-place)"

PLATE_LEFT, PLATE_RIGHT = "R->L", "L->R"     # results.json 'dir': the cube is carried to the left / to the right
FAIL = {"no release / stop": "carried without release", "grasp": "grasp failed", "released off plate": "released short"}


def wilson(k, n, z=1.959963984540054):
    """Wilson 95% interval of k of n, in percent."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def share_rows(cid, where, printed, eps):
    """placed / n (percent, Wilson low, Wilson high) of a list of episodes; printed = (k, n, pct, lo, hi) strings."""
    k, n = sum(e["place"] for e in eps), len(eps)
    lo, hi = wilson(k, n)
    rows = [eq(cid + "_k", where + ", placed", printed[0], k), eq(cid + "_n", where + ", episodes", printed[1], n)]
    names = ("pct", "rate (%)"), ("lo", "Wilson low (%)"), ("hi", "Wilson high (%)")
    for (s, label), p, v in zip(names, printed[2:], (100 * k / n, lo, hi)):
        if p is not None:
            rows.append(num(f"{cid}_{s}", f"{where}, {label}", p, v))
    return rows


def overlay_json(data_dir, name):
    """A config file of the code overlay so101_pick_place/code/source.tar.gz (source/<name>)."""
    with tarfile.open(path(data_dir, P + "code/source.tar.gz"), "r:gz") as tar:
        return json.load(io.TextIOWrapper(tar.extractfile("source/" + name), encoding="utf-8"))


def robot(data_dir):
    rows = []
    r = load_json(data_dir, P + "results/robot/results.json")
    E = [e for e in r["episodes"] if e["group"] == "stress_tb10"]
    left = [e for e in E if e["dir"] == PLATE_LEFT]
    right = [e for e in E if e["dir"] == PLATE_RIGHT]
    near = [e for e in E if e["cube_r_mm"] < 190]
    fails = [e for e in E if not e["place"]]
    count = lambda cls, eps=fails: sum(FAIL[e["fail_class"]] == cls for e in eps)

    # Table tab:pickplace
    rows += share_rows("pp_all", f"{T_PP}, All", ("36", "50", "72", "58", "83"), E)
    rows += share_rows("pp_left", f"{T_PP}, Plate left of the cube", ("19", "23", "83", "63", "93"), left)
    rows += share_rows("pp_right", f"{T_PP}, Plate right of the cube", ("17", "27", "63", "44", "78"), right)
    rows += share_rows("pp_near", f"{T_PP}, Cube within 19 cm of the base axis", ("1", "7", None, None, None), near)
    rows.append(eq("pp_fail_n", f"{T_PP}, Failures", "14", len(fails)))
    for cid, cls, p in (("pp_fail_norel", "carried without release", "6"), ("pp_fail_grasp", "grasp failed", "5"),
                        ("pp_fail_short", "released short", "3")):
        rows.append(eq(cid, f"{T_PP}, Failures, {cls}", p, count(cls)))

    # Fig. fig:pickplace (c): one marker per trial, legend counts by outcome
    rows.append(eq("fig_c_trials", "Fig. fig:pickplace (c), trials shown", "50", len(E)))
    for cid, label, p, v in (("fig_c_placed", "Placed", "36", len(E) - len(fails)),
                             ("fig_c_grasp", "Failed grasp", "5", count("grasp failed")),
                             ("fig_c_norel", "No release", "6", count("carried without release")),
                             ("fig_c_short", "Short release", "3", count("released short"))):
        rows.append(eq(cid, f"Fig. fig:pickplace (c) legend, {label}", p, v))

    # Sec. VIII-A text
    sessions = sorted({e["session"] for e in E})
    rows += share_rows("hw_outcome", f"{S_HW}, Outcome", ("36", "50", "72", "58", "83"), E)
    rows.append(eq("hw_sessions", f"{S_HW}, Outcome: six sessions", "6", len(sessions)))
    rows.append(eq("pp_caption_sessions", f"{T_PP} caption: six sessions", "6", len(sessions)))
    pct = 100 * sum(e["place"] for e in E) / len(E)
    rows.append(num("hw_outcome_pct2", f"{S_HW}, Outcome: 'the 72% describes this selected student'", "72", pct))
    rows.append(num("hw_sel_pct", f"{S_HW}, Selection: 'The 72% therefore describes the selected student'", "72", pct))
    # the robot's own session logs (robot/logs/<session>/session.json), from which results.json was built
    logs = [load_json(data_dir, P + f"robot/logs/{x}/session.json") for x in sessions]
    res = sorted({x["args"]["thumb_res"] for x in logs})
    rows.append(eq("fig_logged_px", "Fig. fig:pickplace caption: images logged at (pixels)", "112",
                   res[0] if len(res) == 1 else str(res)))
    rows.append(eq("hw_outcome_k_logs", f"{S_HW}, Outcome: placed, recounted from the six session logs", "36",
                   sum(bool(e["place"]) for x in logs for e in x["episodes"])))
    rows.append(eq("hw_outcome_n_logs", f"{S_HW}, Outcome: episodes, recounted from the six session logs", "50",
                   sum(len(x["episodes"]) for x in logs)))
    s = load_json(data_dir, P + "results/robot/stress_episodes.json")         # unrounded positions of results.json
    assert sorted(x["id"] for x in s) == sorted(f"{e['session'][-6:]}/{e['ep']}" for e in E)
    rows.append(num("hw_r_lo", f"{S_HW}, Robot test: cube radius from (mm)", "177", min(x["cube_r"] for x in s)))
    rows.append(num("hw_r_hi", f"{S_HW}, Robot test: cube radius to (mm)", "289", max(x["cube_r"] for x in s)))
    rows.append(num("hw_a_lo", f"{S_HW}, Robot test: cube angle from (deg)", "-47", min(x["cube_deg"] for x in s)))
    rows.append(num("hw_a_hi", f"{S_HW}, Robot test: cube angle to (deg)", "40", max(x["cube_deg"] for x in s)))
    ex = [x for x in r["excluded"] if x["session"] in sessions]
    rows.append(eq("hw_excluded", f"{S_HW}, Robot test: starts excluded (no policy step)", "1",
                   sum("no policy step" in x["why"] for x in ex)))
    by_start = sorted(sessions, key=lambda x: r["sessions"][x]["start"])
    got = [f"{sum(e['place'] for e in E if e['session'] == x)}/{sum(e['session'] == x for e in E)}" for x in by_start]
    for i, (p, v) in enumerate(zip(["8/10", "2/2", "5/8", "7/10", "8/10", "6/10"], got)):
        rows.append(eq(f"hw_session{i + 1}", f"{S_HW}, Results: score of session {i + 1}", p, v))
    rows.append(eq("hw_fail_n", f"{S_HW}, Results: failures", "14", len(fails)))
    rows.append(eq("hw_fail_norel", f"{S_HW}, Results: carried without release", "6", count("carried without release")))
    rows.append(eq("hw_fail_norel_right", f"{S_HW}, Results: ... of them with the plate to the right", "5",
                   count("carried without release", [e for e in fails if e["dir"] == PLATE_RIGHT])))
    rows.append(eq("hw_fail_grasp", f"{S_HW}, Results: failed grasps", "5", count("grasp failed")))
    rows.append(eq("hw_fail_short", f"{S_HW}, Results: released short", "3", count("released short")))
    rows.append(eq("hw_fail_short_right", f"{S_HW}, Results: released short with the plate to the right (all)", "3",
                   count("released short", [e for e in fails if e["dir"] == PLATE_RIGHT])))
    rows.append(num("hw_right_pct", f"{S_HW}, Results: plate right (%)", "63", 100 * sum(e["place"] for e in right) / len(right)))
    rows.append(num("hw_left_pct", f"{S_HW}, Results: plate left (%)", "83", 100 * sum(e["place"] for e in left) / len(left)))
    rows.append(eq("hw_near_k", f"{S_HW}, Results: cubes close to the base placed (once)", "1", sum(e["place"] for e in near)))
    rows.append(eq("hw_near_n", f"{S_HW}, Results: ... in seven episodes", "7", len(near)))

    # Selection (Sec. VIII-A) and Appendix B: the screen, recounted from the episode records of the screening group
    screen = {}
    for e in r["episodes"]:
        if e["group"] == "screening_20261027":
            k, n = screen.get(e["student"], (0, 0))
            screen[e["student"]] = (k + e["place"], n + 1)
    chosen = {e["student"] for e in E}
    assert len(chosen) == 1
    chosen = chosen.pop()
    rows.append(eq("hw_sel_students", f"{S_HW}, Selection: candidate students in the robot screen", "7", len(screen)))
    rows.append(eq("hw_sel_new", f"{S_HW}, Selection: stress episodes", "50", len(E)))
    rows.append(eq("app_students", f"{APP}: candidate students", "7", len(screen)))
    others = sorted({n for k, (_, n) in screen.items() if k != "D"})
    rows.append(eq("app_eps_each", f"{APP}: episodes per candidate (all but the previous student)", "4",
                   others[0] if len(others) == 1 else str(others)))
    rows.append(eq("app_eps_prev", f"{APP}: episodes of the previous student", "8", screen["D"][1]))
    rows.append(eq("app_screen_k", f"{APP}: placements in the screen", "22", sum(k for k, _ in screen.values())))
    rows.append(eq("app_screen_n", f"{APP}: screen episodes", "32", sum(n for _, n in screen.values())))
    rows.append(eq("app_chosen_k", f"{APP}: chosen student, placed", "4", screen[chosen][0]))
    rows.append(eq("app_chosen_n", f"{APP}: chosen student, episodes", "4", screen[chosen][1]))
    rows.append(eq("app_stress_k", f"{APP}: 'the 36 of 50 of the selected student', placed", "36", sum(e["place"] for e in E)))
    rows.append(eq("app_stress_n", f"{APP}: 'the 36 of 50 of the selected student', episodes", "50", len(E)))
    D = [e for e in r["episodes"] if e["student"] == "D" and e["group"] != "stress_tb10"]
    noted = [e for e in D if e["place"] and re.search(r"OFF MAT|WRONG SPOT", e["typed"].upper())]
    days = sorted({e["session"][5:13] for e in D})
    rows.append(eq("app_prev_k", f"{APP}: previous student, placed", "19", sum(e["place"] for e in D)))
    rows.append(eq("app_prev_n", f"{APP}: previous student, episodes", "28", len(D)))
    rows.append(eq("app_prev_days", f"{APP}: previous student, days", "4", len(days)))
    rows.append(eq("app_prev_stressday", f"{APP}: the days include the stress-test day", "True",
                   str(sorted({e["session"][5:13] for e in E}) == [days[-1]])))
    rows.append(eq("app_prev_k_strict", f"{APP}: previous student, without the two noted placements", "17",
                   sum(e["place"] for e in D) - len(noted)))
    rows.append(eq("app_prev_noted", f"{APP}: noted placements (off the mat or in the wrong spot)", "2", len(noted)))
    return rows


def selection_sim(data_dir):
    rows = []
    g = load_json(data_dir, P + "results/sim_checks/v12_tb10_s1210_it1000.json")
    assert g["ckpt_sha256"] == load_json(data_dir, P + "results/robot/results.json")["students"]["tb10"]["student_sha256"]
    gates = g["gates"]
    rows.append(num("app_g1", f"{APP}: placed on the nominal simulated table (%)", "3.5",
                    sum(gates["G1"]["cand_sets"]) / len(gates["G1"]["cand_sets"])))
    online = overlay_json(data_dir, "configs/so101_policy/vision/viral_r2s_online_v12_tb10.json")
    rows.append(num("app_table", f"{APP}: trained for a table lower by (mm)", "10", -1000 * online["table_bias"]["plane"][0]))
    p3 = gates["G3"]["planes"]["g3_p3"]["place"]
    rows.append(eq("app_g3", f"{APP}: cubes placed in the second table-height check", "94", p3["cand"]))
    rows.append(num("app_g3_line", f"{APP}: threshold of that check", "144.9", p3["D"] - p3["tol"]))
    rule = path(data_dir, P + "results/sim_checks/LAB_PICK_RULE_v13.md").read_text()
    m = re.search(r"G3 at -3 mm and \+3 mm: places >= (\d+)", rule)
    rows.append(eq("app_rule_line", f"{APP}: later rule, lowered threshold", "90", int(m.group(1)) if m else "not found"))
    rows.append(eq("app_rule_exempt", f"{APP}: later rule exempts lower-table students from the nominal check", "True",
                   str("Lower-table students are exempt" in rule)))
    plan = path(data_dir, P + "results/sim_checks/LAB_PLAN_v13.md").read_text()
    line = next((x for x in plan.splitlines() if g["ckpt_sha256"][:8] in x), "")
    m = re.search(r"(\d)th by places", line)
    rows.append(eq("app_fifth", f"{APP}: reached the robot as optional candidate number", "5",
                   int(m.group(1)) if m and line.startswith("| opt.") else "not found"))
    return rows


def chain(data_dir):
    """Training chain (Sec. VIII-A) and the pick-and-place row of Table tab:cases (with Sec. IV-A)."""
    rows = []
    man = {k: load_json(data_dir, P + f"nrd_data/{k}/manifest.json") for k in ("production_plus", "noisy_v1", "expert_v2", "policy_v3")}
    prod = load_json(data_dir, P + "nrd_data/production_plus/production_manifest.json")
    extra = load_json(data_dir, P + "nrd_data/production_plus/extra_manifest.json")
    base = sum(prod["episode_counts"].values()) + sum(extra["episode_counts"].values())
    assert base == man["production_plus"]["episodes"]
    fams = set(prod["episode_counts"]) | set(extra["episode_counts"])
    add = {k: man[k]["episodes"] for k in ("noisy_v1", "expert_v2", "policy_v3")}
    for k in add:
        assert sum(man[k]["split_counts"].values()) == add[k]
    policies = man["policy_v3"]["policies"]
    test = load_json(data_dir, P + "nrd_test/manifest.json")
    system = load_json(data_dir, P + "nrd_test/system.json")
    bodies = {b["name"]: b for b in system["bodies"]}
    pairs = [p["name"] for p in system["pair_metadata"]]

    rows.append(eq("hw_base", f"{S_HW}, Training chain: base NRD scripted episodes", "37,500", base))
    rows.append(eq("hw_base_fam", f"{S_HW}, Training chain: grasp families", "12", len(fams)))
    rows.append(eq("hw_noisy", f"{S_HW}, Training chain: episodes with command noise", "10,000", add["noisy_v1"]))
    rows.append(eq("hw_expert", f"{S_HW}, Training chain: scripted expert episodes", "26,763", add["expert_v2"]))
    rows.append(eq("hw_policy", f"{S_HW}, Training chain: PPO-policy episodes", "19,231", add["policy_v3"]))
    rows.append(eq("hw_policies", f"{S_HW}, Training chain: PPO policies", "7", len({p["file"] for p in policies})))
    h110 = overlay_json(data_dir, "configs/so101_pick_place/teacher/env_jt_h110.json")
    v8 = overlay_json(data_dir, "configs/so101_policy/ppo/r2s/teacher_roll_v8.json")
    v12 = overlay_json(data_dir, "configs/so101_policy/ppo/r2s/teacher_roll_v12_fr10.json")
    student = overlay_json(data_dir, "configs/so101_policy/vision/viral_r2s_v1.json")
    rows.append(num("hw_hold", f"{S_HW}, Training chain: hold limit (s)", "2.5", h110["task"]["hold_cap_s"]))
    rows.append(num("hw_roll", f"{S_HW}, Training chain: wrist-roll limit (deg)", "98", v8["roll_hi_deg"]))
    m = re.search(r"robot stalls: ([^;]*);", v8["note"])                    # the robot episodes that set this limit
    rows.append(eq("hw_stalls", f"{S_HW}, Use of real data: wrist-roll stalls on the robot", "2",
                   len(set(re.findall(r"eval_\d{8}_\d{6}/ep_\d+", m.group(1)))) if m else "not found"))
    rows.append(num("hw_table", f"{S_HW}, Training chain: lower table (mm)", "10", 1000 * v12["floor_raise"][0]))
    rows.append(eq("hw_res", f"{S_HW}, Training chain: image size (px)", "224", student["res"]))
    rows.append(eq("hw_cams", f"{S_HW}, Training chain: image encoders (external + wrist)", "2", len(student["cameras"])))
    rows.append(eq("hw_encoder", f"{S_HW}, Training chain: encoder", "ResNet18", {"resnet18": "ResNet18"}.get(student["encoder"], student["encoder"])))
    rows.append(eq("hw_chunk", f"{S_HW}, Training chain: joint targets per chunk", "10", student["chunk"]))
    rows.append(eq("hw_exec", f"{S_HW}, Training chain: targets executed per query", "5", student["n_exec"]))
    files = load_json(data_dir, P + "release_manifest.json")["files"]
    recs = {k.split("/")[3] for k in files if k.startswith(P + "robot/lerobot_recordings/") and k.endswith("/meta/info.json")}
    rows.append(eq("hw_teleop", f"{S_HW}, Use of real data: teleoperation recordings", "2", len(recs)))

    w = "Table tab:cases, SO101 pick-and-place"
    rows.append(eq("cases_mujoco", f"{w}: source simulator", "MuJoCo 3.15",
                   "MuJoCo " + ".".join(test["environment"]["packages"]["mujoco"].split(".")[:2])))
    rows.append(num("cases_step", f"{w}: physics step (ms)", "0.5", 1000 * test["config"]["physics"]["timestep_s"]))
    rows.append(eq("cases_arm", f"{w}: arm state size", "12", bodies["arm"]["state_dim"]))
    rows.append(eq("cases_cube", f"{w}: cube state size", "13", bodies["cube"]["state_dim"]))
    rows.append(eq("cases_pairs", f"{w}: contact pairs", "fixed_jaw_cube, moving_jaw_cube, cube_table", ", ".join(pairs)))
    rows.append(eq("cases_action", f"{w}: joint targets", "6", bodies["arm"]["action_dim"]))
    rows.append(eq("cases_base", f"{w}: base scripted episodes", "37,500", base))
    rows.append(eq("cases_base_fam", f"{w}: grasp families of the base data", "12", len(fams)))
    rows.append(eq("cases_added", f"{w}: policy NRD adds (noisy, expert, policy)", "55,994", sum(add.values())))
    rows.append(eq("cases_test", f"{w}: test episodes", "3,050", test["episodes"]))
    rows.append(eq("cases_real", f"{w}: real arm trials", "50",
                   sum(e["group"] == "stress_tb10" for e in load_json(data_dir, P + "results/robot/results.json")["episodes"])))

    rows.append(eq("sc_joints", f"{S_CASES}: joints of the arm", "6", len(bodies["arm"]["joint_names"])))
    rows.append(num("sc_cube", f"{S_CASES}: cube size (mm)", "30", 1000 * test["config"]["cube"]["size_m"]))
    rows.append(num("sc_len", f"{S_CASES}: episode length (s)", "4", system["target_time_s"]))
    rows.append(eq("sc_fam", f"{S_CASES}: grasp families", "12", len(fams)))
    rows.append(eq("sc_policies", f"{S_CASES}: PPO policies", "7", len({p["file"] for p in policies})))
    rows.append(eq("dyn_text_policies", f"{S_DYN}: the policy NRD was fine-tuned on episodes of seven PPO policies", "7",
                   len({p["file"] for p in policies})))
    return rows


def dynamics(data_dir):
    """Pick-and-place rows of Table tab:dynamics: 1 s windows from the stored summary of the selected families (the
    test record keeps no per-window errors; T2 recomputes them), whole 4 s rollouts recomputed from per_episode."""
    rows = []
    d = load_json(data_dir, P + "results/nrd/sealed_test.json")
    system = load_json(data_dir, P + "nrd_test/system.json")
    sel = {f["name"] for f in system["families"] if f["select"]}
    for label, m, printed in (("Model A (base NRD c0_s62)", "c0_s62", ("0.16", "3.48", "1.20", "9.41")),
                              ("Model B (policy NRD c1_s62)", "c1_s62", ("0.22", "4.13", "1.37", "11.03"))):
        M = d["models"][m]
        eps = [e for e in M["per_episode"] if e["family"] in sel]
        assert all(e["scored_finite"] for e in eps)
        rows.append(eq(f"dyn_{m}_n", f"{T_DYN}, {label}: test episodes", "2,000", len(eps)))
        w = M["selected"]["windows"]["1.0"]["cube"]["pos_m"]
        rows.append(num(f"dyn_{m}_w_med", f"{T_DYN}, {label}: cube position 1 s windows, median (mm)", printed[0], w["median"], 1000))
        rows.append(num(f"dyn_{m}_w_p95", f"{T_DYN}, {label}: cube position 1 s windows, p95 (mm)", printed[1], w["p95"], 1000))
        v = np.array([e["free"]["target"]["cube"]["pos_m"] for e in eps])
        rows.append(num(f"dyn_{m}_f_med", f"{T_DYN}, {label}: cube position whole 4 s, median (mm)", printed[2], np.median(v), 1000))
        rows.append(num(f"dyn_{m}_f_p95", f"{T_DYN}, {label}: cube position whole 4 s, p95 (mm)", printed[3], np.quantile(v, 0.95), 1000))
        if m == "c0_s62":
            fams = {e["family"] for e in eps}
            rows.append(eq("dyn_text_n", f"{S_DYN}: scripted test episodes", "2,000", len(eps)))
            rows.append(eq("dyn_text_fam", f"{S_DYN}: grasp families", "7", len(fams)))
        tag = "base NRD" if m == "c0_s62" else "policy NRD"
        rows.append(num(f"dyn_text_{m}_w_med", f"{S_DYN}: {tag}, 1 s windows median (mm)", printed[0], w["median"], 1000))
        rows.append(num(f"dyn_text_{m}_w_p95", f"{S_DYN}: {tag}, 1 s windows p95 (mm)", printed[1], w["p95"], 1000))
        rows.append(num(f"dyn_text_{m}_f_p95", f"{S_DYN}: {tag}, whole 4 s p95 (mm)", printed[3], np.quantile(v, 0.95), 1000))
    rows.append(num("dyn_whole_s", f"{T_DYN}: whole rollout (s; target step x step of the test record)", "4",
                    d["target_step"] * d["dt_s"]))
    w = "Sec. IV-B text (study_cases.tex, protocol)"
    rows.append(eq("protocol_test", f"{w}: pick-and-place NRD test episodes", "3,050",
                   load_json(data_dir, P + "nrd_test/manifest.json")["episodes"]))
    rows.append(eq("protocol_models", f"{w}: released NRDs run on the test", "2", len(d["models"])))
    # window rollouts of the pick-and-place test, as each model was evaluated, and the state history of each model
    one = lambda vals: vals[0] if len(set(vals)) == 1 else float("nan")          # the two models must agree
    ev = [d["models"][m]["evaluation"]["windows"] for m in sorted(d["models"])]
    hist = [load_json(data_dir, P + f"nrd/{m}/run_config.json")["model_config"]["history"] for m in sorted(d["models"])]
    rows.append(eq("protocol_history", f"{w}: pick-and-place rollouts start from a recorded history of (states)", "4", one(hist)))
    rows.append(num("protocol_every", f"{w}: pick-and-place, a window starts every (s)", "0.5", one([x["start_every_s"] for x in ev])))
    rows.append(num("protocol_horizon", f"{w}: pick-and-place window rollouts run for (s; longest window horizon)", "1",
                    one([max(x["horizons_s"]) for x in ev])))
    return rows


def run(data_dir):
    return robot(data_dir) + selection_sim(data_dir) + chain(data_dir) + dynamics(data_dir)
