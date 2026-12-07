"""Architecture study, pick-and-place (Sec. VI, Appendix A; Table 2 tab:architecture, Table 3 tab:architecture-policies).

Records:
  so101_pick_place/results/nrd/sealed_test.json             released test record of the 3T (policy NRD c1_s62)
  so101_pick_place/nrd/c1_s62/complete.json                 released policy NRD (SHA-256 of the file the study used)
  so101_pick_place/nrd_data/policy_v3/manifest.json         released data manifest (the seven data policies)
  so101_pick_place/release_manifest.json                    SHA-256 of the released 3T run-b teacher (second computer)
  so101_pick_place/arch_ablation/...                        the study records (3M, 1T, 1M NRDs, teachers, evaluations)
  so101_pick_place/arch_ablation/nrd/3m_c1_s62/best.pt      the 3M NRD, read without torch for its tensor shapes only
  so101_pick_place/arch_ablation/eval/mujoco{,_second_computer}/  per-task MuJoCo records of the twelve teachers (Table 3;
                                                            second computer)

Labels: 3t = released policy NRD c1_s62; 3m; 1tlt / 1mlt = one network with a trained linear path (the 1T and 1M of
the tables). The release also holds one-network models without a linear path (1t, 1m) and with a fixed one (1tlf,
1mlf); the paper does not report them. Teachers: first PPO teacher (teacher A), PPO runs a, b, c, 256 development tasks.
"""
import math

import numpy as np

from checks.arch_justin import torch_dict
from checks.common import eq, load_json, num, path

A = "so101_pick_place/arch_ablation"
HELD = "fixed_jaw_cube+moving_jaw_cube"          # cube in both jaws and off the table at the window start
TAB = "Table 2 (tab:architecture), pick-and-place"
POL = "Table 3 (tab:architecture-policies), pick-and-place"
VIA, VID, VIF = "Sec. VI-A text", "Sec. VI-D text", "Sec. VI-F text"
INTRO, CONCL = "Sec. I text", "Sec. X (conclusion) text"


def claim(cid, where, printed, recomputed, ok):
    """A printed statement (bound, label) against a recomputed value; ok computed by the caller."""
    return {"id": cid, "where": where, "printed": printed, "recomputed": recomputed, "ok": bool(ok)}


def run(data_dir):
    rows = []
    # ---------------------------------------------------------------- open-loop test (2,000 scripted episodes)
    pub = load_json(data_dir, "so101_pick_place/results/nrd/sealed_test.json")["models"]
    s2 = load_json(data_dir, f"{A}/results/sealed_test_stage2.json")["models"]
    lt = load_json(data_dir, f"{A}/results/sealed_test_linmap_allsteps_stage2.json")["models"]
    model = {"3T": pub["c1_s62"], "3M": s2["3m"], "1T": lt["1tlt"], "1M": lt["1mlt"]}

    def win(m):
        return m["selected"]["windows"]["1.0"]

    def held(m):
        return m["selected"]["windows"]["by_start_contact"][HELD]["1.0"]

    def ang(k):
        return math.degrees(held(model[k])["cube"]["angle_rad"]["p95"])

    sha3t = {pub["c1_s62"]["checkpoint_sha256"], s2["3t"]["checkpoint_sha256"], lt["3t"]["checkpoint_sha256"]}
    rows.append(claim("pp_3t_policy_nrd", f"{TAB}, caption: the 3T is the policy NRD (c1_s62), also in the study's scoring runs",
                      "the policy NRD", "3T checkpoint SHA-256 in the three test records: "
                      + ", ".join(s[:8] for s in sorted(sha3t)), len(sha3t) == 1))
    eps = {k: m["selected"]["episodes"] for k, m in model.items()}
    rows.append(eq("pp_episodes", f"{TAB}, row label (2,000 scripted episodes)", "2,000",
                   eps["3T"] if len(set(eps.values())) == 1 else str(eps)))
    nw = {k: held(m)["windows"] for k, m in model.items()}
    rows.append(eq("pp_held_windows", f"{TAB}, held windows (6,315 windows)", "6,315",
                   nw["3T"] if len(set(nw.values())) == 1 else str(nw)))
    printed = {"3T": ("0.22", "4.13", "3.2", "5.0"), "3M": ("0.65", "13.69", "4.8", "19.2"),
               "1T": ("0.31", "6.35", "16.1", "8.8"), "1M": ("0.41", "10.50", "20.2", "13.1")}
    for k, (p50, p95, a95, pos) in printed.items():
        w, h = win(model[k]), held(model[k])
        rows.append(num(f"pp_win1s_med_{k}", f"{TAB}, cube position 1 s windows, median, {k} (mm)", p50,
                        w["cube"]["pos_m"]["median"], 1e3))
        rows.append(num(f"pp_win1s_p95_{k}", f"{TAB}, cube position 1 s windows, p95, {k} (mm)", p95,
                        w["cube"]["pos_m"]["p95"], 1e3))
        rows.append(num(f"pp_held_ang_{k}", f"{TAB}, held cube angle after 1 s, p95, {k} (deg)", a95, ang(k)))
        rows.append(num(f"pp_held_pos_{k}", f"{TAB}, held cube position after 1 s, p95, {k} (mm)", pos,
                        h["cube"]["pos_m"]["p95"], 1e3))
        rows.append(num(f"pp_held_ang_{k}_txt", f"{VID}, held cube angle p95, {k} (deg)", a95, ang(k)))
    pos = {k: held(m)["cube"]["pos_m"]["p95"] * 1e3 for k, m in model.items()}
    three, one = (pos["3T"], pos["3M"]), (pos["1T"], pos["1M"])
    rows.append(claim("pp_held_pos_overlap", f"{VID}, held windows: the p95 cube position error does not separate one "
                      "network from three", "does not separate",
                      f"three networks {min(three):.1f}-{max(three):.1f} mm, one network {min(one):.1f}-{max(one):.1f} mm",
                      max(min(three), min(one)) <= min(max(three), max(one))))
    rows.append(num("pp_intro_ang_3T", f"{INTRO}, held cube angle p95, three Transformers (deg)", "3.2", ang("3T")))
    rows.append(num("pp_intro_ang_1T", f"{INTRO}, held cube angle p95, one Transformer (deg)", "16.1", ang("1T")))
    for k, p in (("3T", "3.2"), ("1T", "16.1"), ("1M", "20.2")):
        rows.append(num(f"pp_concl_ang_{k}", f"{CONCL}, held cube angle p95 after 1 s, {k} (deg)", p, ang(k)))

    # ---------------------------------------------------------------- Sec. VI-A: parameter matching
    par = {"3T": s2["3t"]["parameters"], "3M": s2["3m"]["parameters"], "1T": lt["1tlt"]["parameters"],
           "1M": lt["1mlt"]["parameters"]}
    diff = {k: 100.0 * (v / par["3T"] - 1.0) for k, v in par.items() if k != "3T"}
    rows.append(claim("pp_param_3t_range", f"{VIA}, pick-and-place 3T inside 2.40-2.53 M parameters", "2.40-2.53 M",
                      f"{par['3T']:,} parameters", 2.395e6 <= par["3T"] < 2.535e6))
    rows.append(claim("pp_param_within3", f"{VIA}, pick-and-place 3M, 1T, 1M within 3 % of the 3T", "within 3%",
                      ", ".join(f"{k} {v:+.3f} %" for k, v in diff.items()), max(abs(v) for v in diff.values()) < 3.0))
    rows.append(num("pp_param_1t_diff", f"{VIA}, the exception, pick-and-place 1T (%)", "2.6", diff["1T"]))
    small = {k: diff[k] for k in ("3M", "1M")}
    rows.append(claim("pp_param_within1", f"{VIA}, pick-and-place 3M and 1M within 1 %", "within 1%",
                      ", ".join(f"{k} {v:+.3f} %" for k, v in small.items()),
                      max(abs(v) for v in small.values()) < 1.0))
    # Sec. VI-A: 3M trunks, from the tensor shapes of the 3M NRD (read without torch)
    sd = torch_dict(path(data_dir, f"{A}/nrd/3m_c1_s62/best.pt"))["model_state_dict"]
    shape = {}
    for net in ("core", "collision", "contact"):
        pre = f"{net}.trunk.blocks."
        blocks = {k[len(pre):].split(".")[0] for k in sd if k.startswith(pre)}
        width = {sd[k][0] for k in sd if k.startswith(pre) and k.endswith(".ln.weight")} | {sd[f"{net}.trunk.inp.weight"][0]}
        shape[net] = (len(blocks), width)
    rows.append(claim("pp_trunk_3m", f"{VIA}, pick-and-place 3M, two-block residual MLP of width 256 in place of each "
                      "Transformer encoder (core, collision, contact)", "two blocks of width 256",
                      "; ".join(f"{k} {nb} blocks, width {sorted(w)}" for k, (nb, w) in shape.items()),
                      all(nb == 2 and w == {256} for nb, w in shape.values())))

    # ---------------------------------------------------------------- Sec. VI-F and Fig. 2(e): MLP against Transformer trunks
    vals = {k: (win(model[k])["cube"]["pos_m"]["median"], win(model[k])["cube"]["pos_m"]["p95"],
                held(model[k])["cube"]["angle_rad"]["p95"], held(model[k])["cube"]["pos_m"]["p95"]) for k in ("3T", "3M")}
    rows.append(claim("pp_trunk_3m_worse", f"{VIF}, pick-and-place 3M less accurate than the 3T (four values of Table 2)",
                      "3M less accurate", "3M / 3T = " + ", ".join(f"{m / t:.2f}" for m, t in zip(vals["3M"], vals["3T"])),
                      all(m > t for m, t in zip(vals["3M"], vals["3T"]))))
    h = load_json(data_dir, f"{A}/horizon/horizon_errors.json")
    for where in ("Fig. 2 (fig:architecture) caption (e), whole 4 s rollouts", f"{VIF}, median error after 4 s"):
        rows.append(num(f"pp_horizon_s[{where}]", f"{where}, rollout horizon of the scorer (s)", "4",
                        h["target_step"] * h["dt_s"]))
    i4 = h["time_s"].index(4.0)
    med4 = {k: h["stages"]["stage2"][k]["subsets"]["selected"]["scorer"]["cube_pos_m"]["median"][i4] for k in ("3t", "3m")}
    rows.append(num("pp_trunk_4s", f"{VIF}, 3M / 3T median cube error after 4 s (Fig. 2(e))", "2.8", med4["3m"] / med4["3t"]))

    # ---------------------------------------------------------------- Table 3: first PPO teacher, tasks solved
    res = load_json(data_dir, f"{A}/eval/chrono/results.json")
    own = load_json(data_dir, f"{A}/eval/own_nrd/own_nrd_success.json")
    t = {}
    for r in res["teachers"]:
        t.setdefault(r["label"], {})[r["seed"]] = r
    o = {}
    for r in own["rows"]:
        o.setdefault(r["label"], {})[r["run"]] = r
    n_tasks = {r[w]["n"] for r in res["teachers"] for w in ("own_nrd", "mujoco", "chrono")}
    ntask = next(iter(n_tasks)) if len(n_tasks) == 1 else str(n_tasks)
    rows.append(eq("pp_tasks", f"{POL}, caption (256 development tasks)", "256", ntask))
    runs = {lab: "".join(sorted(v)) for lab, v in t.items()}
    rows.append(claim("pp_three_seeds", f"{POL}, caption (three PPO runs per variant)", "3 per variant",
                      ", ".join(f"{k}: {v}" for k, v in runs.items()),
                      set(runs) == {"3t", "3m", "1tlt", "1mlt"} and set(runs.values()) == {"abc"}))
    n_runs = {len(v) for v in t.values()}
    n_runs = next(iter(n_runs)) if len(n_runs) == 1 else str(n_runs)
    for where in (f"{INTRO} (3T teachers, over three PPO seeds)", f"{VID} (the three 1T teachers)"):
        rows.append(eq(f"pp_three_seeds_txt[{where}]", f"{where}, PPO runs", "3", n_runs))
    same = all(o[lab][x][w]["success15_count"] == t[lab][x][w]["success"] for lab in t for x in t[lab]
               for w in ("own_nrd", "mujoco"))
    rows.append(claim("pp_success_rule", f"{POL}, caption: success = cube within 15 mm and 15 deg of the goal",
                      "15 mm and 15 deg", f"record title {own['title']!r}; its counts equal the table counts "
                      f"(own NRD, MuJoCo) in all {sum(len(v) for v in t.values())} runs: {same}",
                      "15 mm / 15 deg" in own["title"] and same))
    printed = {"3t": ("3T", "248, 249, 248", "252, 253, 251", "252, 252, 250"),
               "3m": ("3M", "7, 0, 1", "5, 0, 0", "4, 0, 0"),
               "1tlt": ("1T", "0, 240, 228", "0, 16, 28", "0, 19, 29"),
               "1mlt": ("1M", "97, 141, 159", "15, 23, 29", "17, 23, 30")}
    for lab, (name, p_own, p_mj, p_ch) in printed.items():
        for col, p, key in (("own NRD", p_own, "own_nrd"), ("MuJoCo", p_mj, "mujoco"), ("Chrono", p_ch, "chrono")):
            for x, pv in zip("abc", p.split(", ")):
                rows.append(eq(f"pp_teacher_{lab}_{key}_{x}", f"{POL}, {name}, {col}, run {x}", pv,
                               t[lab][x][key]["success"]))

    # ---------------------------------------------------------------- Sec. VI-D text (and Sec. I, Sec. X, abstract)
    it = {int(r["ckpt"].split("model_")[-1].split(".")[0]) for r in res["teachers"]}
    rows.append(claim("pp_one_budget", f"{VID}, the first PPO teacher of every variant trained with one budget",
                      "one budget", "PPO iteration of the checkpoint: " + ", ".join(str(i) for i in sorted(it))
                      + f" in all {len(res['teachers'])} runs", len(it) == 1))
    c1 = load_json(data_dir, "so101_pick_place/nrd/c1_s62/complete.json")["checkpoint_sha256"]
    nrd3t = {o["3t"][x]["chain_nrd_sha256"] for x in "abc"} | {o["3t"][x]["own_nrd"]["nrd_sha256"] for x in "abc"}
    rows.append(claim("pp_3t_row_nrd", f"{VID}, the 3T row uses the policy NRD of the real-arm student (released c1_s62)",
                      "the policy NRD", "NRD SHA-256 of the 3T teachers " + ", ".join(s[:8] for s in sorted(nrd3t))
                      + f"; released c1_s62 {c1[:8]}", nrd3t == {c1}))
    mj = lambda lab: [t[lab][x]["mujoco"]["success"] for x in "abc"]        # noqa: E731
    for where in (VID, INTRO, CONCL, "Abstract"):
        rows.append(num(f"pp_3t_mj_min[{where}]", f"{where}, 3T teachers in MuJoCo, low", "251", min(mj("3t"))))
        rows.append(num(f"pp_3t_mj_max[{where}]", f"{where}, 3T teachers in MuJoCo, high", "253", max(mj("3t"))))
        rows.append(eq(f"pp_tasks_txt[{where}]", f"{where}, development tasks (of 256)", "256", ntask))
    one_mj = mj("1tlt") + mj("1mlt")
    # ---------------------------------------------------------------- Sec. VI-D, abstract, Sec. I, Sec. X: second computer
    # The same MuJoCo evaluation of the twelve teachers on a second computer (eval/mujoco_second_computer/), compared task
    # by task with the per-task records of Table 3 (eval/mujoco/<label>/). Counts are net: solved there minus solved here.
    SC = f"{A}/eval/mujoco_second_computer"
    keys = [(lab, x) for lab in ("3t", "3m", "1tlt", "1mlt") for x in "abc"]

    def gate2(rel):
        with np.load(path(data_dir, rel), allow_pickle=False) as z:
            return {k: z[k] for k in ("success", "seeds", "world", "device", "policy_sha256")}

    ref = {k: gate2(f"{A}/eval/mujoco/{k[0]}/tA_{k[0]}_s62_{k[1]}_final_gate2.npz") for k in keys}
    sec = {k: gate2(f"{SC}/tA_{k[0]}_s62_{k[1]}_final_gate2.npz") for k in keys}
    ok_ref = all(int(ref[k]["success"][:256].sum()) == t[k[0]][k[1]]["mujoco"]["success"] for k in keys)
    rows.append(claim("pp_sc_ref_records", f"{POL}, MuJoCo column: the per-task records give the table counts",
                      "Table 3 counts", f"per-task records eval/mujoco/ equal results.json in {len(keys)} runs: {ok_ref}",
                      ok_ref))
    same_in = [k for k in keys if np.array_equal(ref[k]["seeds"], sec[k]["seeds"]) and len(sec[k]["seeds"]) == 256
               and str(sec[k]["world"]) == "mujoco" and str(sec[k]["device"]) == "cpu"]
    other_sha = [k for k in keys if str(ref[k]["policy_sha256"]) != str(sec[k]["policy_sha256"])]
    rel_b = load_json(data_dir, "so101_pick_place/release_manifest.json")["files"][
        "so101_pick_place/teacher/t0_nC1_s62_b/model_00171.pt"]["sha256"]
    sec_b = str(sec[("3t", "b")]["policy_sha256"])
    rows.append(eq("pp_sc_teachers", f"{VID}, second computer: the same MuJoCo evaluation of the twelve teachers "
                   "(same 256 task seeds, CPU MuJoCo, same teacher file; 3T run b: the released copy "
                   "so101_pick_place/teacher/t0_nC1_s62_b; SHA-256 checked here)", "12",
                   len(same_in) if other_sha in ([], [("3t", "b")]) and sec_b == rel_b
                   else f"{len(same_in)}; other files: {other_sha}; 3T run b {sec_b[:8]}, released copy {rel_b[:8]}"))
    succ = {k: (ref[k]["success"][:256].astype(bool), sec[k]["success"][:256].astype(bool)) for k in keys}
    same = {k: int((a == b).sum()) for k, (a, b) in succ.items()}
    net = {k: int(b.sum()) - int(a.sum()) for k, (a, b) in succ.items()}
    flips = {k: (int((~a & b).sum()), int((a & ~b).sum())) for k, (a, b) in succ.items()}
    three = [k for k in keys if k[0] in ("3t", "3m")]
    rows.append(claim("pp_sc_same_3t3m", f"{VID}, second computer: the 3T and 3M teachers solved the same tasks as in "
                      "Table 3 (task by task)", "the same tasks",
                      "tasks with the same outcome (of 256): " + ", ".join(f"{a.upper()} {x} {same[a, x]}" for a, x in three),
                      all(same[k] == 256 for k in three)))
    one = [k for k in keys if k[0] in ("1tlt", "1mlt")]
    more = [k for k in one if net[k] > 0]
    txt = "; ".join(f"{a} {x} {net[a, x]:+d} (+{flips[a, x][0]} -{flips[a, x][1]})" for a, x in one)
    rows.append(claim("pp_sc_more_n", f"{VID}, second computer: three of the six one-network teachers solved more tasks, "
                      "none fewer", "three of six", f"net change per teacher (tasks gained, lost): {txt}",
                      len(one) == 6 and len(more) == 3 and all(net[k] >= 0 for k in one)))
    rows.append(eq("pp_sc_more_min", f"{VID}, second computer: one-network teachers, tasks more (net), low", "1",
                   min(net[k] for k in more) if more else "none"))
    rows.append(eq("pp_sc_more_max", f"{VID}, second computer: one-network teachers, tasks more (net), high", "3",
                   max(net[k] for k in more) if more else "none"))
    best_sc = max(int(succ[k][1].sum()) for k in one)
    rows.append(eq("pp_sc_at_most", f"{VID}, second computer: one-network teachers, at most", "31", best_sc))
    best_ref = max(one_mj)
    for where in ("Abstract", INTRO, CONCL):
        rows.append(claim(f"pp_best_one[{where}]", f"{where}, single-network (1T, 1M) teachers in MuJoCo, 'about 30 at "
                          "most' (within one task of 30 on both computers)", "about 30 at most",
                          f"at most {best_ref} (Table 3 records), at most {best_sc} (second computer)",
                          abs(best_ref - 30) <= 1 and abs(best_sc - 30) <= 1))
    for where in (VID, INTRO, CONCL, "Abstract"):
        rows.append(num(f"pp_3m_max[{where}]", f"{where}, 3M teachers in MuJoCo, at most", "5", max(mj("3m"))))
    others = max(max(mj(lab)) for lab in ("3m", "1tlt", "1mlt"))
    rows.append(claim("pp_3t_most", f"{INTRO} (contributions), 3T teachers solved the most pick-and-place tasks in MuJoCo",
                      "the most", f"3T at least {min(mj('3t'))}; 3M, 1T, 1M at most {others}", min(mj("3t")) > others))
    v8 = load_json(data_dir, f"{A}/mechanism/3m_verify/v8_jump.json")
    rows.append(num("pp_3m_shift", f"{VID}, 3M grasped-cube shift in 0.2 s after arm motion starts (about, mm)", "6",
                    v8["MMM"]["median_abs_dx_in_0p2s_after_onset_mm"]))
    rows.append(num("pp_3t_shift", f"{VID}, 3T grasped-cube shift in 0.2 s after arm motion starts (about, mm)", "1",
                    v8["TTT"]["median_abs_dx_in_0p2s_after_onset_mm"]))
    rows.append(num("pp_tr_mj_min", f"{VID}, one-network (1T, 1M) teachers in MuJoCo, low", "0", min(one_mj)))
    rows.append(num("pp_tr_mj_max", f"{VID}, one-network (1T, 1M) teachers in MuJoCo, high", "29", max(one_mj)))
    lift = {x: t["1tlt"][x]["mujoco"]["lifted_pct"] for x in "abc"}
    two = [x for x in "abc" if lift[x] > 0]
    rows.append(eq("pp_1tlt_own_b", f"{VID}, 1T, own NRD, first of the two lifting teachers", "240",
                   t["1tlt"][two[0]]["own_nrd"]["success"]))
    rows.append(eq("pp_1tlt_own_c", f"{VID}, 1T, own NRD, second of the two lifting teachers", "228",
                   t["1tlt"][two[1]]["own_nrd"]["success"]))
    third = [x for x in "abc" if x not in two]
    rows.append(claim("pp_1tlt_third", f"{VID}, the third 1T teacher never lifted the cube", "never lifted",
                      f"run {third}: lifted % own NRD {o['1tlt'][third[0]]['own_nrd']['lifted_pct'] if third else '-'}, "
                      f"MuJoCo {lift[third[0]] if third else '-'}",
                      len(third) == 1 and lift[third[0]] == 0 and o["1tlt"][third[0]]["own_nrd"]["lifted_pct"] == 0))
    met = load_json(data_dir, f"{A}/mechanism/metrics.json")["table"]
    turn = {k: met[k]["carry: cube turn in gripper frame 1 s p95 |yaw|"] for k in ("3t", "3m", "1tlt", "1mlt")}
    rows.append(num("pp_turn_tr_min", f"{VID}, cube turn in gripper, one-network NRDs, low (deg)", "28.5",
                    min(turn["1tlt"], turn["1mlt"])))
    rows.append(num("pp_turn_tr_max", f"{VID}, cube turn in gripper, one-network NRDs, high (deg)", "33.1",
                    max(turn["1tlt"], turn["1mlt"])))
    rows.append(num("pp_turn_3_min", f"{VID}, cube turn in gripper, three-network NRDs, low (deg)", "3.5",
                    min(turn["3t"], turn["3m"])))
    rows.append(num("pp_turn_3_max", f"{VID}, cube turn in gripper, three-network NRDs, high (deg)", "5.5",
                    max(turn["3t"], turn["3m"])))
    yaw = [t[lab][x]["mujoco"]["end_yaw_deg_p50_all"] for lab in ("1tlt", "1mlt") for x in "abc"
           if t[lab][x]["mujoco"]["lifted_pct"] > 0]
    rows.append(eq("pp_tr_lifters", f"{VID}, one-network teachers that lift the cube", "5", len(yaw)))
    rows.append(num("pp_tr_yaw_min", f"{VID}, end yaw error in MuJoCo, one-network lifters, low (deg)", "26", min(yaw)))
    rows.append(num("pp_tr_yaw_max", f"{VID}, end yaw error in MuJoCo, one-network lifters, high (deg)", "35", max(yaw)))
    rows.append(claim("pp_tr_yaw_tol", f"{VID}, these teachers leave the cube outside the 15 deg tolerance",
                      "outside 15 deg", f"median end yaw error per teacher {min(yaw):.1f}-{max(yaw):.1f} deg",
                      min(yaw) > 15.0))
    gap = max(abs(t[lab][x]["chrono"]["success"] - t[lab][x]["mujoco"]["success"]) for lab in t for x in t[lab])
    rows.append(eq("pp_chrono_n", f"{VID}, teachers evaluated in Chrono (twelve)", "12", sum(len(v) for v in t.values())))
    rows.append(claim("pp_chrono_within3", f"{VID}, each Chrono count within three tasks of MuJoCo", "within 3 tasks",
                      f"largest |Chrono - MuJoCo| = {gap}", gap <= 3))
    ex = {e["decoder"]: e for e in res["expert"]}["v2"]
    rows.append(eq("pp_expert_mj", f"{VID}, scripted expert in MuJoCo", "255", ex["mujoco"]["success"]))
    rows.append(eq("pp_expert_ch", f"{VID}, scripted expert in Chrono", "255", ex["chrono"]["success"]))

    # ---------------------------------------------------------------- Appendix A (pick-and-place)
    man = load_json(data_dir, "so101_pick_place/nrd_data/policy_v3/manifest.json")
    fam = [p["family"] for p in man["policies"]]
    rows.append(eq("pp_app_policies", "Appendix A, data policies of the pick-and-place NRD data", "7", len(fam)))
    rows.append(eq("pp_app_nrd_policies", "Appendix A, data policies trained in an NRD (3T)", "2", fam.count("policy_nrd")))
    rows.append(claim("pp_app_no_variant", "Appendix A, no data policy trained in another variant",
                      "none in another variant", f"data manifest written {man['created_utc']}; variant runs start 2026-11-18",
                      man["created_utc"] < "2026-11-18"))
    comp = {k: load_json(data_dir, f"{A}/nrd/{k}_c1_s62/complete.json") for k in ("3m", "1tlt", "1mlt")}
    rows.append(claim("pp_app_validation", "Appendix A, checkpoints selected on validation episodes",
                      "validation episodes", ", ".join(f"{k}: test_used_for_selection={c['test_used_for_selection']}"
                                                       for k, c in comp.items()),
                      all(c["test_used_for_selection"] is False for c in comp.values())))
    terms = sorted({s for k in ("1tlt", "1mlt") for s in comp[k]["score_terms"]})
    rows.append(claim("pp_app_score_terms", "Appendix A, one-network selection score without contact-event, lift and drop terms",
                      "no contact, lift, drop terms", f"{len(terms)} terms: " + ", ".join(terms),
                      not any("contacts" in s or "flags" in s for s in terms)))
    return rows
