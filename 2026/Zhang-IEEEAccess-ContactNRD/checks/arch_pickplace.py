"""Architecture study, pick-and-place (Sec. VI, Appendix A; Tables tab:architecture and tab:architecture-policies).

Records:
  so101_pick_place/results/nrd/sealed_test.json             released sealed test of the 3T (model c1_s62)
  so101_pick_place/nrd_data/policy_v3/manifest.json         released data manifest (the seven data policies)
  so101_pick_place/arch_ablation/...                        the study records (3M, 1T, 1M NRDs, teachers, evaluations)

Labels: 3t = released policy NRD c1_s62; 3m; 1t / 1m = one network without a linear path; 1tlf / 1mlf = with a fixed
(frozen) linear path; 1tlt / 1mlt = with a trained linear path (the 1T and 1M of the tables); 3t_control = the second
3T training run. Teachers: first PPO teacher (teacher A), PPO seeds a, b, c, 256 development tasks.
"""
import math

import numpy as np

from checks.common import eq, load_json, num, path

A = "so101_pick_place/arch_ablation"
HELD = "fixed_jaw_cube+moving_jaw_cube"          # cube in both jaws and off the table at the window start
TAB = "Table 3 (tab:architecture), pick-and-place"
POL = "Table 4 (tab:architecture-policies), pick-and-place"
VIA, VID, VIF = "Sec. VI-A text", "Sec. VI-D text", "Sec. VI-F text"


def claim(cid, where, printed, recomputed, ok):
    """A printed statement (bound, label) against a recomputed value; ok computed by the caller."""
    return {"id": cid, "where": where, "printed": printed, "recomputed": recomputed, "ok": bool(ok)}


def run(data_dir):
    rows = []
    # ---------------------------------------------------------------- open-loop sealed test (2,000 scripted episodes)
    pub = load_json(data_dir, "so101_pick_place/results/nrd/sealed_test.json")["models"]
    s2 = load_json(data_dir, f"{A}/results/sealed_test_stage2.json")["models"]
    lf = load_json(data_dir, f"{A}/results/sealed_test_linmap_stage2.json")["models"]
    lt = load_json(data_dir, f"{A}/results/sealed_test_linmap_allsteps_stage2.json")["models"]
    ctl = load_json(data_dir, f"{A}/results/sealed_test_3t_control.summary.json")["models"]
    model = {"3T": pub["c1_s62"], "3M": s2["3m"], "1T": lt["1tlt"], "1M": lt["1mlt"]}
    other_one = {"1t": s2["1t"], "1m": s2["1m"], "1tlf": lf["1tlf"], "1mlf": lf["1mlf"]}

    def win(m):
        return m["selected"]["windows"]["1.0"]

    def held(m):
        return m["selected"]["windows"]["by_start_contact"][HELD]["1.0"]

    eps = {k: m["selected"]["episodes"] for k, m in model.items()}
    rows.append(eq("pp_episodes", f"{TAB}, row label (2,000 scripted episodes)", "2,000",
                   eps["3T"] if len(set(eps.values())) == 1 else str(eps)))
    nw = {k: held(m)["windows"] for k, m in model.items()}
    nwv = nw["3T"] if len(set(nw.values())) == 1 else str(nw)
    rows.append(eq("pp_held_windows", f"{TAB}, held windows (6,315 windows)", "6,315", nwv))
    rows.append(eq("pp_held_windows_txt", f"{VID} (6,315 windows)", "6,315", nwv))
    printed = {"3T": ("0.22", "4.13", "3.2", "5.0"), "3M": ("0.65", "13.69", "4.8", "19.2"),
               "1T": ("0.31", "6.35", "16.1", "8.8"), "1M": ("0.41", "10.50", "20.2", "13.1")}
    for k, (p50, p95, ang, pos) in printed.items():
        w, h = win(model[k]), held(model[k])
        rows.append(num(f"pp_win1s_med_{k}", f"{TAB}, cube position 1 s windows, median, {k} (mm)", p50,
                        w["cube"]["pos_m"]["median"], 1e3))
        rows.append(num(f"pp_win1s_p95_{k}", f"{TAB}, cube position 1 s windows, p95, {k} (mm)", p95,
                        w["cube"]["pos_m"]["p95"], 1e3))
        rows.append(num(f"pp_held_ang_{k}", f"{TAB}, held cube angle after 1 s, p95, {k} (deg)", ang,
                        math.degrees(h["cube"]["angle_rad"]["p95"])))
        rows.append(num(f"pp_held_pos_{k}", f"{TAB}, held cube position after 1 s, p95, {k} (mm)", pos,
                        h["cube"]["pos_m"]["p95"], 1e3))
        rows.append(num(f"pp_held_ang_{k}_txt", f"{VID}, held cube angle p95, {k} (deg)", ang,
                        math.degrees(h["cube"]["angle_rad"]["p95"])))
        rows.append(num(f"pp_held_pos_{k}_txt", f"{VID}, held cube position p95, {k} (mm)", pos,
                        h["cube"]["pos_m"]["p95"], 1e3))
    four = [math.degrees(held(m)["cube"]["angle_rad"]["p95"]) for m in other_one.values()]
    rows.append(num("pp_other_one_ang_min", f"{VID}, four other one-network models, held angle p95, low (deg)", "12.7",
                    min(four)))
    rows.append(num("pp_other_one_ang_max", f"{VID}, four other one-network models, held angle p95, high (deg)", "22.4",
                    max(four)))
    six = four + [math.degrees(held(model[k])["cube"]["angle_rad"]["p95"]) for k in ("1T", "1M")]
    rows.append(num("pp_six_one_ang_min", "Sec. I text, six single-network models, held angle p95, low (deg)", "12.7",
                    min(six)))
    rows.append(num("pp_six_one_ang_max", "Sec. I text, six single-network models, held angle p95, high (deg)", "22.4",
                    max(six)))
    rows.append(num("pp_intro_ang_3T", "Sec. I text, held cube angle p95, three Transformers (deg)", "3.2",
                    math.degrees(held(model["3T"])["cube"]["angle_rad"]["p95"])))
    rows.append(num("pp_intro_ang_1T", "Sec. I text, held cube angle p95, one Transformer (deg)", "16.1",
                    math.degrees(held(model["1T"])["cube"]["angle_rad"]["p95"])))
    rows.append(num("pp_concl_ang_3T", "Sec. X (conclusion) text, held cube angle p95, 3T (deg)", "3.2",
                    math.degrees(held(model["3T"])["cube"]["angle_rad"]["p95"])))
    rows.append(num("pp_concl_ang_one_min", "Sec. X (conclusion) text, single networks, held angle p95, low (deg)",
                    "12.7", min(six)))
    rows.append(num("pp_concl_ang_one_max", "Sec. X (conclusion) text, single networks, held angle p95, high (deg)",
                    "22.4", max(six)))

    # ---------------------------------------------------------------- Sec. VI-A: parameter matching
    par = {"3T": s2["3t"]["parameters"], "3M": s2["3m"]["parameters"], "1T": lt["1tlt"]["parameters"],
           "1M": lt["1mlt"]["parameters"], "1t": s2["1t"]["parameters"], "1m": s2["1m"]["parameters"],
           "1tlf": lf["1tlf"]["parameters"], "1mlf": lf["1mlf"]["parameters"]}
    diff = {k: 100.0 * (v / par["3T"] - 1.0) for k, v in par.items() if k != "3T"}
    rows.append(claim("pp_param_3t_range", f"{VIA}, pick-and-place 3T inside 2.40-2.53 M parameters", "2.40-2.53 M",
                      f"{par['3T']:,} parameters", 2.395e6 <= par["3T"] < 2.535e6))
    rows.append(claim("pp_param_within3", f"{VIA}, pick-and-place variants within 3 % of the 3T", "within 3%",
                      f"largest |difference| {max(abs(v) for v in diff.values()):.2f} %",
                      max(abs(v) for v in diff.values()) < 3.0))
    rows.append(num("pp_param_1t_diff", f"{VIA}, largest difference, pick-and-place 1T (%)", "2.6", diff["1T"]))
    small = {k: v for k, v in diff.items() if not k.lower().startswith("1t")}
    rows.append(claim("pp_param_within1", f"{VIA}, other pick-and-place models (3M, 1M variants) within 1 %",
                      "within 1%", ", ".join(f"{k} {v:+.3f} %" for k, v in small.items()),
                      max(abs(v) for v in small.values()) < 1.0))

    # ---------------------------------------------------------------- Sec. VI-F: trunk ratios
    p95 = {k: win(m)["cube"]["pos_m"]["p95"] for k, m in model.items()}
    rows.append(num("pp_trunk_p95", f"{VIF}, 3M / 3T p95 cube error, 1 s windows", "3.3", p95["3M"] / p95["3T"]))
    rows.append(num("pp_trunk_p95_ctl", f"{VIF}, 3M / second 3T run, p95 cube error, 1 s windows", "2.9",
                    p95["3M"] / (ctl["3t_control_c1"]["primary"]["windows_1s_cube_pos_mm_p95"] / 1e3)))
    h = load_json(data_dir, f"{A}/horizon/horizon_errors.json")
    for where in ("Fig. 2 (fig:architecture) caption (e), whole rollouts", f"{VIF}, median error after 4 s"):
        rows.append(num(f"pp_horizon_s[{where}]", f"{where}, rollout horizon of the scorer (s)", "4",
                        h["target_step"] * h["dt_s"]))
    i4 = h["time_s"].index(4.0)
    med4 = {k: h["stages"]["stage2"][k]["subsets"]["selected"]["scorer"]["cube_pos_m"]["median"][i4] for k in ("3t", "3m")}
    rows.append(num("pp_trunk_4s", f"{VIF}, 3M / 3T median cube error after 4 s (Fig. 2(e))", "2.8", med4["3m"] / med4["3t"]))

    # ---------------------------------------------------------------- Table 4: first PPO teacher, tasks solved
    res = load_json(data_dir, f"{A}/eval/chrono/results.json")
    own = load_json(data_dir, f"{A}/eval/own_nrd/own_nrd_success.json")["rows"]
    t = {}
    for r in res["teachers"]:
        t.setdefault(r["label"], {})[r["seed"]] = r
    o = {}
    for r in own:
        o.setdefault(r["label"], {})[r["run"]] = r
    n_tasks = {r["mujoco"]["n"] for r in res["teachers"]} | {r[w]["n"] for r in own for w in ("own_nrd", "mujoco")}
    ntask = next(iter(n_tasks)) if len(n_tasks) == 1 else str(n_tasks)
    rows.append(eq("pp_tasks", f"{POL}, caption (256 development tasks)", "256", ntask))
    seeds = {lab: "".join(sorted(v)) for lab, v in list(t.items()) + [("1m", o["1m"])]}
    rows.append(claim("pp_three_seeds", f"{POL}, caption (three PPO seeds per variant)", "3 per variant",
                      ", ".join(f"{k}: {v}" for k, v in seeds.items()), set(seeds.values()) == {"abc"}))
    n_seeds = {len(v) for v in seeds.values()}
    n_seeds = next(iter(n_seeds)) if len(n_seeds) == 1 else str(n_seeds)
    for where in (f"{VIA} (each policy comparison)", f"{VID} (first PPO teacher, per variant)",
                  "Sec. I text (3T teachers)"):
        rows.append(eq(f"pp_three_seeds_txt[{where}]", f"{where}, PPO seeds", "3", n_seeds))
    printed = {"3t": ("3T", "248, 249, 248", "252, 253, 251", "252, 252, 250"),
               "3m": ("3M", "7, 0, 1", "5, 0, 0", "4, 0, 0"),
               "1tlt": ("1T, trained linear path", "0, 240, 228", "0, 16, 28", "0, 19, 29"),
               "1mlt": ("1M, trained linear path", "97, 141, 159", "15, 23, 29", "17, 23, 30")}
    for lab, (name, p_own, p_mj, p_ch) in printed.items():
        for col, p, key in (("own NRD", p_own, "own_nrd"), ("MuJoCo", p_mj, "mujoco"), ("Chrono", p_ch, "chrono")):
            for x, pv in zip("abc", p.split(", ")):
                rows.append(eq(f"pp_teacher_{lab}_{key}_{x}", f"{POL}, {name}, {col}, seed {x}", pv,
                               t[lab][x][key]["success"]))
    for col, p, key in (("own NRD", "209, 196, 172", "own_nrd"), ("MuJoCo", "208, 202, 167", "mujoco")):
        for x, pv in zip("abc", p.split(", ")):
            rows.append(eq(f"pp_teacher_1m_{key}_{x}", f"{POL}, 1M, no linear path, {col}, seed {x}", pv,
                           o["1m"][x][key]["success15_count"]))
    rows.append(claim("pp_1t_nolift_note", f"{POL}, note b: no 1T-without-path teacher lifted the cube",
                      "no teacher lifted", "lifted % own NRD " + ", ".join(f"{o['1t'][x]['own_nrd']['lifted_pct']:g}" for x in "abc"),
                      all(o["1t"][x]["own_nrd"]["lifted_pct"] == 0 for x in "abc")))

    # ---------------------------------------------------------------- Sec. VI-D text (and Sec. VI intro, Sec. I, Sec. X, abstract)
    mj = lambda lab: [t[lab][x]["mujoco"]["success"] for x in "abc"]        # noqa: E731
    ch = lambda lab: [t[lab][x]["chrono"]["success"] for x in "abc"]        # noqa: E731
    mjo = lambda lab: [o[lab][x]["mujoco"]["success15_count"] for x in "abc"]   # noqa: E731
    owno = lambda lab: [o[lab][x]["own_nrd"]["success15_count"] for x in "abc"]  # noqa: E731
    one_labels = ("1t", "1m", "1tlf", "1mlf", "1tlt", "1mlt")
    best_one = max(max(mjo(lab)) for lab in one_labels)
    for where in ("Sec. VI intro text", f"{VID} (first PPO teachers)", f"{VID} (against the 1M without path)",
                  "Sec. I text", "Sec. I text (contributions)", "Sec. X (conclusion) text", "Abstract"):
        rows.append(num(f"pp_3t_mj_min[{where}]", f"{where}, 3T teachers in MuJoCo, low", "251", min(mj("3t"))))
        rows.append(num(f"pp_3t_mj_max[{where}]", f"{where}, 3T teachers in MuJoCo, high", "253", max(mj("3t"))))
        if "against" not in where:      # "of 256" is printed in the other six places
            rows.append(eq(f"pp_tasks_txt[{where}]", f"{where}, development tasks (of 256)", "256", ntask))
    for where in ("Abstract", "Sec. I text", "Sec. I text (contributions)", "Sec. X (conclusion) text"):
        rows.append(num(f"pp_best_one[{where}]", f"{where}, best single-network teachers, at most", "208", best_one))
    for where in (VID, "Sec. I text", "Sec. X (conclusion) text"):
        rows.append(num(f"pp_3m_max[{where}]", f"{where}, 3M teachers in MuJoCo, at most", "5", max(mj("3m"))))
    v8 = load_json(data_dir, f"{A}/mechanism/3m_verify/v8_jump.json")
    rows.append(num("pp_3m_shift", f"{VID}, 3M grasped-cube shift in 0.2 s after arm motion starts (about, mm)", "6",
                    v8["MMM"]["median_abs_dx_in_0p2s_after_onset_mm"]))
    rows.append(num("pp_3t_shift", f"{VID}, 3T grasped-cube shift in 0.2 s after arm motion starts (about, mm)", "1",
                    v8["TTT"]["median_abs_dx_in_0p2s_after_onset_mm"]))
    tr = mj("1tlt") + mj("1mlt")
    rows.append(num("pp_tr_mj_min", f"{VID}, trained-path teachers in MuJoCo, low", "0", min(tr)))
    rows.append(num("pp_tr_mj_max", f"{VID}, trained-path teachers in MuJoCo, high", "29", max(tr)))
    lift = {x: t["1tlt"][x]["mujoco"]["lifted_pct"] for x in "abc"}
    two = [x for x in "abc" if lift[x] > 0]
    rows.append(eq("pp_1tlt_own_b", f"{VID}, 1T trained path, own NRD, first lifting teacher", "240", t["1tlt"][two[0]]["own_nrd"]["success"]))
    rows.append(eq("pp_1tlt_own_c", f"{VID}, 1T trained path, own NRD, second lifting teacher", "228", t["1tlt"][two[1]]["own_nrd"]["success"]))
    rows.append(eq("pp_1tlt_mj_b", f"{VID}, 1T trained path, MuJoCo, first lifting teacher", "16", t["1tlt"][two[0]]["mujoco"]["success"]))
    rows.append(eq("pp_1tlt_mj_c", f"{VID}, 1T trained path, MuJoCo, second lifting teacher", "28", t["1tlt"][two[1]]["mujoco"]["success"]))
    third = [x for x in "abc" if x not in two]
    rows.append(claim("pp_1tlt_third", f"{VID}, third 1T trained-path teacher never lifted the cube", "never lifted",
                      f"seed {third}: lifted % own NRD {o['1tlt'][third[0]]['own_nrd']['lifted_pct'] if third else '-'}, "
                      f"MuJoCo {lift[third[0]] if third else '-'}",
                      len(third) == 1 and lift[third[0]] == 0 and o["1tlt"][third[0]]["own_nrd"]["lifted_pct"] == 0))
    rows.append(num("pp_1tlf_min", f"{VID}, fixed-path 1T teachers in MuJoCo, low", "31", min(mjo("1tlf"))))
    rows.append(num("pp_1tlf_max", f"{VID}, fixed-path 1T teachers in MuJoCo, high", "33", max(mjo("1tlf"))))
    rows.append(num("pp_1mlf_min", f"{VID}, fixed-path 1M teachers in MuJoCo, low", "35", min(mjo("1mlf"))))
    rows.append(num("pp_1mlf_max", f"{VID}, fixed-path 1M teachers in MuJoCo, high", "47", max(mjo("1mlf"))))
    rows.append(claim("pp_1t_nolift_txt", f"{VID}, 1T without path: no teacher lifted the cube in it", "no teacher lifted",
                      "lifted % own NRD " + ", ".join(f"{o['1t'][x]['own_nrd']['lifted_pct']:g}" for x in "abc"),
                      all(o["1t"][x]["own_nrd"]["lifted_pct"] == 0 for x in "abc")))
    best_lab = max(one_labels, key=lambda lab: max(mjo(lab)))
    rows.append(eq("pp_best_one_label", f"{VID}, one-network NRD with the best teachers", "1M, no linear path",
                   {"1m": "1M, no linear path"}.get(best_lab, best_lab)))
    rows.append(num("pp_1m_mj_min", f"{VID}, 1M no-path teachers in MuJoCo, low", "167", min(mjo("1m"))))
    rows.append(num("pp_1m_mj_max", f"{VID}, 1M no-path teachers in MuJoCo, high", "208", max(mjo("1m"))))
    rows.append(num("pp_1m_own_min", f"{VID}, 1M no-path teachers in own NRD, low", "172", min(owno("1m"))))
    rows.append(num("pp_1m_own_max", f"{VID}, 1M no-path teachers in own NRD, high", "209", max(owno("1m"))))
    met = load_json(data_dir, f"{A}/mechanism/metrics.json")["table"]
    turn = {k: met[k]["carry: cube turn in gripper frame 1 s p95 |yaw|"] for k in ("3t", "3m", "1tlt", "1mlt", "1m")}
    rows.append(num("pp_turn_tr_min", f"{VID}, cube turn in gripper, trained-path NRDs, low (deg)", "28.5",
                    min(turn["1tlt"], turn["1mlt"])))
    rows.append(num("pp_turn_tr_max", f"{VID}, cube turn in gripper, trained-path NRDs, high (deg)", "33.1",
                    max(turn["1tlt"], turn["1mlt"])))
    rows.append(num("pp_turn_3_min", f"{VID}, cube turn in gripper, three-network NRDs, low (deg)", "3.5",
                    min(turn["3t"], turn["3m"])))
    rows.append(num("pp_turn_3_max", f"{VID}, cube turn in gripper, three-network NRDs, high (deg)", "5.5",
                    max(turn["3t"], turn["3m"])))
    rows.append(num("pp_turn_1m", f"{VID}, cube turn in gripper, 1M without linear path (deg)", "17.8", turn["1m"]))
    yaw = [t[lab][x]["mujoco"]["end_yaw_deg_p50_all"] for lab in ("1tlt", "1mlt") for x in "abc"
           if t[lab][x]["mujoco"]["lifted_pct"] > 0]
    rows.append(eq("pp_tr_lifters", f"{VID}, trained-path teachers that lift the cube", "5", len(yaw)))
    rows.append(num("pp_tr_yaw_min", f"{VID}, end yaw error in MuJoCo, trained-path lifters, low (deg)", "26", min(yaw)))
    rows.append(num("pp_tr_yaw_max", f"{VID}, end yaw error in MuJoCo, trained-path lifters, high (deg)", "35", max(yaw)))
    y1m = [math.degrees(np.median(np.abs(np.load(path(data_dir, f"{A}/eval/own_nrd/episodes/mj__1m_{x}.npz"))["end_yaw"])))
           for x in "abc"]
    rows.append(num("pp_1m_yaw_min", f"{VID}, end yaw error in MuJoCo, 1M no path, low (deg)", "7.5", min(y1m)))
    rows.append(num("pp_1m_yaw_max", f"{VID}, end yaw error in MuJoCo, 1M no path, high (deg)", "9.6", max(y1m)))
    gap = max(abs(t[lab][x]["chrono"]["success"] - t[lab][x]["mujoco"]["success"]) for lab in t for x in t[lab])
    rows.append(eq("pp_chrono_n", f"{VID}, teachers evaluated in Chrono (twelve)", "12", sum(len(v) for v in t.values())))
    rows.append(claim("pp_chrono_within3", f"{VID}, each Chrono count within three tasks of MuJoCo", "within 3 tasks",
                      f"largest |Chrono - MuJoCo| = {gap}", gap <= 3))
    rows.append(num("pp_3t_ch_min", f"{VID}, 3T teachers in Chrono, low", "250", min(ch("3t"))))
    rows.append(num("pp_3t_ch_max", f"{VID}, 3T teachers in Chrono, high", "252", max(ch("3t"))))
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
