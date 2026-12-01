"""Dynamics of the ball, pool, push-T and G1 systems.

Covers Table 1 (tab:cases) rows of these four systems, Table 2 (tab:dynamics) rows of these four systems, and the
numbers about them in Sec. IV-A, IV-B (G1 windows) and Sec. V-A, V-B, V-C. Records (HF dataset uwsbel/NeDM,
revisions in files/dynamics.json):

- contact_nrd/release_manifest.json             provenance: episode counts, array shapes, campaign seeds, model seeds
- contact_nrd/<case>/test/system.json           physics and scene settings, bodies, contact pairs, actions
- contact_nrd/<case>/results/test_seed61_seed62.json
                                                per-episode open-loop test of the released NRDs (ball, pool, push-T)
- contact_nrd/g1_locomotion/results/sealed_test_seed61_seed62.json
                                                G1 test record (window statistics, per-episode whole-episode rollouts)
- contact_nrd/so101_push_t/test/unified_data.npz
                                                array 'scenario', column 0 = episode type (index into
                                                system.json physics_config.generator.scenario_mix)
- so101_push_rl/release_manifest.json           data of the push-T policy NRD
- so101_push_rl/results/test_M6_C1f_D2f/summary.json
                                                push-T policy test (goals)
- contact_nrd/arch_ablation/so101_push_t/other_results/test_scores_so101_push_t_3t_s61.json
                                                policy NRD rot_sc8_s61 on the scripted-push test set

Not checked here: the pick-and-place and Go2 rows of Tables 1 and 2 (modules pickplace and go2) and "320 courses" in
the G1 row of Table 1 (G1 final-test records, checked with Table 6).
"""
import math
import re

import numpy as np

from checks.common import eq, load_json, num, path

SEEDS = ("seed61", "seed62")
T1, T2 = "Table 1 (tab:cases)", "Table 2 (tab:dynamics)"
MODEL = {"seed61": "model A", "seed62": "model B"}
DEG = 180 / math.pi


def q(values):
    """Median and p95 as in nedm.contact_nrd.data.quantiles (numpy, linear interpolation)."""
    v = np.asarray(values, dtype=float)
    return float(np.median(v)), float(np.quantile(v, 0.95))


def moved(e):
    """Rule of nedm.contact_nrd.data.free_metrics: the target body moves more than 5 mm or turns more than 0.05 rad."""
    return e["true_displacement_m"] > 0.005 or e["true_rotation_rad"] > 0.05


def span(rows, cid, where, lo, hi, values, scale=1.0):
    """A printed range 'lo-hi' over the two models: lo against the smaller value, hi against the larger one."""
    rows.append(num(cid + ".lo", where + ", lower end", lo, min(values), scale))
    rows.append(num(cid + ".hi", where + ", upper end", hi, max(values), scale))


def model_seed(rows, cid, where, prov, manifest, record, case_dir):
    """Models A and B are the released seed-61 and seed-62 checkpoints: the provenance seed, and the record's
    checkpoint SHA-256 equal to the released file's SHA-256."""
    for s, printed in zip(SEEDS, ("61", "62")):
        ok = record["models"][s]["checkpoint_sha256"] == manifest["files"][f"{case_dir}/models/{s}.pt"]["sha256"]
        rows.append(eq(f"{cid}.{s}", f"{where}, {MODEL[s]} seed (record checkpoint = released {s}.pt)", printed,
                       str(prov["models"][s]["seed"]) if ok else "checkpoint SHA-256 differs from the release"))


def free_case(data_dir, case):
    rec = load_json(data_dir, f"contact_nrd/{case}/results/test_seed61_seed62.json")
    per = {s: rec["models"][s]["per_episode"] for s in SEEDS}
    fin = {s: [e for e in per[s] if e["finite"]] for s in SEEDS}
    return rec, per, fin


def run(data_dir):
    rows = []
    man = load_json(data_dir, "contact_nrd/release_manifest.json")
    prov = man["provenance"]

    # ---------------------------------------------------------------- bouncing ball
    case = "bouncing_ball"
    sysj = load_json(data_dir, f"contact_nrd/{case}/test/system.json")
    pc, p = sysj["physics_config"], prov[case]
    w = f"{T1}, Bouncing ball"
    rows.append(eq("cases.ball.sim", w + ", source simulator", "Chrono",
                   "Chrono" if "chrono" in pc["dataset_name"] else pc["dataset_name"]))
    rows.append(num("cases.ball.step", w + ", physics step (ms)", "0.125", pc["simulation"]["step_s"], 1000))
    shape = p["test"]["first_array_shape"]
    rows.append(eq("cases.ball.state", w + ", moving bodies (state)", "Ball (9)",
                   f"{sysj['bodies'][0]['name'].capitalize()} ({shape[-1]})" if shape[-2] == 1 else str(shape)))
    names = [b["name"] for b in sysj["bodies"]]
    rows.append(eq("cases.ball.pairs", w + ", contact pairs", "ball-floor, ball-wall",
                   ", ".join(f"{names[a]}-{names[b]}" for a, b in sysj["pairs"])))
    rows.append(eq("cases.ball.action", w + ", action", "None",
                   "None" if not any(b.get("action_dim") for b in sysj["bodies"]) else "has actions"))
    rows.append(eq("cases.ball.train", w + ", training episodes", "5,400", p["train"]["episodes_per_split"]["train"]))
    rows.append(eq("cases.ball.val", w + ", validation episodes", "900", p["train"]["episodes_per_split"]["val"]))
    rows.append(eq("cases.ball.test", w + ", test episodes", "1,800", p["test"]["episodes_per_split"]["test"]))
    rows.append(eq("cases.ball.newseed", T1 + " caption, ball test set from a new campaign seed", "new seed",
                   "new seed" if p["test"]["source_campaign"]["seed"] != p["train"]["source_campaign"]["seed"]
                   else "same seed"))
    w = "Sec. IV-A text, bouncing ball"
    sc, la = pc["scene"], pc["launch"]
    rows.append(num("text4.ball.radius", w + ", radius (m)", "0.1", sc["radius_m"]))
    rows.append(num("text4.ball.mass", w + ", mass (kg)", "1", sc["mass_kg"]))
    rows.append(num("text4.ball.wall", w + ", wall at x (m)", "5", sc["wall_front_x_m"]))
    rows.append(num("text4.ball.vx.lo", w + ", horizontal speed, lower end (m/s)", "4", la["vx_range_mps"][0]))
    rows.append(num("text4.ball.vx.hi", w + ", horizontal speed, upper end (m/s)", "7", la["vx_range_mps"][1]))
    rows.append(num("text4.ball.vz.lo", w + ", vertical speed, lower end (m/s)", "-10.5", la["vz_range_mps"][0]))
    rows.append(num("text4.ball.vz.hi", w + ", vertical speed, upper end (m/s)", "-9", la["vz_range_mps"][1]))
    rows.append(num("text4.ball.margin", w + ", episode ends before the second floor contact (s)", "0.02",
                    p["test"]["converted_from"]["terminal_margin_s"]))

    rec, per, fin = free_case(data_dir, case)
    rows.append(eq("dyn.ball.n", T2 + ", Bouncing ball, test shots", "1,800", len(per["seed61"])))
    rows.append(num("dyn.ball.time", T2 + ", Bouncing ball, position and path error at / up to ... s (record: target "
                    "step x model step)", "1.7", rec["target_step"] * rec["dt_s"]))
    tt = sysj["target_time_s"]
    stats = {s: dict(pos=q([e["target_pos_m"] for e in fin[s]]), rms=q([e["path_rmse_m"] for e in fin[s]]),
                     ev=sum(e["event_ok"] for e in per[s])) for s in SEEDS}
    printed = {"seed61": dict(pos=("0.90", "2.09"), rms=("0.60", "1.08"), ev="1,800"),
               "seed62": dict(pos=("0.90", "2.09"), rms=("0.61", "1.10"), ev="1,800")}
    for s in SEEDS:
        w = f"{T2}, Bouncing ball, {MODEL[s]}"
        rows.append(num(f"dyn.ball.{s}.pos.med", w + f", ball position at {tt:g} s, median (mm)",
                        printed[s]["pos"][0], stats[s]["pos"][0], 1000))
        rows.append(num(f"dyn.ball.{s}.pos.p95", w + f", ball position at {tt:g} s, p95 (mm)",
                        printed[s]["pos"][1], stats[s]["pos"][1], 1000))
        rows.append(num(f"dyn.ball.{s}.rms.med", w + ", path RMS error, median (mm)", printed[s]["rms"][0],
                        stats[s]["rms"][0], 1000))
        rows.append(num(f"dyn.ball.{s}.rms.p95", w + ", path RMS error, p95 (mm)", printed[s]["rms"][1],
                        stats[s]["rms"][1], 1000))
        rows.append(eq(f"dyn.ball.{s}.events", w + ", shots with all contact events right", printed[s]["ev"],
                       stats[s]["ev"]))
    model_seed(rows, "dyn.ball.seed", f"{T2} caption, bouncing ball", p, man, rec, "contact_nrd/" + case)
    w = "Sec. V-A text, ball"
    span(rows, "text5a.ball.pos.med", w + ", both models within ... mm (median; printed once)", "0.90", "0.90",
         [stats[s]["pos"][0] for s in SEEDS], 1000)
    span(rows, "text5a.ball.pos.p95", w + ", both models within ... mm (p95; printed once)", "2.09", "2.09",
         [stats[s]["pos"][1] for s in SEEDS], 1000)
    rows.append(num("text5a.ball.time", w + ", position at (s)", "1.7", tt))
    for s in SEEDS:
        rows.append(eq(f"text5a.ball.{s}.recorded", w + f", shots with one recorded floor and one wall contact "
                       f"({MODEL[s]} record)", "1,800", sum(e["events_true"] == [1, 1] for e in per[s])))
        rows.append(eq(f"text5a.ball.{s}.noextra", w + f", shots with no missing or extra event ({MODEL[s]})",
                       "1,800", sum(e["events_pred"] == e["events_true"] for e in per[s])))

    # ---------------------------------------------------------------- pool
    case = "pool"
    sysj = load_json(data_dir, f"contact_nrd/{case}/test/system.json")
    pc, p = sysj["physics_config"], prov[case]
    w = f"{T1}, Pool"
    rows.append(eq("cases.pool.sim", w + ", source simulator", "Chrono",
                   "Chrono" if "chrono" in pc["dataset_name"] else pc["dataset_name"]))
    rows.append(num("cases.pool.step", w + ", physics step (us)", "12.5", pc["simulation"]["step_s"], 1e6))
    shape = p["test"]["first_array_shape"]
    movers = [b["name"] for b in sysj["bodies"] if b["moving"]]
    rows.append(eq("cases.pool.state", w + ", moving bodies (state)", "ball A (9), ball B (9)",
                   ", ".join(f"ball {n} ({shape[-1]})" for n in movers) if shape[-2] == len(movers) else str(shape)))
    names = [b["name"] for b in sysj["bodies"]]
    cushions = [n for n in names if n.startswith("cushion")]
    ab = sum(1 for a, b in sysj["pairs"] if {names[a], names[b]} == {"A", "B"})
    per_ball = {m: sum(1 for a, b in sysj["pairs"] if names[a] == m and names[b] in cushions) for m in movers}
    rows.append(eq("cases.pool.pairs.ab", w + ", contact pairs, A-B", "1", ab))
    for m in movers:
        rows.append(eq(f"cases.pool.pairs.{m}", w + f", contact pairs, ball {m} with cushions", "4", per_ball[m]))
    rows.append(eq("cases.pool.pairs.n", w + ", contact pairs, total", "9", len(sysj["pairs"])))
    rows.append(eq("cases.pool.action", w + ", action", "None",
                   "None" if not any(b.get("action_dim") for b in sysj["bodies"]) else "has actions"))
    rows.append(eq("cases.pool.train", w + ", training episodes", "19,200", p["train"]["episodes_per_split"]["train"]))
    rows.append(eq("cases.pool.val", w + ", validation episodes", "2,400", p["train"]["episodes_per_split"]["val"]))
    rows.append(eq("cases.pool.test", w + ", test episodes", "4,800", p["test"]["episodes_per_split"]["test"]))
    rows.append(eq("cases.pool.newseed", T1 + " caption, pool test set from a new campaign seed", "new seed",
                   "new seed" if p["test"]["source_campaign"]["seed"] != p["train"]["source_campaign"]["seed"]
                   else "same seed"))
    w = "Sec. IV-A text, pool"
    sc, la = pc["scene"], pc["launch"]
    rows.append(num("text4.pool.length", w + ", table length (m)", "2.54", 2 * sc["half_length_m"]))
    rows.append(num("text4.pool.width", w + ", table width (m)", "1.27", 2 * sc["half_width_m"]))
    rows.append(num("text4.pool.v.lo", w + ", shot speed, lower end (m/s)", "1.5", la["speed_range_mps"][0]))
    rows.append(num("text4.pool.v.hi", w + ", shot speed, upper end (m/s)", "3.0", la["speed_range_mps"][1]))
    rows.append(num("text4.pool.cut", w + ", cut angle up to (deg)", "65", la["max_cut_angle_deg"]))
    rows.append(num("text4.pool.duration", w + ", episode (s)", "2.5", pc["simulation"]["duration_s"]))

    rec, per, fin = free_case(data_dir, case)
    rows.append(eq("dyn.pool.n", T2 + ", Pool, test shots", "4,800", len(per["seed61"])))
    rows.append(num("dyn.pool.time", T2 + ", Pool, ball B position and path error at / up to ... s (record: target "
                    "step x model step)", "2", rec["target_step"] * rec["dt_s"]))
    tt = sysj["target_time_s"]
    stats = {s: dict(pos=q([e["target_pos_m"] for e in fin[s]]), rms=q([e["path_rmse_m"] for e in fin[s]]),
                     ev=sum(e["event_ok"] for e in per[s])) for s in SEEDS}
    printed = {"seed61": dict(pos=("0.69", "2.41"), rms=("0.41", "1.31"), ev="4,787"),
               "seed62": dict(pos=("0.64", "2.52"), rms=("0.38", "1.44"), ev="4,783")}
    target = sysj["bodies"][sysj["target_body"]]["name"]
    for s in SEEDS:
        w = f"{T2}, Pool, {MODEL[s]}"
        rows.append(num(f"dyn.pool.{s}.pos.med", w + f", ball {target} position at {tt:g} s, median (mm)",
                        printed[s]["pos"][0], stats[s]["pos"][0], 1000))
        rows.append(num(f"dyn.pool.{s}.pos.p95", w + f", ball {target} position at {tt:g} s, p95 (mm)",
                        printed[s]["pos"][1], stats[s]["pos"][1], 1000))
        rows.append(num(f"dyn.pool.{s}.rms.med", w + f", path RMS error of ball {target}, median (mm)",
                        printed[s]["rms"][0], stats[s]["rms"][0], 1000))
        rows.append(num(f"dyn.pool.{s}.rms.p95", w + f", path RMS error of ball {target}, p95 (mm)",
                        printed[s]["rms"][1], stats[s]["rms"][1], 1000))
        rows.append(eq(f"dyn.pool.{s}.events", w + ", shots with all contact events right", printed[s]["ev"],
                       stats[s]["ev"]))
    rows.append(eq("dyn.pool.target", T2 + ", Pool, error body", "B", target))
    model_seed(rows, "dyn.pool.seed", f"{T2} caption, pool", p, man, rec, "contact_nrd/" + case)
    w = "Sec. V-A text, pool"
    span(rows, "text5a.pool.pos.med", w + ", ball B at 2 s, median (mm)", "0.64", "0.69",
         [stats[s]["pos"][0] for s in SEEDS], 1000)
    span(rows, "text5a.pool.pos.p95", w + ", ball B at 2 s, p95 (mm)", "2.41", "2.52",
         [stats[s]["pos"][1] for s in SEEDS], 1000)
    span(rows, "text5a.pool.events", w + ", shots with every recorded event", "4,783", "4,787",
         [stats[s]["ev"] for s in SEEDS])
    rows.append(num("text5a.pool.time", w + ", position of ball B at (s)", "2", tt))
    rows.append(eq("text5a.pool.n", w + ", of the ... shots", "4,800", len(per["seed61"])))
    rows.append(eq("text5a.pool.pairs", w + ", event counts compared for ... pairs", "9",
                   sorted({len(e["events_true"]) for s in SEEDS for e in per[s]})[0]
                   if len({len(e["events_true"]) for s in SEEDS for e in per[s]}) == 1 else "varies"))

    # ---------------------------------------------------------------- SO101 push-T
    case = "so101_push_t"
    sysj = load_json(data_dir, f"contact_nrd/{case}/test/system.json")
    pc, p = sysj["physics_config"], prov[case]
    bodies = {b["name"]: b for b in sysj["bodies"]}
    w = f"{T1}, SO101 push-T"
    rows.append(eq("cases.pusht.sim", w + ", source simulator", "Chrono",
                   "Chrono" if p["test"]["chrono"]["name"] == "pychrono" else p["test"]["chrono"]["name"]))
    rows.append(num("cases.pusht.step", w + ", physics step (us)", "83.3", pc["simulation"]["step_s"], 1e6))
    rows.append(eq("cases.pusht.state.arm", w + ", arm state", "10", bodies["arm"]["state_dim"]))
    rows.append(eq("cases.pusht.state.t", w + ", T state", "13", bodies["tshape"]["state_dim"]))
    names = [b["name"] for b in sysj["bodies"]]
    rows.append(eq("cases.pusht.pairs", w + ", contact pairs", "arm-tshape",
                   ", ".join(f"{names[a]}-{names[b]}" for a, b in sysj["pairs"])))
    rows.append(eq("cases.pusht.action", w + ", joint position commands", "5", bodies["arm"]["action_dim"]))
    rows.append(eq("cases.pusht.train", w + ", training episodes", "51,200", p["train"]["episodes_per_split"]["train"]))
    rows.append(eq("cases.pusht.val", w + ", validation episodes", "6,400", p["train"]["episodes_per_split"]["val"]))
    rows.append(eq("cases.pusht.test", w + ", test episodes", "1,000", p["test"]["episodes_per_split"]["test"]))
    rows.append(eq("cases.pusht.newseed", T1 + " caption, push-T test set from a new campaign seed", "new seed",
                   "new seed" if p["test"]["source_campaign"]["seed"] != p["train"]["source_campaign"]["seed"]
                   else "same seed"))
    pr = load_json(data_dir, "so101_push_rl/release_manifest.json")["provenance"]["nrd_data"]["episodes_per_split"]
    rows.append(eq("cases.pusht.policy_nrd.train", w + ", policy NRD training episodes", "144,112", pr["train"]))
    rows.append(eq("cases.pusht.policy_nrd.val", w + ", policy NRD validation episodes", "7,828", pr["val"]))
    summ = load_json(data_dir, "so101_push_rl/results/test_M6_C1f_D2f/summary.json")
    rows.append(eq("cases.pusht.goals", w + ", sealed Chrono test goals (C1f)", "912", summ["C1f"]["n"]))
    w = "Sec. IV-A text, SO101 push-T"
    geo = bodies["tshape"]["geometry"]
    rows.append(eq("text4.pusht.joints", w + ", five-joint arm", "5", len(bodies["arm"]["joint_names"])))
    rows.append(num("text4.pusht.bar.l", w + ", bar length (mm)", "100", geo["bar_size_m"][0], 1000))
    rows.append(num("text4.pusht.bar.w", w + ", bar width (mm)", "25", geo["bar_size_m"][1], 1000))
    rows.append(num("text4.pusht.stem.w", w + ", stem width (mm)", "25", geo["stem_size_m"][0], 1000))
    rows.append(num("text4.pusht.stem.l", w + ", stem length (mm)", "75", geo["stem_size_m"][1], 1000))
    rows.append(num("text4.pusht.mass", w + ", T mass (g)", "78.75", geo["mass_kg"], 1000))
    rows.append(num("text4.pusht.cmd", w + ", command changes every (ms)", "20", pc["simulation"]["control_step_s"],
                    1000))
    rows.append(num("text4.pusht.duration", w + ", scripted episodes of (s)", "4", pc["simulation"]["duration_s"]))

    rec, per, fin = free_case(data_dir, case)
    tt = sysj["target_time_s"]
    rows.append(eq("dyn.pusht.n", T2 + ", SO101 push-T, test episodes", "1,000", len(per["seed61"])))
    rows.append(num("dyn.pusht.time", T2 + ", SO101 push-T, T position, angle and path error at / up to ... s (record: "
                    "target step x model step)", "4", rec["target_step"] * rec["dt_s"]))
    stats = {s: dict(pos=q([e["target_pos_m"] for e in fin[s]]), ang=q([e["target_angle_rad"] for e in fin[s]]),
                     rms=q([e["path_rmse_m"] for e in fin[s]]), ev=sum(e["event_ok"] for e in per[s]),
                     still=[e for e in fin[s] if not moved(e)],
                     moving=q([e["target_pos_m"] for e in fin[s] if moved(e)]),
                     n_moving=sum(moved(e) for e in fin[s]),
                     worst=max(fin[s], key=lambda e: e["target_pos_m"])) for s in SEEDS}
    printed = {"seed61": dict(pos=("0.43", "2.70"), ang=("0.23", "1.61"), rms=("0.30", "1.63"), ev="708"),
               "seed62": dict(pos=("0.37", "3.07"), ang=("0.20", "1.61"), rms=("0.27", "1.71"), ev="697")}
    for s in SEEDS:
        w = f"{T2}, SO101 push-T, {MODEL[s]}"
        for k, label, scale in (("pos", f"T position at {tt:g} s (mm)", 1000),
                                ("ang", f"T angle at {tt:g} s (deg)", DEG),
                                ("rms", f"T path RMS error up to {tt:g} s (mm)", 1000)):
            rows.append(num(f"dyn.pusht.{s}.{k}.med", f"{w}, {label}, median", printed[s][k][0], stats[s][k][0], scale))
            rows.append(num(f"dyn.pusht.{s}.{k}.p95", f"{w}, {label}, p95", printed[s][k][1], stats[s][k][1], scale))
        rows.append(eq(f"dyn.pusht.{s}.events", w + ", episodes with all contact events right", printed[s]["ev"],
                       stats[s]["ev"]))
    model_seed(rows, "dyn.pusht.seed", f"{T2} caption, push-T", p, man, rec, "contact_nrd/" + case)
    w = "Sec. V-B text"
    span(rows, "text5b.pos.med", w + ", T position at 4 s, median (mm)", "0.37", "0.43",
         [stats[s]["pos"][0] for s in SEEDS], 1000)
    span(rows, "text5b.pos.p95", w + ", T position at 4 s, p95 (mm)", "2.70", "3.07",
         [stats[s]["pos"][1] for s in SEEDS], 1000)
    span(rows, "text5b.ang.med", w + ", T angle at 4 s, median (deg)", "0.20", "0.23",
         [stats[s]["ang"][0] for s in SEEDS], DEG)
    span(rows, "text5b.ang.p95", w + ", T angle at 4 s, p95 (deg; printed once)", "1.61", "1.61",
         [stats[s]["ang"][1] for s in SEEDS], DEG)
    rows.append(num("text5b.time", w + ", after ... s of open-loop rollout", "4", tt))
    for s in SEEDS:
        rows.append(eq(f"text5b.{s}.still", f"{w}, episodes in which the T does not move ({MODEL[s]} record)", "181",
                       len(stats[s]["still"])))
        rows.append(eq(f"text5b.{s}.moving", f"{w}, other episodes ({MODEL[s]} record)", "819", stats[s]["n_moving"]))
    rows.append(eq("text5b.n", w + ", of the ... test episodes", "1,000", len(per["seed61"])))
    span(rows, "text5b.moving.med", w + ", moving episodes, position at 4 s, median (mm)", "0.51", "0.56",
         [stats[s]["moving"][0] for s in SEEDS], 1000)
    span(rows, "text5b.events", w + ", event count matches the record in ... episodes", "697", "708",
         [stats[s]["ev"] for s in SEEDS])
    span(rows, "text5b.worst", w + ", largest error (mm)", "44", "55",
         [stats[s]["worst"]["target_pos_m"] for s in SEEDS], 1000)
    # episode types: column 0 of 'scenario' indexes the generator's scenario_mix (key order); the test counts per
    # type equal the mix fractions x 1,000 (280 / 300 / 240 / 100 / 80)
    kinds = list(pc["generator"]["scenario_mix"])
    with np.load(path(data_dir, f"contact_nrd/{case}/test/unified_data.npz")) as z:
        kind = [kinds[int(k)] for k in z["scenario"][:, 0]]
    for s in SEEDS:
        still_kinds = [kind[e["index"]] for e in stats[s]["still"]]
        pushes = sum(k.startswith("push_") for k in still_kinds)
        rows.append(eq(f"text5b.{s}.still.kinds", f"{w}, types of the still episodes ({MODEL[s]} record)",
                       "free_motion, near_miss",
                       ", ".join(sorted({k for k in still_kinds if not k.startswith("push_")}))))
        rows.append(eq(f"text5b.{s}.still.push", f"{w}, 'one short push' among the still episodes ({MODEL[s]} record)",
                       "1", pushes))
        e = stats[s]["worst"]
        rows.append(eq(f"text5b.{s}.worst.kind", f"{w}, largest error occurs in a near miss ({MODEL[s]})", "near_miss",
                       kind[e["index"]]))
        rows.append(eq(f"text5b.{s}.worst.false", f"{w}, in it the model starts a contact that does not occur "
                       f"({MODEL[s]})", "recorded 0, predicted > 0",
                       "recorded 0, predicted > 0" if sum(e["events_true"]) == 0 and sum(e["events_pred"]) > 0
                       else f"recorded {e['events_true']}, predicted {e['events_pred']}"))
    rows.append(eq("text5b.policy_nrd.train", w + ", policy NRD trained on ... episodes", "144,112", pr["train"]))
    ts = load_json(data_dir, "contact_nrd/arch_ablation/so101_push_t/other_results/"
                             "test_scores_so101_push_t_3t_s61.json")["released_3t_s61"]
    rows.append(eq("text5b.policy_nrd.n", w + ", policy NRD scored on the 1,000 scripted-push test episodes",
                   "1,000", ts["episodes"]))
    rows.append(num("text5b.policy_nrd.med", w + ", policy NRD, T position at 4 s, median (mm)", "0.44",
                    ts["target_pos_m"]["median"], 1000))
    rows.append(num("text5b.policy_nrd.p95", w + ", policy NRD, T position at 4 s, p95 (mm)", "2.35",
                    ts["target_pos_m"]["p95"], 1000))
    rows.append(num("text5b.seed61.med", w + ", against the seed-61 model, median (mm)", "0.43",
                    stats["seed61"]["pos"][0], 1000))
    rows.append(num("text5b.seed61.p95", w + ", against the seed-61 model, p95 (mm)", "2.70",
                    stats["seed61"]["pos"][1], 1000))

    # ---------------------------------------------------------------- G1 walking
    case = "g1_locomotion"
    sysj = load_json(data_dir, f"contact_nrd/{case}/test/system.json")
    pc, p = sysj["physics_config"], prov[case]
    robot = sysj["bodies"][0]
    w = f"{T1}, G1 walking"
    rows.append(eq("cases.g1.mujoco", w + ", MuJoCo version", "3.15",
                   re.match(r"MuJoCo (\d+\.\d+)", pc["simulator"]).group(1)))
    rows.append(num("cases.g1.step", w + ", physics step (ms)", "1", pc["timestep_s"], 1000))
    rows.append(eq("cases.g1.state", w + ", robot state", "67", robot["state_dim"]))
    rows.append(eq("cases.g1.pairs", w + ", contact pairs", "left_foot_ground, right_foot_ground",
                   ", ".join(m["name"] for m in sysj["pair_metadata"])))
    rows.append(eq("cases.g1.action", w + ", joint targets", "27", robot["action_dim"]))
    rows.append(eq("cases.g1.homie", w + ", joint targets from HOMIE (policy output)", "12",
                   int(re.match(r"\[N, T, (\d+)\]", sysj["extras"]["policy_output"]).group(1))))
    rows.append(eq("cases.g1.train", w + ", training episodes", "30,685", p["train"]["split_counts"]["0"]))
    rows.append(eq("cases.g1.val", w + ", validation episodes", "3,413", p["train"]["split_counts"]["1"]))
    rows.append(eq("cases.g1.test", w + ", test episodes", "3,608", p["test"]["split_counts"]["2"]))
    rows.append(eq("cases.g1.newseed", T1 + " caption, G1 test set from a new campaign seed", "new seed",
                   "new seed" if p["test"]["master_seed"] != p["train"]["master_seed"] else "same seed"))
    w = "Sec. IV-A text, G1 walking"
    rows.append(eq("text4.g1.joints", w + ", 27-joint humanoid", "27", len(robot["joint_names"])))
    rows.append(num("text4.g1.control", w + ", HOMIE acts every (ms)", "20", sysj["control_step_s"], 1000))
    rows.append(eq("text4.g1.legs", w + ", leg joint targets", "12",
                   int(re.match(r"\[N, T, (\d+)\]", sysj["extras"]["policy_output"]).group(1))))
    rows.append(num("text4.g1.episode", w + ", task episodes of (s)", "10",
                    (sysj["records_per_episode"] - 1) * sysj["record_step_s"]))
    w = "Sec. IV-B text, G1 dynamics rollouts"
    ev = sysj["evaluation"]["windows"]
    rows.append(num("text4b.g1.every", w + ", a window starts every (s)", "0.5", ev["start_every_s"]))
    rows.append(num("text4b.g1.horizon", w + ", window rollouts run for (s; longest window horizon)", "1",
                    max(ev["horizons_s"])))

    rec = load_json(data_dir, f"contact_nrd/{case}/results/sealed_test_seed61_seed62.json")
    select = {f["name"] for f in sysj["families"] if f["select"]}
    g = {}
    for s in SEEDS:
        m = rec["models"][s]
        per = m["per_episode"]
        task = [e for e in per if e["family"] in select]
        win = m["selected"]["windows"]
        c = win["contacts"]["all"]
        falls = [(e["family"], e["free"]["flags"]["fall"]) for e in per]
        g[s] = dict(
            n_task=len(task), n_all=len(per),
            pos=(win["1.0"]["robot"]["pos_m"]["median"], win["1.0"]["robot"]["pos_m"]["p95"]),
            ang=(win["1.0"]["robot"]["angle_rad"]["median"], win["1.0"]["robot"]["angle_rad"]["p95"]),
            joint=(win["1.0"]["robot"]["joint_rms_rad"]["median"], win["1.0"]["robot"]["joint_rms_rad"]["p95"]),
            wrong=(c["onset"]["missed"] + c["onset"]["false"] + c["offset"]["missed"] + c["offset"]["false"])
            / (c["onset"]["true"] + c["offset"]["true"]),
            timing=c["timing_s"]["p95"],
            nominal_p95=m["families"]["nominal"]["windows"]["1.0"]["robot"]["pos_m"]["p95"],
            drift=float(np.median([e["free"]["final"]["robot"]["pos_m"] for e in task])),
            recorded=sum(f["recorded"] for _, f in falls),
            found=sum(f["recorded"] and f["predicted"] for _, f in falls),
            false=sum(f["predicted"] and not f["recorded"] for _, f in falls),
            fall_families=sorted({fam for fam, f in falls if f["recorded"]}),
            dt=m["dt_s"])
    rows.append(eq("dyn.g1.n", T2 + ", G1 walking, task episodes", "2,000", g["seed61"]["n_task"]))
    printed = {"seed61": dict(pos=("6.9", "59.8"), ang=("0.68", "6.8"), joint=("2.5", "18.1"), wrong="0.100"),
               "seed62": dict(pos=("7.2", "60.8"), ang=("0.68", "6.7"), joint=("2.6", "18.2"), wrong="0.097")}
    for s in SEEDS:
        w = f"{T2}, G1 walking, {MODEL[s]}"
        for k, label, scale in (("pos", "root position after 1 s (mm)", 1000),
                                ("ang", "root orientation after 1 s (deg)", DEG),
                                ("joint", "joint RMS error after 1 s (mrad)", 1000)):
            rows.append(num(f"dyn.g1.{s}.{k}.med", f"{w}, {label}, median", printed[s][k][0], g[s][k][0], scale))
            rows.append(num(f"dyn.g1.{s}.{k}.p95", f"{w}, {label}, p95", printed[s][k][1], g[s][k][1], scale))
        rows.append(num(f"dyn.g1.{s}.wrong", w + ", wrong foot-contact events per recorded event", printed[s]["wrong"],
                        g[s]["wrong"]))
    model_seed(rows, "dyn.g1.seed", f"{T2} caption, G1", p, man, rec, "contact_nrd/" + case)
    w = "Sec. V-C text, G1"
    span(rows, "text5c.pos.med", w + ", root after 1 s, median (mm)", "6.9", "7.2", [g[s]["pos"][0] for s in SEEDS],
         1000)
    span(rows, "text5c.pos.p95", w + ", root after 1 s, p95 (mm)", "59.8", "60.8", [g[s]["pos"][1] for s in SEEDS],
         1000)
    span(rows, "text5c.ang.med", w + ", root orientation, median (deg; printed once)", "0.68", "0.68",
         [g[s]["ang"][0] for s in SEEDS], DEG)
    span(rows, "text5c.ang.p95", w + ", root orientation, p95 (deg)", "6.7", "6.8", [g[s]["ang"][1] for s in SEEDS],
         DEG)
    span(rows, "text5c.nominal", w + ", nominal family, p95 root error after 1 s (mm)", "16.9", "17.6",
         [g[s]["nominal_p95"] for s in SEEDS], 1000)
    span(rows, "text5c.wrong", w + ", wrong events per recorded event", "0.097", "0.100",
         [g[s]["wrong"] for s in SEEDS])
    rows.append(num("text5c.timing", w + ", matched events within ... ms at the p95 (larger of the two models)", "20",
                    max(g[s]["timing"] for s in SEEDS), 1000))
    rows.append(num("text5c.step", w + ", one model step (ms)", "20", g["seed61"]["dt"], 1000))
    rows.append(num("text5c.episode", w + ", over a whole ... s episode", "10",
                    (sysj["records_per_episode"] - 1) * sysj["record_step_s"]))
    span(rows, "text5c.drift", w + ", whole-episode root drift, median over task episodes (mm)", "92", "93",
         [g[s]["drift"] for s in SEEDS], 1000)
    rows.append(eq("text5c.n_task", w + ", median over the ... task episodes", "2,000", g["seed62"]["n_task"]))
    rows.append(eq("text5c.n_all", w + ", among ... test episodes", "3,608", g["seed61"]["n_all"]))
    for s in SEEDS:
        rows.append(eq(f"text5c.{s}.false", f"{w}, false falls ({MODEL[s]})", "0", g[s]["false"]))
        rows.append(eq(f"text5c.{s}.recorded", f"{w}, recorded falls ({MODEL[s]} record)", "36", g[s]["recorded"]))
        rows.append(eq(f"text5c.{s}.where", f"{w}, recorded falls all in drop probes ({MODEL[s]} record)",
                       "probe_drop", ", ".join(g[s]["fall_families"])))
    rows.append(eq("text5c.found.61", w + ", falls found, model A", "12", g["seed61"]["found"]))
    rows.append(eq("text5c.found.62", w + ", falls found, model B", "23", g["seed62"]["found"]))
    return rows
