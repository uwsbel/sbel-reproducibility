"""Sec. IX (Discussion) and Table 8 (tab:compute).

Covers the numbers printed in sections/discussion.tex: every cell of Table 8 and the count of its footnote (the
footnote's run times, 5.7 h and 59 to 67 min, have no released record), the Computational Cost text (rate range of
the PPO runs, E2 speed, E1 MuJoCo Warp comparison, E4 render benchmark), the Data Coverage text (E3, the study
without policy episodes) and the G1 falls of the Limitations.

Records: released files of uwsbel/NeDM (Hugging Face) at their pinned revisions, the study READMEs on GitHub
uwsbel/NeDM main (for times that have no released log), and the Discussion records under
so101_pick_place/discussion/ and the Go2 PPO run go2_sand_finetune/arch_ablation/ppo/go2ppo_3t_ctl_s81/ (revision
881735e8, tag nrd-access-2026).
"""
import csv
import io
import json
import re

import numpy as np

from checks.common import eq, num, path

PP = "so101_pick_place"
D = "so101_pick_place/discussion"
GH = "github/uwsbel/NeDM"
T8 = "Table 8 (tab:compute)"
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight")
CC = "Sec. IX-C text (Computational Cost)"
DC = "Sec. IX-B text (Data Coverage)"


def _text(data, rel):
    return path(data, rel).read_text()


def _json(data, rel):
    return json.loads(_text(data, rel))


def _jsonl(data, rel):
    return [json.loads(x) for x in _text(data, rel).splitlines() if x.strip()]


def _csv(data, rel):
    return list(csv.DictReader(io.StringIO(_text(data, rel))))


def _npz(data, rel):
    return np.load(path(data, rel), allow_pickle=False)


def _grep(text, pattern):
    m = re.search(pattern, text, re.M)
    if m is None:
        raise ValueError(f"pattern not found: {pattern}")
    return m.groups()


def num_u(cid, where, printed, value):
    """A printed integer with trailing zeros ('161,100') is taken as rounded to that place (here: to 100)."""
    s = printed.replace(",", "")
    unit = 10 ** (len(s) - len(s.rstrip("0"))) if "." not in s and s.strip("0") else 1
    r = num(cid, where, printed, round(value / unit) * unit)
    r["recomputed"] = f"{value:.2f} (rounded to {unit}: {round(value / unit) * unit})"
    return r


def _segments_s(rows, key="elapsed_s"):
    """Training time of a run that was resumed: the sum of the last elapsed_s of each job segment. elapsed_s restarts
    at a resume, and the resume repeats the work after the last check, so that work is counted once (README rule).
    key="wall_s" applies the same rule to the validation history of a PPO done.json."""
    segs, last = [], None
    for r in rows:
        e = r.get(key)
        if e is None:
            continue
        if last is not None and e < last:
            segs.append(last)
        last = e
    segs.append(last)
    return sum(segs)


def _hm(h, m):
    return int(h) + int(m) / 60


def run(data):
    rows = []
    add = rows.append

    # ---------------- Table 8: README-only times (no released training log) ----------------
    cnrd = _text(data, f"{GH}/contact_nrd/README.md")
    (gpu_cnrd,) = _grep(cnrd, r"Training time, one (MI\d+X)")
    for cid, name, printed in (("ball", "Bouncing ball", "4.5"), ("pool", "Pool", "5.0"),
                               ("pusht", "SO101 push-T", "5.9")):
        (h,) = _grep(cnrd, rf"^\|\s*{re.escape(name)}\s*\|[^|]*\|\s*about ([\d.]+) h\s*\|")
        add(num(f"t8_{cid}_nrd_h", f"{T8}, {name}, NRD training h (contact_nrd README; run logs not released)",
                printed, float(h)))
        add(eq(f"t8_{cid}_nrd_gpu", f"{T8}, {name}, NRD training GPU (contact_nrd README)", "MI350X", gpu_cnrd))

    # G1 NRD: released training logs of both seeds, same rule as the pick-and-place base NRD
    g1h = [_segments_s(_jsonl(data, f"contact_nrd/g1_locomotion/models/seed{s}_training/train_log.jsonl")) / 3600
           for s in (61, 62)]
    add(num("t8_g1_nrd_h", f"{T8}, G1 walking, NRD training h (train_log.jsonl of seeds 61 and 62, mean; "
                           "resume-repeated work excluded)", "4.9", sum(g1h) / 2))
    add(eq("t8_g1_nrd_gpu", f"{T8}, G1 walking, NRD training GPU (contact_nrd README)", "MI350X", gpu_cnrd))

    # ---------------- Table 8: push-T PPO ----------------
    prl = _text(data, f"{GH}/so101_push_rl/README.md")
    b1 = _grep(prl, r"^\|\s*B1, 400 updates\s*\|\s*(\d+) h (\d+) min\s*\|\s*one AMD (MI\d+X)")
    c1 = _grep(prl, r"^\|\s*C1, 250 updates\s*\|\s*(\d+) h (\d+) min\s*\|\s*one AMD (MI\d+X)")
    pt_done = [_json(data, f"so101_push_rl/policy/{r}/done.json") for r in ("b1f_fresh_stage12", "c1f_selected")]
    pt_train_s = sum(_segments_s(d["history"], "wall_s") for d in pt_done)
    pt_job_h = _hm(b1[0], b1[1]) + _hm(c1[0], c1[1])
    add(num("t8_pusht_ppo_h", f"{T8}, SO101 push-T, PPO h (done.json history wall_s of B1 + C1, the rule of the "
                              f"pick-and-place T0 row; the README job times give {pt_job_h:.2f} h)", "4.0",
            pt_train_s / 3600))
    add(eq("t8_pusht_ppo_gpu", f"{T8}, SO101 push-T, PPO GPU (README)", "MI350X", b1[2] if b1[2] == c1[2] else "mixed"))
    pt_dec = sum(d["transitions"] for d in pt_done)
    dec_cfg = _json(data, "so101_push_rl/policy/c1f_selected/env_cfg.json")["decoder"]
    dec_cfg_b = _json(data, "so101_push_rl/policy/b1f_fresh_stage12/env_cfg.json")["decoder"]
    assert (dec_cfg["decision_steps"], dec_cfg["ctrl"]) == (dec_cfg_b["decision_steps"], dec_cfg_b["ctrl"])
    pt_steps = pt_dec * dec_cfg["decision_steps"]
    pt_sim = pt_steps * dec_cfg["ctrl"]
    add(num("t8_pusht_steps", f"{T8}, SO101 push-T, B NRD steps (done.json transitions x decision_steps)", "2.56",
            pt_steps / 1e9))
    add(num("t8_pusht_sim", f"{T8}, SO101 push-T, M simulated s (x 20 ms)", "51.1", pt_sim / 1e6))

    # ---------------- Table 8: G1 PPO ----------------
    g1r = _text(data, f"{GH}/g1_footstep_rl/README.md")
    s1 = _grep(g1r, r"^\|\s*s1 \(`fs_cmd_s1`\)\s*\|[^|]*\|[^|]*\|\s*[\d.]+ h "
                    r"\((\d+) h (\d+) min, then a resume of (\d+) min\)\s*\|\s*AMD (MI\d+X)")
    s2 = _grep(g1r, r"^\|\s*s2 \(`fs_cmd_s2`\)\s*\|[^|]*\|[^|]*\|\s*([\d.]+) h\s*\|\s*AMD (MI\d+X)")
    g1_done = [_json(data, f"g1_footstep_rl/policy/fs_cmd_s{s}/done.json") for s in (1, 2)]
    g1_s1_s, g1_s2_s = (_segments_s(d["history"], "wall_s") for d in g1_done)
    add(num("t8_g1_ppo_s1_h", f"{T8}, G1 walking, PPO, first of the two seeds (fs_cmd_s1) h (done.json history "
                              "wall_s, job + resume)", "4.2", g1_s1_s / 3600))
    add(eq("t8_g1_ppo_s1_gpu", f"{T8}, G1 walking, PPO, first seed GPU (README)", "MI300X", s1[3]))
    add(num("t8_g1_ppo_s2_h", f"{T8}, G1 walking, PPO, second seed (fs_cmd_s2) h (done.json history wall_s)", "3.1",
            g1_s2_s / 3600))
    add(eq("t8_g1_ppo_s2_gpu", f"{T8}, G1 walking, PPO, second seed GPU (README)", "MI350X", s2[1]))
    g1_steps = [d["transitions"] for d in g1_done]
    g1_dt = _json(data, "contact_nrd/g1_locomotion/models/seed61_training/run_config.json")["dt_s"]
    add(num("t8_g1_steps_s1", f"{T8}, G1 walking, B steps, first seed (done.json transitions)", "1.25",
            g1_steps[0] / 1e9))
    add(num("t8_g1_steps_s2", f"{T8}, G1 walking, B steps, second seed (done.json transitions)", "1.32",
            g1_steps[1] / 1e9))

    # ---------------- Table 8: pick-and-place ----------------
    base_s = _segments_s(_jsonl(data, f"{PP}/nrd/c0_s62/train_log.jsonl"))
    add(num("t8_pp_base_nrd_h", f"{T8}, SO101 pick-and-place, base NRD h (train_log.jsonl segments)", "8.5",
            base_s / 3600))
    pol_s = _json(data, f"{PP}/nrd/c1_s62/complete.json")["total_elapsed_s"]
    add(num("t8_pp_policy_nrd_h", f"{T8}, SO101 pick-and-place, policy NRD h (complete.json)", "1.6", pol_s / 3600))
    pp_readme = _text(data, f"{PP}/README.md")
    pp_gpu, pp_alt_stage, pp_alt_gpu = _grep(pp_readme, r"GPU: one AMD (MI\d+X) \(S(\d): (MI\d+X)\) per job")
    add(eq("t8_pp_nrd_gpu", f"{T8}, SO101 pick-and-place, NRD GPU (HF README)", "MI350X", pp_gpu))
    t0 = _json(data, f"{PP}/teacher/t0_nC1_s62_b/done.json")
    add(num("t8_pp_t0_h", f"{T8}, SO101 pick-and-place, first PPO teacher h (done.json wall_s)", "3.1",
            t0["wall_s"] / 3600))
    jt = []
    for rel, it in (("t3_jt_b140", 140), ("t4_jt_h110", 110), ("t5_tppo_roll_v8_s21", 200),
                    ("t6_tppo_v12_fr10_s122", 200)):
        r = next(x for x in _csv(data, f"{PP}/teacher/{rel}/learning_curve.csv") if int(x["iteration"]) == it)
        jt.append((float(r["wall_s"]), int(r["world_steps"])))
    add(num("t8_pp_jt_h", f"{T8}, SO101 pick-and-place, joint-target teacher PPO stages h (learning_curve.csv "
                          "wall_s at the used checkpoint)", "2.1", sum(w for w, _ in jt) / 3600))
    n_ppo = sum(_json(data, f"{PP}/teacher/{t}/args.json").get("cmd") == "ppo"
                for t in ("t2_bc_all", "t3_jt_b140", "t4_jt_h110", "t5_tppo_roll_v8_s21", "t6_tppo_v12_fr10_s122"))
    add(eq("t8_pp_jt_n", f"{T8}, SO101 pick-and-place, 'four PPO stages' (teacher args.json cmd == ppo after T0)",
           "four", WORDS[n_ppo]))
    st_min = 0.0
    for rel, it in (("s1_v2_online_s18", 3000), ("s2_v2_online2_s28", 3000), ("s3_v4_relabel_s63", 2000),
                    ("s4_v8_roll_s801", 2000), ("s5_v12_tb10_s1210", 1000)):
        r = next(x for x in _csv(data, f"{PP}/student/{rel}/curve.csv") if int(x["it"]) == it)
        st_min += float(r["wall_min"])
    add(num("t8_pp_student_h", f"{T8}, SO101 pick-and-place, camera student h (curve.csv wall_min at the used "
                               "checkpoint, S1-S5)", "3.5", st_min / 60))
    n_online = sum(_json(data, f"{PP}/student/{s}/args.json").get("cmd") == "online"
                   for s in ("s0_v2_start_s2", "s1_v2_online_s18", "s2_v2_online2_s28", "s3_v4_relabel_s63",
                             "s4_v8_roll_s801", "s5_v12_tb10_s1210"))
    add(eq("t8_pp_student_n", f"{T8}, SO101 pick-and-place, 'five stages of online DAgger' (student args.json cmd "
                              "== online)", "five", WORDS[n_online]))
    add(eq("t8_pp_policy_gpu", f"{T8}, SO101 pick-and-place, policy GPU (HF README)", "MI350X", pp_gpu))
    add(eq("t8_pp_policy_gpu_alt", f"{T8}, SO101 pick-and-place, 'one student stage on an MI300X' (HF README: S"
                                   f"{pp_alt_stage})", "MI300X", pp_alt_gpu))

    # ---------------- Table 8: Go2 ----------------
    go2c = _json(data, "go2_sand_finetune/nrd/fresh_b/complete.json")
    add(num("t8_go2_nrd_h", f"{T8}, Go2 on sand, NRD training h (complete.json elapsed_total_s)", "2.4",
            go2c["elapsed_total_s"] / 3600))
    dev = _json(data, "go2_sand_finetune/nrd/fresh_b/gpu_preflight_509956.json")["device"]
    add(eq("t8_go2_nrd_gpu", f"{T8}, Go2 on sand, NRD GPU (gpu_preflight)", "MI350X",
           "MI350X" if dev.endswith("MI350X") else dev))
    go2_run = "go2_sand_finetune/arch_ablation/ppo/go2ppo_3t_ctl_s81"     # PPO run of the released policy (3T, seed 81)
    met = _jsonl(data, f"{go2_run}/metrics.jsonl")
    go2_start = _json(data, f"{go2_run}/start.json")
    # training time as defined for this row: the iteration loop ('time' is stamped at the end of each iteration, so
    # the loop starts collect_s + learn_s before the first stamp) plus the environment build
    go2_loop_s = met[-1]["time"] - (met[0]["time"] - met[0]["collect_s"] - met[0]["learn_s"])
    go2_train_s = go2_loop_s + go2_start["env_build_s"]
    add(num("t8_go2_ppo_min", f"{T8}, Go2 on sand, PPO min (metrics.jsonl iteration loop {go2_loop_s:.1f} s + "
                              f"start.json env build {go2_start['env_build_s']:.1f} s)", "8.5", go2_train_s / 60))
    gpu = _json(data, f"{go2_run}/recipe.json")["gpu"]
    add(eq("t8_go2_ppo_gpu", f"{T8}, Go2 on sand, PPO GPU (recipe.json)", "A100", "A100" if "A100" in gpu else gpu))
    go2_cfg = _json(data, f"{go2_run}/config.json")
    go2_it = _json(data, f"{go2_run}/complete.json")["iterations"]
    assert go2_it == len(met) and go2_cfg["rewards"]["scale_by_dt"]
    go2_steps = go2_it * go2_cfg["env"]["num_envs"] * go2_cfg["runner"]["num_steps_per_env"]
    tl = go2_start["rewards"]["track_linear_velocity"]                  # per-step scale = weight x policy step
    go2_dt = tl["per_step_scale"] / tl["weight"]
    go2_sim = go2_steps * go2_dt
    add(num("t8_go2_steps", f"{T8}, Go2 on sand, M steps (iterations x envs x steps)", "7.4", go2_steps / 1e6))
    add(num("t8_go2_sim", f"{T8}, Go2 on sand, M simulated s (x {1000 * go2_dt:.0f} ms, start.json reward scale)",
            "0.15", go2_sim / 1e6))

    # ---------------- Table 8 footnote a ----------------
    chain = _json(data, "so101_push_rl/release_manifest.json")["provenance"]["nrd"]["fine_tune_chain"]
    n_warm = sum(1 for c in chain if c.get("init_from"))
    add(eq("t8_fn_warm_n", f"{T8}, footnote a, 'seven warm-started runs' (push_rl manifest fine_tune_chain)", "seven",
           WORDS[n_warm]
           if n_warm == len(chain) - 1 else f"{n_warm} of {len(chain)}"))

    # ---------------- Sec. IX-C text: budgets of the PPO runs of Table 8 ----------------
    pp_dt = _json(data, f"{PP}/nrd/c1_s62/run_config.json")["dt_s"]
    runs = [  # (name, NRD steps, simulated s, training s)
        ("push-T B1+C1", pt_steps, pt_sim, pt_train_s),
        ("G1 s1", g1_steps[0], g1_steps[0] * g1_dt, g1_s1_s),
        ("G1 s2", g1_steps[1], g1_steps[1] * g1_dt, g1_s2_s),
        ("pick-and-place T0", t0["world_steps"], t0["world_steps"] * pp_dt, t0["wall_s"]),
        ("Go2", go2_steps, go2_sim, go2_train_s),
    ] + [(f"pick-and-place JT stage {k + 3}", s, s * pp_dt, w) for k, (w, s) in enumerate(jt)]
    rates = [r[2] / r[3] for r in runs]
    slow, fast = runs[rates.index(min(rates))][0], runs[rates.index(max(rates))][0]
    add(num_u("cc_rate_min", f"{CC}, 288 simulated s per s (slowest PPO run: {slow})", "288", min(rates)))
    add(num_u("cc_rate_max", f"{CC}, 3,520 simulated s per s (fastest PPO run: {fast}; training time as in Table 8 "
                             "rows)", "3,520", max(rates)))

    # ---------------- E4: render benchmark (MI350X, 1,024 worlds, tiled 8x8, shadows on) ----------------
    bench = _jsonl(data, f"{D}/e4_render_benchmark/records/bench_gfx950.jsonl")
    sel = [r for r in bench if r["worlds"] == 1024 and r.get("order") == "tiled" and r["shadows"]]
    vps = [(r["worlds"] * len(r["cameras"]) / (r["ms_median"] / 1000), r) for r in sel]
    lo, hi = min(vps, key=lambda x: x[0]), max(vps, key=lambda x: x[0])
    add(num_u("e4_vps_min", f"{CC}, E4 render: 2,500 views/s (worlds x cameras / median call time)", "2,500", lo[0]))
    add(num_u("e4_vps_max", f"{CC}, E4 render: 4,060 views/s", "4,060", hi[0]))
    add(eq("e4_res_min", f"{CC}, E4 render: '288' px at the low end", "288", str(lo[1]["res"])))
    add(eq("e4_res_max", f"{CC}, E4 render: '128' px at the high end", "128", str(hi[1]["res"])))
    add(eq("e4_cameras", f"{CC}, E4 render: 'an external and a wrist camera'", "external + wrist",
           "external + wrist" if all(r["cameras"] == ["top", "wrist"] for r in sel) else "other"))
    add(eq("e4_gpu", f"{CC}, E4 render: 'one AMD MI350X'", "MI350X",
           "MI350X" if all(r["device"] == "AMD Instinct MI350X" for r in sel) else "other"))

    # ---------------- E2: MuJoCo Warp and NRD speed on the RTX 5090 ----------------
    mjw = _json(data, f"{D}/e2_speed/records/mjwarp_grasp_5090_b.json")
    gr = _json(data, f"{D}/e2_speed/rebench_c1_s62/gpu_ratio_c1_s62_5090.json")
    bn = _json(data, f"{D}/e2_speed/rebench_c1_s62/bench_c1_s62_5090.json")
    add(eq("e2_gpu", f"{CC}, E2: 'one RTX 5090' (all three records)", "RTX 5090",
           "RTX 5090" if all(x["gpu"] == "NVIDIA GeForce RTX 5090" for x in (mjw, gr, bn)) else "other"))
    w_mjw = max(r["nworld"] for r in mjw["rows"])
    w_nrd = max(r["n"] for r in bn["throughput"])
    add(eq("e2_worlds", f"{CC}, E2: '16,384 worlds' (largest world count of the MuJoCo Warp and NRD records)",
           "16,384", w_mjw if w_mjw == w_nrd else -1))
    add(num("e2_dt", f"{CC}, E2: MuJoCo Warp '0.5 ms' physics step", "0.5", mjw["dt"], 1000))
    add(num("e2_ctrl", f"{CC}, E2: 'steps of 20 ms' (dt x substeps)", "20", mjw["dt"] * mjw["substeps_per_20ms"], 1000))
    m16 = next(r for r in mjw["rows"] if r["nworld"] == 16384)
    add(num_u("e2_mjwarp", f"{CC}, E2: MuJoCo Warp 161,100 steps/s at 16,384 worlds", "161,100",
              m16["ctrl_steps_per_s"]))
    dense = [r["steps_per_s"] for r in gr["rows"] if r["model"] == "c1_s62" and r["batch"] == 16384]
    b16 = next(r for r in bn["throughput"] if r["n"] == 16384)
    dense.append(b16["dense_env_steps_per_s"])
    add(eq("e2_nrd_ckpt", f"{CC}, E2: 'the released policy NRD' (checkpoint of the bench record)", "c1_s62",
           "c1_s62" if bn["ckpt"].endswith("nrd/c1_s62/original/best.pt") else bn["ckpt"]))
    add(num_u("e2_nrd_min", f"{CC}, E2: NRD 86,200 steps/s (slower of the two dense records at 16,384 worlds)",
              "86,200", min(dense)))
    add(num_u("e2_nrd_max", f"{CC}, E2: NRD 110,200 steps/s (sparse step, 16,384 worlds)", "110,200",
              b16["sparse_env_steps_per_s"]))

    # ---------------- E1: preliminary comparison on 200 new MuJoCo tasks ----------------
    st = {k: _npz(data, f"{D}/e1_mjwarp_comparison/records/state/{k}_test200.npz")
          for k in ("nC1_s62_a", "nC1_s62_b", "nC1_s62_c", "w5_dc", "w5_dc_s2", "kC", "kC_s2", "kC_s3")}
    vi = {k: _npz(data, f"{D}/e1_mjwarp_comparison/records/vision/{k}_test200.npz")
          for k in ("fullnrd_scratch_ps1", "fullnrd_ps1", "mj_ps1", "mj_ps1_s1", "mj_ps1_s2")}
    seeds = [np.asarray(z["seeds"]) for z in list(st.values()) + list(vi.values())]
    same = all(np.array_equal(seeds[0], s) for s in seeds) and len(np.unique(seeds[0])) == len(seeds[0])
    add(eq("e1_tasks", f"{CC}, E1: '200 new MuJoCo tasks' (same task seeds in all 13 records)", "200",
           len(seeds[0]) if same else -1))
    pct = {k: 100 * float(np.mean(z["success"])) for k, z in {**st, **vi}.items()}
    for k, p in (("nC1_s62_a", "96.5"), ("nC1_s62_b", "97.0"), ("nC1_s62_c", "97.5")):
        add(num(f"e1_nrd_{k[-1]}", f"{CC}, E1: state policy trained from scratch in the policy NRD, seed {k[-1]}",
                p, pct[k]))
    pp_man = _json(data, f"{PP}/release_manifest.json")["files"]
    t0_sha = pp_man[f"{PP}/teacher/t0_nC1_s62_b/model_00171.pt"]["sha256"]
    add(eq("e1_t0", f"{CC}, E1: the 97.0 % policy is 'the first PPO teacher' (policy sha256 = released T0)",
           "first PPO teacher", "first PPO teacher" if str(st["nC1_s62_b"]["policy_sha256"]) == t0_sha else "other"))
    add(num("e1_mjw_1", f"{CC}, E1: state policy trained in MuJoCo Warp, seed 1", "94.0", pct["w5_dc"]))
    add(num("e1_mjw_2", f"{CC}, E1: state policy trained in MuJoCo Warp, seed 2", "97.0", pct["w5_dc_s2"]))
    kin = [pct[k] for k in ("kC", "kC_s2", "kC_s3")]
    add(num("e1_kin_min", f"{CC}, E1: kinematic world, lowest of three seeds", "91.5", min(kin)))
    add(num("e1_kin_max", f"{CC}, E1: kinematic world, highest of three seeds", "94.0", max(kin)))
    add(eq("e1_kin_n", f"{CC}, E1: kinematic world, 'three seeds' (distinct policy sha256)", "three",
           WORDS[len({str(st[k]["policy_sha256"]) for k in ("kC", "kC_s2", "kC_s3")})]))
    # the policy NRD data hold MuJoCo episodes of these five policies on other tasks
    pv3 = _json(data, f"{PP}/nrd_data/policy_v3/manifest.json")
    fam = {p["file"]: p["family"] for p in pv3["policies"]}
    sha_fam = {pp_man[f"{PP}/nrd_data/policy_v3/policies/{f}"]["sha256"]: fm for f, fm in fam.items()}
    want = {"w5_dc": "policy_mjwarp", "w5_dc_s2": "policy_mjwarp", "kC": "policy_kin", "kC_s2": "policy_kin",
            "kC_s3": "policy_kin"}
    n_in = sum(sha_fam.get(str(st[k]["policy_sha256"])) == f and str(st[k]["policy_sha256"]) in pv3["policy_sha256"]
               for k, f in want.items())
    add(eq("e1_in_data", f"{CC}, E1: policy NRD data hold episodes of 'these five' policies (sha256 in policy_v3)",
           "five", WORDS[n_in]))
    ranges = [tuple(v) for v in pv3["start_seeds"].values() if isinstance(v, list) and len(v) == 2]
    overlap = any(((seeds[0] >= a) & (seeds[0] <= b)).any() for a, b in ranges)
    add(eq("e1_other_tasks", f"{CC}, E1: policy_v3 episodes are 'on other tasks' (start-seed ranges vs test seeds)",
           "other tasks", "overlap" if overlap else "other tasks"))
    add(num("e1_cam_nrd_scratch", f"{CC}, E1: camera student distilled in the NRD (teacher trained in it)", "89.5",
            pct["fullnrd_scratch_ps1"]))
    add(num("e1_cam_nrd_ft", f"{CC}, E1: camera student distilled in the NRD (teacher fine-tuned in it)", "93.5",
            pct["fullnrd_ps1"]))
    tch = {k: json.loads(str(z["teacher"])) for k, z in vi.items()}
    nrd_t = {tch[k]["sha256"] for k in ("fullnrd_scratch_ps1", "fullnrd_ps1")}
    add(eq("e1_cam_nrd_teachers", f"{CC}, E1: NRD camera students 'from two teachers' (distinct teacher sha256; one "
                                  "is the released T0)", "two",
           "two" if len(nrd_t) == 2 and t0_sha in nrd_t else f"{len(nrd_t)}"))
    mj = [pct[k] for k in ("mj_ps1", "mj_ps1_s1", "mj_ps1_s2")]
    add(num("e1_cam_mj_min", f"{CC}, E1: camera students distilled in MuJoCo, lowest of three seeds", "91.0", min(mj)))
    add(num("e1_cam_mj_max", f"{CC}, E1: camera students distilled in MuJoCo, highest of three seeds", "92.5", max(mj)))
    mj_keys = ("mj_ps1", "mj_ps1_s1", "mj_ps1_s2")
    mj_t = {tch[k]["sha256"] for k in mj_keys}
    n_students = len({str(vi[k]["policy"]) for k in mj_keys})
    one_mjw = len(mj_t) == 1 and sha_fam.get(next(iter(mj_t))) == "policy_mjwarp"
    add(eq("e1_cam_mj_teacher", f"{CC}, E1: MuJoCo camera students, 'three seeds' from 'a MuJoCo Warp teacher' "
                                "(distinct students; one teacher sha256 of family policy_mjwarp)",
           "three seeds, one MuJoCo Warp teacher",
           ("three" if n_students == 3 else str(n_students)) + " seeds, "
           + ("one MuJoCo Warp teacher" if one_mjw else "other teacher")))

    # ---------------- E3: study without the policy episodes (Sec. IX-B) ----------------
    add(eq("e3_policy_eps", f"{DC}, '19,231 policy episodes' (policy_v3 manifest)", "19,231", pv3["episodes"]))
    dv = f"{D}/e3_no_policy_episodes/records/teacher_dev256"
    wo = {s: _npz(data, f"{dv}/{f}_gate2.npz") for s, f in (("a", "nC1np_s62_a_model_00287"),
                                                         ("b", "nC1np_s62_b_model_00166"),
                                                         ("c", "nC1np_s62_c_model_00169"))}
    wi = {s: _npz(data, f"{dv}/nC1_s62_{s}_final_gate2.npz") for s in "abc"}
    s61 = _npz(data, f"{dv}/nC1np_s61_a_model_00164_gate2.npz")
    all_dev = list(wo.values()) + list(wi.values()) + [s61]
    same = all(np.array_equal(all_dev[0]["seeds"], z["seeds"]) for z in all_dev)
    add(eq("e3_dev_n", f"{DC}, '256 development tasks' (same task seeds in all 7 records)", "256",
           len(all_dev[0]["seeds"]) if same else -1))
    add(eq("e3_seeds_n", f"{DC}, 'three PPO seeds' (distinct teachers without policy episodes)", "three",
           WORDS[len({str(z["policy_sha256"]) for z in wo.values()})]))
    for s, p in zip("abc", ("0.0", "7.4", "63.3")):
        add(num(f"e3_without_{s}", f"{DC}, teacher trained without the policy episodes, PPO seed {s}", p,
                100 * float(np.mean(wo[s]["success"]))))
    for s, p in zip("abc", ("98.0", "98.8", "97.7")):
        add(num(f"e3_with_{s}", f"{DC}, same PPO seed {s} trained in the policy NRD", p,
                100 * float(np.mean(wi[s]["success"]))))
    add(num("e3_s61", f"{DC}, second fine-tuning seed of the NRD without policy episodes", "99.2",
            100 * float(np.mean(s61["success"]))))
    sd = f"{D}/e3_no_policy_episodes/records/student"
    a = [_npz(data, f"{sd}/np_o17_o5_jl0_it02000/{f}") for f in ("fresh_mujoco.npz", "fresh300_mujoco.npz")]
    b = [_npz(data, f"{sd}/o17_it03000/{f}") for f in ("fresh_mujoco.npz", "fresh300_mujoco.npz")]
    la = np.concatenate([np.asarray(z["lenient"]).astype(bool) for z in a])
    lb = np.concatenate([np.asarray(z["lenient"]).astype(bool) for z in b])
    sa = np.concatenate([np.asarray(z["seeds"]) for z in a])
    sb = np.concatenate([np.asarray(z["seeds"]) for z in b])
    paired = np.array_equal(sa, sb) and len(np.unique(sa)) == len(sa)
    add(eq("e3_student_n", f"{DC}, '400 new MuJoCo tasks' (fresh100 + fresh300, same seeds for both students)", "400",
           len(sa) if paired else -1))
    add(num("e3_student_without", f"{DC}, camera student of the chain without policy episodes (lenient)", "90.5",
            100 * float(la.mean())))
    add(num("e3_student_with", f"{DC}, camera student of the chain with the policy episodes (lenient)", "99.25",
            100 * float(lb.mean())))
    je = _text(data, f"{GH}/src/nedm/so101_policy/joint_env.py")
    (half,) = _grep(je, r"^BLOCK_HALF = ([\d.]+)")
    add(num("e3_block_mm", f"{DC}, '50 mm goal block' of the lenient success (2 x BLOCK_HALF, joint_env.py)", "50",
            2 * float(half), 1000))

    # ---------------- Sec. IX-D (Limitations): G1 NRD falls on the sealed test ----------------
    g1t = _json(data, "contact_nrd/g1_locomotion/results/sealed_test_seed61_seed62.json")["models"]
    falls = [g1t[m]["free"]["flags"]["fall"] for m in ("seed61", "seed62")]
    found = [f["matched"] for f in falls]
    rec = {f["recorded"] for f in falls}
    LIM = "Sec. IX-D text (Limitations)"
    add(eq("lim_g1_falls_min", f"{LIM}, G1 NRD 'found 12' of the recorded falls (fewer of the two seeds)", "12",
           min(found)))
    add(eq("lim_g1_falls_max", f"{LIM}, G1 NRD found '23' (more of the two seeds)", "23", max(found)))
    add(eq("lim_g1_falls_rec", f"{LIM}, '36 recorded falls' (sealed G1 test)", "36",
           rec.pop() if len(rec) == 1 else -1))
    return rows
