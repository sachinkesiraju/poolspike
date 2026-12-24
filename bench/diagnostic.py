"""Prototype diagnostic benchmark for noise-robust pool decision-making.

Harvests deterministic mid-game positions, scores arbitrary wire actions by
noisy simulation under Poolspike's learned position judge, and compares agents
by reference gap, target-selection gap, execution gap, and fragility.

This is a validation prototype, not a frozen benchmark. The "reference" is the
best action found in a fixed procedural portfolio, not a proof of global optimality.
No evaluated agent's action is injected into that portfolio. Reference selection
and reporting use independent noise streams to avoid winner's-curse bias in the
headline values.

Example:
  python -B diagnostic.py --positions 12 --rollouts 24 --out diagnostic_out
"""
from __future__ import annotations

import argparse
import collections as C
import copy
import dataclasses
import json
import math
import multiprocessing as mp
import os
import random
import shlex
import statistics as stats
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("POOL_COWORLD", os.path.join(HERE, "pool8"))
os.environ.setdefault("POOL_WORKERS", "1")
BENCH_POOL_WORKERS = os.environ["POOL_WORKERS"]
HARVEST_WORKERS = 1
for p in (os.path.join(HERE, "ref"), os.environ["POOL_COWORLD"], HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import baseline  # noqa: E402
import engine  # noqa: E402
import policy as P  # noqa: E402
import poolspike_player as PP  # noqa: E402
import reference_agents  # noqa: E402
import shotnet as SN  # noqa: E402
from rl import encode as E  # noqa: E402
from rl.env import PoolEnv, call_to_wire, greedy_policy  # noqa: E402

RULES = {"call-shot": "wpa", "bar": "standard"}
_JUDGE = PP.ShotNet5(os.path.join(HERE, "ref", "nets", "poolspike.npz"), seed=0)
PP.VNET = _JUDGE.vnet


def ctx_for(turn: dict) -> dict:
    me = E.GROUPS[turn.get("my_group")]
    opp = None if me is None else (P.STRIPES if me == P.SOLIDS else P.SOLIDS)
    return {"me": me, "opp": opp}


def parse_wire(turn: dict, wire: dict) -> dict:
    return E._shim_match(turn).parse(wire)  # engine.Match.parse is the validator


def clean_wire(wire: dict) -> dict:
    return {k: copy.deepcopy(wire[k]) for k in ("call", "stroke", "cue") if k in wire}


def wire_key(wire: dict) -> tuple:
    st = wire.get("stroke") or {}
    call = wire.get("call") or {}
    cue = wire.get("cue") or {}
    return (call.get("ball"), call.get("pocket"),
            round(float(st.get("phi", 0.0)), 5), round(float(st.get("speed", 0.0)), 4),
            round(float(st.get("side", 0.0)), 4), round(float(st.get("vertical", 0.0)), 4),
            round(float(cue.get("x", 0.0)), 4), round(float(cue.get("y", 0.0)), 4))


def target_key(call: dict) -> str | None:
    if call.get("kind") != "pot":
        return None
    return f"{call.get('ball')}->{call.get('pocket')}"


def summarize_outcome(state, ctx, call, res):
    """One simulated outcome: learned-judge value plus diagnostic counts."""
    val, j = PP.outcome_value(state, ctx, call, res)
    result = j["result"]
    made = bool(call.get("kind") == "pot" and res is not None
                and res["pm"].get(call.get("ball")) == call.get("pocket"))
    next_odds = None
    opp_odds = None
    if result == "continue" and j.get("me") is not None:
        next_odds = SN._best_odds(j["state"], j["me"])[0]
    if result in ("turnover", "foul") and j.get("opp") is not None and res is not None:
        if "cue" not in res["pm"]:
            opp_odds = SN._best_odds(j["state"], j["opp"])[0]
    return {"value": val, "judge": j, "result": result, "made": made,
            "foul": result == "foul", "loss": result == "loss",
            "continuation": result in ("continue", "win"),
            "next_odds": next_odds, "opp_odds": opp_odds}


def mean_present(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def noisy_z(stroke, zs, cfg: P.Config):
    """policy.noisy for explicit standard-normal deviates."""
    phi, v, a, b = stroke
    z0, z1, z2, z3 = zs
    return (phi + z0 * P.sigma_phi(stroke, cfg),
            max(0.3, v * (1 + z1 * cfg.sigma_v)),
            max(-0.6, min(0.6, a + z2 * cfg.sigma_ab)),
            max(-0.6, min(0.6, b + z3 * cfg.sigma_ab)))


def score_wire(turn: dict, wire: dict, rollouts: int, seed: int,
               noise_scale: float = 1.0) -> dict:
    """Expected shooter win probability and diagnostics for one wire action.

    Every action uses the same RNG seed, so the same sequence of Gaussian
    deviates is reused as common random numbers. The scale multiplies the
    benchmark's default stroke-noise sigmas.
    """
    P.RULES = RULES["call-shot"]
    # Agents in the n5 family mutate poolspike_player.VNET when they act.
    # Benchmark scoring must always use the fixed reference judge instead.
    PP.VNET = _JUDGE.vnet
    state = E.to_state(turn)
    ctx = ctx_for(turn)
    try:
        call = parse_wire(turn, wire)
        invalid = None
    except engine.InvalidAction as e:
        return {"invalid": str(e), "value": 0.0, "mean_value": 0.0,
                "nominal_value": 0.0, "fragility": 0.0, "call_kind": None,
                "target": None, "continuation_rate": 0.0, "called_pot_rate": 0.0,
                "value_if_continue": None, "value_if_not_continue": None,
                "foul_rate": 1.0, "loss_rate": 0.0, "next_odds_continue": None,
                "opp_odds_after_turnover": None, "result_counts": {"invalid": 1}}
    if call.get("cue_place"):
        state = P.with_cue(state, call["cue_place"])
    cfg = dataclasses.replace(P.DEFAULT,
                              sigma_phi=P.DEFAULT.sigma_phi * noise_scale,
                              sigma_v=P.DEFAULT.sigma_v * noise_scale,
                              sigma_ab=P.DEFAULT.sigma_ab * noise_scale)
    rng = random.Random(seed)
    jobs = []
    # Antithetic pairs (+z/-z) reduce Monte Carlo noise while preserving the
    # same marginal Gaussian execution model. rollouts is rounded up to even.
    for _ in range((rollouts + 1) // 2):
        zs = [rng.gauss(0.0, 1.0) for _ in range(4)]
        for sign in (1.0, -1.0):
            stroke = noisy_z(call["stroke"], [sign * z for z in zs], cfg)
            jobs.append((state, stroke))
    # Physics simulation dominates scoring cost. Batch it through policy's
    # worker pool when POOL_WORKERS > 1; pmap preserves job order, so the
    # paired antithetic noise sequence is unchanged.
    os.environ["POOL_WORKERS"] = BENCH_POOL_WORKERS
    results = P.pmap(P.task_simulate, jobs)
    rows = [summarize_outcome(state, ctx, call, res) for res in results]
    nominal_res = P.summarize(P.simulate(state, call["stroke"]), state)
    nominal = summarize_outcome(state, ctx, call, nominal_res)["value"]
    n = max(1, len(rows))
    mean_value = sum(r["value"] for r in rows) / n
    cont_vals = [r["value"] for r in rows if r["continuation"]]
    stop_vals = [r["value"] for r in rows if not r["continuation"]]
    out = {
        "invalid": invalid,
        "call_kind": call.get("kind"),
        "target": target_key(call),
        "value": mean_value,
        "mean_value": mean_value,
        "nominal_value": nominal,
        "fragility": nominal - mean_value,
        "continuation_rate": sum(r["continuation"] for r in rows) / n,
        "called_pot_rate": sum(r["made"] for r in rows) / n,
        "value_if_continue": mean_present(cont_vals),
        "value_if_not_continue": mean_present(stop_vals),
        "foul_rate": sum(r["foul"] for r in rows) / n,
        "loss_rate": sum(r["loss"] for r in rows) / n,
        "next_odds_continue": mean_present([r["next_odds"] for r in rows]),
        "opp_odds_after_turnover": mean_present([r["opp_odds"] for r in rows]),
        "result_counts": dict(C.Counter(r["result"] for r in rows)),
    }
    return out


def position_features(turn: dict) -> dict:
    state = E.to_state(turn)
    me = E.GROUPS[turn.get("my_group")]
    if turn["phase"] == "shoot":
        c = P.cue_xy(state)
    else:
        # Estimate the placement a simple player would choose; the stale cue
        # coordinate in a pocketed-cue state is meaningless.
        try:
            c = baseline.place_cue(state, me, kitchen=turn["phase"] == "ball_in_hand_kitchen")
            state = P.with_cue(state, c)
        except Exception:
            c = P.cue_xy(state)
    probs = [P.shot_prob(state, c, b, pk) for b in turn["legal_targets"] for pk in P.POCKETS]
    banks = [P.bank_prob(state, c, b, pk) for b in turn["legal_targets"] for pk in P.POCKETS]
    deep = P.deep_lanes(state, set(turn["legal_targets"]))
    routes = C.Counter(ln["route"] for ln in deep)
    balls = turn["balls_left"]
    return {"easiest_direct_pot": max(probs, default=0.0),
            "easiest_bank_pot": max(banks, default=0.0),
            "deep_lanes": len(deep), "bank_lanes": routes.get("bank", 0),
            "kick_lanes": routes.get("kick", 0), "combo_lanes": routes.get("combo", 0),
            "my_balls": balls["me"], "opp_balls": balls["opp"],
            "total_balls": len(P.live(state)), "ball_diff": balls["me"] - balls["opp"]}


def position_bin(pos: dict) -> tuple:
    f = pos["features"]
    phase = pos["turn"]["phase"]
    stage = "early" if f["total_balls"] >= 10 else "mid" if f["total_balls"] >= 5 else "late"
    ease = "hard" if f["easiest_direct_pot"] < 0.35 else "medium" if f["easiest_direct_pot"] < 0.7 else "easy"
    pressure = "behind" if f["ball_diff"] >= 2 else "ahead" if f["ball_diff"] <= -2 else "even"
    return phase, stage, ease, pressure


def choose_diverse(rows: list[dict], n: int) -> list[dict]:
    """Cover difficulty/stage/score bins, with a soft per-game quota."""
    if n <= 0:
        return []
    buckets = C.defaultdict(list)
    for p in rows:
        buckets[p["bin"]].append(p)
    nseeds = len({p["seed"] for p in rows}) or 1
    quota = max(1, math.ceil(n / nseeds))
    chosen, used, seed_count = [], set(), C.Counter()
    keys = sorted(buckets)
    for enforce_quota in (True, False):
        for depth in range(max((len(v) for v in buckets.values()), default=0)):
            for k in keys:
                if depth >= len(buckets[k]):
                    continue
                p = buckets[k][depth]
                if p["position_id"] in used:
                    continue
                if enforce_quota and seed_count[p["seed"]] >= quota:
                    continue
                chosen.append(p)
                used.add(p["position_id"])
                seed_count[p["seed"]] += 1
                if len(chosen) >= n:
                    return chosen
    return chosen


def position_slices(pos: dict) -> list[str]:
    """All benchmark slices a position can satisfy; slices may overlap."""
    f = pos["features"]
    turn = pos["turn"]
    if turn["phase"] != "shoot":
        return ["ball_in_hand"]
    hard = f["easiest_direct_pot"] < 0.35
    deep = f["deep_lanes"] > 0 and (f["easiest_bank_pot"] > 0.20
                                    or f["kick_lanes"] or f["combo_lanes"])
    out = []
    if turn["legal_targets"] == ["8"] or f["total_balls"] <= 5:
        out.append("endgame")
    if hard:
        out.append("hard_safety")
    if deep and (hard or f["easiest_direct_pot"] < 0.85):
        out.append("bank_kick")
    if not hard:
        out.append("open_shape")
    return out or ["open_shape"]


def target_category(pos: dict) -> str:
    """Primary display/ordering slice for a position."""
    slices = position_slices(pos)
    for cat in ("ball_in_hand", "endgame", "hard_safety", "bank_kick", "open_shape"):
        if cat in slices:
            return cat
    return "open_shape"


def category_targets(n: int) -> dict:
    """Approximate slice counts for an n-position suite."""
    if n <= 0:
        return {}
    if n == 1:
        return {"ball_in_hand": 1}
    counts = {"ball_in_hand": round(0.25 * n),
              "hard_safety": round(0.25 * n),
              "endgame": round(0.20 * n),
              "bank_kick": round(0.15 * n)}
    counts["open_shape"] = max(0, n - sum(counts.values()))
    while sum(counts.values()) > n:
        k = max((k for k in counts if k != "open_shape" and counts[k] > 0),
                key=lambda x: counts[x], default=None)
        if k is None:
            counts["open_shape"] -= 1
        else:
            counts[k] -= 1
    while sum(counts.values()) < n:
        counts["open_shape"] += 1
    return {k: v for k, v in counts.items() if v}


def select_positions(rows: list[dict], n: int) -> list[dict]:
    """Mine a targeted slice mix, with diversity inside each slice."""
    for p in rows:
        p["features"] = position_features(p["turn"])
        p["bin"] = position_bin(p)
        p["category"] = target_category(p)
    targets = category_targets(n)
    chosen, used = [], set()
    # Positions can satisfy several slices (e.g. a hard endgame bank). Credit
    # those overlaps instead of filling the suite with redundant primaries.
    for cat in ("ball_in_hand", "hard_safety", "bank_kick", "endgame", "open_shape"):
        want = targets.get(cat, 0)
        have = sum(cat in position_slices(p) for p in chosen)
        candidates = [p for p in rows if cat in position_slices(p)
                      and p["position_id"] not in used]
        for p in choose_diverse(candidates, max(0, want - have)):
            if p["position_id"] not in used:
                chosen.append(p)
                used.add(p["position_id"])
    # Natural ball-in-hand decisions are scarce; synthesize the remaining
    # placement quota from real object-ball layouts before generic backfill.
    want_bih = targets.get("ball_in_hand", 0)
    have_bih = sum(p["category"] == "ball_in_hand" for p in chosen)
    if have_bih < want_bih:
        donors = [p for p in rows if p["turn"]["phase"] == "shoot" and p["position_id"] not in used]
        donors += [p for p in chosen if p["turn"]["phase"] == "shoot"]
        for donor in donors:
            if have_bih >= want_bih or len(chosen) >= n:
                break
            q = synthesize_bih(donor)
            if q["position_id"] not in used:
                q["category"] = "ball_in_hand"
                chosen.append(q)
                used.add(q["position_id"])
                have_bih += 1
    if len(chosen) < n:
        rest = [p for p in rows if p["position_id"] not in used
                and (have_bih < want_bih or p["turn"]["phase"] == "shoot")]
        if not rest:
            rest = [p for p in rows if p["position_id"] not in used]
        for p in choose_diverse(rest, n - len(chosen)):
            chosen.append(p)
            used.add(p["position_id"])
    # Round-robin slices so one diagnostic family is not clustered at the front.
    queues = C.defaultdict(list)
    for p in chosen[:n]:
        queues[p["category"]].append(p)
    order = ["open_shape", "hard_safety", "endgame", "bank_kick", "ball_in_hand"]
    out = []
    while len(out) < len(chosen[:n]):
        for cat in order:
            if queues[cat] and len(out) < len(chosen[:n]):
                out.append(queues[cat].pop(0))
    return out


def synthesize_bih(pos: dict) -> dict:
    """Reuse a real object-ball layout as a ball-in-hand decision.

    Once the cue is in hand its prior location is irrelevant, so pocketing the
    cue in a real layout yields a valid placement/decision position.
    """
    q = copy.deepcopy(pos)
    q["position_id"] += "-bih"
    q["synthetic_bih_from"] = pos["position_id"]
    q["turn"]["phase"] = "ball_in_hand"
    q["turn"]["balls"]["cue"]["pocketed"] = True
    q["turn"]["balls"]["cue"]["x"] = -P.BALL_R
    q["turn"]["balls"]["cue"]["y"] = -P.BALL_R
    q["features"] = position_features(q["turn"])
    q["bin"] = position_bin(q)
    return q


def _bench_worker_init():
    """Outer benchmark workers must not create nested policy worker pools."""
    global BENCH_POOL_WORKERS
    os.environ["POOL_WORKERS"] = "1"
    BENCH_POOL_WORKERS = "1"


def parallel_map(fn, jobs: list, workers: int) -> list:
    """Ordered process map for independent benchmark units."""
    if workers <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, initializer=_bench_worker_init) as pool:
        return pool.map(fn, jobs, chunksize=1)


def _harvest_game_task(job):
    game_i, seed, per_game = job
    env = PoolEnv(opponent="greedy", agent_seat="A" if game_i % 2 == 0 else "B")
    obs = env.reset(seed)
    while obs is not None:
        obs, _, done, _ = env.step(greedy_policy(obs))
    rows = [h for h in env.history if h["turn"]["phase"] != "break"]
    if not rows:
        return []
    indexes = sorted({round(i * (len(rows) - 1) / max(1, per_game - 1)) for i in range(per_game)})
    return [{"position_id": f"s{seed}-shot{rows[int(i)]['shot_no']}", "seed": seed,
             "shot_no": rows[int(i)]["shot_no"], "turn": rows[int(i)]["turn"],
             "harvest_action": rows[int(i)]["action"], "harvest_kind": rows[int(i)]["kind"]}
            for i in indexes]


def _evaluate_position_task(job):
    pos, specs, rollouts, seed = job
    t0 = time.time()
    out = evaluate_position(pos, specs, rollouts, seed)
    out["eval_seconds"] = time.time() - t0
    return out


def harvest_positions(seeds: list[int], per_game: int = 4) -> list[dict]:
    """Record non-break turns from deterministic greedy-vs-greedy games."""
    jobs = [(game_i, seed, per_game) for game_i, seed in enumerate(seeds)]
    nested = parallel_map(_harvest_game_task, jobs, HARVEST_WORKERS)
    return [p for rows in nested for p in rows]


def dedupe_wires(wires: list[dict]) -> list[dict]:
    seen, out = set(), []
    for w in wires:
        k = wire_key(w)
        if k not in seen:
            seen.add(k)
            out.append(w)
    return out


def lane_scan_wires(st0: dict, legal, covered_pairs: set[tuple] | None = None,
                    audit_deep: bool | None = None) -> list[dict]:
    """Fixed procedural lane audit: verify target/pocket lanes Poolspike missed.

    This deliberately does not use any evaluated agent's action. Direct lanes use
    policy's robust solver; deep lanes use the lite scan to keep offline oracle
    construction bounded. Verified seeds are centered in their aim basin and
    returned as neutral-pace/zero-spin candidates.
    """
    covered_pairs = covered_pairs or set()
    tg = set(legal)
    lanes = []
    for ln in P.direct_lanes(st0, tg):
        if (ln["ball"], ln["pocket"]) not in covered_pairs:
            lanes.append(ln)
    # Banks/kicks/combos are expensive to audit. Always scan direct lanes; scan
    # deep lanes only for positions intended to test them or without a strong
    # direct pot. This keeps oracle construction bounded without omitting the
    # very alternatives a bank/kick diagnostic is meant to measure.
    cxy = P.cue_xy(st0)
    best_direct = max((P.shot_prob(st0, cxy, b, pk) for b in tg for pk in P.POCKETS),
                      default=0.0)
    if audit_deep is None:
        audit_deep = best_direct < 0.5
    if audit_deep:
        for ln in P.deep_lanes(st0, tg):
            if (ln["ball"], ln["pocket"]) not in covered_pairs:
                lanes.append({**ln, "lite": True})
    if not lanes:
        return []
    seeds = P.pmap(P._task_seed, [(st0, ln) for ln in lanes])
    wires = []
    for seed in seeds:
        if seed is None:
            continue
        stroke = (seed["phi"] % 360.0, float(seed["seed_v"]), 0.0, 0.0)
        bas = P._task_basin((st0, {"ball": seed["ball"], "pocket": seed["pocket"],
                                   "first": seed["first"], "stroke": stroke}))
        if bas is not None:
            lo, hi, _ = bas
            stroke = ((stroke[0] + (lo + hi) / 2) % 360.0, *stroke[1:])
        call = {"kind": "pot", "ball": seed["ball"], "pocket": seed["pocket"],
                "first": seed["first"], "route": seed["route"], "stroke": stroke}
        wires.append(call_to_wire(call))
    return dedupe_wires(wires)


def poolspike_decision(turn: dict):
    """Run ShotNet5 once, returning its action and the sampled option objects.

    This is ShotNet5.act with the options retained, so reference construction
    does not repeat the most expensive part of the evaluation.
    """
    opts, st0, me, ctx = PP.options(turn)
    evcall = None
    if not opts:
        try:
            if turn["phase"] == "shoot":
                evcall = P.choose(st0, ctx, P.LITE, turn.get("shot_no", 0))
            else:
                evcall = P.choose_bih(st0, ctx, P.LITE, turn.get("shot_no", 0),
                                      kitchen=turn["phase"] == "ball_in_hand_kitchen")
            return call_to_wire(evcall), opts, st0, me, ctx, evcall
        except Exception:
            return baseline.action(st0, turn["phase"], me), opts, st0, me, ctx, None
    for o in opts:
        o.sample(PP.NOISY0)
    s = _JUDGE.score(np.array([o.vector() for o in opts]))
    keep = [opts[i] for i in np.argsort(-s)[:PP.TOP]]
    for o in keep:
        o.refine()
        o.sample(PP.NOISY0 + PP.NOISY1)
    X = np.array([o.vector() for o in keep])
    scores = _JUDGE.score(X)
    chosen = keep[int(np.argmax(scores))]
    return chosen.wire, opts, st0, me, ctx, evcall


def opt_score(o) -> dict:
    """Approximate action score from Poolspike's already-collected samples."""
    v = o.vector()
    meanv = float(v[PP.F["value_mean"]])
    try:
        nominal_res = P.summarize(P.simulate(o.st, o.stroke), o.st)
        nominal = float(PP.outcome_value(o.st, o.ctx, o.call, nominal_res)[0])
    except Exception:  # noqa: BLE001
        nominal = float(o.base[PP.F["value_nominal"]])
    return {"invalid": None, "call_kind": o.call.get("kind"), "target": target_key(o.call),
            "value": meanv, "mean_value": meanv, "nominal_value": nominal,
            "fragility": nominal - meanv,
            "continuation_rate": float(v[PP.F["noisy_make"]]),
            "called_pot_rate": float(v[PP.F["noisy_make"]]),
            "value_if_continue": float(v[PP.F["value_make"]]),
            "value_if_not_continue": float(v[PP.F["value_miss"]]),
            "foul_rate": float(v[PP.F["foul_risk"]]),
            "loss_rate": float(v[PP.F["loss_risk"]]),
            "next_odds_continue": float(v[PP.F["noisy_next"]]),
            "opp_odds_after_turnover": float(v[PP.F["opp_after_miss"]]),
            "result_counts": {}, "sample_count": int(o.n), "approximate": True}


def execution_probe_wires(turn: dict, rows: list[dict], max_targets: int = 4) -> list[dict]:
    """Locally probe pace/spin/aim variants around verified reference pot lanes.

    Finite lane generation otherwise conflates target holes with execution holes:
    a reference can contain the right ball/pocket but only a pace or spin that
    leaves badly. This fixed local grid is procedural and agent-independent. It
    is deliberately nominal-first: many probes are tried once, then only the
    best few verified variants per target enter the noisy reference portfolio.
    """
    base_state = E.to_state(turn)
    ctx = ctx_for(turn)
    by_target = {}
    for row in rows:
        target = row["score"].get("target")
        wire = row["wire"]
        if not target or not wire.get("call"):
            continue
        cue = wire.get("cue") or {}
        key = (target, round(cue.get("x", 0.0), 3), round(cue.get("y", 0.0), 3))
        if key not in by_target or row["score"]["mean_value"] > by_target[key]["score"]["mean_value"]:
            by_target[key] = row
    sources = sorted(by_target.values(), key=lambda r: -r["score"]["mean_value"])[:max_targets]
    tails = ((1.4, 0.0, -0.4), (1.4, 0.0, 0.0), (1.4, 0.0, 0.4),
             (1.8, 0.0, 0.0), (1.8, 0.0, 0.4),
             (2.4, 0.0, -0.4), (2.4, 0.0, 0.0), (2.4, 0.0, 0.4),
             (2.4, -0.3, 0.0), (2.4, 0.3, 0.0),
             (3.3, 0.0, 0.35))
    offsets = (0.0, 0.4, -0.4)
    jobs, metas = [], []
    for si, row in enumerate(sources):
        wire = row["wire"]
        try:
            call0 = parse_wire(turn, wire)
        except engine.InvalidAction:
            continue
        state0 = P.with_cue(base_state, call0["cue_place"]) if call0.get("cue_place") else base_state
        phi0 = float(wire["stroke"]["phi"])
        for tail in tails:
            for off in offsets:
                stroke = ((phi0 + off) % 360.0, *tail)
                probe = copy.deepcopy(wire)
                probe["stroke"].update(phi=stroke[0], speed=stroke[1], side=stroke[2], vertical=stroke[3])
                jobs.append((state0, stroke))
                metas.append((si, tail, probe, state0, call0, stroke))
    if not jobs:
        return []
    results = P.pmap(P.task_simulate, jobs)
    best = {}
    for (si, tail, probe, state0, call0, stroke), res in zip(metas, results):
        out = summarize_outcome(state0, ctx, {**call0, "stroke": stroke}, res)
        if not (out["made"] and out["continuation"]):
            continue
        # Nominal value is only a probe ranking signal. Noise robustness is
        # measured later on the common reference scan stream.
        k = (si, tail)
        if k not in best or out["value"] > best[k][0]:
            best[k] = (out["value"], probe)
    grouped = C.defaultdict(list)
    for (si, tail), (value, probe) in best.items():
        grouped[si].append((value, tail, probe))
    wires = []
    for si, variants in grouped.items():
        variants.sort(key=lambda x: -x[0])
        wires += [copy.deepcopy(p) for _, _, p in variants[:3]]
    return dedupe_wires(wires)


def bih_audit_wires(turn: dict, max_spots: int = 8) -> list[dict]:
    """Broader fixed ball-in-hand placement audit than Poolspike's SPOTS cap.

    Poolspike keeps only five ranked placements because it is a bounded player;
    placement caps are therefore target-coverage holes rather than physical
    impossibilities. The offline oracle repeats the same public geometry with a
    slightly wider cap and verifies each proposed placement through the semantic
    direct-lane compiler. This is fixed and procedural, not agent-derived.
    """
    if turn["phase"] == "shoot":
        return []
    import semantic as SEM

    st0 = E.to_state(turn)
    legal = turn["legal_targets"]
    kitchen = turn["phase"] == "ball_in_hand_kitchen"
    places = []
    for b in legal:
        ball = st0["balls"].get(b)
        if not ball or ball.get("pocketed"):
            continue
        for pk, hole in P.POCKETS.items():
            if not P.pocket_lane_open(st0, b, pk):
                continue
            d = math.dist((ball["x"], ball["y"]), hole) or 1e-6
            ux, uy = (hole[0] - ball["x"]) / d, (hole[1] - ball["y"]) / d
            ghost = (ball["x"] - ux * 2 * P.BALL_R, ball["y"] - uy * 2 * P.BALL_R)
            for dist in (0.10, 0.22, 0.40):
                for ang in (0, 20, -20, 40, -40):
                    th = math.radians(ang)
                    dx = -ux * math.cos(th) + uy * math.sin(th)
                    dy = -uy * math.cos(th) - ux * math.sin(th)
                    cue = (ghost[0] + dx * dist, ghost[1] + dy * dist)
                    if not P.placement_ok(st0, cue, kitchen):
                        continue
                    q = P.shot_prob(P.with_cue(st0, cue), cue, b, pk)
                    if q > 0.3:
                        places.append((q, b, pk, cue))
    places.sort(key=lambda x: -x[0])
    chosen, counts = [], {}
    for q, b, pk, cue in places:
        pair = (b, pk)
        if counts.get(pair, 0) >= 2:
            continue
        counts[pair] = counts.get(pair, 0) + 1
        chosen.append((b, pk, cue))
        if len(chosen) >= max_spots:
            break
    wires = []
    for b, pk, cue in chosen:
        action = {"type": "pot", "ball": b, "pocket": pk, "route": "direct",
                  "pace": "medium", "side": 0.0, "vertical": 0.0,
                  "cue": {"x": cue[0], "y": cue[1]}}
        try:
            wires.append(SEM.compile_action(turn, action))
        except SEM.SemanticError:
            pass
    return dedupe_wires(wires)


def oracle_ev_config() -> P.Config:
    """Bounded but deliberately stronger-than-lite fixed EV search for references.

    The oracle is offline, so it uses the full pace/spin execution grid and more
    finalist lanes than the realtime lite agent. It remains capped rather than
    the unbounded default search.
    """
    return dataclasses.replace(P.LITE, safeties=True, shortlist=8, finalists=6,
                               max_lanes=10, exec_grid="full")


def reference_actions(turn: dict, rollouts: int, seed: int, audit_deep: bool | None = None) -> dict:
    """Build the fixed reference portfolio without using evaluated-agent actions."""
    os.environ["POOL_WORKERS"] = BENCH_POOL_WORKERS
    PP.VNET = _JUDGE.vnet
    poolspike_wire, opts, st0, me, ctx, fallback_call = poolspike_decision(turn)
    rows = []
    seen = set()
    for o in opts:
        k = wire_key(o.wire)
        if k in seen:
            continue
        seen.add(k)
        rows.append({"wire": clean_wire(o.wire), "score": opt_score(o),
                     "from_poolspike_action": wire_key(o.wire) == wire_key(poolspike_wire)})

    # Independent procedural audit of target/pocket lanes Poolspike's learned
    # portfolio did not cover. This fills geometric-prior holes (thin but real
    # direct lanes, banks/kicks) without leaking any evaluated agent's choice.
    covered = {(str(o.call.get("ball")), o.call.get("pocket")) for o in opts
               if o.call.get("kind") == "pot"}
    scan_rollouts = max(8, rollouts // 2)
    scan_wires = (lane_scan_wires(st0, turn["legal_targets"], covered, audit_deep)
                  if turn["phase"] == "shoot" else [])
    for wire in scan_wires:
        k = wire_key(wire)
        if k in seen:
            continue
        seen.add(k)
        rows.append({"wire": clean_wire(wire), "score": score_wire(turn, wire, scan_rollouts, seed),
                     "from_poolspike_action": wire_key(wire) == wire_key(poolspike_wire)})

    # Safety-aware EV proposals make the reference set partly independent of
    # Poolspike's lane generator. Ball-in-hand gets one fixed independent
    # placement search because placement quality is the point of that slice.
    evwires = []
    if turn["phase"] != "shoot":
        try:
            # Placement quality is the point of ball-in-hand positions, so include
            # one fixed independent placement search rather than relying only on
            # Poolspike's generated placement portfolio.
            fixed_ev = oracle_ev_config()
            evcall = P.choose_bih(st0, ctx, fixed_ev, seed=seed,
                                  kitchen=turn["phase"] == "ball_in_hand_kitchen")
            if evcall is not None:
                evwires.append(call_to_wire(evcall))
            evwires += bih_audit_wires(turn)
        except Exception:
            pass
        if fallback_call is not None:
            evwires.append(call_to_wire(fallback_call))
            evwires += [call_to_wire(c) for c in fallback_call.get("candidates", [])]
    elif turn["phase"] == "shoot":
        try:
            fixed_ev = oracle_ev_config()
            evcall = P.choose(st0, ctx, fixed_ev, seed=seed, keep=6, variant_keep=10)
            evwires.append(call_to_wire(evcall))
            evwires += [call_to_wire(c) for c in evcall.get("candidates", [])]
            evwires += [call_to_wire(c) for c in evcall.get("execution_candidates", [])]
        except Exception:
            pass
    if poolspike_wire is not None:
        evwires.append(poolspike_wire)
    for wire in dedupe_wires(evwires):
        k = wire_key(wire)
        if k in seen:
            continue
        seen.add(k)
        rows.append({"wire": clean_wire(wire), "score": score_wire(turn, wire, scan_rollouts, seed),
                     "from_poolspike_action": wire_key(wire) == wire_key(poolspike_wire)})
    for wire in execution_probe_wires(turn, rows):
        k = wire_key(wire)
        if k in seen:
            continue
        seen.add(k)
        rows.append({"wire": clean_wire(wire), "score": score_wire(turn, wire, scan_rollouts, seed),
                     "from_poolspike_action": wire_key(wire) == wire_key(poolspike_wire)})
    valid = [r for r in rows if not r["score"].get("invalid")]
    if not valid:
        raise RuntimeError("no valid reference actions")
    nominal_best = max(valid, key=lambda r: r["score"]["nominal_value"])
    make_best = max(valid, key=lambda r: (r["score"]["continuation_rate"], r["score"]["mean_value"]))
    prelim_targets = {}
    for r in valid:
        t = r["score"].get("target")
        if t and (t not in prelim_targets or r["score"]["mean_value"] > prelim_targets[t]["score"]["mean_value"]):
            prelim_targets[t] = r
    ranked = sorted(valid, key=lambda r: -r["score"]["mean_value"])
    preselect = []
    seen_pre = set()
    for r in (ranked[:8] + [nominal_best, make_best] + list(prelim_targets.values())
              + [r for r in valid if r.get("from_poolspike_action")]):
        k = wire_key(r["wire"])
        if k not in seen_pre:
            seen_pre.add(k)
            preselect.append(r)
    # Candidate selection and headline evaluation use separate independent
    # noise streams. Reusing the selection stream for the reported value would
    # create a winner's-curse bias because the reference is itself a maximum.
    select_seed = seed + 900001
    eval_seed = seed + 970003

    def rescore(rows_in, noise_seed, n_rollouts=None):
        cache, out = {}, []
        for row in rows_in:
            k = wire_key(row["wire"])
            if k not in cache:
                cache[k] = score_wire(turn, row["wire"], n_rollouts or rollouts, noise_seed)
            q = dict(row)
            q["score"] = cache[k]
            out.append(q)
        return out

    # Exact-score a broad shortlist on the selection stream: the top
    # approximate actions, every target leader, and the fixed Poolspike action.
    # This covers plausible oracle contenders without paying full simulation
    # cost for every speed/spin variant in the generated portfolio. The
    # headline values below still use a separate full evaluation stream, so
    # selection noise does not directly inflate the reported reference.
    # Selection noise was empirically the largest oracle-construction failure:
    # correct portfolio actions sometimes lost at rollout/3 and never reached
    # the final independent stream. Selection is offline, so use full fidelity.
    select_rollouts = rollouts
    select_rows = rescore(preselect, select_seed, select_rollouts)
    best_select = max(select_rows, key=lambda r: r["score"]["mean_value"])
    eval_make_select = max(select_rows, key=lambda r: (r["score"]["continuation_rate"], r["score"]["mean_value"]))
    nominal_sel = nominal_best
    by_target_sel = {}
    for r in select_rows:
        t = r["score"].get("target")
        if t and (t not in by_target_sel or r["score"]["mean_value"] > by_target_sel[t]["score"]["mean_value"]):
            by_target_sel[t] = r

    final_rows = rescore([best_select, nominal_sel, eval_make_select] + list(by_target_sel.values()), eval_seed)
    final_by_key = {wire_key(r["wire"]): r for r in final_rows}
    best_eval = final_by_key[wire_key(best_select["wire"])]
    nominal_eval = final_by_key[wire_key(nominal_sel["wire"])]
    make_eval = final_by_key[wire_key(eval_make_select["wire"])]
    by_target_eval = {t: final_by_key[wire_key(r["wire"])] for t, r in by_target_sel.items()}
    tags = []
    if wire_key(best_eval["wire"]) != wire_key(nominal_eval["wire"]):
        tags.append("nominal_noisy_diverge")
    if wire_key(best_eval["wire"]) != wire_key(make_eval["wire"]):
        tags.append("make_value_tradeoff")
    if best_eval["score"]["fragility"] > 0.08:
        tags.append("fragile_reference")
    return {"n_candidates": len(valid), "best": best_eval, "nominal_best": nominal_eval,
            "make_best": make_eval, "by_target": by_target_eval, "rows": rows, "tags": tags,
            "select_seed": select_seed, "eval_seed": eval_seed, "poolspike_action": clean_wire(poolspike_wire)}


def evaluate_position(pos: dict, agents: list[str], rollouts: int, seed: int) -> dict:
    turn = pos["turn"]
    # The reference is constructed before and independently of every evaluated
    # action. Agents may share algorithms with oracle components, but their
    # concrete actions cannot alter the reference and make regret circular.
    pos_slices = position_slices(pos)
    audit_deep = ("bank_kick" in pos_slices
                  or pos.get("features", {}).get("easiest_direct_pot", 0.0) < 0.5)
    ref = reference_actions(turn, rollouts, seed + 1000, audit_deep=audit_deep)
    precomputed, errors = {}, {}
    for spec in agents:
        if spec in ("poolspike", "r19"):
            continue
        try:
            agent = reference_agents.make(spec, pos["seed"], "A", role="a")
            precomputed[spec] = agent(copy.deepcopy(turn))
            errors[spec] = None
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"agent {spec!r} failed on {pos['position_id']}") from e
    rows = []
    for spec in agents:
        if spec in ("poolspike", "r19"):
            wire = copy.deepcopy(ref["poolspike_action"])
            agent_error = None
        else:
            wire = precomputed[spec]
            agent_error = errors[spec]
        sc = score_wire(turn, wire, rollouts, ref["eval_seed"])
        bestv = ref["best"]["score"]["mean_value"]
        gap = bestv - sc["mean_value"]
        target = sc.get("target")
        target_bestv = None
        selection_gap = None
        execution_gap = None
        target_covered = False
        if target:
            targ = ref["by_target"].get(target)
            if targ:
                target_bestv = targ["score"]["mean_value"]
                selection_gap = bestv - target_bestv
                execution_gap = target_bestv - sc["mean_value"]
                target_covered = True
        ref_target = ref["best"]["score"].get("target")
        rows.append({"agent": spec, "action": clean_wire(wire), "agent_error": agent_error,
                     "score": sc, "reference_gap": gap,
                     "selection_gap": selection_gap, "execution_gap": execution_gap,
                     "target_covered": target_covered,
                     "target_best_value": target_bestv,
                     # None==None would make every safety "agree" regardless of
                     # the chosen safety. Agreement is specifically pot-target
                     # agreement; kind agreement is reported separately.
                     "agrees_with_reference_target": target is not None and target == ref_target,
                     "same_action_kind_as_reference": (target is None) == (ref_target is None)})
    return {"position_id": pos["position_id"], "seed": pos["seed"], "shot_no": pos["shot_no"],
            "turn": turn,
            "reference": {k: ref[k] for k in ("n_candidates", "best", "nominal_best", "make_best",
                                              "by_target", "rows", "tags", "select_seed", "eval_seed")},
            "agents": rows}


def aggregate(rows: list[dict]) -> dict:
    by = C.defaultdict(list)
    for r in rows:
        for a in r["agents"]:
            by[a["agent"]].append((r, a))
    out = {}
    for spec, xs in by.items():
        def vals(key, missing_none=True):
            return [a[key] for _, a in xs if a.get(key) is not None]
        scs = [a["score"] for _, a in xs]
        out[spec] = {
            "positions": len(xs),
            "mean_value": stats.mean(a["score"]["mean_value"] for _, a in xs),
            "mean_reference_gap": stats.mean(a["reference_gap"] for _, a in xs),
            "median_reference_gap": stats.median(a["reference_gap"] for _, a in xs),
            "mean_selection_gap": stats.mean(vals("selection_gap")) if vals("selection_gap") else None,
            "mean_execution_gap": stats.mean(vals("execution_gap")) if vals("execution_gap") else None,
            "target_coverage": (sum(a["target_covered"] for _, a in xs) /
                                max(1, sum(a["score"].get("target") is not None for _, a in xs))),
            "reference_decision_agreement": stats.mean(a["agrees_with_reference_target"] for _, a in xs),
            "reference_kind_agreement": stats.mean(a.get("same_action_kind_as_reference", False) for _, a in xs),
            "reference_target_agreement": (sum(a["agrees_with_reference_target"] and a["score"].get("target") is not None
                                               for _, a in xs) /
                                           max(1, sum(a["score"].get("target") is not None for _, a in xs))),
            "continuation_rate": stats.mean(s["continuation_rate"] for s in scs),
            "value_if_continue": mean_present([s.get("value_if_continue") for s in scs]),
            "foul_rate": stats.mean(s["foul_rate"] for s in scs),
            "loss_rate": stats.mean(s["loss_rate"] for s in scs),
            "fragility": stats.mean(s["fragility"] for s in scs),
            "agent_errors": sum(a["agent_error"] is not None for _, a in xs),
            "gap_se": (stats.stdev(a["reference_gap"] for _, a in xs) / math.sqrt(len(xs))
                       if len(xs) > 1 else 0.0),
        }
    return out


def _perturbation_position_task(job):
    i, r, rollouts = job
    variants = {
        "aim+0.5deg": lambda w: w["stroke"].__setitem__("phi", (w["stroke"]["phi"] + 0.5) % 360),
        "aim-0.5deg": lambda w: w["stroke"].__setitem__("phi", (w["stroke"]["phi"] - 0.5) % 360),
        "speed+20%": lambda w: w["stroke"].__setitem__("speed", min(6.0, w["stroke"]["speed"] * 1.2)),
        "speed-20%": lambda w: w["stroke"].__setitem__("speed", max(0.3, w["stroke"]["speed"] * 0.8)),
        "no-vertical": lambda w: w["stroke"].__setitem__("vertical", 0.0),
    }
    w0 = r["reference"]["best"]["wire"]
    seed = 810000 + i * 997
    base = score_wire(r["turn"], w0, rollouts, seed)["mean_value"]
    repeat = score_wire(r["turn"], w0, rollouts, seed + 123457)["mean_value"]
    row = {"position_id": r["position_id"], "base": base, "repeat": repeat, "variants": {}}
    deltas = {}
    for name, fn in variants.items():
        w = copy.deepcopy(w0)
        fn(w)
        v = score_wire(r["turn"], w, rollouts, seed)["mean_value"]
        deltas[name] = v - base
        row["variants"][name] = v - base
    return row, deltas, abs(repeat - base)


def _noise_position_task(job):
    i, r, rollouts, scales = job
    seed = 920000 + i * 991
    row = {"position_id": r["position_id"], "agents": C.defaultdict(dict)}
    vals = []
    for a in r["agents"]:
        for scale in scales:
            sc = score_wire(r["turn"], a["action"], rollouts, seed, noise_scale=scale)
            vals.append((a["agent"], scale, sc["mean_value"]))
            row["agents"][a["agent"]][str(scale)] = sc["mean_value"]
    row["agents"] = dict(row["agents"])
    return row, vals


def _semantic_position_task(job):
    i, r, check_rollouts = job
    import semantic as SA

    w0 = r["reference"]["best"]["wire"]
    seed = 730000 + i * 991
    row = {"position_id": r["position_id"], "target": w0["call"]}
    try:
        # Reconstruct route intent when the nominal shot unambiguously shows a
        # bank/kick/combo. That tests exact-aim compilation rather than conflating
        # it with route=any lane-choice policy. Fall back to route=any when the
        # route inference is physically ambiguous or over-constrained.
        meta = SA.infer_wire_route(r["turn"], w0)
        route_fallback = False
        try:
            sem = SA.semantic_from_wire(w0, **meta)
            compiled = SA.compile_action(r["turn"], sem)
        except SA.SemanticError:
            route_fallback = True
            sem = SA.semantic_from_wire(w0, route="any")
            compiled = SA.compile_action(r["turn"], sem)
        base = score_wire(r["turn"], w0, check_rollouts, seed)["mean_value"]
        comp = score_wire(r["turn"], compiled, check_rollouts, seed)["mean_value"]
        row.update(valid=True, base_value=base, compiled_value=comp,
                   value_delta=comp - base, inferred_route=meta,
                   route_fallback=route_fallback,
                   phi_delta=abs((compiled["stroke"]["phi"] - w0["stroke"]["phi"] + 180) % 360 - 180))
    except Exception as e:  # noqa: BLE001 - validation report, not control flow
        row.update(valid=False, error=str(e))
    return row


def perturbation_check(rows: list[dict], rollouts: int, workers: int = 1) -> dict:
    """Sensitivity controls: small degradations of the reference action should
    lower paired value, and independent noise streams should be stable."""
    jobs = [(i, r, rollouts) for i, r in enumerate(rows)]
    results = parallel_map(_perturbation_position_task, jobs, workers)
    details = [x[0] for x in results]
    repeat_diffs = [x[2] for x in results]
    names = list(results[0][1]) if results else []
    deltas = {k: [x[1][k] for x in results] for k in names}
    return {"mean_repeat_abs_diff": stats.mean(repeat_diffs),
            "max_repeat_abs_diff": max(repeat_diffs),
            "variant_mean_delta": {k: stats.mean(x) for k, x in deltas.items()},
            "variant_median_delta": {k: stats.median(x) for k, x in deltas.items()},
            "details": details}

def validation_subset(rows: list[dict], limit: int = 6) -> list[dict]:
    """Evenly spaced subset for expensive controlled-validation simulations."""
    if len(rows) <= limit:
        return rows
    step = (len(rows) - 1) / (limit - 1)
    return [rows[round(i * step)] for i in range(limit)]


def semantic_compile_check(rows: list[dict], rollouts: int, limit: int = 6,
                           workers: int = 1) -> dict:
    """Round-trip reference pot intents through the semantic compiler.

    The compiler is not expected to reproduce a possibly edge-centered input
    aim bit-for-bit; the useful control is that it emits a valid stroke for the
    same target with close paired value.
    """
    check_rollouts = min(rollouts, 16)
    todo = []
    # Use an evenly spaced suite subset rather than the first few positions;
    # reference safeties are skipped, so oversample positions to fill the pot
    # round-trip quota without clustering in one slice.
    spaced = validation_subset(rows, min(len(rows), max(limit, limit * 2)))
    for i, r in enumerate(spaced):
        if len(todo) >= limit:
            break
        if r["reference"]["best"]["wire"].get("call"):
            todo.append((i, r, check_rollouts))
    details = parallel_map(_semantic_position_task, todo, workers)
    ok = [d for d in details if d.get("valid")]
    return {"attempted": len(details), "valid": len(ok),
            "mean_abs_value_delta": stats.mean([abs(d["value_delta"]) for d in ok]) if ok else None,
            "max_abs_value_delta": max([abs(d["value_delta"]) for d in ok], default=None),
            "mean_phi_delta": stats.mean([d["phi_delta"] for d in ok]) if ok else None,
            "details": details}

def noise_scale_check(rows: list[dict], rollouts: int,
                      scales: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0),
                      workers: int = 1) -> dict:
    """Paired agent-value degradation as execution-noise scale increases."""
    jobs = [(i, r, rollouts, scales) for i, r in enumerate(rows)]
    results = parallel_map(_noise_position_task, jobs, workers)
    details = [x[0] for x in results]
    vals = C.defaultdict(list)
    for _, items in results:
        for spec, scale, value in items:
            vals[(spec, scale)].append(value)
    means = {spec: {str(scale): stats.mean(vals[(spec, scale)]) for scale in scales}
             for spec in {a["agent"] for r in rows for a in r["agents"]}}
    for spec in means:
        lo, hi = str(scales[0]), str(scales[-1])
        means[spec]["degradation"] = means[spec][lo] - means[spec][hi]
    return {"scales": list(scales), "means": means, "details": details}

def atomic_write_text(path: str, text: str) -> None:
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def write_jsonl(path: str, rows: list[dict]) -> None:
    atomic_write_text(path, "".join(json.dumps(r) + "\n" for r in rows))


def write_summary(path: str, positions: list[dict], rows: list[dict], elapsed: float,
                  rollouts: int, validation: dict | None = None) -> None:
    agg = aggregate(rows)
    tag_counts = C.Counter(t for r in rows for t in r["reference"]["tags"])
    slice_counts = C.Counter(p.get("category", "unknown") for p in positions)
    satisfied_counts = C.Counter(cat for p in positions for cat in position_slices(p))
    lines = [
        "# Poolspike diagnostic prototype",
        "",
        f"{len(rows)} positions, {rollouts} noisy rollouts per action, {elapsed:.1f}s wall.",
        "Reference gap is best generated candidate value minus agent action value; negative values mean the agent beat the incomplete reference set.",
        "",
        "| agent | positions | mean value | mean ref gap ±95% | median ref gap | selection gap | execution gap | pot-target agree | action-kind agree | continuation | value if continue | foul | loss | fragility |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for spec, x in sorted(agg.items()):
        def f(v, pct=False):
            if v is None:
                return "—"
            return f"{v:.1%}" if pct else f"{v:.3f}"
        lines.append(
            f"| {spec} | {x['positions']} | {f(x['mean_value'],1)} | {f(x['mean_reference_gap'])} ±{1.96 * x['gap_se']:.3f} | "
            f"{f(x['median_reference_gap'])} | {f(x['mean_selection_gap'])} | {f(x['mean_execution_gap'])} | "
            f"{f(x['reference_decision_agreement'],1)} | {f(x.get('reference_kind_agreement'),1)} | {f(x['continuation_rate'],1)} | {f(x['value_if_continue'])} | "
            f"{f(x['foul_rate'],1)} | {f(x['loss_rate'],1)} | {f(x['fragility'])} |")
    # Paired mean-value differences on identical positions/noise streams. These
    # are descriptive prototype intervals, not independent-position inference:
    # positions remain clustered by game and share a learned-judge reference.
    specs = sorted(agg)
    if len(specs) > 1:
        lines += ["", "## Paired mean-value differences", ""]
        for i, a in enumerate(specs):
            for b in specs[i + 1:]:
                diffs = []
                for r in rows:
                    aa = next(x for x in r["agents"] if x["agent"] == a)
                    bb = next(x for x in r["agents"] if x["agent"] == b)
                    diffs.append(aa["score"]["mean_value"] - bb["score"]["mean_value"])
                se = stats.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
                lines.append(f"- {a} minus {b}: {stats.mean(diffs):+.3f} ±{1.96 * se:.3f}")
    lines += ["", "## Position slices", "",
              "Primary categories: " + ", ".join(f"{k} {v}" for k, v in sorted(slice_counts.items())),
              "Satisfied overlapping slices: " + ", ".join(f"{k} {v}" for k, v in sorted(satisfied_counts.items()))]
    lines += ["", "## Diagnostic-position tags", ""]
    for tag, n in tag_counts.most_common():
        lines.append(f"- {tag}: {n}/{len(rows)}")
    ref_ns = [r["reference"]["n_candidates"] for r in rows]
    lines += ["", "## Oracle coverage audit", "",
              f"Reference candidates per position: mean {stats.mean(ref_ns):.1f}, max {max(ref_ns)}.",
              "Negative gaps are places an evaluated action beat the fixed reference on paired noise.",
              "", "| agent | negative gaps | worst negative gap |", "|---|---:|---:|"]
    for spec, x in sorted(agg.items()):
        gaps = [a["reference_gap"] for r in rows for a in r["agents"] if a["agent"] == spec]
        neg = [g for g in gaps if g < 0]
        lines.append(f"| {spec} | {len(neg)} | {min(neg) if neg else 0.0:.3f} |")
    if validation:
        lines += ["", "## Controlled perturbation validation", "",
                  f"Independent-repeat mean absolute difference: {validation['mean_repeat_abs_diff']:.3f} "
                  f"(max {validation.get('max_repeat_abs_diff', 0.0):.3f}).",
                  "Deltas are perturbed-action value minus reference-best value on paired noise streams."]
        for k, v in validation["variant_mean_delta"].items():
            lines.append(f"- {k}: mean {v:+.3f}, median {validation['variant_median_delta'][k]:+.3f}")
        comp = validation.get("semantic_compiler")
        if comp:
            mean_delta = comp.get("mean_abs_value_delta")
            max_delta = comp.get("max_abs_value_delta")
            mean_txt = "—" if mean_delta is None else f"{mean_delta:.3f}"
            max_txt = "—" if max_delta is None else f"{max_delta:.3f}"
            lines += ["", "## Semantic compiler validation", "",
                      f"Valid round-trips: {comp['valid']}/{comp['attempted']}; "
                      f"mean/max absolute paired value delta {mean_txt}/{max_txt}. "
                      "Aim deltas are diagnostic only because fallback route=any can choose a disjoint physical lane."]
        sweep = validation.get("noise_sweep")
        if sweep:
            scales = [str(x) for x in sweep["scales"]]
            lines += ["", "## Execution-noise sweep", "",
                      "| agent | " + " | ".join(f"value at {k}× noise" for k in scales) + " | degradation |",
                      "|" + "|".join(["---"] + ["---:"] * (len(scales) + 1)) + "|"]
            for spec, x in sorted(sweep["means"].items()):
                lines.append(f"| {spec} | " + " | ".join(f"{x[k]:.3f}" for k in scales) +
                             f" | {x['degradation']:.3f} |")
    lines += ["", "## Caveats", "",
              "- Reference actions are a fixed procedural portfolio (Poolspike-generated candidates, safety-aware EV search, and an independent lane audit), not global-oracle actions; evaluated agents cannot alter the portfolio, but incomplete coverage can still overstate regret. In particular, the continuous action space includes mixed multi-contact routes (for example kick-into-combo) outside the finite lane taxonomy.",
              "- Lite and Poolspike overlap algorithms used in reference construction, so they are sanity controls rather than independent subjects; CueCard, greedy, and future external agents are the less-circular comparisons.",
              "- Positions are still mined heuristically rather than handcrafted; targeted safety/endgame/bank/kick coverage is improving but not yet a final frozen suite.",
              "- The learned judge is calibrated but not exact ground truth.",
              "- Positions are clustered within a small number of games, so intervals are descriptive rather than independent-position inference.",
              f"- {rollouts}-rollout scores still have Monte-Carlo error; small gaps below roughly 0.03 should not be interpreted."]
    atomic_write_text(path, "\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=int, default=24)
    ap.add_argument("--rollouts", type=int, default=32)
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--seed0", type=int, default=700000)
    ap.add_argument("--agents", default="greedy,lite,cc,poolspike")
    ap.add_argument("--out", default="diagnostic_out")
    ap.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1),
                    help="independent position/game worker processes; inner search stays serial")
    args = ap.parse_args()
    global HARVEST_WORKERS
    HARVEST_WORKERS = max(1, args.workers)
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    seeds = [args.seed0 + 17 * i for i in range(args.games)]
    harvested = harvest_positions(seeds, per_game=20)
    t_harvest = time.time()
    print(f"harvested {len(harvested)} positions in {t_harvest - t0:.1f}s", flush=True)
    positions = select_positions(harvested, args.positions)
    t_select = time.time()
    print(f"selected {len(positions)} positions in {t_select - t_harvest:.1f}s", flush=True)
    specs = args.agents.split(",")
    jobs = [(p, specs, args.rollouts, args.seed0 * 31 + i * 100003)
            for i, p in enumerate(positions)]
    rows = parallel_map(_evaluate_position_task, jobs, max(1, args.workers))
    t_eval = time.time()
    print(f"evaluated {len(rows)} positions in {t_eval - t_select:.1f}s", flush=True)
    for i, p in enumerate(positions):
        print(f"[{i + 1}/{len(positions)}] {p['position_id']}", flush=True)
    control_rows = validation_subset(rows)
    validation = perturbation_check(control_rows, args.rollouts, max(1, args.workers))
    validation["noise_sweep"] = noise_scale_check(control_rows, args.rollouts, workers=max(1, args.workers))
    validation["semantic_compiler"] = semantic_compile_check(rows, args.rollouts, workers=max(1, args.workers))
    print(f"validation completed in {time.time() - t_eval:.1f}s", flush=True)
    # Publish artifacts only after the whole run succeeds; otherwise a failed
    # rerun into an existing directory must not mix new positions with stale
    # scores, validation, or summary files.
    write_jsonl(os.path.join(args.out, "positions.jsonl"), positions)
    write_jsonl(os.path.join(args.out, "scores.jsonl"), rows)
    atomic_write_text(os.path.join(args.out, "validation.json"), json.dumps(validation, indent=2))
    write_summary(os.path.join(args.out, "SUMMARY.md"), positions, rows, time.time() - t0, args.rollouts,
                  validation=validation)
    command = shlex.join([sys.executable, "-B", *sys.argv])
    atomic_write_text(os.path.join(args.out, "COMMAND.txt"),
                      f"cwd: {os.getcwd()}\ncommand: {command}\n")
    print(open(os.path.join(args.out, "SUMMARY.md")).read())


if __name__ == "__main__":
    main()
