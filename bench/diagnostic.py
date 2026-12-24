"""Prototype diagnostic benchmark for noise-robust pool decision-making.

Harvests deterministic mid-game positions, scores arbitrary wire actions by
noisy simulation under Poolspike's learned position judge, and compares agents
by reference gap, target-selection gap, execution gap, and fragility.

This is a validation prototype, not a frozen benchmark. The "reference" is the
best action found in a generated fixed portfolio, not a proof of global optimality.
Reference selection and reporting use independent noise streams to avoid
winner's-curse bias in the headline values.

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
import os
import random
import statistics as stats
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("POOL_COWORLD", os.path.join(HERE, "pool8"))
os.environ["POOL_WORKERS"] = "1"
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
    rows = []
    # Antithetic pairs (+z/-z) reduce Monte Carlo noise while preserving the
    # same marginal Gaussian execution model. rollouts is rounded up to even.
    for _ in range((rollouts + 1) // 2):
        zs = [rng.gauss(0.0, 1.0) for _ in range(4)]
        for sign in (1.0, -1.0):
            stroke = noisy_z(call["stroke"], [sign * z for z in zs], cfg)
            res = P.summarize(P.simulate(state, stroke), state)
            rows.append(summarize_outcome(state, ctx, call, res))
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
    balls = turn["balls_left"]
    return {"easiest_direct_pot": max(probs, default=0.0),
            "my_balls": balls["me"], "opp_balls": balls["opp"],
            "total_balls": balls["me"] + balls["opp"], "ball_diff": balls["me"] - balls["opp"]}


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


def select_positions(rows: list[dict], n: int) -> list[dict]:
    """Stratify roughly 3/4 ordinary shots and 1/4 ball-in-hand decisions."""
    for p in rows:
        p["features"] = position_features(p["turn"])
        p["bin"] = position_bin(p)
    n_bih = max(1, n // 4)
    n_shoot = n - n_bih
    shoot_rows = [p for p in rows if p["turn"]["phase"] == "shoot"]
    natural_bih = [p for p in rows if p["turn"]["phase"] != "shoot"]
    shoot = choose_diverse(shoot_rows, n_shoot)
    bih = choose_diverse(natural_bih, n_bih)
    if len(bih) < n_bih:
        donors = [p for p in shoot_rows if p["position_id"] not in {q["position_id"] for q in shoot}]
        donors += shoot
        for donor in donors:
            if len(bih) >= n_bih:
                break
            q = synthesize_bih(donor)
            if q["position_id"] not in {x["position_id"] for x in bih}:
                bih.append(q)
    # Interleave placement positions rather than clustering them at the front.
    out, shoot_q, bih_q = [], list(shoot), list(bih)
    while len(out) < n and (shoot_q or bih_q):
        if bih_q and (len(out) % 4 == 2 or not shoot_q):
            out.append(bih_q.pop(0))
        elif shoot_q:
            out.append(shoot_q.pop(0))
        elif bih_q:
            out.append(bih_q.pop(0))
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
    q["features"] = position_features(q["turn"])
    q["bin"] = position_bin(q)
    return q


def harvest_positions(seeds: list[int], per_game: int = 4) -> list[dict]:
    """Record non-break turns from deterministic greedy-vs-greedy games."""
    out = []
    for game_i, seed in enumerate(seeds):
        env = PoolEnv(opponent="greedy", agent_seat="A" if game_i % 2 == 0 else "B")
        obs = env.reset(seed)
        while obs is not None:
            obs, _, done, _ = env.step(greedy_policy(obs))
        rows = [h for h in env.history if h["turn"]["phase"] != "break"]
        if not rows:
            continue
        # Deterministic thin sample across the game rather than only early/mid/late.
        indexes = sorted({round(i * (len(rows) - 1) / max(1, per_game - 1)) for i in range(per_game)})
        for i in indexes:
            h = rows[int(i)]
            out.append({"position_id": f"s{seed}-shot{h['shot_no']}", "seed": seed,
                        "shot_no": h["shot_no"], "turn": h["turn"],
                        "harvest_action": h["action"], "harvest_kind": h["kind"]})
    return out


def dedupe_wires(wires: list[dict]) -> list[dict]:
    seen, out = set(), []
    for w in wires:
        k = wire_key(w)
        if k not in seen:
            seen.add(k)
            out.append(w)
    return out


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


def reference_actions(turn: dict, rollouts: int, seed: int,
                      extra_wires: list[dict] | None = None) -> dict:
    """Build a reference set without resimulating every generated candidate."""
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

    # Safety-aware EV proposals are cheap enough for ordinary shots and make
    # the reference set partly independent of Poolspike's lane generator. For
    # ball-in-hand, a full independent placement search is disproportionately
    # expensive; fallback searches are reused when Poolspike itself had to run one.
    evwires = []
    if fallback_call is not None:
        evwires.append(call_to_wire(fallback_call))
        evwires += [call_to_wire(c) for c in fallback_call.get("candidates", [])]
    elif turn["phase"] == "shoot":
        try:
            cheap = dataclasses.replace(P.LITE, safeties=True, shortlist=2,
                                        finalists=1, n_pot_mc=2, n_safe_mc=2,
                                        max_lanes=4)
            evcall = P.choose(st0, ctx, cheap, seed=seed, keep=4)
            evwires.append(call_to_wire(evcall))
            evwires += [call_to_wire(c) for c in evcall.get("candidates", [])]
        except Exception:
            pass
    if poolspike_wire is not None:
        evwires.append(poolspike_wire)
    evwires += list(extra_wires or [])
    for wire in dedupe_wires(evwires):
        k = wire_key(wire)
        if k in seen:
            continue
        seen.add(k)
        rows.append({"wire": clean_wire(wire), "score": score_wire(turn, wire, rollouts, seed),
                     "from_poolspike_action": wire_key(wire) == wire_key(poolspike_wire)})
    valid = [r for r in rows if not r["score"].get("invalid")]
    if not valid:
        raise RuntimeError("no valid reference actions")
    best = max(valid, key=lambda r: r["score"]["mean_value"])
    nominal_best = max(valid, key=lambda r: r["score"]["nominal_value"])
    make_best = max(valid, key=lambda r: (r["score"]["continuation_rate"], r["score"]["mean_value"]))
    by_target = {}
    for r in valid:
        t = r["score"].get("target")
        if t and (t not in by_target or r["score"]["mean_value"] > by_target[t]["score"]["mean_value"]):
            by_target[t] = r
    # Candidate selection and headline evaluation use separate independent
    # noise streams. Reusing the selection stream for the reported value would
    # create a winner's-curse bias because the reference is itself a maximum.
    select_seed = seed + 900001
    eval_seed = seed + 970003

    def rescore(rows_in, noise_seed):
        cache, out = {}, []
        for row in rows_in:
            k = wire_key(row["wire"])
            if k not in cache:
                cache[k] = score_wire(turn, row["wire"], rollouts, noise_seed)
            q = dict(row)
            q["score"] = cache[k]
            out.append(q)
        return out

    best_sel = rescore([best], select_seed)[0]
    nominal_sel = rescore([nominal_best], select_seed)[0]
    make_sel = rescore([make_best], select_seed)[0]
    by_target_sel = {}
    for t, r in by_target.items():
        by_target_sel[t] = rescore([r], select_seed)[0]
    evaluated = []
    seen_eval = set()
    for r in [best_sel, nominal_sel, make_sel] + list(by_target_sel.values()):
        k = wire_key(r["wire"])
        if k not in seen_eval:
            seen_eval.add(k)
            evaluated.append(r)
    best_select = max(evaluated, key=lambda r: r["score"]["mean_value"])
    eval_make_select = max(evaluated, key=lambda r: (r["score"]["continuation_rate"], r["score"]["mean_value"]))
    best_target = best_select["score"].get("target")
    if best_target:
        by_target_sel[best_target] = best_select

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
    # Run non-Poolspike portfolio agents first and add their actions to the
    # fixed reference portfolio. That catches physically valid lanes missed by
    # Poolspike's heuristic lane proposal; future external agents would be
    # compared against this frozen portfolio rather than added to it.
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
    # Only fixed baseline agents form the reference portfolio. Parameterized or
    # external agents are excluded so they cannot make their own regret circular
    # merely by being evaluated.
    oracle_wires = [w for spec, w in precomputed.items() if spec in ("greedy", "lite", "ev", "cc")]
    ref = reference_actions(turn, rollouts, seed + 1000, extra_wires=oracle_wires)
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
        rows.append({"agent": spec, "action": clean_wire(wire), "agent_error": agent_error,
                     "score": sc, "reference_gap": gap,
                     "selection_gap": selection_gap, "execution_gap": execution_gap,
                     "target_covered": target_covered,
                     "target_best_value": target_bestv,
                     "agrees_with_reference_target": target == ref["best"]["score"].get("target")})
    return {"position_id": pos["position_id"], "seed": pos["seed"], "shot_no": pos["shot_no"],
            "turn": turn, "reference": {k: ref[k] for k in ("n_candidates", "best", "nominal_best", "make_best", "tags")},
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


def perturbation_check(rows: list[dict], rollouts: int) -> dict:
    """Sensitivity controls: small degradations of the reference action should
    lower paired value, and independent noise streams should be stable."""
    variants = {
        "aim+0.5deg": lambda w: w["stroke"].__setitem__("phi", (w["stroke"]["phi"] + 0.5) % 360),
        "aim-0.5deg": lambda w: w["stroke"].__setitem__("phi", (w["stroke"]["phi"] - 0.5) % 360),
        "speed+20%": lambda w: w["stroke"].__setitem__("speed", min(6.0, w["stroke"]["speed"] * 1.2)),
        "speed-20%": lambda w: w["stroke"].__setitem__("speed", max(0.3, w["stroke"]["speed"] * 0.8)),
        "no-vertical": lambda w: w["stroke"].__setitem__("vertical", 0.0),
    }
    deltas = {k: [] for k in variants}
    repeat_diffs = []
    details = []
    for i, r in enumerate(rows):
        w0 = r["reference"]["best"]["wire"]
        seed = 810000 + i * 997
        base = score_wire(r["turn"], w0, rollouts, seed)["mean_value"]
        repeat = score_wire(r["turn"], w0, rollouts, seed + 123457)["mean_value"]
        repeat_diffs.append(abs(repeat - base))
        row = {"position_id": r["position_id"], "base": base, "repeat": repeat, "variants": {}}
        for name, fn in variants.items():
            w = copy.deepcopy(w0)
            fn(w)
            v = score_wire(r["turn"], w, rollouts, seed)["mean_value"]
            deltas[name].append(v - base)
            row["variants"][name] = v - base
        details.append(row)
    return {"mean_repeat_abs_diff": stats.mean(repeat_diffs),
            "max_repeat_abs_diff": max(repeat_diffs),
            "variant_mean_delta": {k: stats.mean(x) for k, x in deltas.items()},
            "variant_median_delta": {k: stats.median(x) for k, x in deltas.items()},
            "details": details}


def noise_scale_check(rows: list[dict], rollouts: int,
                      scales: tuple[float, ...] = (0.5, 1.0, 1.5)) -> dict:
    """Paired agent-value degradation as execution-noise scale increases."""
    vals = C.defaultdict(list)
    details = []
    for i, r in enumerate(rows):
        seed = 920000 + i * 991
        row = {"position_id": r["position_id"], "agents": C.defaultdict(dict)}
        for a in r["agents"]:
            for scale in scales:
                sc = score_wire(r["turn"], a["action"], rollouts, seed, noise_scale=scale)
                vals[(a["agent"], scale)].append(sc["mean_value"])
                row["agents"][a["agent"]][str(scale)] = sc["mean_value"]
        row["agents"] = dict(row["agents"])
        details.append(row)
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
    lines = [
        "# Poolspike diagnostic prototype",
        "",
        f"{len(rows)} positions, {rollouts} noisy rollouts per action, {elapsed:.1f}s wall.",
        "Reference gap is best generated candidate value minus agent action value; negative values mean the agent beat the incomplete reference set.",
        "",
        "| agent | positions | mean value | mean ref gap ±95% | median ref gap | selection gap | execution gap | decision agree | continuation | value if continue | foul | loss | fragility |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for spec, x in sorted(agg.items()):
        def f(v, pct=False):
            if v is None:
                return "—"
            return f"{v:.1%}" if pct else f"{v:.3f}"
        lines.append(
            f"| {spec} | {x['positions']} | {f(x['mean_value'],1)} | {f(x['mean_reference_gap'])} ±{1.96 * x['gap_se']:.3f} | "
            f"{f(x['median_reference_gap'])} | {f(x['mean_selection_gap'])} | {f(x['mean_execution_gap'])} | "
            f"{f(x['reference_decision_agreement'],1)} | {f(x['continuation_rate'],1)} | {f(x['value_if_continue'])} | "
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
    lines += ["", "## Diagnostic-position tags", ""]
    for tag, n in tag_counts.most_common():
        lines.append(f"- {tag}: {n}/{len(rows)}")
    if validation:
        lines += ["", "## Controlled perturbation validation", "",
                  f"Independent-repeat mean absolute difference: {validation['mean_repeat_abs_diff']:.3f} "
                  f"(max {validation.get('max_repeat_abs_diff', 0.0):.3f}).",
                  "Deltas are perturbed-action value minus reference-best value on paired noise streams."]
        for k, v in validation["variant_mean_delta"].items():
            lines.append(f"- {k}: mean {v:+.3f}, median {validation['variant_median_delta'][k]:+.3f}")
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
              "- Reference actions are generated candidates plus this prototype's portfolio-agent actions, not global-oracle actions; gaps for those portfolio agents are partly circular, so mean value and perturbation controls are the validation evidence.",
              "- Greedy-harvested positions overrepresent easy direct pots; targeted mining is needed for safety/endgame/payoff-depth slices.",
              "- The learned judge is calibrated but not exact ground truth.",
              "- Positions are clustered within a small number of games, so intervals are descriptive rather than independent-position inference.",
              f"- {rollouts}-rollout scores still have Monte-Carlo error; small gaps below roughly 0.03 should not be interpreted."]
    atomic_write_text(path, "\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=int, default=12)
    ap.add_argument("--rollouts", type=int, default=24)
    ap.add_argument("--games", type=int, default=6)
    ap.add_argument("--seed0", type=int, default=700000)
    ap.add_argument("--agents", default="greedy,lite,cc,poolspike")
    ap.add_argument("--out", default="diagnostic_out")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    seeds = [args.seed0 + 17 * i for i in range(args.games)]
    harvested = harvest_positions(seeds, per_game=20)
    positions = select_positions(harvested, args.positions)
    rows = []
    for i, p in enumerate(positions):
        rows.append(evaluate_position(p, args.agents.split(","), args.rollouts,
                                      args.seed0 * 31 + i * 100003))
        print(f"[{i + 1}/{len(positions)}] {p['position_id']}", flush=True)
    validation = perturbation_check(rows, args.rollouts)
    validation["noise_sweep"] = noise_scale_check(rows, args.rollouts)
    # Publish artifacts only after the whole run succeeds; otherwise a failed
    # rerun into an existing directory must not mix new positions with stale
    # scores, validation, or summary files.
    write_jsonl(os.path.join(args.out, "positions.jsonl"), positions)
    write_jsonl(os.path.join(args.out, "scores.jsonl"), rows)
    atomic_write_text(os.path.join(args.out, "validation.json"), json.dumps(validation, indent=2))
    write_summary(os.path.join(args.out, "SUMMARY.md"), positions, rows, time.time() - t0, args.rollouts,
                  validation=validation)
    print(open(os.path.join(args.out, "SUMMARY.md")).read())


if __name__ == "__main__":
    main()
