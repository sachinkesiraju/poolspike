"""Semantic action interface for pool agents.

The interface separates strategy from exact stroke execution: an agent names a
pot target/route, pace, spin, and (with ball in hand) cue placement; the
compiler solves the precise aim against the physics engine. Direct low-level
wire actions remain a separate benchmark track.

Typical action:
  {"type": "pot", "ball": "13", "pocket": "lt", "route": "direct",
   "pace": "medium", "side": 0.0, "vertical": 0.1}

Safety action:
  {"type": "safety", "ball": "13", "contact": 0.25, "pace": "soft"}
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("POOL_COWORLD", os.path.join(HERE, "pool8"))
os.environ.setdefault("POOL_WORKERS", "1")
for p in (os.path.join(HERE, "pool8"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import engine  # noqa: E402
import policy as P  # noqa: E402
import pooltool as pt  # noqa: E402
from pooltool.events.datatypes import AgentType  # noqa: E402
from rl import encode as E  # noqa: E402
from rl.env import call_to_wire  # noqa: E402


class SemanticError(ValueError):
    """Action cannot be represented or verified as a legal physical stroke."""


PACE = {"soft": 1.4, "medium": 2.4, "firm": 3.6}
SPIN_WORDS = {"draw": -0.3, "stun": 0.0, "follow": 0.3}


def ctx_for(turn: dict) -> dict:
    me = E.GROUPS[turn.get("my_group")]
    opp = None if me is None else (P.STRIPES if me == P.SOLIDS else P.SOLIDS)
    return {"me": me, "opp": opp}


def action_schema() -> dict:
    """Compact machine-readable schema included in agent prompts."""
    return {
        "pot": {
            "type": "pot", "ball": "legal object-ball id",
            "pocket": sorted(P.POCKETS),
            "route": "direct|bank|kick|combo|any (default direct)",
            "rail": "optional L|R|B|T for bank/kick",
            "via": "optional carrier-ball id for combo",
            "pace": "soft|medium|firm, or numeric speed in m/s",
            "side": "tip offset in [-0.6, 0.6], +right",
            "vertical": "tip offset in [-0.6, 0.6], +follow/-draw, or draw|stun|follow",
        },
        "safety": {
            "type": "safety", "ball": "legal object-ball id for direct safeties",
            "route": "direct (default) | kick",
            "contact": "direct only: fullness/offset in [-1,1]; 0 is full, +/- shift the aim perpendicular to the cue-ball line",
            "rail": "kick only: L|R|B|T",
            "rail_offset": "kick only: fractional contact point along the rail in [0.05,0.95]",
            "pace": "soft|medium|firm, or numeric speed in m/s",
            "side": "same as pot", "vertical": "same as pot",
        },
        "cue": {"x": "required with ball in hand", "y": "required with ball in hand"},
    }


def observation(turn: dict) -> dict:
    """Text/JSON state intended for language-model agents."""
    balls = []
    for bid in sorted((b for b in turn["balls"] if b != "cue"), key=int):
        b = turn["balls"][bid]
        if not b.get("pocketed"):
            balls.append({"id": bid, "x": round(b["x"], 4), "y": round(b["y"], 4)})
    cue = turn["balls"]["cue"]
    return {
        "game": "8-ball", "phase": turn["phase"], "shot_no": turn["shot_no"],
        "coordinate_frame": "meters; x across table width, y along table length; kitchen is y < head_string",
        "table": {"width": P.TX, "length": P.TY, "ball_radius": P.BALL_R,
                  "head_string": P.HEAD_STRING, "pockets": P.POCKETS},
        "you": {"group": turn.get("my_group"), "legal_targets": turn["legal_targets"],
                "balls_left": turn["balls_left"]["me"]},
        "opponent": {"group": turn.get("opp_group"), "balls_left": turn["balls_left"]["opp"]},
        "cue": {"x": round(cue["x"], 4), "y": round(cue["y"], 4),
                "pocketed": bool(cue.get("pocketed"))},
        "object_balls": balls,
        "execution_noise": {"aim_sigma_deg": P.DEFAULT.sigma_phi,
                            "speed_sigma_relative": P.DEFAULT.sigma_v,
                            "tip_sigma": P.DEFAULT.sigma_ab},
        "action_schema": action_schema(),
    }


def _number(x, name: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise SemanticError(f"{name} must be numeric") from None
    if not math.isfinite(v):
        raise SemanticError(f"{name} must be finite")
    return v


def _stroke_params(action: dict) -> tuple[float, float, float]:
    if "speed" in action:
        v = _number(action["speed"], "speed")
    else:
        pace_raw = action.get("pace", "medium")
        if isinstance(pace_raw, str):
            pace = pace_raw.lower()
            if pace not in PACE:
                raise SemanticError(f"pace must be one of {sorted(PACE)} or numeric m/s")
            v = PACE[pace]
        else:
            v = _number(pace_raw, "pace")
    a = _number(action.get("side", 0.0), "side")
    vertical = action.get("vertical", 0.0)
    if isinstance(vertical, str):
        word = vertical.lower()
        if word not in SPIN_WORDS:
            raise SemanticError(f"vertical must be numeric or one of {sorted(SPIN_WORDS)}")
        b = SPIN_WORDS[word]
    else:
        b = _number(vertical, "vertical")
    if not 0.3 <= v <= engine.SPEED_MAX["shoot"]:
        raise SemanticError(f"speed must be in [0.3, {engine.SPEED_MAX['shoot']}]")
    if abs(a) > engine.SPIN_MAX or abs(b) > engine.SPIN_MAX:
        raise SemanticError(f"side/vertical must be in [-{engine.SPIN_MAX}, {engine.SPIN_MAX}]")
    if math.hypot(a, b) > engine.TIP_MAX:
        raise SemanticError(f"tip offset hypot(side, vertical) must be <= {engine.TIP_MAX}")
    return v, a, b


def _straight_object_rails(shot, ball: str) -> list[str]:
    """Straight-rail object-ball cushion contacts before it pockets.

    pooltool models pocket jaws as short linear/circular cushion segments. The
    shared route classifier ignores all near-pocket contacts so ordinary jaw
    brushes are not labelled banks. For semantic route validation, however, a
    rebound off a long straight rail is a bank even when it happens near the
    pocket; only the short jaw segments should be ignored.
    """
    def pos_at(t):
        sts = shot.balls[ball].history.states
        st = min(sts, key=lambda x: abs(x.t - t))
        return (float(st.rvw[0][0]), float(st.rvw[0][1]))

    rails = []
    for e in shot.events:
        ids = [a.id for a in e.agents]
        if e.event_type == pt.EventType.BALL_POCKET and ball in ids:
            break
        if e.event_type != pt.EventType.BALL_LINEAR_CUSHION:
            continue
        # Ball ids and cushion ids share the same numeric namespace (for
        # example ball "15" and right-rail segment "15"), so test participant
        # types rather than inferring roles from unequal ids.
        if not any(a.id == ball and a.agent_type == AgentType.BALL for a in e.agents):
            continue
        cushion = next((a for a in e.agents
                        if a.agent_type == AgentType.LINEAR_CUSHION_SEGMENT), None)
        if cushion is None:
            continue
        segment = P._T.cushion_segments.linear.get(cushion.id)
        if segment is None or math.dist(segment.p1[:2], segment.p2[:2]) < 0.5:
            continue  # short slanted pocket jaw, not a straight rail
        rail = P._rail_at(pos_at(e.time))
        if not rails or rails[-1] != rail:
            rails.append(rail)
    return rails


def _classify_route_precise(shot, ball: str, pocket: str) -> dict:
    info = dict(P.classify_route(shot, ball, pocket))
    info["rails"] = _straight_object_rails(shot, ball)
    info["route"] = ("kick" if info["cue_rails"] else "combo"
                     if info["first"] not in (None, ball)
                     else "bank" if info["rails"] else "direct")
    return info


def _route_matches(info: dict, route: str | None, rail=None, via=None) -> bool:
    """Whether the simulated physical path honors explicit route intent."""
    if route in (None, "any"):
        return True
    if route == "direct":
        return info["route"] == "direct"
    if route == "bank":
        if info["route"] != "bank" or not info.get("rails"):
            return False
        return rail is None or info["rails"][0] == rail
    if route == "kick":
        if not info.get("cue_rails"):
            return False
        return rail is None or info["cue_rails"][0] == rail
    if route == "combo":
        if info["route"] != "combo":
            return False
        return via is None or info.get("first") == via
    return False


def _centered(st: dict, ball: str, pocket: str, first: str, stroke,
              route: str | None = None, rail=None, via=None) -> tuple | None:
    """Center a verified pot stroke in its aim basin, or None if it misses.

    Returns (stroke, basin_width_deg). The width lets the compiler prefer the
    robust basin when several disjoint physical lanes hit the same target.
    Explicit routes are checked against the simulated path, not the lane family
    that generated the probe.
    """
    bas = P._task_basin((st, {"ball": ball, "pocket": pocket, "first": first,
                              "stroke": stroke}))
    if bas is None:
        return None
    lo, hi, _ = bas
    phi = stroke[0] + (lo + hi) / 2
    centered = (phi % 360.0, stroke[1], stroke[2], stroke[3])
    shot = P.simulate(st, centered)
    if shot is None:
        return None
    path = _classify_route_precise(shot, ball, pocket)
    if not _route_matches(path, route, rail, via):
        return None
    return (centered, hi - lo)


def _scan_centered(st: dict, ball: str, pocket: str, first: str, base_phi: float,
                   stroke_tail, offsets, route: str | None = None,
                   rail=None, via=None) -> tuple | None:
    for d in offsets:
        stroke = ((base_phi + d) % 360.0, *stroke_tail)
        hit = _centered(st, ball, pocket, first, stroke, route=route,
                        rail=rail, via=via)
        if hit is not None:
            return hit
    return None


def _compile_direct(st: dict, ball: str, pocket: str, stroke_tail,
                    expected_route: str | None = "direct") -> tuple:
    v, a, b = stroke_tail
    bb = st["balls"][ball]
    B = (bb["x"], bb["y"])
    c = P.cue_xy(st)
    offsets = (0.0, 0.05, -0.05, 0.1, -0.1, 0.2, -0.2, 0.35, -0.35)
    candidates = []
    for tgt in P.mouth_targets(pocket):
        g = P.ghost_ball_aim(B, tgt)
        phi0 = P.phi_towards(c, g)
        phi, first = P._aim_solve(st, ball, pocket, phi0, v, a, b,
                                  iters=6, target=tgt)
        bases = [phi] if phi is not None else []
        for base in bases:
            hit = _scan_centered(st, ball, pocket, ball, base, stroke_tail, offsets,
                             route=expected_route)
            if hit is not None:
                candidates.append(hit)
    if candidates:
        return max(candidates, key=lambda x: x[1])[0]
    # The custom solve above is normally enough. The robust lane solver adds
    # mouth-target scans and blocker-thinning fallbacks at a neutral stroke;
    # its aim is then re-solved for the requested pace/spin.
    lane = {"ball": ball, "pocket": pocket, "first": ball, "route": "direct",
            "aims": [], "speeds": (v,)}
    seed = P._solve_direct(st, lane)
    if seed is None:
        raise SemanticError(f"no verified direct lane for {ball}->{pocket}")
    bases = [seed["phi"]]
    solved, _ = P._aim_solve(st, ball, pocket, seed["phi"], v, a, b, iters=5)
    if solved is not None:
        bases.insert(0, solved)
    wide = (0.0, 0.1, -0.1, 0.2, -0.2, 0.4, -0.4, 0.8, -0.8)
    candidates = []
    for base in bases:
        hit = _scan_centered(st, ball, pocket, ball, base, stroke_tail, wide,
                             route=expected_route)
        if hit is not None:
            candidates.append(hit)
    if candidates:
        return max(candidates, key=lambda x: x[1])[0]
    raise SemanticError(f"direct lane for {ball}->{pocket} does not survive requested pace/spin")


def _matching_deep_lanes(st: dict, legal: set[str], ball: str, pocket: str,
                         route: str, rail=None, via=None) -> list[dict]:
    routes = {"bank", "kick", "combo"} if route == "any" else {route}
    out = []
    for ln in P.deep_lanes(st, set(legal)):
        if ln["ball"] != ball or ln["pocket"] != pocket or ln["route"] not in routes:
            continue
        if rail is not None and ln.get("rail") != rail:
            continue
        if via is not None and ln.get("via") != via:
            continue
        out.append(ln)
    return out


def _synthetic_deep_lanes(st: dict, ball: str, pocket: str, route: str,
                          rail=None) -> list[dict]:
    """Unfiltered one-rail bank/kick lanes for an explicit semantic route.

    policy.deep_lanes is a search heuristic and drops some corridors that are
    physically makeable through jaws or imperfect contact. Compilation of an
    explicit agent intent should try the ideal mirrored lane anyway; full
    simulation remains the authority.
    """
    bb = st["balls"][ball]
    B = (bb["x"], bb["y"])
    PKT = P.POCKETS[pocket]
    cue = P.cue_xy(st)
    rails = [rail] if rail else list(P.RAILS)
    out = []
    for r in rails:
        if route == "bank":
            mp = P._mirror(PKT, r)
            K = P._rail_point(B, mp, r)
            if not K:
                # Mirroring is degenerate when the pocket lies on the banked
                # rail (corner jaws and side pockets). Those brush-the-rail
                # banks have no specular rail point, but are physically real;
                # probe a narrow fan around the direct ghost and let full
                # simulation plus route verification decide.
                xr = 0.0 if r == "L" else P.TX
                yr = 0.0 if r == "B" else P.TY
                on_rail = (abs(PKT[0] - xr) < 1e-9 if r in ("L", "R")
                           else abs(PKT[1] - yr) < 1e-9)
                if not on_rail:
                    continue
                g0 = P.ghost_ball_aim(B, PKT)
                phi0 = math.radians(P.phi_towards(cue, g0))
                dist = math.dist(cue, g0)
                aims = [(cue[0] + dist * math.cos(phi0 + math.radians(da)),
                         cue[1] + dist * math.sin(phi0 + math.radians(da)))
                        for da in (-1.6, -1.2, -0.8, -0.4, 0.0,
                                   0.4, 0.8, 1.2, 1.6)]
                out.append({"ball": ball, "pocket": pocket, "first": ball,
                            "route": "bank", "rail": r, "target": PKT,
                            "aims": aims, "speeds": (1.8, 2.6, 3.4)})
                continue
            g = P.ghost_ball_aim(B, mp)
            out.append({"ball": ball, "pocket": pocket, "first": ball,
                        "route": "bank", "rail": r, "target": mp,
                        "aims": P._offsets(g, mp, P.BANK_OFFS),
                        "speeds": (1.8, 2.6, 3.4)})
        elif route == "kick":
            G = P.ghost_ball_aim(B, PKT)
            g2 = P._mirror(G, r)
            out.append({"ball": ball, "pocket": pocket, "first": ball,
                        "route": "kick", "rail": r,
                        "aims": P._offsets(g2, P.cue_xy(st), P.KICK_OFFS),
                        "speeds": (1.8, 2.6, 3.4)})
    return out


def _compile_deep(st: dict, legal: set[str], ball: str, pocket: str, route: str,
                  rail, via, stroke_tail) -> tuple:
    v, a, b = stroke_tail
    lanes = _matching_deep_lanes(st, legal, ball, pocket, route, rail, via)
    if not lanes and route in ("bank", "kick"):
        lanes = _synthetic_deep_lanes(st, ball, pocket, route, rail)
    if not lanes:
        raise SemanticError(f"no geometric {route} lane for {ball}->{pocket}")
    offsets = (0.0, 0.1, -0.1, 0.2, -0.2, 0.4, -0.4, 0.8, -0.8,
               1.2, -1.2, 1.6, -1.6)
    misses = 0
    candidates = []
    cue = P.cue_xy(st)
    for lane in lanes:
        lane = {**lane, "speeds": (v,)}
        seed = P._task_seed((st, lane))
        hit = None
        expected = None if route == "any" else route
        if seed is not None:
            hit = _scan_centered(st, ball, pocket, seed["first"], seed["phi"],
                                 stroke_tail, offsets, route=expected,
                                 rail=lane.get("rail"), via=lane.get("via"))
        if hit is None:
            # Pace/spin can be load-bearing on banks and kicks: a lane may not
            # pot at the neutral seeding stroke at all, so no seed exists even
            # though the requested tail is makeable. Scan the lane's geometric
            # aim points directly with that tail before giving up.
            bases = []
            for aim in lane.get("aims", []):
                base = P.phi_towards(cue, aim)
                if all(abs((base - b + 180) % 360 - 180) > 0.01 for b in bases):
                    bases.append(base)
            for base in bases:
                hit = _scan_centered(st, ball, pocket, lane["first"], base,
                                     stroke_tail, offsets, route=expected,
                                     rail=lane.get("rail"), via=lane.get("via"))
                if hit is not None:
                    break
        if hit is not None:
            candidates.append(hit)
            if len(candidates) >= 4:
                break
        else:
            misses += 1
    if candidates:
        return max(candidates, key=lambda x: x[1])[0]
    detail = "no verified lane" if not misses else "verified seed does not survive requested pace/spin"
    raise SemanticError(f"{detail} for {ball}->{pocket} route {route}")


def compile_pot(st: dict, turn: dict, action: dict) -> dict:
    ball = str(action.get("ball", ""))
    pocket = str(action.get("pocket", ""))
    legal = set(turn["legal_targets"])
    if ball not in legal:
        raise SemanticError(f"ball {ball!r} is not legal (legal: {sorted(legal, key=int)})")
    if pocket not in P.POCKETS:
        raise SemanticError(f"pocket must be one of {sorted(P.POCKETS)}")
    route = str(action.get("route", "direct")).lower()
    if route not in ("direct", "bank", "kick", "combo", "any"):
        raise SemanticError("route must be direct, bank, kick, combo, or any")
    rail = action.get("rail")
    rail = None if rail is None else str(rail).upper()
    via = None if action.get("via") is None else str(action.get("via"))
    tail = _stroke_params(action)
    if route == "direct":
        stroke = _compile_direct(st, ball, pocket, tail)
    elif route in ("bank", "kick", "combo"):
        stroke = _compile_deep(st, legal, ball, pocket, route, rail, via, tail)
    else:
        try:
            stroke = _compile_direct(st, ball, pocket, tail, expected_route=None)
        except SemanticError:
            stroke = _compile_deep(st, legal, ball, pocket, "any", rail, via, tail)
    return call_to_wire({"kind": "pot", "ball": ball, "pocket": pocket,
                         "stroke": stroke})


def _safety_legal(st: dict, ctx: dict, ball: str | None, stroke,
                  require_first: bool = False) -> tuple[bool, str | None]:
    call = {"kind": "safe", "ball": ball, "route": "direct" if ball else "kick",
            "stroke": stroke}
    shot = P.simulate(st, stroke)
    if shot is None:
        return False, "physics simulation failed"
    res = P.summarize(shot, st)
    if require_first and (res is None or res.get("fc") != ball):
        return False, f"cue does not contact {ball} first"
    j = P.adjudicate(st, ctx, call, res)
    return bool(j["legal"]), j.get("reason")


def _rail_target(rail: str, offset: float):
    if rail == "L":
        return (0.0, offset * P.TY)
    if rail == "R":
        return (P.TX, offset * P.TY)
    if rail == "B":
        return (offset * P.TX, 0.0)
    return (offset * P.TX, P.TY)


def _cue_rails_before_contact(shot) -> list[str]:
    """Cue cushions encountered before the cue first contacts any ball."""
    def pos_at(bid, t):
        sts = shot.balls[bid].history.states
        st = min(sts, key=lambda x: abs(x.t - t))
        return (float(st.rvw[0][0]), float(st.rvw[0][1]))

    rails = []
    for e in shot.events:
        ids = [a.id for a in e.agents]
        if e.event_type == pt.EventType.BALL_BALL and "cue" in ids:
            break
        if e.event_type in (pt.EventType.BALL_LINEAR_CUSHION,
                            pt.EventType.BALL_CIRCULAR_CUSHION) and "cue" in ids:
            rails.append(P._rail_at(pos_at("cue", e.time)))
    return rails


def _kick_safety_legal(st: dict, ctx: dict, rail: str, stroke) -> tuple[bool, str | None]:
    call = {"kind": "safe", "ball": None, "route": "kick", "stroke": stroke}
    shot = P.simulate(st, stroke)
    if shot is None:
        return False, "physics simulation failed"
    rails = _cue_rails_before_contact(shot)
    if not rails:
        return False, "cue contacts a ball before any cushion"
    if rails[0] != rail:
        return False, f"cue contacts rail {rails[0]} before requested rail {rail}"
    res = P.summarize(shot, st)
    j = P.adjudicate(st, ctx, call, res)
    return bool(j["legal"]), j.get("reason")


def compile_kick_safety(st: dict, action: dict, ctx: dict) -> dict:
    rail = str(action.get("rail", "")).upper()
    if rail not in ("L", "R", "B", "T"):
        raise SemanticError("kick safety requires rail L, R, B, or T")
    offset = _number(action.get("rail_offset", 0.5), "rail_offset")
    if not 0.05 <= offset <= 0.95:
        raise SemanticError("rail_offset must be in [0.05, 0.95]")
    v, a, b = _stroke_params(action)
    c = P.cue_xy(st)
    phi0 = P.phi_towards(c, _rail_target(rail, offset))
    # Cushion-first safeties have wider windows than pots. Keep the closest
    # aim that actually makes legal contact rather than silently choosing a
    # different strategic target.
    for d in (0.0, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0):
        stroke = ((phi0 + d) % 360.0, v, a, b)
        legal, _ = _kick_safety_legal(st, ctx, rail, stroke)
        if legal:
            return call_to_wire({"kind": "safe", "route": "kick", "stroke": stroke})
    raise SemanticError("no legal kick safety found within 2 degrees of the requested rail target")


def compile_safety(st: dict, turn: dict, action: dict, ctx: dict) -> dict:
    route = str(action.get("route", "direct")).lower()
    if route == "kick":
        return compile_kick_safety(st, action, ctx)
    if route != "direct":
        raise SemanticError("safety route must be direct or kick")
    ball = str(action.get("ball", ""))
    legal = set(turn["legal_targets"])
    if ball not in legal:
        raise SemanticError(f"ball {ball!r} is not legal (legal: {sorted(legal, key=int)})")
    contact = _number(action.get("contact", 0.0), "contact")
    if not -1.0 <= contact <= 1.0:
        raise SemanticError("contact must be in [-1, 1]")
    v, a, b = _stroke_params(action)
    c = P.cue_xy(st)
    bb = st["balls"][ball]
    B = (bb["x"], bb["y"])
    if not P._seg_clear(c, B, st, {ball, "cue"}):
        raise SemanticError(f"direct safety contact on {ball} is blocked; use route='kick' with a rail target")
    d = math.dist(c, B) or 1.0
    px, py = -(B[1] - c[1]) / d, (B[0] - c[0]) / d
    aim = (B[0] + px * contact * 2 * P.BALL_R,
           B[1] + py * contact * 2 * P.BALL_R)
    phi = P.phi_towards(c, aim)
    stroke = (phi, v, a, b)
    call = {"kind": "safe", "ball": ball, "route": "direct", "stroke": stroke}
    legal, reason = _safety_legal(st, ctx, ball, stroke, require_first=True)
    if not legal:
        raise SemanticError(f"requested safety is not legal: {reason}")
    return call_to_wire(call)


def compile_action(turn: dict, action: dict) -> dict:
    """Compile one semantic JSON action into a validated wire action."""
    if not isinstance(action, dict):
        raise SemanticError("action must be a JSON object")
    phase = turn["phase"]
    if phase == "break":
        raise SemanticError("semantic break compilation is not supported")
    st = E.to_state(turn)
    cue_wire = None
    if phase.startswith("ball_in_hand"):
        try:
            xy = (_number(action["cue"]["x"], "cue.x"),
                  _number(action["cue"]["y"], "cue.y"))
        except KeyError:
            raise SemanticError(f"phase {phase} requires cue {{x, y}}") from None
        kitchen = phase == "ball_in_hand_kitchen"
        if not P.placement_ok(st, xy, kitchen):
            raise SemanticError("cue placement is off the table, overlapping a ball, or outside the kitchen")
        st = P.with_cue(st, xy)
        cue_wire = {"x": xy[0], "y": xy[1]}
    elif "cue" in action:
        raise SemanticError("cue placement is only valid with ball in hand")
    kind = str(action.get("type", action.get("kind", ""))).lower()
    ctx = ctx_for(turn)
    if kind == "pot":
        wire = compile_pot(st, turn, action)
    elif kind in ("safety", "safe"):
        wire = compile_safety(st, turn, action, ctx)
    else:
        raise SemanticError("type must be pot or safety")
    if cue_wire is not None:
        wire["cue"] = cue_wire
    # compile_action must never emit an action the authoritative parser rejects.
    E._shim_match(turn).parse(wire)
    return wire


def infer_wire_route(turn: dict, wire: dict) -> dict:
    """Infer route/rail/via intent metadata lost by the minimal wire format.

    Used for compiler validation. Unknown or non-making strokes conservatively
    default to direct.
    """
    out = {"route": "direct"}
    try:
        call = E._shim_match(turn).parse(wire)
    except Exception:  # noqa: BLE001 - validation metadata fallback
        return out
    if call.get("kind") != "pot":
        return out
    st = E.to_state(turn)
    if call.get("cue_place"):
        st = P.with_cue(st, call["cue_place"])
    shot = P.simulate(st, call["stroke"])
    if shot is None:
        return out
    res = P.summarize(shot, st)
    ball, pocket = call["ball"], call["pocket"]
    if res is None or res["pm"].get(ball) != pocket or "cue" in res["pm"]:
        return out
    info = _classify_route_precise(shot, ball, pocket)
    route = info["route"]
    out["route"] = route
    if route == "kick" and len(info["cue_rails"]) == 1:
        out["rail"] = info["cue_rails"][0]
    elif route == "bank" and len(info["rails"]) == 1:
        out["rail"] = info["rails"][0]
    elif route == "combo" and info.get("first") != ball:
        out["via"] = info.get("first")
    return out


def semantic_from_wire(wire: dict, route: str = "direct", rail=None, via=None) -> dict:
    """Lossy wire -> semantic conversion for compiler round-trip validation."""
    if not wire.get("call"):
        raise SemanticError("safety wires do not carry enough intent to invert")
    st = wire["stroke"]
    out = {"type": "pot", "ball": str(wire["call"]["ball"]),
           "pocket": wire["call"]["pocket"], "route": route,
           "speed": st["speed"], "side": st.get("side", 0.0),
           "vertical": st.get("vertical", 0.0)}
    if rail is not None:
        out["rail"] = rail
    if via is not None:
        out["via"] = via
    if wire.get("cue"):
        out["cue"] = copy.deepcopy(wire["cue"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--positions", help="positions.jsonl for compiler round-trip validation")
    ap.add_argument("--limit", type=int, default=5)
    args = ap.parse_args()
    if not args.positions:
        print(json.dumps(action_schema(), indent=2))
        return
    import diagnostic  # local validation-only import
    positions = [json.loads(x) for x in open(args.positions)][:args.limit]
    rows = []
    for pos in positions:
        turn = pos["turn"]
        wire = pos.get("harvest_action")
        if not wire or not wire.get("call") or turn["phase"] != "shoot":
            rows.append({"position_id": pos["position_id"], "skipped": True})
            continue
        try:
            sem = semantic_from_wire(wire, **infer_wire_route(turn, wire))
            compiled = compile_action(turn, sem)
            base = diagnostic.score_wire(turn, wire, 12, 12345)["mean_value"]
            comp = diagnostic.score_wire(turn, compiled, 12, 12345)["mean_value"]
            rows.append({"position_id": pos["position_id"], "target": wire["call"],
                         "phi_delta": abs((compiled["stroke"]["phi"] - wire["stroke"]["phi"] + 180) % 360 - 180),
                         "base_value": base, "compiled_value": comp,
                         "value_delta": comp - base})
        except Exception as e:  # noqa: BLE001 - validation report, not control flow
            rows.append({"position_id": pos["position_id"], "error": str(e)})
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
