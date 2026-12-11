"""Reference agents and the spec -> agent factory used by match.py.

Every agent is a callable `turn -> action` (see example_agent.py). Seeds follow the
original evaluation harness (poolspike/judge_net.py): the first agent of a match gets
crc32(f"{seed}{seat}"), the second crc32(f"o{seed}{seat}"), so a match here
reproduces the published numbers game for game.

  greedy        bundled baseline: easiest geometric pot, no search
  lite          EV search, budget preset
  ev            noise-aware expected-value search (pool8/policy.py, POLICY.md)
  ev:K          EV with its search scaled by K: shortlist, finalists and noisy
                samples per pot and per safety, each x K, rounded
  cc[:mult]     CueCard rebuild (ref/cuecard.py); mult scales its search budget
  poolspike     Poolspike: the one-ply search below, then stroke refinement of
                every finalist on shared noise draws (ref/poolspike_search.py,
                weights ref/nets/poolspike.npz). `refine_all`, its name in the
                logs, is an alias.
  oneply        Poolspike's one-ply search alone: hand-written candidates + noisy
                simulations, judged by a value net trained by 19 rounds of
                self-play (ref/poolspike_player.py). About a quarter of the CPU.
  oneply:L,T,N0,N1  the one-ply search with a larger search: L aim lanes,
                shortlist T, N0 + N1 noisy plays (standard: 5,6,4,20).
                `oneply_x` is oneply:10,16,8,120, at Poolspike's CPU.
  rla_late      an earlier version of Poolspike: refine the best shot; with 4 or
                fewer balls left, refine the top 3 and look two shots ahead.
  n5:<npz>      any ShotNet5 weights file
  py:<file.py>:<factory>   your agent: factory(seed=int, seat=str)
"""
from __future__ import annotations

import importlib.util
import os
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
POOLSPIKE = os.path.join(HERE, "ref", "nets", "poolspike.npz")


def _seed(seed, seat, role):
    return zlib.crc32(f"{'' if role == 'a' else 'o'}{seed}{seat}".encode())


def make(spec: str, seed: int, seat: str, role: str = "a"):
    from rl import env as ENV
    s = _seed(seed, seat, role)
    if spec in ("greedy", "lite", "ev"):
        return ENV.make_policy(spec)
    if spec.startswith("ev:"):
        from dataclasses import replace
        import policy as P
        k, base = float(spec[3:]), P.PRESETS["ev"]
        P.PRESETS[spec] = replace(base, shortlist=round(base.shortlist * k), finalists=round(base.finalists * k),
                                  n_pot_mc=round(base.n_pot_mc * k), n_safe_mc=round(base.n_safe_mc * k))
        os.environ["POOL_WORKERS"] = "1"
        return ENV.search_policy(spec)
    if spec == "cc" or spec.startswith("cc:"):
        import cuecard
        return cuecard.CueCard(spec, seed=s).act
    if spec == "oneply_x":
        spec = "oneply:10,16,8,120"
    if spec in ("poolspike", "refine_all", "oneply", "rla_late") or spec.startswith(("n5:", "oneply:")):
        import poolspike_player
        from rl import encode as E
        knobs = {}
        if spec in ("poolspike", "refine_all"):
            import poolspike_search
            me = poolspike_search.Poolspike(POOLSPIKE, seed=s)
        elif spec == "rla_late":
            import poolspike_search
            me = poolspike_search.RefineLate(POOLSPIKE, seed=s)
        else:
            me = poolspike_player.ShotNet5(spec[3:] if spec.startswith("n5:") else POOLSPIKE, seed=s)
            if spec.startswith("oneply:"):
                knobs = dict(zip(("LANES", "TOP", "NOISY0", "NOISY1"), map(int, spec[7:].split(","))))

        def play(turn):
            old = {k: getattr(poolspike_player, k) for k in knobs}
            for k, v in knobs.items():
                setattr(poolspike_player, k, v)
            try:
                return me.act(turn)
            finally:
                for k, v in old.items():
                    setattr(poolspike_player, k, v)

        def act(turn):
            # record the judge's win chance for the position before each shot
            # (for calibration checks); the move itself is unchanged
            ph = turn["phase"]
            if ph != "break" and me.vnet is not None:
                try:
                    act.judge.append((turn["shot_no"], me.vnet(E.to_state(turn), E.GROUPS[turn["my_group"]],
                                                              E.GROUPS[turn["opp_group"]], ph.startswith("ball_in_hand"),
                                                              ph == "ball_in_hand_kitchen")))
                except Exception:
                    pass
            return play(turn)
        act.judge = []
        act.stats = getattr(me, "stats", None)
        return act
    if spec.startswith("py:"):
        path, _, name = spec[3:].rpartition(":")
        mod_spec = importlib.util.spec_from_file_location(
            "user_agent_" + str(abs(hash(path))), os.path.abspath(path))
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        obj = getattr(mod, name)(seed=s, seat=seat)
        return obj.act if hasattr(obj, "act") else obj
    raise ValueError(f"unknown agent spec {spec!r}")
