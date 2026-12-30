"""$0 adversarial contract gate. Runs against the local release library, on CPU.

Without a checkpoint the comparison trains a small policy for two real PPO
updates. The comparison tests reward signal and mask soundness, not mastery.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import ctypes as ct
import inspect
import io
import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import (ARG_SLICES, ENT_END, ENT_FEAT, IDS, INV_END, MASKS, MOVE_VERBS,
               OBS, OBS_SPEC, PRIV_OBS, SELF_END)
from .env import (DstNativePool, DstPoolObsSpec, MultiScenarioPool, NativeAction, SCENARIOS,
                  library_path, validate_actions, validate_masks)


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _reject(expected, call):
    try:
        call()
    except expected:
        return
    raise RuntimeError(f"{call} did not reject invalid input with {expected.__name__}")


def abi_gate(lib_path):
    sizes = ct.sizeof(DstPoolObsSpec), ct.sizeof(NativeAction)
    _require(sizes == (52, 4), "ABI size drift")
    with DstNativePool(lib_path, 2) as pool:
        spec = pool.spec.as_tuple()
        _require(spec == OBS_SPEC, "ABI field drift")
        _require(all(not a.flags.writeable for a in pool.views), "writable native storage")
    return dict(spec_bytes=sizes[0], action_bytes=sizes[1], fields=spec)


def ffi_adversaries(lib_path):
    for kwargs in (dict(num_envs=0), dict(num_envs=4097), dict(seed=-1), dict(seed=2**64),
                   dict(scenario=-1), dict(scenario=4), dict(num_envs=2**32 + 2)):
        _reject(ValueError, lambda: DstNativePool(lib_path, **kwargs))
    for kwargs in (dict(num_envs=True), dict(seed=1.2), dict(scenario=False)):
        _reject(TypeError, lambda: DstNativePool(lib_path, **kwargs))
    pool = DstNativePool(lib_path, 2)
    with pool:
        _reject(AttributeError, lambda: setattr(pool, "_owner", None))
        _reject(AttributeError, lambda: setattr(pool, "_num_envs", 9))
        _reject(AttributeError, lambda: delattr(pool, "_config"))
        _reject(TypeError, lambda: copy.copy(pool))
        _reject(TypeError, lambda: copy.deepcopy(pool))
        _reject(TypeError, lambda: pickle.dumps(pool))
        _reject(TypeError, pool.__reduce__)
        _reject(ValueError, lambda: pool.views[0].setflags(write=True))
        _reject(ValueError, lambda: pool.step(np.zeros((3, 4), np.uint8)))
        _reject(TypeError, lambda: pool.step(np.zeros((2, 4), np.int32)))
        _reject(ValueError, lambda: pool.reset(np.zeros(1, np.uint8)))
        _reject(TypeError, lambda: pool.reset(np.zeros(2, np.bool_)))
        _reject(TypeError, lambda: pool.reset(seeds=np.zeros(2, np.int64)))
        _reject(ValueError, lambda: pool.reset(seeds=np.zeros(1, np.uint64)))
        misaligned = np.ndarray((2,), np.uint64, buffer=bytearray(17), offset=1)
        _reject(ValueError, lambda: pool.reset(seeds=misaligned))
        before = pool.reset()
        bad = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], np.uint8)
        _reject(RuntimeError, lambda: pool.step(bad))
        _require(all(np.array_equal(x, y) for x, y in zip(before, pool.views)), "non-atomic action rejection")
    pool.close()
    _reject(RuntimeError, pool.reset)
    _reject(RuntimeError, lambda: pool.step(np.zeros((2, 4), np.uint8)))


def optimized_ffi_gate(lib_path):
    code = ("import sys; from sim.native_train.truth_gate import ffi_adversaries; "
            "sys.exit(1) if __debug__ else ffi_adversaries(sys.argv[1])")
    subprocess.run([sys.executable, "-O", "-W", "error", "-c", code, str(library_path(lib_path))],
                   cwd=Path(__file__).resolve().parents[2], check=True)
    return dict(optimized=True, bounds=True, immutable=True, noncopyable=True)


def adversarial_batch(n=3):
    """All nine verbs, nonuniform pair fanout, and both extreme slot indices."""
    import torch
    gen = torch.Generator().manual_seed(111)
    obs = torch.randn(n, OBS, generator=gen) * 0.35
    obs[:, 11] = 1
    obs[:, SELF_END:INV_END:32] = 1
    obs[:, INV_END:ENT_END:ENT_FEAT] = 1
    obs[:, ENT_END::8] = 1
    ids = torch.randint(1, 2**32, (n, IDS), generator=gen)
    masks = torch.zeros(n, MASKS, dtype=torch.uint8)
    masks[:, [0, 2, 8]] = 1
    masks[:, 9:18] = 1
    for v, sl in enumerate(ARG_SLICES, 1):
        if v in (6, 7):
            matrix = masks[:, sl].reshape(n, 32, 32)
            matrix[:, 0, [1, 2, 31]] = 1
            matrix[:, 31, 0] = 1
            matrix[:, v, [2, 17]] = 1
        else:
            masks[:, [sl.start, sl.start + v, sl.stop - 1]] = 1
    return obs, ids, masks


def enumerate_legal(mask):
    """Enumerate canonical physical actions, independently of torch factorization."""
    for v in np.flatnonzero(mask[9:18]):
        moves = np.flatnonzero(mask[:9]) if v in MOVE_VERBS else [0]
        if not v:
            args = [(0, 0)]
        elif v in (6, 7):
            args = np.argwhere(mask[ARG_SLICES[v - 1]].reshape(32, 32))
        else:
            args = [(j, 0) for j in np.flatnonzero(mask[ARG_SLICES[v - 1]])]
        for move in moves:
            for a, b in args:
                yield move, v, a, b


def entropy_gate(actor):
    import torch
    obs, ids, masks = adversarial_batch()
    # Fully populated masks admit 2,721 distinct decisions. The sparse rows
    # above also exercise conditional masks with asymmetric destination counts.
    dense = torch.ones_like(masks[0])
    dense[ARG_SLICES[5]].reshape(32, 32).fill_diagonal_(0)
    cases = [*zip(obs, ids, masks), (obs[0], ids[0], dense)]
    max_diff, mass_error, total = 0., 0., 0
    with torch.no_grad():
        for o, i, m in cases:
            actions = torch.tensor(list(enumerate_legal(m.numpy())), dtype=torch.uint8)
            total += len(actions)
            log_probs, entropies = [], []
            for chunk in actions.split(64):
                n = len(chunk)
                out = actor(o.expand(n, -1), i.expand(n, -1), m.expand(n, -1), actions=chunk)
                log_probs.append(out["log_prob"])
                entropies.append(out["entropy"])
                _require(torch.equal(chunk, out["actions"]), "action changed when rescored")
                _require(torch.allclose(out["entropy"], out["ent_verb"] + out["ent_move"] + out["ent_arg"]),
                         "component entropy mismatch")
                _require(torch.equal(out["move_active"], torch.isin(chunk[:, 1], torch.tensor(MOVE_VERBS))),
                         "move eligibility mismatch")
            lp = torch.cat(log_probs)
            joint = -(lp.exp() * lp).sum()
            mass_error = max(mass_error, abs(lp.exp().sum().item() - 1))
            max_diff = max(max_diff, (torch.cat(entropies).double() - joint).abs().max().item())
    _require(max_diff < 1e-6 and mass_error < 1e-6, f"joint entropy error {max_diff}, mass error {mass_error}")
    return dict(max_diff=max_diff, mass_error=mass_error, actions=total, verbs=9)


def isolation_gate(model):
    import torch
    _require("priv_obs" not in inspect.signature(model.actor.forward).parameters, "privileged actor API")
    _require(set(model.actor.parameters()).isdisjoint(model.critic.parameters()), "shared critic parameters")
    batch = adversarial_batch()
    priv = torch.randn(len(batch[0]), PRIV_OBS)
    with torch.no_grad():
        a = model(*batch, deterministic=True, priv_obs=priv)
        priv.mul_(-3).add_(1)
        b = model(*batch, deterministic=True, priv_obs=priv)
        public = set(a) - {"value", "value_logits", "next_critic_hx"}
        _require(all(torch.equal(a[k], b[k]) for k in public), "privileged change leaked into actor")
        critic_change = (a["value"] - b["value"]).abs().max().item()
        _require(critic_change > 0, "privileged critic failed positive control")
    return dict(actor_max_delta=0., critic_max_delta=critic_change, checked=sorted(public))


def extreme_gate():
    import torch
    from .model import masked_log_probs_and_entropy
    checked = []
    for dtype, scale in ((torch.float32, 3e38), (torch.bfloat16, 3e38), (torch.float16, 6e4)):
        for validate in (True, False):
            x = torch.tensor([[scale, -scale, torch.nan, torch.inf, -torch.inf],
                              [torch.nan, torch.inf, -torch.inf, 0., 0.]], dtype=dtype, requires_grad=True)
            mask = torch.tensor([[True, True, False, False, False], [False] * 5])
            lp, p, h = masked_log_probs_and_entropy(x, mask, torch.tensor([True, False]),
                                                   validate_inputs=validate)
            _require(lp.dtype == torch.float64 and lp[0, 1] == -2 * x[0, 0].double(), "log-probability overflow")
            _require(all(torch.isfinite(t).all() for t in (lp, p, h)), "non-finite masked output")
            (lp[0, 1] + h.sum()).backward()
            _require(torch.isfinite(x.grad).all() and (x.grad[~mask] == 0).all(), "non-finite or leaking gradient")
        checked.append(str(dtype))
    _reject(ValueError, lambda: masked_log_probs_and_entropy(
        torch.tensor([[torch.nan]]), torch.tensor([[True]])))
    return dict(finite_gradients=True, dtypes=checked, illegal_nan_inf=True)


def random_actions(masks, rng):
    """Independent, uniform-per-conditional sampler for the random control."""
    actions = np.zeros((len(masks), 4), np.uint8)
    for i, mask in enumerate(masks):
        v = int(rng.choice(np.flatnonzero(mask[9:18])))
        actions[i, 1] = v
        if v in MOVE_VERBS:
            actions[i, 0] = rng.choice(np.flatnonzero(mask[:9]))
        if v in (6, 7):
            matrix = mask[ARG_SLICES[v - 1]].reshape(32, 32)
            src = rng.choice(np.flatnonzero(matrix.any(-1)))
            actions[i, 2:] = (src, rng.choice(np.flatnonzero(matrix[src])))
        elif v:
            actions[i, 2] = rng.choice(np.flatnonzero(mask[ARG_SLICES[v - 1]]))
    return actions


def policy_sanity(lib_path, actor, steps=64):
    import torch
    from .eval import VAL_SEED_MIN, client_tensors
    rng = np.random.default_rng(131)
    torch.manual_seed(131)
    results = {}
    with MultiScenarioPool.for_shard("all", 16, lib_path=lib_path) as pool, torch.no_grad():
        for name in ("random", "trained"):
            seeds = np.arange(VAL_SEED_MIN, VAL_SEED_MIN + pool.num_envs, dtype=np.uint64)
            batch = pool.reset(seeds=seeds)
            hx = done = None
            episodes = np.zeros(pool.num_envs, np.int64)
            rewards = np.zeros((steps, pool.num_envs))
            counts = np.zeros(9, dtype=np.int64)
            for t in range(steps):
                obs, ids, masks = batch
                _require(np.isfinite(obs).all(), f"non-finite {name} observation at step {t}")
                validate_masks(masks)
                if name == "random":
                    actions = random_actions(masks, rng)
                else:
                    out = actor(*client_tensors(batch, "cpu"), hx=hx, done_mask=done, validate_inputs=False)
                    hx = out["next_hx"]
                    actions = out["actions"].numpy()
                    for key in ("log_prob", "entropy", "verb_probs", "move_probs"):
                        _require(torch.isfinite(out[key]).all(), f"non-finite {key}")
                validate_actions(actions, masks)
                counts += np.bincount(actions[:, 1], minlength=9)
                o, i, m, reward, dones = pool.step(actions)
                _require(np.isfinite(o).all() and np.isfinite(reward).all(), f"non-finite transition at {t}")
                batch = o, i, m
                rewards[t] = reward
                episodes += dones
                done = torch.from_numpy(dones)
                if dones.any():
                    batch = pool.reset(dones, seeds + episodes.astype(np.uint64) * pool.num_envs)
            _require(np.ptp(rewards) > 0, f"{name} received no reward variation")
            by_scenario = {}
            for spec, span in zip(SCENARIOS, pool.slices, strict=True):
                r = rewards[:, span]
                by_scenario[spec.name] = dict(mean_return=float(r.sum(0).mean()), nonzero=int(np.count_nonzero(r)))
            results[name] = dict(actions=int(counts.sum()), verb_counts=counts.tolist(), scenarios=by_scenario)
    for s in SCENARIOS:
        _require(any(result["scenarios"][s.name]["nonzero"] for result in results.values()),
                 f"no reward signal for {s.name}")
    return dict(**results, illegal_actions=0, nonfinite_obs=0)


def run_truth_gate(lib_path=None, checkpoint=None):
    import torch
    from .model import DstNativeV1ActorCritic, ModelConfig, load_checkpoint
    from .ppo import PPOConfig, train_ppo
    path = library_path(lib_path)
    torch.manual_seed(42)
    config = ModelConfig(d_model=64, gru_dim=64, n_layers=1)
    model = DstNativeV1ActorCritic(config).eval()
    report = {
        "abi": abi_gate(path),
        "ffi": optimized_ffi_gate(path),
        "entropy": entropy_gate(model.actor),
        "zero_cheat": isolation_gate(model),
        "extreme_logits": extreme_gate(),
    }
    if checkpoint is None:
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
            cfg = PPOConfig(shard="all", num_envs=8, total_steps=256, rollout_len=16, bptt_len=8,
                            ppo_epochs=2, num_minibatches=2, eval_steps=8, eval_episodes=1,
                            device="cpu", model=config, lib_path=path, out_dir=Path(out))
            train_ppo(cfg)
            trained, state = load_checkpoint(Path(out) / "latest.pt")
            _require(any(not torch.equal(x, y) for x, y in zip(model.actor.parameters(), trained.actor.parameters())),
                     "training did not change any actor weights")
    else:
        trained, state = load_checkpoint(checkpoint)
    _require(state.get("update", 0) > 0, "comparison requires a trained checkpoint")
    report["policy"] = policy_sanity(path, trained.actor.eval())
    report["policy"]["training_updates"] = state["update"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib-path", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args(argv)
    report = run_truth_gate(args.lib_path, args.checkpoint)
    print(json.dumps(report, allow_nan=False, indent=2))
    print(f"$0 Adversarial Truth Gate PASS ({len(report)}/6)")


if __name__ == "__main__":
    main()
