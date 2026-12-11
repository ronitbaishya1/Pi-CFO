"""REV-02G v2: optimized adaptive equilibrium subtraction gate for frozen PI-CFO.

Place beside rev02_equilibrium.py and rev02f_hard_wb.py.
Methods:
  original       : N_theta(q)
  subtract_fixed : N_theta(q) - N_theta(q_eq)
  gate_tau_*     : N_theta(q) - alpha(q) N_theta(q_eq),
                   alpha=exp[-(rho(q,q_eq)/tau)^2].

The gate is recomputed at every RK4 stage. No training or checkpoint writes.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "false")

import h5py
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import rev02f_hard_wb as wb

base = wb.base
EXPECTED = wb.EXPECTED


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["equilibrium", "perturb", "id"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--checkpoint", type=Path, default=base.DEFAULT_CKPT)
    p.add_argument("--step", type=int, default=180)
    p.add_argument("--dataset", type=Path, default=base.DEFAULT_DATA)
    p.add_argument("--references", type=Path)
    p.add_argument("--cases", nargs="+", choices=base.TERRAIN_NAMES, default=["gaussian"])
    p.add_argument("--eta", nargs="+", type=float, default=[1.5])
    p.add_argument("--eps", nargs="+", type=float, default=[1e-4, 1e-3, 1e-2, 1e-1])
    p.add_argument("--taus", nargs="+", type=float, default=[0.005, 0.01, 0.02, 0.05])
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--reference-eta", type=float, default=1.5)
    p.add_argument("--tfinal", type=float, default=20.0)
    p.add_argument("--output-dt", type=float, default=0.02)
    p.add_argument("--substeps", type=int, default=4)
    p.add_argument("--progress-every", type=int, default=50)
    p.add_argument("--max-abs-state", type=float, default=100.0)
    p.add_argument("--allow-different-checkpoint", action="store_true")
    a = p.parse_args()
    if a.mode == "perturb" and a.references is None:
        p.error("--references is required for perturb mode")
    if min(a.taus) <= 0 or min(a.substeps, a.samples, a.progress_every) < 1:
        p.error("taus, substeps, samples and progress interval must be positive")
    if a.output_dt <= 0 or a.tfinal <= 0:
        p.error("tfinal and output-dt must be positive")
    if a.mode == "equilibrium" and not np.isclose(
        round(a.tfinal / a.output_dt) * a.output_dt, a.tfinal
    ):
        p.error("tfinal must be an integer multiple of output-dt")
    return a


def method_names(a):
    # Keep the original and fixed-subtraction baselines in every mode so
    # equilibrium, perturbation, and ID comparisons are directly paired.
    return ["original", "subtract_fixed"] + [f"gate_tau_{t:g}" for t in a.taus]


def method_tau(method):
    if method.startswith("gate_tau_"):
        return float(method[len("gate_tau_"):])
    return None


def equilibrium_state(b, eta):
    q = np.zeros((base.N, base.N, 3), dtype=np.float32)
    q[..., 0] = np.float32(eta) - np.asarray(b, dtype=np.float32)
    if not np.isfinite(q).all() or q[..., 0].min() <= 0:
        raise ValueError(f"Not a fully wet equilibrium: eta={eta}")
    return q


def normalized_distance_np(q, eq, eta_scale):
    d = np.asarray(q, dtype=np.float64) - np.asarray(eq, dtype=np.float64)
    hs = max(float(eta_scale), 1e-6)
    ms = hs * np.sqrt(hs)  # g=1, so h*sqrt(g*h)
    rho2 = np.mean((d[..., 0] / hs) ** 2
                   + (d[..., 1] / ms) ** 2
                   + (d[..., 2] / ms) ** 2)
    return float(np.sqrt(max(rho2, 0.0)))


def make_interval(model, params, substeps, method, eta_scale):
    tau = method_tau(method)

    def raw(q, t, b):
        tt = jnp.full((q.shape[0],), t, dtype=jnp.float32)
        return model.apply({"params": params}, q, tt, b)

    def alpha(q, eq):
        if method == "subtract_fixed":
            return jnp.float32(1.0)
        delta = q - eq
        hs = jnp.float32(max(float(eta_scale), 1e-6))
        ms = hs * jnp.sqrt(hs)
        rho2 = jnp.mean(
            (delta[..., 0] / hs) ** 2
            + (delta[..., 1] / ms) ** 2
            + (delta[..., 2] / ms) ** 2
        )
        return jnp.exp(-rho2 / jnp.float32(tau * tau))

    @jax.jit
    def interval(q, t, dt, b, eq):
        h = dt / substeps

        def body(i, state):
            ti = t + i * h
            if method == "original":
                k1 = raw(state, ti, b)
                k2 = raw(state + 0.5 * h * k1, ti + 0.5 * h, b)
                k3 = raw(state + 0.5 * h * k2, ti + 0.5 * h, b)
                k4 = raw(state + h * k3, ti + h, b)
            else:
                # The equilibrium reference is identical at RK4 k2 and k3
                # because both stages use the same time. Evaluate it once.
                r1 = raw(eq, ti, b)
                k1 = raw(state, ti, b) - alpha(state, eq) * r1

                tmid = ti + 0.5 * h
                rmid = raw(eq, tmid, b)
                stage2 = state + 0.5 * h * k1
                k2 = raw(stage2, tmid, b) - alpha(stage2, eq) * rmid
                stage3 = state + 0.5 * h * k2
                k3 = raw(stage3, tmid, b) - alpha(stage3, eq) * rmid

                tend = ti + h
                rend = raw(eq, tend, b)
                stage4 = state + h * k3
                k4 = raw(stage4, tend, b) - alpha(stage4, eq) * rend
            return state + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        return jax.lax.fori_loop(0, substeps, body, q)

    return interval


def build_reference_eq(q0, b, eta):
    eq = np.zeros_like(q0, dtype=np.float32)
    eq[..., 0] = np.float32(eta) - np.asarray(b, dtype=np.float32)
    if eq[..., 0].min() <= 0:
        raise ValueError(f"Reference equilibrium is not fully wet at eta={eta}")
    return eq


def run_one(a, method, case, q0, b, times, eta, folder, interval, reference=None, eps=None):
    folder.mkdir(parents=True, exist_ok=False)
    q0 = np.asarray(q0, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32).reshape(base.N, base.N)
    eq0 = build_reference_eq(q0, b, eta)
    eq = jnp.asarray(eq0[None])
    bed = jnp.asarray(b[None, ..., None])
    state = jnp.asarray(q0[None])
    mass0 = float(q0[..., 0].astype(np.float64).sum() * base.DX * base.DY)
    histories = []
    predictions = [q0.copy()]
    timings = []
    status = "completed"
    started = time.perf_counter()
    first_interval = None

    def record(p, t, sec):
        m = base.measure(p, b, eta, mass0, float(t), sec)
        m["max_state_change"] = float(np.max(np.abs(p.astype(np.float64)-q0.astype(np.float64))))
        rho = normalized_distance_np(p, eq0, eta)
        tau = method_tau(method)
        m["gate_rho"] = rho
        m["gate_alpha"] = (1.0 if method == "subtract_fixed" else
                           0.0 if method == "original" else
                           float(np.exp(-((rho / tau) ** 2))))
        return m

    histories.append(record(q0, times[0], 0.0))
    for k in range(1, len(times)):
        tic = time.perf_counter()
        state = interval(state, jnp.float32(times[k-1]),
                         jnp.float32(times[k]-times[k-1]), bed, eq)
        p = wb.sync(state)[0].astype(np.float32)
        sec = time.perf_counter() - tic
        if first_interval is None:
            first_interval = sec
        else:
            timings.append(sec)
        m = record(p, times[k], sec)
        histories.append(m)
        if not m["finite"]:
            status = "nonfinite"
            break
        if m["min_depth"] <= 0:
            status = "nonpositive_depth"
            break
        if m["state_max_abs"] > a.max_abs_state:
            status = "blowup_guard"
            break
        predictions.append(p.copy())
        if k % a.progress_every == 0 or k == len(times)-1:
            print(f"{folder.name}: {k}/{len(times)-1}, t={times[k]:g}, "
                  f"rho={m['gate_rho']:.4e}, alpha={m['gate_alpha']:.4e}, "
                  f"hmin={m['min_depth']:.5g}, elapsed={time.perf_counter()-started:.1f}s",
                  flush=True)

    wb.csv(folder / "history.csv", histories)
    pred = np.asarray(predictions, dtype=np.float32)
    valid_times = np.asarray(times[:len(pred)])
    save = dict(prediction=pred, time=valid_times, bathymetry=b, initial=q0,
                equilibrium=eq0, reference_eta=np.float64(eta))
    if reference is not None:
        save["reference"] = np.asarray(reference[:len(pred)])
    np.savez_compressed(folder / "fields.npz", **save)

    row = dict(case=case, method=method, status=status, reference_eta=float(eta),
               requested_tfinal=float(times[-1]), last_valid_time=float(valid_times[-1]),
               max_state_change=max(r["max_state_change"] for r in histories),
               max_eta_error=max(r["eta_linf"] for r in histories),
               max_momentum=max(r["momentum_linf"] for r in histories),
               max_mass_drift=max(r["mass_rel_drift"] for r in histories),
               min_depth=min(r["min_depth"] for r in histories),
               initial_gate_rho=histories[0]["gate_rho"],
               initial_gate_alpha=histories[0]["gate_alpha"],
               final_gate_rho=histories[-1]["gate_rho"],
               final_gate_alpha=histories[-1]["gate_alpha"],
               first_interval_seconds=first_interval,
               median_warm_interval_seconds=float(np.median(timings)) if timings else None,
               wall_seconds=time.perf_counter()-started,
               attempted_network_evaluations=(len(histories)-1)*a.substeps*
                   (4 if method == "original" else 7),
               bitwise_stationary=bool(status == "completed" and
                   np.array_equal(pred, np.broadcast_to(q0, pred.shape))) if eps is None and reference is None else None)

    if reference is not None:
        r = np.asarray(reference[:len(pred)], dtype=np.float64)
        d = pred.astype(np.float64) - r
        rel = lambda x, y: float(np.linalg.norm(y)/(np.linalg.norm(x)+1e-12))
        row["rel_l2_full"] = rel(r, d) if status == "completed" else None
        row["h_rel_l2_full"] = rel(r[..., 0], d[..., 0]) if status == "completed" else None
        row["hu_rel_l2_full"] = rel(r[..., 1], d[..., 1]) if status == "completed" else None
        row["hv_rel_l2_full"] = rel(r[..., 2], d[..., 2]) if status == "completed" else None
        row["final_reference_rmse"] = float(np.sqrt(np.mean(d[-1]**2)))
        if eps is not None:
            pref = r - eq0[None].astype(np.float64)
            row["perturbation_relative_l2"] = rel(pref, d)
            for c, label in enumerate(("h", "hu", "hv")):
                row[f"{label}_perturbation_relative_l2"] = rel(pref[..., c], d[..., c])
            row["eta_rmse_over_amplitude"] = float(np.sqrt(np.mean(d[..., 0]**2))/eps)
            row["momentum_rmse_over_amplitude"] = float(np.sqrt(np.mean(d[..., 1:]**2))/eps)

    wb.dump(folder / "summary.json", row)
    return row, histories, pred


def plot_group(out, tag, results):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for label, hist in results:
        axes[0].plot([x["time"] for x in hist], [x["eta_linf"] for x in hist], label=label)
        axes[1].plot([x["time"] for x in hist], [x["momentum_linf"] for x in hist], label=label)
        axes[2].plot([x["time"] for x in hist], [x["gate_alpha"] for x in hist], label=label)
    axes[0].set_ylabel("Free-surface deviation (Linf)")
    axes[1].set_ylabel("Momentum (Linf)")
    axes[2].set_ylabel("Equilibrium correction gate alpha")
    for ax in axes:
        ax.set_xlabel("Time")
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    fig.suptitle(tag)
    wb.base.savefig(fig, out, tag + "_diagnostics")


def main():
    a = parse_args()
    out = a.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)

    # Use the same loader and exact architecture as REV-02F.
    data_args = SimpleNamespace(dataset=a.dataset, samples=a.samples,
                                mode="reproduce" if a.mode == "id" else "field")
    data = base.read_test(data_args)
    model, params, info = base.load_model(SimpleNamespace(checkpoint=a.checkpoint, step=a.step))
    if info["parameter_sha256"] != EXPECTED and not a.allow_different_checkpoint:
        raise RuntimeError("Checkpoint fingerprint differs from the submitted REV-02 checkpoint.")

    names = method_names(a)
    interval_cache = {}
    def get_interval(method, eta_scale):
        key = (method, float(eta_scale))
        if key not in interval_cache:
            interval_cache[key] = make_interval(model, params, a.substeps, method, eta_scale)
        return interval_cache[key]
    configuration = {
        **info,
        "mode": a.mode,
        "methods": names,
        "taus": a.taus,
        "jax": jax.__version__,
        "devices": [str(d) for d in jax.devices()],
        "precision": "float32",
        "gate": "alpha=exp(-(rho/tau)^2), rho=normalized RMS distance from fixed q_eq; recomputed at every RK4 stage",
        "scales": "h_scale=eta_star; momentum_scale=eta_star*sqrt(g*eta_star), g=1",
        "rk4_reference_evaluations": "3 per substep for corrected methods; k2 and k3 share the same equilibrium reference time",
        "checkpoint_write": False,
    }
    wb.dump(out / "configuration.json", configuration)

    rows = []
    histories_by_tag = {}

    if a.mode == "equilibrium":
        cases = base.terrain_cases(data[3], data[4], data[1][0])
        times = np.arange(round(a.tfinal/a.output_dt)+1, dtype=np.float64)*a.output_dt
        for terrain in a.cases:
            b = cases[terrain]
            for eta in a.eta:
                q0, _ = base.equilibrium(b, eta)
                q0 = wb.sync(q0)[0]
                tag = f"{terrain}_eta{eta:g}"
                group = []
                for method in names:
                    folder = out / f"{tag}_{method}"
                    row, hist, pred = run_one(a, method, tag, q0, b, times, eta, folder, get_interval(method, eta))
                    rows.append(row)
                    group.append((method, hist))
                    wb.csv(out / "metrics.csv", rows)
                plot_group(out, tag, group)
    elif a.mode == "perturb":
        for terrain in a.cases:
            for eta in a.eta:
                for eps in a.eps:
                    ref_path = a.references / f"{terrain}_eta{eta:g}_eps{eps:g}.npz"
                    if not ref_path.exists():
                        raise FileNotFoundError(f"Missing PyClaw reference: {ref_path}")
                    with np.load(ref_path) as f:
                        reference = f["reference"]
                        q0 = f["initial"].astype(np.float32)
                        b = f["bathymetry"].astype(np.float32)
                        times = f["time"].astype(np.float64)
                    if reference.shape != (len(times), base.N, base.N, 3):
                        raise ValueError(f"Unexpected reference shape in {ref_path}: {reference.shape}")
                    if not np.isclose(times[-1], 1.0) or not np.array_equal(reference[0].astype(np.float32), q0):
                        raise ValueError(f"Reference initial state/time mismatch in {ref_path}")
                    tag = f"{terrain}_eta{eta:g}_eps{eps:g}"
                    group = []
                    for method in names:
                        folder = out / f"{tag}_{method}"
                        row, hist, pred = run_one(a, method, tag, q0, b, times, eta, folder, get_interval(method, eta), reference, eps)
                        rows.append(row)
                        group.append((method, hist))
                        wb.csv(out / "metrics.csv", rows)
                    plot_group(out, tag, group)
    else:  # ID trajectories
        q, b, t, _, _, total = data
        for i in range(len(q)):
            q0 = q[i, 0]
            bed = b[i, ..., 0]
            times = t[i].astype(np.float64)
            tag = f"id_{i:02d}"
            group = []
            for method in names:
                folder = out / f"{tag}_{method}"
                row, hist, pred = run_one(a, method, tag, q0, bed, times,
                                          a.reference_eta, folder, get_interval(method, a.reference_eta), q[i])
                rows.append(row)
                group.append((method, hist))
                wb.csv(out / "metrics.csv", rows)
            plot_group(out, tag, group)

    summary = {
        "mode": a.mode,
        "rows": len(rows),
        "methods": names,
        "by_method": {
            method: {
                "completed": sum(r["method"] == method and r["status"] == "completed" for r in rows),
                "total": sum(r["method"] == method for r in rows),
                "mean_rel_l2": float(np.mean([r["rel_l2_full"] for r in rows
                    if r["method"] == method and r.get("rel_l2_full") is not None]))
                    if any(r["method"] == method and r.get("rel_l2_full") is not None for r in rows) else None,
                "mean_perturbation_relative_l2": float(np.mean([r["perturbation_relative_l2"] for r in rows
                    if r["method"] == method and r.get("perturbation_relative_l2") is not None]))
                    if any(r["method"] == method and r.get("perturbation_relative_l2") is not None for r in rows) else None,
                "mean_median_interval_seconds": float(np.mean([r["median_warm_interval_seconds"] for r in rows
                    if r["method"] == method and r.get("median_warm_interval_seconds") is not None]))
                    if any(r["method"] == method and r.get("median_warm_interval_seconds") is not None for r in rows) else None,
            } for method in names
        },
    }
    wb.dump(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
