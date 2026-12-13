#!/usr/bin/env python3
"""
REV09X7D2A — source-grounded architecture audit.

Read-only: does not train, restore checkpoints, run a PDE solver, or modify
research source files. It verifies the local source files against the
pof-revision GitHub blob SHAs inspected for this audit, extracts Python
symbols, and writes a machine-readable architecture specification.

Python 3.10+; standard library only.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import subprocess
from pathlib import Path

VERSION = "REV09X7D2A_architecture_audit_v1"

# GitHub blob SHAs returned when the pof-revision branch was inspected.
EXPECTED_BLOB_SHAS = {
    "models/geometry_ufno.py": "d44d7931bac9857fd8e1e0279e8dfd4d84fd4246",
    "models/geometry_encoder.py": "78d3e5460bfbbf910882ff3cb8395a002442efb7",
    "cfo.py": "3865b98e203522018fb68cb0ea9df8ffd80de136",
    "bathy_bed_pi_cfo.py": "de8f68018fdbe61a471ab4b8509ee3379214c70e",
    "wb_bathy_bed_pi_cfo.py": "240108bea951275fadcd52f95793a7aa2a93a322",
    "utils/physics_swe_bathy.py": "d0f310fca0420a1a3e5db26d6ec9926fefa20d17",
    "scripts/train_geometry_wb_bathy_bed_pi_cfo.py": "550880bfeede78e91259094240d31216036275af",
    "scripts/pof_revision/rev02_equilibrium.py": "4571de20ef23e9674a74468626cb34a0be5ae42c",
    "scripts/pof_revision/rev02i2_tc_cfo_v1.py": "cdd8761891e69e1f83168c46d3f6194cce16a9ae",
    "scripts/pof_revision/rev02i1_physical_tangent_v1.py": "50bc0ac0f782f6f29b0bcb46d14dbb7ae1db36e5",
    "scripts/pof_revision/rev02h_linearized_operator_v1.py": "228e2a63236d5503c1b32f8660985b3b262bef63",
    "scripts/pof_revision/rev09x6c6e_cfo_vectorfield_v1.py": "500e4a205d0e98e25529e186cc85754ef315e902",
}

REQUIRED_SYMBOLS = {
    "models/geometry_ufno.py": {
        "class": ["GeometryUFNO2d"],
        "function": ["downsample_to_resolution", "upsample_to_resolution"],
        "method": ["GeometryUFNO2d.__call__", "GeometryUFNO2d._encode_geometry",
                   "GeometryUFNO2d._apply_unet_branch"],
    },
    "models/geometry_encoder.py": {
        "class": ["GeometryEncoder2d"],
        "function": ["ensure_geometry_channels", "geometry_ddx", "geometry_ddy",
                     "build_geometry_features"],
        "method": ["GeometryEncoder2d.__call__"],
    },
    "cfo.py": {
        "class": ["ContinuousFlowOperator"],
    },
    "bathy_bed_pi_cfo.py": {
        "class": ["BathymetryBedRegularizedPICFO"],
        "method": ["BathymetryBedRegularizedPICFO.bed_response_loss",
                   "BathymetryBedRegularizedPICFO.loss_components"],
    },
    "wb_bathy_bed_pi_cfo.py": {
        "class": ["WellBalancedBathymetryBedPICFO"],
        "method": ["WellBalancedBathymetryBedPICFO.well_balanced_loss",
                   "WellBalancedBathymetryBedPICFO.loss_components"],
    },
    "utils/physics_swe_bathy.py": {
        "function": ["swe_bathy_fluxes", "well_balanced_bed_source",
                     "swe_bathy_residual", "swe_bathy_physics_loss",
                     "lake_at_rest_state"],
    },
    "scripts/train_geometry_wb_bathy_bed_pi_cfo.py": {
        "function": ["parse_args", "build_backbone", "main"],
    },
    "scripts/pof_revision/rev02_equilibrium.py": {
        "function": ["load_model", "make_functions", "equilibrium"],
    },
    "scripts/pof_revision/rev02i2_tc_cfo_v1.py": {
        "function": ["fv_rhs", "build", "integrate"],
    },
    "scripts/pof_revision/rev02i1_physical_tangent_v1.py": {
        "class": ["Operator"],
        "method": ["Operator.rhs"],
    },
    "scripts/pof_revision/rev02h_linearized_operator_v1.py": {
        "function": ["direction_bank", "references"],
    },
    "scripts/pof_revision/rev09x6c6e_cfo_vectorfield_v1.py": {
        "function": ["eq_state", "flux_rhs", "tangent_checks"],
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha(repo: Path, rel: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "hash-object", rel],
            cwd=repo,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def git_value(repo: Path, args: list[str]) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=repo, text=True,
            stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def collect_definitions(source: str):
    tree = ast.parse(source)
    rows = []

    def walk(node, prefix=""):
        for child in getattr(node, "body", []):
            if isinstance(child, ast.ClassDef):
                rows.append({
                    "kind": "class", "name": child.name,
                    "qualified_name": f"{prefix}{child.name}",
                    "start_line": child.lineno,
                    "end_line": getattr(child, "end_lineno", child.lineno),
                })
                walk(child, f"{prefix}{child.name}.")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                rows.append({
                    "kind": "function" if not prefix else "method",
                    "name": child.name,
                    "qualified_name": f"{prefix}{child.name}",
                    "start_line": child.lineno,
                    "end_line": getattr(child, "end_lineno", child.lineno),
                })
    walk(tree)
    return rows


def check_symbols(rel: str, defs: list[dict]) -> list[str]:
    required = REQUIRED_SYMBOLS.get(rel, {})
    found = {d["qualified_name"] for d in defs}
    missing = []
    for kind, names in required.items():
        for name in names:
            if name not in found:
                missing.append(f"{kind}:{name}")
    return missing


def compact(text: str) -> str:
    return "".join(text.split())


def build_spec(sources: dict[str, str], symbol_rows: list[dict],
               source_rows: list[dict], head: str | None,
               branch: str | None, tag_commit: str | None):
    geometry_source = sources["models/geometry_ufno.py"]
    encoder_source = sources["models/geometry_encoder.py"]
    tc_source = sources["scripts/pof_revision/rev02i2_tc_cfo_v1.py"]
    wb_source = sources["wb_bathy_bed_pi_cfo.py"]
    bed_source = sources["bathy_bed_pi_cfo.py"]
    pde_source = sources["utils/physics_swe_bathy.py"]
    restore_source = sources["scripts/pof_revision/rev02_equilibrium.py"]
    train_source = sources["scripts/train_geometry_wb_bathy_bed_pi_cfo.py"]

    tc_compact = compact(tc_source)
    checks = {
        "tc_formula_present":
            "returnfv(v,t,b,eq)+(raw(eq+v,t,b)-n0-jv)" in tc_compact,
        "neural_jvp_present":
            "jax.jvp(lambdaq:raw(q,t,b),(eq,),(v,))" in tc_compact,
        "fv_tangent_uses_equilibrium_depth":
            "fv_rhs(v,eq[...,0],jnp)" in tc_compact,
        "rk4_integrator_present":
            "k1=rhs(z,ti,b,eq)" in tc_compact and
            "k4=rhs(z+dt*k3,ti+dt,b,eq)" in tc_compact,
        "geometry_features_include_b_bx_by":
            all(x in encoder_source for x in
                ["features = [", "geometry,", "geometry_x,", "geometry_y,"]),
        "geometry_encoder_added_to_lifted_state":
            "z = (z + geometry_latent)" in geometry_source or
            ("z\n            +\n            geometry_latent" in geometry_source),
        "fourier_and_pointwise_branches":
            "self.convs" in geometry_source and "self.ws" in geometry_source,
        "unet_branch_present":
            "self.unets" in geometry_source and "_apply_unet_branch" in geometry_source,
        "bed_response_is_counterfactual":
            "q_t_flat" in bed_source and "zero_bathymetry" in bed_source,
        "wb_loss_penalizes_equilibrium_vector_field":
            "q_t_equilibrium**2" in wb_source,
        "pde_residual_uses_centered_derivatives":
            "ddx_center(fx, dx)" in pde_source and "ddy_center(fy, dy)" in pde_source,
        "lake_at_rest_state_defined":
            "def lake_at_rest_state(" in pde_source,
        "restoration_uses_geometry_ufno":
            "GeometryUFNO2d(" in restore_source,
        "training_script_selects_geometry_ufno":
            '"geometry_ufno"' in train_source,
    }

    source_index = {r["path"]: r for r in source_rows}

    spec = {
        "version": VERSION,
        "repository_branch": branch,
        "local_head": head,
        "milestone_tag_commit": tag_commit,
        "source_files": source_index,
        "source_checks": checks,
        "geometry_ufno_checkpoint_configuration": {
            "model": "GeometryUFNO2d",
            "state_channels": ["h", "hu", "hv"],
            "modes1": 12,
            "modes2": 12,
            "width": 64,
            "num_blocks": 4,
            "num_u_blocks": 2,
            "geometry_width": 16,
            "geometry_depth": 2,
            "dx": "5/64",
            "dy": "5/64",
            "use_time": True,
            "source": "scripts/pof_revision/rev02_equilibrium.py::load_model",
            "note": "These are the explicit settings used to reconstruct the submitted 64x64 checkpoint."
        },
        "geometry_encoding": {
            "input_geometry": "b(x,y)",
            "features": ["b", "b_x", "b_y"],
            "gradient_magnitude": False,
            "derivative_stencil": "One-sided first/last grid rows and centered differences in the interior.",
            "encoder": "Two 3x3 SAME convolutions with GELU, hidden width 16, then a 1x1 projection to width 64.",
            "fusion": "Geometry latent is added to the lifted state/grid/raw-geometry latent.",
            "source": "models/geometry_encoder.py::build_geometry_features and GeometryEncoder2d.__call__; models/geometry_ufno.py::GeometryUFNO2d.__call__"
        },
        "operator_backbone": {
            "lifting_input": ["state q (3 channels)", "normalized 2D grid coordinates (2 channels)", "raw bathymetry c (1 channel)"],
            "lifting": "Dense projection to width 64.",
            "time_conditioning": "Sinusoidal time embedding added to latent features.",
            "blocks": "Four blocks; each has a spectral convolution and a pointwise 1x1 convolution. The final two blocks also add a Mini-U-Net response.",
            "projection": "Dense 128, GELU, Dense 3 state-derivative channels.",
            "source": "models/geometry_ufno.py::GeometryUFNO2d"
        },
        "training_objective": {
            "formula": "L_total = L_CFO + lambda_PDE L_PDE + lambda_bed L_bed + lambda_WB L_WB",
            "cfo": "Conditional flow-matching loss: network vector field is compared with the conditional-path target.",
            "pde": "Variable-bottom 2D SWE residual loss. The implementation uses centered spatial differences for flux divergence and a neighbor-averaged-depth bathymetry source on interior cells.",
            "bed": "Counterfactual bathymetry-response loss: compare N_theta(t,q,b)-N_theta(t,q,0) with the negative bed-slope source in the two momentum channels, holding q and t fixed.",
            "well_balanced": "Lake-at-rest penalty: mean square of N_theta(t,q_eq,b), where q_eq=[eta0-b,0,0].",
            "source": "bathy_bed_pi_cfo.py::loss_components; wb_bathy_bed_pi_cfo.py::well_balanced_loss and loss_components; utils/physics_swe_bathy.py",
            "critical_distinction": "The training PDE residual is not the same operator as the later FV tangent correction. The training residual uses centered finite differences."
        },
        "post_training_tangent_correction": {
            "status": "Frozen-checkpoint inference correction; no retraining in REV-02I2.",
            "coordinates": "v = q - q_eq; q_eq = [eta0-b, 0, 0]. The audited submitted-checkpoint diagnostic uses eta0=1.5.",
            "formula": "N_TC(v,t,b) = F_FV(v; h0) + N_theta(q_eq+v,t,b) - N_theta(q_eq,t,b) - D_q N_theta(q_eq,t,b)[v].",
            "interpretation": [
                "Evaluate the original neural vector field at the perturbed state.",
                "Subtract its equilibrium bias N_theta(q_eq).",
                "Subtract the neural model's local linear response D_q N_theta(q_eq)[v], computed by JAX JVP.",
                "Replace that linear response with the validated finite-volume linearized physical tangent F_FV(v;h0).",
                "Retain the neural nonlinear remainder."
            ],
            "fv_operator": "The REV-02I2 fv_rhs is an algebraic port of the separately validated REV-02I1 fv_linear operator. It uses piecewise-linear reconstructed perturbation states, local acoustic speeds based on sqrt(h0), and a jump-diffusion term. It is a linearized tangent operator, not a full nonlinear SWE solver.",
            "integration": "Classical RK4 with configurable substeps per output interval.",
            "source": "scripts/pof_revision/rev02i2_tc_cfo_v1.py::fv_rhs, build, integrate; scripts/pof_revision/rev02i1_physical_tangent_v1.py::Operator.rhs"
        },
        "ablation_variants": {
            "original": "N_theta(q_eq+v,t,b)",
            "fixed": "N_theta(q_eq+v,t,b)-N_theta(q_eq,t,b)",
            "fv_linear": "F_FV(v;h0)",
            "tc_cfo": "F_FV(v;h0)+neural nonlinear remainder",
            "source": "scripts/pof_revision/rev02i2_tc_cfo_v1.py::build"
        },
        "figure_design_rules": [
            "Show training-time losses and post-training inference correction in separate panels or clearly separated lanes.",
            "Do not depict the FV tangent correction as part of the original neural-network training objective.",
            "Do not label the training SWE residual as a finite-volume discretization; its source uses centered finite differences.",
            "Label F_FV as a linearized finite-volume physical tangent, not a nonlinear finite-volume SWE solver.",
            "Show the equilibrium subtraction and JVP subtraction explicitly before adding the FV tangent.",
            "Keep optional canonical-resolution branches out of the submitted-checkpoint architecture panel unless a separate cross-resolution configuration is being illustrated."
        ],
        "ready_for_diagram": all(checks.values()) and all(r["status"] == "MATCH" for r in source_rows)
    }
    return spec


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--out", type=Path,
                   default=Path("results/pof_revision/REV09X7D2A_architecture_audit_v1"))
    args = p.parse_args()

    repo = args.repo.expanduser().resolve()
    out = (repo / args.out).resolve() if not args.out.is_absolute() else args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    source_rows = []
    sources = {}
    symbol_rows = []
    missing = []
    parse_errors = []

    for rel, expected in EXPECTED_BLOB_SHAS.items():
        path = repo / rel
        if not path.is_file():
            missing.append(rel)
            source_rows.append({
                "path": rel, "exists": False, "status": "MISSING",
                "expected_git_blob_sha": expected
            })
            continue

        content = path.read_text(encoding="utf-8")
        sources[rel] = content
        blob = git_blob_sha(repo, rel)
        status = "MATCH" if blob == expected else "SOURCE_DRIFT"
        row = {
            "path": rel,
            "exists": True,
            "bytes": path.stat().st_size,
            "lines": len(content.splitlines()),
            "sha256": sha256_file(path),
            "git_blob_sha": blob,
            "expected_git_blob_sha": expected,
            "status": status,
        }
        source_rows.append(row)

        try:
            defs = collect_definitions(content)
            for d in defs:
                symbol_rows.append({"path": rel, **d})
            for symbol in check_symbols(rel, defs):
                parse_errors.append(f"{rel}: missing {symbol}")
        except SyntaxError as exc:
            parse_errors.append(f"{rel}: syntax error at line {exc.lineno}: {exc.msg}")

    branch = git_value(repo, ["branch", "--show-current"])
    head = git_value(repo, ["rev-parse", "HEAD"])
    tag_commit = git_value(repo, ["rev-parse", "REV09X7C7-complete^{commit}"])

    source_paths = set(sources)
    expected_paths = set(EXPECTED_BLOB_SHAS)
    missing_symbols = [x for x in parse_errors]
    required_files_present = not missing and source_paths == expected_paths
    all_hashes_match = bool(source_rows) and all(
        r.get("status") == "MATCH" for r in source_rows
    )

    spec = None
    if required_files_present:
        spec = build_spec(
            sources, symbol_rows, source_rows, head, branch, tag_commit
        )

    summary = {
        "version": VERSION,
        "repository": str(repo),
        "branch": branch,
        "head": head,
        "REV09X7C7_tag_commit": tag_commit,
        "expected_source_files": len(EXPECTED_BLOB_SHAS),
        "present_source_files": len(sources),
        "missing_source_files": missing,
        "source_hash_matches": sum(r.get("status") == "MATCH" for r in source_rows),
        "source_drift_files": [
            r["path"] for r in source_rows if r.get("status") == "SOURCE_DRIFT"
        ],
        "missing_or_invalid_symbols": missing_symbols,
        "source_hashes_all_match": all_hashes_match,
        "symbol_checks_pass": not missing_symbols,
        "ready_for_diagram": bool(spec and spec["ready_for_diagram"]),
        "note": (
            "Source-grounded architecture extraction only. No model training, "
            "checkpoint restoration, PDE simulation, or source modification."
        ),
    }

    write_csv(out / "source_manifest.csv", source_rows)
    write_csv(out / "source_symbol_map.csv", symbol_rows)
    if spec is not None:
        (out / "architecture_spec.json").write_text(
            json.dumps(spec, indent=2), encoding="utf-8"
        )

        md = f"""# REV09X7D2A — Source-grounded architecture specification

## Provenance

- Branch: `{branch}`
- Local HEAD: `{head}`
- REV09X7C7 tag commit: `{tag_commit}`
- All source hashes match inspected `pof-revision` sources: `{all_hashes_match}`

## 1. Submitted Geometry-U-FNO backbone

The restored submitted checkpoint is reconstructed as `GeometryUFNO2d` with:
- 3 state channels: `h`, `hu`, `hv`
- Fourier modes: 12 by 12
- latent width: 64
- 4 operator blocks
- 2 U-Net branches
- geometry encoder hidden width: 16
- geometry encoder depth: 2
- `dx = dy = 5/64`
- sinusoidal time conditioning

The model receives the physical state, normalized grid coordinates, and bathymetry. It lifts their concatenation to width 64, adds a learned geometry latent, adds a sinusoidal time embedding, applies four spectral-plus-pointwise blocks, adds Mini-U-Net responses in the final two blocks, and projects to three vector-field channels.

## 2. Geometry encoding

The geometry encoder constructs `[b, b_x, b_y]`. The first and last grid points use one-sided differences; interior points use centered differences. Two 3x3 convolutions with GELU produce a hidden geometry representation, followed by a 1x1 projection to width 64. This latent field is added to the lifted state representation.

## 3. Training-time physical objectives

`L_total = L_CFO + lambda_PDE L_PDE + lambda_bed L_bed + lambda_WB L_WB`.

- `L_CFO`: conditional flow-matching target loss.
- `L_PDE`: variable-bottom SWE residual; centered flux derivatives and a well-balanced bed source.
- `L_bed`: counterfactual bed-response matching with fixed `q` and `t`, comparing the network's bathymetry response with the negative bed-slope source in the momentum channels.
- `L_WB`: mean-square vector field at `q_eq = [eta0-b, 0, 0]`.

**Important:** the training PDE residual uses centered finite differences. It is not the same operator as the later finite-volume tangent correction.

## 4. Post-training tangent correction

For perturbation coordinates `v = q - q_eq`, the frozen-checkpoint REV-02I2 correction is

`N_TC(v,t,b) = F_FV(v; h0) + N_theta(q_eq+v,t,b) - N_theta(q_eq,t,b) - D_q N_theta(q_eq,t,b)[v]`.

The JVP term is calculated with `jax.jvp`. The finite-volume tangent is a linearized operator around the equilibrium depth `h0`, with piecewise-linear reconstruction and a jump-diffusion contribution. It is not a full nonlinear SWE finite-volume solver. The nonlinear neural remainder is retained. The correction is integrated with classical RK4 and configurable substeps.

The audited submitted-checkpoint equilibrium uses `eta0=1.5`, so `q_eq=[1.5-b,0,0]`.

## 5. Ablation variants

- `original`: raw neural vector field.
- `fixed`: raw neural field minus its equilibrium bias.
- `fv_linear`: finite-volume linearized tangent alone.
- `tc_cfo`: finite-volume tangent plus the neural nonlinear remainder.

## 6. Figure construction constraints

1. Separate training-time losses from the post-training inference correction.
2. Do not describe the training PDE residual as finite volume.
3. Label the replacement as a linearized finite-volume physical tangent.
4. Show the equilibrium-bias subtraction and JVP subtraction explicitly.
5. Do not include optional canonical-resolution branches in the submitted-checkpoint architecture panel unless explicitly depicting that separate configuration.

## 7. Source symbol map

See `source_symbol_map.csv` for exact definition line ranges and `source_manifest.csv` for local source fingerprints.
"""
        (out / "architecture_spec.md").write_text(md, encoding="utf-8")

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print(f"\nOUTPUT: {out}")

    if not summary["ready_for_diagram"]:
        raise SystemExit(
            "SOURCE AUDIT NOT READY: inspect source_manifest.csv and "
            "source_symbol_map.csv before drawing the architecture."
        )


if __name__ == "__main__":
    main()
