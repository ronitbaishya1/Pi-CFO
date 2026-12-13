# REV09X7D2A — Source-grounded architecture specification

## Provenance

- Branch: `pof-revision`
- Local HEAD: `2ce0bd121c373176803192694d7d022091d6d99c`
- REV09X7C7 tag commit: `4eac719f94f37999dc2b3e78d9aebd2c510331a7`
- All source hashes match inspected `pof-revision` sources: `True`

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
