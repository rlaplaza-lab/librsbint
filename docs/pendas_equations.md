# M7 Literature Gate: Francisco et al. (2016) DFT-IQA & Gimferrer–Salvador (2023)

> **Status: DRAFT FOR USER VERIFICATION (Mandatory Gate per Spec §10.1)**
> No DFT-IQA Fortran code in `src/dft/pendas_2016.f90` will be marked `validated` until the equations, hybrid-functional conventions, and numerical reference checks below are verified against the published articles.

---

## 1. Primary Scientific References

1. **Francisco, E.; Casals-Sainz, J. L.; Rocha-Rinza, T.; Martín Pendás, Á.**
   *"Partitioning the DFT exchange-correlation energy in line with the interacting quantum atoms approach"*,
   *Theor. Chem. Acc.* **135**, 170 (2016). DOI: `10.1007/s00214-016-1921-x`.
2. **Gimferrer, M.; Salvador, P.**
   *"Exact decompositions of the total KS-DFT exchange–correlation energy into one- and two-center terms"*,
   *J. Chem. Phys.* **158**, 234105 (2023). DOI: `10.1063/5.0142778`.

---

## 2. Scientific Scope & Caveats

- Semilocal Kohn–Sham DFT functionals evaluated via Libxc provide an exchange-correlation energy density per particle $\epsilon_{xc}^{\text{semi}}(\mathbf{r})$ such that
  $$E_{xc}^{\text{semi}} = \int_{\mathbb{R}^3} \rho(\mathbf{r})\,\epsilon_{xc}^{\text{semi}}(\mathbf{r})\,d\mathbf{r}.$$
- Integrating $\rho(\mathbf{r})\epsilon_{xc}^{\text{semi}}(\mathbf{r})$ over an atomic basin $\Omega_A$ gives an additive one-center quantity $E_{xc,A}^{\text{semi}}$, **not** a unique interacting two-particle pair-density decomposition.
- The Francisco et al. (2016) scheme is therefore labelled explicitly in all outputs as a **DFT energy-partition convention**:
  - `partition_method = "Francisco2016"`
  - `domain_status = "validated_qtaim"` (for atomic QTAIM basins once reference tables are reproduced)
  - `domain_status = "experimental_non_atomic"` (for ELF or arbitrary non-atomic basins, requiring explicit user opt-in).
- Unsupported nonlocal functionals (e.g., VV10/rVV10 dispersion, range-separated hybrids without explicit range-separated exact exchange in M6, double hybrids with PT2 correlation) **must raise `LIBRSBINT_ERR_UNSUPPORTED`** rather than silently dropping energy terms.

---

## 3. Notation-to-Code Mapping Table

All quantities use Hartree ($E_h$), bohr ($a_0$), and elementary charge ($e$), aligned with [conventions.md](file:///home/laplaza/Software/librsbint/docs/conventions.md).

| Paper Symbol | Definition | `librsbint` Code Symbol | Convention / Notes |
|---|---|---|---|
| $\Omega_A$ | Disjoint 3D basin $A$ | `basin_ids(a)` | Exhaustive QTAIM partition ($\sum_A \chi_A = 1$) |
| $\{\phi_{i,\sigma}^{\text{KS}}\}$ | Occupied Kohn–Sham spin-orbitals | `state%mo_coeff_{alpha,beta}` | Validated $\mathbf{C}_\sigma^T \mathbf{S} \mathbf{C}_\sigma = \mathbf{I}$ |
| $X_{AB}^{\text{KS}}$ | Raw ordered KS determinant exchange matrix $-\sum_\sigma \sum_{i,j} \int_{\Omega_A}\int_{\Omega_B} \frac{\phi_{i\sigma}(1)\phi_{j\sigma}(1)\phi_{i\sigma}(2)\phi_{j\sigma}(2)}{r_{12}}$ | `x_ks(a, b)` | Symmetric raw ordered (`diagonal_includes_half = false`); computed by M6 `compute_hf_exchange_matrix` |
| $V_{x}^{\text{KS}}(A, A)$ | Intra-basin HF-like KS exchange $\frac{1}{2} X_{AA}^{\text{KS}}$ | `vx_ks_intra(a)` | Diagonal includes $\frac{1}{2}$ |
| $V_{x}^{\text{KS}}(A, B)$ | Unordered inter-basin HF-like KS exchange $X_{AB}^{\text{KS}}$ ($A < B$) | `vx_ks_inter(a, b)` | Sum of $(A,B)$ and $(B,A)$ ordered halves: $\frac{1}{2}(X_{AB} + X_{BA}) = X_{AB}$ |
| $E_{x,A}^{\text{KS,add}}$ | Additive atomic HF-like KS exchange $V_x^{\text{KS}}(A,A) + \frac{1}{2}\sum_{B\neq A} V_x^{\text{KS}}(A,B) = \frac{1}{2}\sum_{B} X_{AB}^{\text{KS}}$ | `ex_ks_add(a)` | Satisfies $\sum_A E_{x,A}^{\text{KS,add}} = E_x^{\text{KS}} = \frac{1}{2}\sum_{A,B} X_{AB}^{\text{KS}}$ |
| $E_{xc,A}^{\text{semi}}$ | Basin integral of Libxc semilocal XC energy density $\int_{\Omega_A} \rho(\mathbf{r})\,\epsilon_{xc}^{\text{semi}}(\mathbf{r})\,d\mathbf{r}$ | `exc_semi_basin(a)` | Uses spin-resolved $\rho_\alpha,\rho_\beta$, $\sigma_{\alpha\alpha},\sigma_{\alpha\beta},\sigma_{\beta\beta}$, and $\tau_\sigma$ where required |
| $a_x$ | Global hybrid exact-exchange fraction from Libxc `xc_hyb_exx_coef` (or explicit functional table) | `hyb_exx_frac` | $a_x = 0$ for pure LDA/GGA/meta-GGA; verified against parent KS functional |
| $E_{xc,A}^{\text{DFT}}$ | Additive atomic KS-DFT XC energy $a_x E_{x,A}^{\text{KS,add}} + E_{xc,A}^{\text{semi}}$ | `exc_dft_add(a)` | Satisfies $\sum_A E_{xc,A}^{\text{DFT}} = a_x E_x^{\text{KS}} + E_{xc}^{\text{semi}} = E_{xc}^{\text{DFT}}$ |
| $\lambda_A$ | Atomic scaling factor $E_{xc,A}^{\text{DFT}} / E_{x,A}^{\text{KS,add}}$ | `lambda_scale(a)` | Guarded when $|E_{x,A}^{\text{KS,add}}| < \epsilon_{\text{denom}}$ |
| $V_{xc}^{\text{DFT}}(A, A)$ | Scaled intra-atomic DFT XC energy | `vxc_dft_intra(a)` | $= \lambda_A V_x^{\text{KS}}(A, A)$ |
| $V_{xc}^{\text{DFT}}(A, B)$ | Scaled unordered inter-atomic DFT XC energy ($A < B$) | `vxc_dft_inter(a, b)` | $= \frac{1}{2}(\lambda_A + \lambda_B) V_x^{\text{KS}}(A, B)$ |

---

## 4. Exact Equations & Additivity Proof

### 4.1 Pure Semilocal & Global Hybrid KS-DFT Total XC Energy
For a global hybrid functional (including pure LDA/GGA/meta-GGA as $a_x = 0$):
$$E_{xc}^{\text{DFT}} = a_x E_x^{\text{KS}}[\{\phi_i^{\text{KS}}\}] + E_{xc}^{\text{semi}}[\rho_\alpha, \rho_\beta],$$
where $E_{xc}^{\text{semi}}$ is evaluated directly from Libxc's composite functional (e.g., `XC_HYB_GGA_XC_B3LYP`, `XC_HYB_GGA_XC_PBEH`, `XC_GGA_X_PBE + XC_GGA_C_PBE`, `XC_LDA_X + XC_LDA_C_VWN`) rather than assuming a hardcoded $(1-a_x) E_x + E_c$ formula. When a functional is composed of multiple Libxc IDs with explicit mixing weights $\{c_m\}$,
$$\rho(\mathbf{r})\,\epsilon_{xc}^{\text{semi}}(\mathbf{r}) = \sum_m c_m\,\rho(\mathbf{r})\,\epsilon_m(\mathbf{r}).$$

### 4.2 Additive Atomic Scaling Prescription (Francisco et al., 2016)
Define for each basin $A$:
$$E_{x,A}^{\text{KS,add}} = \frac{1}{2}\sum_{B} X_{AB}^{\text{KS}} = V_x^{\text{KS}}(A, A) + \frac{1}{2}\sum_{B \neq A} V_x^{\text{KS}}(A, B),$$
$$E_{xc,A}^{\text{DFT}} = a_x E_{x,A}^{\text{KS,add}} + E_{xc,A}^{\text{semi}}, \qquad \lambda_A = \frac{E_{xc,A}^{\text{DFT}}}{E_{x,A}^{\text{KS,add}}} = a_x + \frac{E_{xc,A}^{\text{semi}}}{E_{x,A}^{\text{KS,add}}}.$$

Then the intra-basin and unordered inter-basin ($A < B$) DFT XC energies are:
$$V_{xc}^{\text{DFT}}(A, A) = \lambda_A \, V_x^{\text{KS}}(A, A) = \frac{1}{2}\,\lambda_A \, X_{AA}^{\text{KS}},$$
$$V_{xc}^{\text{DFT}}(A, B) = \frac{1}{2}(\lambda_A + \lambda_B)\,V_x^{\text{KS}}(A, B) = \frac{1}{2}(\lambda_A + \lambda_B)\,X_{AB}^{\text{KS}} \qquad (A < B).$$

### 4.3 Exact Additivity & Hybrid-Consistency Check
Summing over all basins and unordered pairs:
$$\sum_A V_{xc}^{\text{DFT}}(A, A) + \sum_{A < B} V_{xc}^{\text{DFT}}(A, B)
= \sum_A \lambda_A V_x^{\text{KS}}(A, A) + \frac{1}{2}\sum_{A \neq B} \frac{\lambda_A + \lambda_B}{2} X_{AB}^{\text{KS}}$$
$$= \sum_A \lambda_A \left[ \frac{1}{2} X_{AA}^{\text{KS}} + \frac{1}{2}\sum_{B \neq A} X_{AB}^{\text{KS}} \right]
= \sum_A \lambda_A E_{x,A}^{\text{KS,add}} = \sum_A E_{xc,A}^{\text{DFT}} = E_{xc}^{\text{DFT}}.$$

Furthermore, separating exact exchange $a_x$ from semilocal scaling $\lambda_A^{\text{semi}} = E_{xc,A}^{\text{semi}} / E_{x,A}^{\text{KS,add}}$ yields the **algebraically identical** partition:
$$V_{xc}^{\text{DFT}}(A, A) = a_x V_x^{\text{KS}}(A, A) + \lambda_A^{\text{semi}} V_x^{\text{KS}}(A, A),$$
$$V_{xc}^{\text{DFT}}(A, B) = a_x V_x^{\text{KS}}(A, B) + \frac{1}{2}\left(\lambda_A^{\text{semi}} + \lambda_B^{\text{semi}}\right) V_x^{\text{KS}}(A, B).$$
Thus exact exchange is never double-counted and pure-HF ($E_{xc}^{\text{semi}} \equiv 0, a_x = 1$) reduces identically to exact HF-IQA ($\lambda_A \equiv 1$).

### 4.4 Near-Zero Denominator Guard
If a basin $A$ is empty or nearly empty ($|E_{x,A}^{\text{KS,add}}| < \epsilon_{\text{denom}}$, default $\epsilon_{\text{denom}} = 10^{-10}\,E_h$):
- Flag basin $A$ in diagnostics (`n_guarded_scaling_basins += 1`).
- Set $\lambda_A = a_x$ for inter-basin scaling terms and assign residual $E_{xc,A}^{\text{semi}}$ directly to $V_{xc}^{\text{DFT}}(A, A)$ (so total additivity $\sum_A V_{xc}(A,A) + \sum_{A<B} V_{xc}(A,B) = E_{xc}^{\text{DFT}}$ still holds identically without `0/0` overflow).

---

## 5. Gimferrer & Salvador (2023) Comparison Notes

Gimferrer & Salvador (*J. Chem. Phys.* **158**, 234105, 2023) compare:
1. **Francisco et al. (2016) atomic scaling DFT-IQA** (above): exact additivity to $E_{xc}^{\text{DFT}}$, simple physical scaling of HF-like KS exchange, known sensitivity when $\lambda_A$ differs significantly between strongly ionic or diffuse basins (or in dissociation limits where KS determinant exchange has static-correlation delocalization).
2. **SM-IQA (Salvador–Mayer IQA)**: partitions semilocal XC via a bond-order-density decomposition without atomic scaling factors (can be added as an optional secondary method `method='dft_smiqa'` in a future release after `Francisco2016` is validated).
3. **Two-electron "zero-error" numerical correction**: redistributes numerical integration discrepancies so reported atomic sums match the parent SCF energy to machine precision.
   - **Design decision for `librsbint`**: Do **NOT** enable silent zero-error redistribution by default, because our strict conservation audit policy (§13.4) requires exposing genuine quadrature/tail errors rather than hiding them via cancellation. If implemented later, it will be an opt-in post-processing diagnostic that always reports the raw uncorrected residual alongside the corrected values.

---

## 6. Libxc C ABI Ingredient Conventions (v7.1.2)

Confirmed against `/home/laplaza/miniconda3/envs/molsymm-psi4/include/xc.h`:
- **Unpolarized (`XC_UNPOLARIZED = 1`)**:
  - `rho(nq)` = total $\rho$
  - `sigma(nq)` = $|\nabla \rho|^2$
  - `tau(nq)` = **positive-definite** $\tau = \frac{1}{2}\sum_i |\nabla \phi_i|^2$ (matches `librsbint`'s exact $\tau$ convention!)
  - `exc(nq)` = energy per particle $\epsilon_{xc}$ such that $E_{xc} = \int \rho \epsilon_{xc}\,d\mathbf{r}$.
- **Spin-polarized (`XC_POLARIZED = 2`)**:
  - `rho(2, nq)` = $[\rho_\alpha, \rho_\beta]$ interleaved per point
  - `sigma(3, nq)` = $[\nabla\rho_\alpha\cdot\nabla\rho_\alpha,\; \nabla\rho_\alpha\cdot\nabla\rho_\beta,\; \nabla\rho_\beta\cdot\nabla\rho_\beta]$ interleaved per point
  - `tau(2, nq)` = $[\tau_\alpha, \tau_\beta]$ interleaved per point
  - `exc(nq)` = energy per particle $\epsilon_{xc}$ multiplied by **total** $\rho = \rho_\alpha + \rho_\beta$.

---

## 7. Mandatory Pre-Implementation Verification Checklist (For User Sign-Off)

Before implementing `src/dft/{libxc_adapter,ks_energy,hybrid_xc,pendas_2016}.f90` in Phase 2B, please confirm:
1. **Atomic scaling formula**: Confirm whether you want the exact arithmetic-mean inter-atomic scaling $V_{xc}^{\text{DFT}}(A,B) = \frac{1}{2}(\lambda_A + \lambda_B) X_{AB}^{\text{KS}}$ (Section 4.2 above, matching Francisco 2016 / Gimferrer 2023) — and note if you also have any specific equation numbers or reference table entries from the 2016 PDF/SI (`H2`, `H2O`, `CO`, `N2`, `LiH`) you want added to `tests/reference/test_dft_pendas2016.py`.
2. **Zero-error correction**: Confirm leaving Gimferrer–Salvador zero-error correction disabled by default (audit raw errors first).
3. **ELF DFT-IQA**: Confirm keeping non-atomic ELF DFT-IQA explicitly tagged `experimental_non_atomic` and disabled unless explicitly opted in.
