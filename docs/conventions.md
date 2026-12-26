# Scientific & Numerical Conventions (`librsbint` v0.1)

## 1. Units
- **Length**: bohr ($a_0$)
- **Energy**: hartree ($E_h$)
- **Charge**: elementary charge ($e$, electron charge $= -1$, nuclear charge $+Z_K$)

## 2. Densities & Normalization
- Total electron density: $\rho(\mathbf{r}) = \rho_\alpha(\mathbf{r}) + \rho_\beta(\mathbf{r})$, $\int_{\mathbb{R}^3} \rho(\mathbf{r})\,d\mathbf{r} = N$.
- Spin densities: $\int \rho_\sigma(\mathbf{r})\,d\mathbf{r} = N_\sigma$, validated on import via $\mathrm{Tr}(\mathbf{D}_\sigma \mathbf{S}) = N_\sigma$.
- Ordered spin-summed pair density: $\iint P_2(\mathbf{r}_1, \mathbf{r}_2)\,d\mathbf{r}_1 d\mathbf{r}_2 = N(N-1)$.
- Single determinant (HF/KS):
  $$P_2(\mathbf{r}_1, \mathbf{r}_2) = \rho(\mathbf{r}_1)\rho(\mathbf{r}_2) - \sum_{\sigma \in \{\alpha,\beta\}} |\gamma_\sigma(\mathbf{r}_1, \mathbf{r}_2)|^2.$$

## 3. One-Electron Energy Conventions
- **Positive-definite kinetic energy density**:
  $$\tau_\sigma(\mathbf{r}) = \frac{1}{2}\sum_{\mu\nu} D^\sigma_{\mu\nu}\,\nabla\chi_\mu(\mathbf{r})\cdot\nabla\chi_\nu(\mathbf{r}), \qquad \tau = \tau_\alpha + \tau_\beta.$$
- **Laplacian kinetic energy density**:
  $$K_\sigma(\mathbf{r}) = -\frac{1}{2}\sum_{\mu\nu} D^\sigma_{\mu\nu}\,\chi_\mu(\mathbf{r})\nabla^2\chi_\nu(\mathbf{r}), \qquad K(\mathbf{r}) = \tau(\mathbf{r}) - \frac{1}{4}\nabla^2\rho(\mathbf{r}).$$
  Both integrate to the identical total molecular kinetic energy $T$. Over an arbitrary basin $\Omega_A$, $K_A - \tau_A = -\frac{1}{4}\int_{\Omega_A}\nabla^2\rho(\mathbf{r})\,d\mathbf{r}$, which vanishes for exact QTAIM zero-flux basins and is audited explicitly for non-QTAIM/ELF basins.
- **Electron-nuclear attraction**:
  $$V_{en}(A, K) = -Z_K \int_{\Omega_A} \frac{\rho(\mathbf{r})}{|\mathbf{r} - \mathbf{R}_K|}\,d\mathbf{r}.$$
- **Nuclear-nuclear repulsion**:
  $$V_{nn}(K, L) = \frac{Z_K Z_L}{|\mathbf{R}_K - \mathbf{R}_L|} \quad (K < L).$$

## 4. Two-Electron Matrix & IQA Assembly Conventions
- **Raw ordered basin matrices** (`matrix_convention = "raw_ordered"`, `diagonal_includes_half = false`):
  $$W_{AB} = \int_{\Omega_A} d\mathbf{r}_1 \int_{\Omega_B} d\mathbf{r}_2\,\frac{P_2(\mathbf{r}_1, \mathbf{r}_2)}{r_{12}}, \quad J_{AB} = \int_{\Omega_A}\int_{\Omega_B}\frac{\rho_1\rho_2}{r_{12}}, \quad X_{AB} = -\sum_\sigma \int_{\Omega_A}\int_{\Omega_B}\frac{|\gamma_\sigma|^2}{r_{12}}.$$
  For real states, $W_{AB}=W_{BA}$, $J_{AB}=J_{BA}$, $X_{AB}=X_{BA}$.
- **Total two-electron energies**:
  $$E_{ee} = \frac{1}{2}\sum_{A,B} W_{AB}, \qquad E_H = \frac{1}{2}\sum_{A,B} J_{AB}, \qquad E_x^{\text{HF}} = \frac{1}{2}\sum_{A,B} X_{AB}.$$
- **Assembled IQA diagonal & unordered pair entries**:
  - Intra-basin (`diagonal_includes_half = true`): $E_{ee}^{\text{intra}}(A) = \frac{1}{2} W_{AA}$, $E_H^{\text{intra}}(A) = \frac{1}{2} J_{AA}$, $E_x^{\text{intra}}(A) = \frac{1}{2} X_{AA}$.
  - Inter-basin unordered pair ($A < B$, `inter_convention = "unordered_pair_sum"`):
    $E_{ee}^{\text{inter}}(A,B) = \frac{1}{2}(W_{AB} + W_{BA}) = W_{AB}$.
  - Conservation identity: $E_{ee} = \sum_A E_{ee}^{\text{intra}}(A) + \sum_{A < B} E_{ee}^{\text{inter}}(A,B)$.

## 5. Localization, Delocalization, Variance, & Covariance (Any Partition)
For any exhaustive real-space partition $\{\Omega_A\}$ (QTAIM, ELF, QTAIM $\cap$ ELF, arbitrary scalar fields, or grouped fragments), with spin-resolved orbital overlap integrals $S_{ij}^\sigma(\Omega_A) = \int_{\Omega_A} \phi_{i,\sigma}(\mathbf{r})\phi_{j,\sigma}(\mathbf{r})\,d\mathbf{r}$:
- **Localization index**: $\lambda(A) = \sum_\sigma \sum_{i,j} S_{ij}^\sigma(\Omega_A)^2$.
- **Delocalization index** ($A \ne B$): $\delta(A, B) = 2 \sum_\sigma \sum_{i,j} S_{ij}^\sigma(\Omega_A) S_{ij}^\sigma(\Omega_B)$, satisfying $\lambda(A) + \frac{1}{2}\sum_{B \ne A} \delta(A, B) = N_A$.
- **Population variance**: $\sigma^2(\Omega_A) = \langle N_A^2 \rangle - \langle N_A \rangle^2 = N_A - \lambda(A) = \frac{1}{2}\sum_{B \ne A} \delta(A, B)$.
- **Relative fluctuation**: $\lambda_F(\Omega_A) = \sigma^2(\Omega_A) / N_A$.
- **Inter-basin covariance matrix**: $\mathrm{Cov}(\Omega_A, \Omega_A) = \sigma^2(\Omega_A)$ and $\mathrm{Cov}(\Omega_A, \Omega_B) = -\frac{1}{2}\delta(A, B)$ ($A \ne B$), satisfying the exact zero-row-sum rule $\sum_B \mathrm{Cov}(\Omega_A, \Omega_B) = 0$.

## 6. ELF Convention
Using positive-definite $\tau_\sigma = \frac{1}{2}\sum_i |\nabla\phi_{i,\sigma}|^2$:
$$D_\sigma(\mathbf{r}) = \tau_\sigma(\mathbf{r}) - \frac{|\nabla\rho_\sigma(\mathbf{r})|^2}{8\rho_\sigma(\mathbf{r})}, \qquad D_\sigma^0(\mathbf{r}) = \frac{3}{10}(6\pi^2)^{2/3}\rho_\sigma(\mathbf{r})^{5/3}.$$
- Spin-polarized total ELF (Becke–Edgecombe / Savin): $\chi = \frac{D_\alpha + D_\beta}{D_\alpha^0 + D_\beta^0}$ (identical to $D_\alpha/D_\alpha^0$ for closed-shell $\rho_\alpha=\rho_\beta$).
- $\mathrm{ELF}(\mathbf{r}) = \frac{1}{1 + \chi(\mathbf{r})^2} \in [0, 1]$.
- Exact limits: $\mathrm{ELF} \equiv 1$ for any single-spatial-orbital state (H, closed-shell He); $\mathrm{ELF} = 1/2$ for uniform electron gas ($D_\sigma = D_\sigma^0$).
- Vacuum handling: guarded denominator when $\rho_\sigma < \rho_{\min}$ (default $\rho_{\min} = 10^{-12}\,a_0^{-3}$) with optional Savin regularization $\epsilon_{\text{reg}}$ (default `0.0`); masked points are counted diagnostically.

## 7. Gaussian AO Ordering & Normalization
- Primitive Cartesian Gaussian: $g_{\alpha, ijk}(\mathbf{r}-\mathbf{R}) = N_{\alpha,ijk}\,x^i y^j z^k e^{-\alpha r^2}$, with
  $$N_{\alpha,ijk} = \left(\frac{2\alpha}{\pi}\right)^{3/4} \sqrt{\frac{(4\alpha)^{i+j+k}}{(2i-1)!!(2j-1)!!(2k-1)!!}}.$$
- Contracted shells store explicit `normalization_convention` (`"pyscf_cart"` or `"unit_primitive"`) and are validated against the analytic AO overlap diagonal $S_{\mu\mu} = 1$.
- Cartesian ordering for angular momentum $l$: descending $(i,j,k)$ lexicographic order (`s`: `(0,0,0)`; `p`: `x,y,z`; `d`: `xx,xy,xz,yy,yz,zz`; `f`: `xxx,xxy,xxz,xyy,xyz,xzz,yyy,yyz,yzz,zzz`) matching PySCF.
- Real spherical harmonics: PySCF/libcint convention (`p`: `px, py, pz` for $l=1$; for $l \ge 2$: $m = -l, \dots, 0, \dots, +l$), explicitly verified pointwise against `pyscf.gto.eval_gto`.
