# Theory and Mathematical Formulation

All internal quantities in `librsbint` use **atomic units** (bohr, hartree, elementary charge $e$). See [conventions.md](conventions.md) for matrix-storage conventions and [pendas_equations.md](pendas_equations.md) for the complete Francisco et al. (2016) DFT-IQA equations.

## 1. Real-Space Partitions and One-Electron Observables
Let $\{\Omega_A\}_{A=1}^{M}$ be a disjoint real-space partition with indicator functions $\chi_A(\mathbf{r})$ satisfying $\sum_A \chi_A(\mathbf{r}) = 1$ up to finite-domain truncation and boundary classification uncertainty. `librsbint` supports QTAIM ($\nabla \rho$), ELF ($\nabla \eta$), analytic implicit domains, and arbitrary boolean combinations (intersection, union, difference, common refinement), without assuming basins are convex, star-shaped, simply connected, or atom-centered.

For each basin $\Omega_A$:
- Spin-resolved populations: $N_{A,\sigma} = \int_{\Omega_A} \rho_\sigma(\mathbf{r})\,d\mathbf{r}$, $N_A = N_{A,\alpha} + N_{A,\beta}$.
- Kinetic energies: positive-definite $T_A^{\tau} = \int_{\Omega_A} \tau(\mathbf{r})\,d\mathbf{r}$ with $\tau = \frac{1}{2}\sum_\sigma \sum_{\mu\nu} D_{\mu\nu}^\sigma \nabla\chi_\mu \cdot \nabla\chi_\nu$, alongside the Laplacian form $T_A^{\text{lap}} = -\frac{1}{2}\int_{\Omega_A} \sum_\sigma \sum_{\mu\nu} D_{\mu\nu}^\sigma \chi_\mu \nabla^2\chi_\nu\,d\mathbf{r}$. Their basin difference equals the surface flux $\frac{1}{4}\oint_{\partial\Omega_A} \nabla\rho\cdot d\mathbf{S}$, while their global sums agree over $\mathbb{R}^3$.
- Electron-nuclear attraction: $V_{en}(A, K) = -Z_K \int_{\Omega_A} \frac{\rho(\mathbf{r})}{|\mathbf{r} - \mathbf{R}_K|}\,d\mathbf{r}$. Octree cells containing or adjacent to nucleus $K$ are integrated via a 6-pyramid Duffy coordinate transformation that cancels the $1/|\mathbf{r} - \mathbf{R}_K|$ Jacobian singularity analytically.
- Nuclear repulsion: $V_{nn}(K, L) = Z_K Z_L / |\mathbf{R}_K - \mathbf{R}_L|$ ($K < L$). For non-atomic partitions (such as ELF), `nuclear_policy="separate"` preserves $V_{en}(A,K)$ and $V_{nn}(K,L)$ separately without forcing artificial nuclear ownership.

## 2. Two-Electron Integrals and Near-Field Singular Quadrature
The raw ordered two-electron basin matrix is defined without the $\frac{1}{2}$ factor on the diagonal (`matrix_convention="raw_ordered"`, `diagonal_includes_half=false`):
$$W_{AB} = \int_{\Omega_A}\! d\mathbf{r}_1 \int_{\Omega_B}\! d\mathbf{r}_2 \, \frac{P_2(\mathbf{r}_1, \mathbf{r}_2)}{r_{12}}, \qquad E_{ee} = \frac{1}{2}\sum_{A,B} W_{AB}.$$
Assembled intra-basin self-energies use $\frac{1}{2} W_{AA}$, while unordered inter-basin interaction energies ($A < B$) use $W_{AB}$.

Because discrete point-source FMM cannot resolve the integrable $1/r_{12}$ singularity on coincident or touching octree cells, `librsbint` computes:
$$J_{AB} = J_{AB}^{\text{FMM,raw}} - J_{AB}^{\text{near,discrete}} + J_{AB}^{\text{near,continuous}}.$$
The continuous near-field operator precomputes four canonical cubic interaction kernels (`self`, `face`, `edge`, `vertex`) by subdividing the reference cube at the source node into 8 corner sub-boxes and applying Duffy transformations on each sub-box, then maps all 26 neighbor orientations via exact cubic permutation symmetry.

## 3. Hartree-Fock / Kohn-Sham Determinant Exchange
For a single Slater determinant with occupied spin-orbitals $\{\phi_{i\sigma}\}$ ($n_{i\sigma} = 1$):
$$P_2(\mathbf{r}_1, \mathbf{r}_2) = \rho(\mathbf{r}_1)\rho(\mathbf{r}_2) - \sum_\sigma |\gamma_\sigma(\mathbf{r}_1, \mathbf{r}_2)|^2,$$
$$X_{AB} = -\sum_\sigma \sum_{i \le j} m_{ij} \int_{\Omega_A}\! d\mathbf{r}_1 \int_{\Omega_B}\! d\mathbf{r}_2 \, \frac{p_{ij\sigma}(\mathbf{r}_1) p_{ij\sigma}(\mathbf{r}_2)}{r_{12}},$$
where $p_{ij\sigma} = \phi_{i\sigma}\phi_{j\sigma}$ and $m_{ij} = 1$ ($i=j$) or $2$ ($i<j$). Orbital products are streamed in bounded batches through the multi-density FMM3D or Direct Coulomb solver. Localization and delocalization indices follow $\lambda(A) = \sum_\sigma \operatorname{Tr}(S^{A,\sigma} S^{A,\sigma})$ and $\delta(A,B) = 2\sum_\sigma \operatorname{Tr}(S^{A,\sigma} S^{B,\sigma})$ ($A \ne B$), satisfying $\lambda(A) + \frac{1}{2}\sum_{B\ne A} \delta(A,B) = N_A$.

## 4. DFT-IQA: Francisco et al. (2016) Atomic Scaling
Using Libxc semilocal XC energy densities $\varepsilon_{xc}^{\text{semi}}(\mathbf{r})$ and explicit global-hybrid exact-exchange fraction $a_x$:
$$E_{x,A}^{\text{KS,add}} = \frac{1}{2}\sum_B X_{AB}^{\text{KS}}, \qquad E_{xc,A}^{\text{DFT}} = a_x E_{x,A}^{\text{KS,add}} + \int_{\Omega_A} \rho(\mathbf{r})\,\varepsilon_{xc}^{\text{semi}}(\mathbf{r})\,d\mathbf{r},$$
$$\lambda_A = \frac{E_{xc,A}^{\text{DFT}}}{E_{x,A}^{\text{KS,add}}}, \qquad V_{xc}(A,A) = \lambda_A \frac{1}{2} X_{AA}^{\text{KS}}, \qquad V_{xc}(A,B) = \frac{\lambda_A + \lambda_B}{2} X_{AB}^{\text{KS}} \ (A \ne B).$$
By construction, $\sum_A V_{xc}(A,A) + \sum_{A<B} V_{xc}(A,B) = E_{xc}^{\text{DFT}}$ to machine precision. Range-separated hybrids (`CAM`/`CAMY`) and nonlocal `VV10` dispersion functionals are explicitly rejected (`LIBRSBINT_ERR_UNSUPPORTED`). Non-QTAIM partitions (e.g., ELF) require explicit opt-in (`allow_experimental_non_atomic=True`) and are tagged `experimental_non_atomic`.

## 5. Correlated 2-RDM Factorization and Energy-Audited Screening
Given a chemist-ordered spin-summed MO-basis 2-RDM $D_2(p,q,r,s)$ (or physicist-ordered converted explicitly), `librsbint` audits $\operatorname{Tr}(D_2) = N(N-1)$ and $\sum_r D_2(p,q,r,r) = (N-1)D_1(p,q)$. Subtracting the classical Hartree product $D_2^{\text{xc}} = D_2 - D_1 \otimes D_1$ and symmetrizing into compact MO-pair space ($n_{\text{pair}} = n_{\text{mo}}(n_{\text{mo}}+1)/2$), LAPACK `DSYEV` produces an exact indefinite factorization:
$$P_2^{\text{xc}}(\mathbf{r}_1, \mathbf{r}_2) = \sum_{k=1}^{r} \lambda_k \, f_k(\mathbf{r}_1) f_k(\mathbf{r}_2), \qquad \lambda_k \in \mathbb{R}.$$
Optional pair screening and low-rank compression bound every discarded factor $f_k$ using the rigorous Young-splitting $L^1$–$L^2$ Coulomb inequality:
$$\frac{1}{2}|\lambda_k| \iint \frac{|f_k(\mathbf{r}_1)||f_k(\mathbf{r}_2)|}{r_{12}}\,d\mathbf{r}_1\,d\mathbf{r}_2 \le \frac{3}{2}\left(\frac{\pi}{2}\right)^{1/3} |\lambda_k|\, \|f_k\|_1^{4/3} \|f_k\|_2^{2/3},$$
guaranteeing that cumulative discarded energy remains strictly below the user budget.
