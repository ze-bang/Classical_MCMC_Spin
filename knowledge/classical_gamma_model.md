# Classical ground-state energy of the honeycomb Γ model (a Kitaev–Γ reference value)

Used by `tests/test_spin_model_file.cpp` (ground-state checks) and `tests/data/spin_model/lattice/honeycomb_gamma_L6.json`.

## Source

I. Rousochatzakis and N. B. Perkins, "Classical spin liquid instability driven by off-diagonal exchange in strong
spin-orbit magnets", Phys. Rev. Lett. **118**, 147204 (2017), doi:10.1103/PhysRevLett.118.147204,
arXiv:1610.08463. Copied from the arXiv v1 text on 2026-12-03.

## Model, as written in the source (Eq. 2)

H = Γ Σ_{⟨ij⟩∈x} (S_i^y S_j^z + S_i^z S_j^y) + Γ Σ_{⟨ij⟩∈y} (S_i^z S_j^x + S_i^x S_j^z) + Γ Σ_{⟨ij⟩∈z} (S_i^x S_j^y + S_i^y S_j^x),
where ⟨ij⟩ ∈ γ are the nearest-neighbour γ-bonds of the honeycomb lattice ("For the 2D case all bonds have the plus
sign"). Classically the S_i are vectors of length S. The source calls H "the symmetric part of the off-diagonal
exchange anisotropy"; in the arXiv v1 text the second half of the x-bond term reads S_i^z S_j^x, which we take as a
typo for S_i^z S_j^y (the symmetric form above; the y- and z-bond terms are written symmetrically). This is the Kitaev–Γ model H = Σ_γ [K S_i^γ S_j^γ +
Γ(S_i^α S_j^β + S_i^β S_j^α)] at K = 0.

## The value

Quoted from the source (classical analysis): "λ1 = −|Γ|" is the lowest of the six flat bands of the coupling matrix,
and "the contribution to the energy from the cluster (1) is E = −2(a² + b² + c²)|Γ| = −2|Γ|S², and the same is true
for any such cluster in the lattice. Since each bond is shared by two sites, the total energy per site is
**E/N = −|Γ|S²**, which saturates the lower energy bound."

The ground states are macroscopically degenerate (Ising variables on the hexagons, plus a continuous choice of
(a, b, c) with a² + b² + c² = S²), so the test checks the energy, not one state.

## How the test uses it

- It builds one exact ground state (each spin along a cubic axis; the source's family with two of a, b, c zero) on
  the 72-site 6 × 6 torus and checks that the engine's energy is −|Γ|S² per site to 10⁻¹³.
- It checks that simulated annealing ends within 2% of −|Γ|S² and never below it: λ_min S² is a strict lower
  bound, per the source's Eq. (A6).

## A second Kitaev–Γ check (derived here, not quoted)

At K = Γ < 0 (J = Γ′ = 0), each bond matrix is −|K| times a permutation matrix that swaps the two components the bond
couples. So the [111] ferromagnet, which every such permutation leaves unchanged, gives −|K|S² on every bond:
E/N = −(3/2)|K|S², the lowest any configuration can have (each bond energy is at least −|K|S²). This parameter point
is one of the hidden-SU(2) points of the extended Kitaev–Heisenberg model, J. Chaloupka and G. Khaliullin, Phys.
Rev. B **92**, 024413 (2015), doi:10.1103/PhysRevB.92.024413, arXiv:1502.02587. That paper is cited for context only;
the test relies on the derivation above.
