# spin_model test data

Used by `tests/test_spin_model_file.cpp`, `tests/test_support_query.cpp` and `tests/smoke/run_smoke.sh` (see
`docs/SPIN_MODEL.md`).

- `lattice/`: hand-written lattice-form models with known classical ground states (triangular and square Heisenberg
  antiferromagnets, the honeycomb Γ model, the Kitaev–Γ model at K = Γ). Their descriptions state the ground states.
- `examples/`, `ground_states/`: explicit forms written by the reference reader `spin_model` from its example library
  and from `lattice/`.
- `refusals/`: hand-written explicit-form files that the classical engine refuses, one obstacle each (a four-spin
  product, three factors on one site, an infinite model, a repeated site, a non-Hermitian H), for the `--support` test.
- `reference.json`: for every model, spin_model's model hash and its classical energies of 100 configurations for
  both spin lengths, with the spin_model version and commit that produced them.

Regenerate everything but `lattice/` with `tests/spin_model/make_reference.py` (needs spin_model and numpy; nothing
in the build or the tests runs Python).
