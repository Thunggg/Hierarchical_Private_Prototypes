# Baselines and adapters

| Name (`method` column) | Kind | Definition | Source |
|---|---|---|---|
| `hpp` | method | Algorithm 1 | draft Sec. 4 |
| `flat_noisy` | direct | leaf-only release at the full budget, mean `Y/max(1,N)`, no projection or correction, arg-max leaf | draft Sec. 5.1 |
| `flat_pdc` | direct | leaf-only release, PDC: `λ = max(max(1,N), ‖Y‖/R)`, correction `d σ_S²/λ²` with `σ_S² = a_S/ρ` | anchor #23734 Sec. 3.1, Eqs. 4-7 |
| `flat_matched` | direct control | `flat_pdc` with the identical back-off; ancestors by summing flat leaf statistics (factor `m_v/ρ`) | draft Sec. 5.1 |
| `hier_uncorrected` | direct | hierarchical release, WLS, projection, back-off, κ = 0 | draft Sec. 5.1 |
| `dp_sgd` | direct | softmax linear probe, clip 1, Poisson q = 0.01, 300 steps, lr 0.5, noise multiplier from a subsampled-Gaussian RDP accountant (`dp_accounting`), update divided by q·N_public | draft Sec. 5.1, App. B |
| `without_consistency` / `without_correction` / `without_backoff` | ablation | one component off on the shared transcript; raw variances when consistency is off | draft Sec. 5.4 |
| `dummy_majority`, `dummy_root` | **test only** | fixtures; flagged `is_dummy = True` and never exported | |
| `PRDCWrapper` | external wrapper | anchor's retrieval variant with a public bank; raises `NotImplementedError` | out of scope per draft Sec. 5.1 |
| `OpacusAccountantCheck` | external wrapper | optional cross-check of the probe noise multiplier with Opacus `get_noise_multiplier` | needs `[probe]` extra |

All prototype baselines reuse γ, the feature dimension and the zCDP accountant of HPP, as the draft requires. Each row logs ε, δ and the budget shares or probe parameters (`probe_sigma`, `probe_epsilon_accountant`).
