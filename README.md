# N-Body Gravity Simulator

A 2D gravity sandbox with velocity Verlet integration, a live energy readout, and click-to-drop bodies.

```bash
pip install -r requirements.txt
python3 sim.py
```

**Keys:** `1` star and planets, `8` figure-eight, click to drop a body at rest.

## Watch the energy

Nothing adds energy to the system, so `ΔE/E₀` should stay near zero. It is a live check that the simulation can be trusted.

An earlier version failed that check. A body dropped at rest falls almost straight into the star, where the force grew without limit and one time step could fling it off the screen.

| Scene, 3,000 frames | Worst energy error before | Now |
|---|---:|---:|
| Star and planets | 0.00000006% | 0.00000006% |
| Figure-eight | 0.00008% | 0.0003% |
| Drop a body at (100, 80) | 11,700,000% | 0.04% |
| Drop a body at (60, -40) | 220,000% | 0.03% |
| Figure-eight plus a dropped body | 3,390% | 0.05% |

Two changes fixed it:

1. **Softened gravity that matches its own energy.** Each pair has potential `-G m₁ m₂ / √(r² + ε²)`, and the force is exactly the slope of it. Bodies behave like small fuzzy balls and can pass through each other.
2. **Smaller steps when bodies are close.** Each frame is split into as many slices as the tightest pair needs.

The system also starts at rest around its center of mass, so it no longer drifts across the screen.

## Limits

- Bodies pass through each other. They do not collide or merge.
- Softening slightly weakens gravity up close. At the innermost planet the change is about 0.03%.
- Every pair is computed directly, which is fine for the 32-body limit here.

## Tests

`pytest -q` checks that force matches potential, energy and momentum are conserved, and the figure-eight returns to its starting point after one period.
