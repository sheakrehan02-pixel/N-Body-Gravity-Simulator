"""
Gravity and time stepping for the sandbox. No plotting in here.

Softening is Plummer's: each pair has potential -G m1 m2 / sqrt(r^2 + eps^2),
and the force is exactly the slope of that potential. Bodies act like small
fuzzy balls, so one can fall straight through another without the force
blowing up.
"""

import numpy as np

G = 1.0


def accel(pos, masses, eps):
    d = pos[None, :, :] - pos[:, None, :]          # d[i, j] points from i to j
    r2 = np.sum(d * d, axis=2) + eps * eps
    return G * np.einsum("ijk,ij,j->ik", d, r2 ** -1.5, masses)


def total_energy(pos, vel, masses, eps):
    kinetic = 0.5 * np.sum(masses * np.sum(vel * vel, axis=1))
    i, j = np.triu_indices(len(masses), 1)
    r = np.sqrt(np.sum((pos[i] - pos[j]) ** 2, axis=1) + eps * eps)
    return kinetic - G * np.sum(masses[i] * masses[j] / r)


def substeps(pos, masses, eps, dt, accuracy=0.005):
    """How many slices dt needs so the tightest pair is followed smoothly."""
    if len(masses) < 2:
        return 1
    i, j = np.triu_indices(len(masses), 1)
    r2 = np.sum((pos[i] - pos[j]) ** 2, axis=1) + eps * eps
    fastest = np.min(np.sqrt(r2 ** 1.5 / (G * (masses[i] + masses[j]))))
    return max(1, int(np.ceil(dt / (accuracy * fastest))))


def step(pos, vel, masses, eps, dt):
    """Advance by dt with velocity Verlet, in finer slices during close passes."""
    left = dt
    acc = accel(pos, masses, eps)
    while left > 1e-12 * dt:
        h = left / substeps(pos, masses, eps, left)
        half = vel + 0.5 * h * acc
        pos = pos + h * half
        acc = accel(pos, masses, eps)
        vel = half + 0.5 * h * acc
        left -= h
    return pos, vel


def center(pos, vel, masses):
    """Shift to the center of mass, at rest, so the whole system does not drift away."""
    w = masses[:, None] / masses.sum()
    return pos - np.sum(w * pos, axis=0), vel - np.sum(w * vel, axis=0)


def circular_speed(mass, r, eps):
    return np.sqrt(G * mass * r * r / (r * r + eps * eps) ** 1.5)
