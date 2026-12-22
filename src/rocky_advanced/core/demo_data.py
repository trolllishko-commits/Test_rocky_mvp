"""Small deterministic datasets for the first-run demonstration workspace."""
from __future__ import annotations

import numpy as np
import pandas as pd


def create_demo_datasets(particle_count: int = 500) -> dict[str, pd.DataFrame]:
    """Return reproducible particle snapshots and global-history examples."""
    if particle_count < 1:
        raise ValueError("particle_count must be positive")
    rng = np.random.default_rng(42)
    time_steps = np.linspace(0.0, 1.0, 31)
    initial = rng.uniform(-1.0, 1.0, size=(particle_count, 3))
    velocity = rng.normal(0.0, 0.25, size=(particle_count, 3))
    diameters = rng.lognormal(mean=-5.0, sigma=0.35, size=particle_count)
    materials = rng.choice(
        ["Material A", "Material B", "Material C"], size=particle_count
    )
    records = []
    for time_value in time_steps:
        positions = initial + velocity * time_value
        for index in range(particle_count):
            records.append({
                "particle_id": index + 1,
                "time_s": float(time_value),
                "x": float(positions[index, 0]),
                "y": float(positions[index, 1]),
                "z": float(positions[index, 2]),
                "velocity_x": float(velocity[index, 0]),
                "velocity_y": float(velocity[index, 1]),
                "velocity_z": float(velocity[index, 2]),
                "speed": float(np.linalg.norm(velocity[index])),
                "diameter_m": float(diameters[index]),
                "material": str(materials[index]),
            })
    t = np.linspace(0.0, 1.0, 301)
    histories = pd.DataFrame({
        "time_s": t,
        "total_kinetic_energy_J": 100.0 + 20.0 * np.sin(2 * np.pi * 4 * t),
        "particle_count": 25000 + 200 * np.sin(2 * np.pi * 0.5 * t),
        "mean_speed_m_s": 0.35 + 0.05 * np.cos(2 * np.pi * 2 * t),
    })
    return {
        "Demo / Particle snapshots": pd.DataFrame(records),
        "Demo / Global histories": histories,
    }
