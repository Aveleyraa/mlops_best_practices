from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/synth_data.csv")
RAW.parent.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

n = 1200
f1 = rng.integers(0, 2, size=n)  # binary
f2 = rng.integers(0, 2, size=n)  # binary
f3 = rng.normal(0.5, 0.2, size=n)  # real-valued

# target with a simple rule + noise
logits = 0.8 * f1 + 0.6 * f2 + 1.2 * f3 - 0.9
prob = 1 / (1 + np.exp(-logits))
y = (rng.random(n) < prob).astype(int)

df = pd.DataFrame({"f1": f1, "f2": f2, "f3": f3, "y": y})
df.to_csv(RAW, index=False)
print(f"✅ Wrote {RAW} with shape:", df.shape)
