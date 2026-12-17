
# Check duplicate records
print("Duplicates:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Check missing values
df = df.dropna()

print("Cleaned dataset shape:", df.shape)
# plp-ai-week-3-for-wk-3-models.ipynb

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Generate reproducible data
rng = np.random.default_rng(2026)

n = 300

hours = rng.uniform(0, 20, n).round(1)
attendance = rng.uniform(40, 100, n).round(0)
previous = rng.uniform(20, 95, n).round(0)
assignments = rng.integers(0, 11, n)

# Generate final examination scores
final = (
    0.8 * hours +
    0.25 * attendance +
    0.35 * previous +
    1.2 * assignments +
    rng.normal(0, 5, n)
)

final = np.clip(final, 0, 100).round(1)

# Create DataFrame
df = pd.DataFrame({
    "hours": hours,
    "attendance": attendance,
    "previous_score": previous,
    "assignments": assignments,
    "final_score": final
})

df.head()
