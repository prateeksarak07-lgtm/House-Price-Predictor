import numpy as np
import pandas as pd

# Generate 1,000 synthetic house records reproducibly
np.random.seed(42)
n = 1000

# House features
area = np.random.randint(500, 4001, n)  # square feet
bedrooms = np.clip((area / 550).astype(int), 1, 6)
bathrooms = np.clip(
    bedrooms + np.random.randint(-1, 2, n),
    1, 6
)

# Synthetic prices in lakhs, with random variation
noise = np.random.normal(0, 5, n)
price = 5 + area * 0.025 + bedrooms * 3 + bathrooms * 2 + noise

# Create and save the dataset
df = pd.DataFrame({
    "Area": area,
    "Bedrooms": bedrooms,
    "Bathrooms": bathrooms,
    "Price": np.round(price, 2)
})

df.to_csv("houseprices.csv", index=False)

print(df.head(10))
print("\\nDataset shape:", df.shape)
print("Dataset saved as houseprices.csv")
