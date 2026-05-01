import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Use sample_data OR real dataset
data_path = os.path.join(BASE_DIR, 'data/sample_data.csv')

df = pd.read_csv(data_path)

# Keep required columns
df = df[['text', 'sentiment']]

# ✅ Safe sampling (fixes your error)
df = df.sample(min(5000, len(df)), random_state=42)

# Save clean dataset
output_path = os.path.join(BASE_DIR, 'data/clean_data.csv')
df.to_csv(output_path, index=False)

print("✅ Clean dataset saved!")
print(df.head())