import os
import pandas as pd

metrics_dir = "./results_DF/results_rlinear"  # main folder
all_metrics = []

# Walk through all province subfolders
for root, dirs, files in os.walk(metrics_dir):
    for file in files:
        if file.endswith("_metrics.csv"):
            filepath = os.path.join(root, file)
            df = pd.read_csv(filepath)
            all_metrics.append(df)

# Combine into one DataFrame
combined_df = pd.concat(all_metrics, ignore_index=True)

# Save to single CSV
output_path = os.path.join(metrics_dir, "all_provinces_rlinear_metrics.csv")
combined_df.to_csv(output_path, index=False)

print(f"✅ Combined metrics saved to {output_path}")
