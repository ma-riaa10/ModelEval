import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import unicodedata
import os
from matplotlib.colors import ListedColormap

save_dir = "./processed_results"

# Robust cleaning function
def robust_clean_name(text):
    if not isinstance(text, str):
        return text

    # Strip accents
    text = unicodedata.normalize('NFD', text)
    text = ''.join([c for c in text if unicodedata.category(c) != 'Mn'])

    # Convert to lowercase and remove spaces/punctuation
    text = text.lower()
    text = ''.join([c for c in text if c.isalnum()])

    return text

# Load map
vn_map = gpd.read_file("gadm41_VNM.gpkg", layer="ADM_ADM_1")
vn_map["NAME_clean"] = vn_map["NAME_1"].apply(robust_clean_name)

# Load best_models
best_models = pd.read_csv("./processed_results/best_models.csv")
best_models["Province_clean"] = best_models["province"].apply(robust_clean_name)

# Manual mapping for problematic provinces (update based on debugging output)
manual_mapping = {
    # Example: 'cleanednamefrombestmodels': 'cleanednamefrommap'
    'binhdinh': 'binhđinh',
    'baccan': 'backan',
    'danang': 'đanang',
    'daklak': 'đaklak',
    'dacnong': 'đaknong',
    'dienbien': 'đienbien',
    'dongthap': 'đongthap',
    'lamdong': 'lamđong',
    'namdinh': 'namđinh'
}

best_models["Province_clean"] = best_models["Province_clean"].replace(manual_mapping)

# Debug: check names
print("Map names:", sorted(vn_map["NAME_clean"].unique()))
print("Best models names:", sorted(best_models["Province_clean"].unique()))

# Find differences to identify remaining mismatches
map_names = set(vn_map["NAME_clean"].unique())
best_model_names = set(best_models["Province_clean"].unique())

print("\nIn map but not in best_models:", sorted(map_names - best_model_names))
print("In best_models but not in map:", sorted(best_model_names - map_names))

# Merge
merged = vn_map.merge(best_models, left_on="NAME_clean", right_on="Province_clean", how="left")
merged["Model"] = merged["Model"].fillna("No data")

# Print unmatched provinces
unmatched = merged[merged["Model"] == "No data"][["NAME_1", "NAME_clean"]]
if not unmatched.empty:
    print("⚠️ Provinces without a matching model:")
    print(unmatched)

# Get unique models and create a proper categorical mapping
all_models = sorted(merged["Model"].unique())
model_to_num = {model: i for i, model in enumerate(all_models)}
merged["Model_num"] = merged["Model"].map(model_to_num)

# Create colormap
base_cmap = plt.get_cmap("tab20")
colors = [base_cmap(i % base_cmap.N) for i in range(len(all_models) - 1)]  # Colors for actual models
colors.append("lightgray")  # Color for "No data"
cmap = ListedColormap(colors)

# Plot
fig, ax = plt.subplots(1, 1, figsize=(12, 10))

# Plot using numerical values instead of categorical
merged.plot(column="Model_num", cmap=cmap, edgecolor="black", linewidth=0.5, ax=ax)

plt.title("Best Performing Model per Province (based on RMSE)", fontsize=14)
plt.axis("off")

# Create proper legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=colors[i], edgecolor='black', label=model)
                  for i, model in enumerate(all_models)]

ax.legend(handles=legend_elements, title="Model", loc='center left',
          bbox_to_anchor=(1, 0.5), frameon=True)

plt.tight_layout()
plt.savefig(os.path.join(save_dir, "Best_Performing_model_map_fixed.png"),
           bbox_inches='tight', dpi=300)
plt.show()

# Additional verification
print("\nVerification of provinces without data:")
no_data_provinces = merged[merged["Model"] == "No data"][["NAME_1", "Model"]]
print(no_data_provinces)
print(f"\nShould be exactly 8 provinces without data: {len(no_data_provinces)}")

# Check if any provinces with actual models are being misclassified
print("\nSample of provinces with models:")
with_data = merged[merged["Model"] != "No data"][["NAME_1", "Model"]].head(10)
print(with_data)
print(f"\nTotal provinces: {len(merged)}")
print(f"Provinces with data: {len(merged[merged['Model'] != 'No data'])}")
print(f"Provinces without data: {len(merged[merged['Model'] == 'No data'])}")