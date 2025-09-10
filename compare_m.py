import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load your best-model files
df_dengue = pd.read_csv("./results_DF/processed_results/best_models.csv")
df_flu = pd.read_csv("./results_IF/processed_results/best_models.csv")

# Standardize province names
df_dengue['province_clean'] = df_dengue['province'].str.strip().str.lower()
df_flu['province_clean'] = df_flu['province'].str.strip().str.lower()

# Merge on cleaned province names
df_merged = pd.merge(
    df_dengue, df_flu,
    on='province_clean',
    suffixes=('_dengue', '_influenza')
)

# Check if best model matches
df_merged['model_match'] = df_merged['Model_dengue'] == df_merged['Model_influenza']

# Count matches/mismatches
count_data = df_merged["model_match"].value_counts().rename({True: "Match", False: "Mismatch"})

plt.figure(figsize=(6,4))
sns.barplot(x=count_data.index, y=count_data.values, palette=["skyblue", "orange"])
plt.ylabel("Number of Provinces")
plt.title("Number of Provinces with Same vs Different Best Models")
plt.tight_layout()
plt.savefig("best_model_match_count.png", dpi=300)
plt.show()


# Save matching provinces
df_merged[df_merged['model_match']].to_csv("matching_best_models.csv", index=False)

# Save mismatching provinces
df_merged[~df_merged['model_match']].to_csv("mismatching_best_models.csv", index=False)

print("✅ Saved matching and mismatching provinces to CSV files.")
