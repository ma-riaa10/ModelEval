from data_provider.Impute_IF import clean_data
import pandas as pd
import os

output_dir = './DF_csv/'

df = pd.read_csv("./DF_csv/Final_full_cleaned_dataset.csv")
df_clean = clean_data(df)

df_clean.to_csv(os.path.join(output_dir, "cleaned_IF.csv"), index=False)
print("✅ Cleaning complete. Saved cleaned_all_provinces.csv")
