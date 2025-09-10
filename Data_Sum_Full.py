# Imports
import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

# Directory for plots
output_dir = './Data_Trend_Plots_Preprocessing/'
os.makedirs(output_dir, exist_ok=True)

# Load full dataset (all provinces together)
all_provinces_file = "./DF_csv/Final_full_cleaned_dataset.csv"
df = pd.read_csv(all_provinces_file)

# Sort and reset index
df.sort_values(["province", "year_month"], inplace=True)
df.reset_index(drop=True, inplace=True)

# Ensure datetime conversion
df['year_month'] = pd.to_datetime(df['year_month'], errors='coerce')

# Drop rows with invalid dates
df = df.dropna(subset=['year_month'])

# Group by province
for province, province_df in df.groupby("province"):
    plt.figure(figsize=(15, 6))
    sb.lineplot(
        data=province_df,
        x='year_month',
        y='Dengue_fever_rates',
        estimator='mean',
        errorbar=None
    )

    # Format x-axis
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    plt.xticks(rotation=45, ha='right')
    plt.title(f'Dengue Fever Rates in {province} (1997-Present)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    # Save one plot per province
    out_path = os.path.join(output_dir, f"{province}_plot.png")
    plt.savefig(out_path)
    plt.close()

    print(f"Saved: {out_path}")

print(f"\n✅ Complete! All province plots saved in {output_dir}")
