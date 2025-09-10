# make_region_plots.py
import os
import re
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import unicodedata
import numpy as np

# ---------- CONFIG ----------
INPUT_CSV = "./DF_csv/Final_full_cleaned_dataset.csv"  # <-- change to your file
OUTDIR = "./general_res/results_data_summary"
os.makedirs(OUTDIR, exist_ok=True)

# If your column names differ, remap them here (left = current in your file, right = expected)
COLUMN_REMAP = {
    "province": "province",
    "year_month": "year_month",
    "Dengue_fever_rates": "DF_incidence",
    "Influenza_rates": "IF_incidence",  # Added influenza mapping
    "Total_Rainfall": "TRain",
    "Total_Evaporation": "TEva",
    "Max_Daily_Rainfall": "MaxDRain",
    "n_raining_days": "nRainDays",
    "Average_temperature": "AvgTemp",
    "Max_Average_Temperature": "MaxAvgT",
    "Min_Average_Temperature": "MinAvgT",
    "Max_Asolute_Temperature": "MaxAbsT",
    "Min_Asolute_Temperature": "MinAbsT",
    "Average_Humidity": "AvgHum",
    "Min_Humudity": "MinHum",
    "n_hours_sunshine": "nSunHours"
}

# Which climate variables to plot in the 4-panel region figure (choose any available)
CLIMATE_FOR_FIG = ["TRain", "AvgTemp", "AvgHum", "nSunHours"]  # Using 4 variables for 4-panel figure


# ---------- HELPERS ----------
def normalize_str(s: str) -> str:
    """Lowercase, strip accents, keep alphanumerics+space, collapse spaces."""
    s = s.strip().lower()
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")  # remove diacritics
    s = re.sub(r"[^a-z0-9\s]", " ", s)  # keep alnum+space
    s = re.sub(r"\s+", " ", s).strip()
    # unify common variants
    s = s.replace("tt hue", "thua thien hue")
    s = s.replace("ho chi minh city", "ho chi minh")
    s = s.replace("br vung tau", "ba ria vung tau")
    s = s.replace("bac can", "bac kan")
    s = s.replace("dac nong", "dak nong")

    return s


# Subregion mapping (covers all 63; your file has 55—this is safe)
# Using Vietnam's standard socio-economic subregions; feel free to tweak labels.
province_to_subregion = {
    # Red River Delta (North)
    "ha noi": "Red River Delta",
    "hai phong": "Red River Delta",
    "bac ninh": "Red River Delta",
    "hai duong": "Red River Delta",
    "hung yen": "Red River Delta",
    "ha nam": "Red River Delta",
    "nam dinh": "Red River Delta",
    "ninh binh": "Red River Delta",
    "thai binh": "Red River Delta",
    "vinh phuc": "Red River Delta",

    # Northern Midlands & Mountains (North) – NE + NW combined
    "ha giang": "Northern Midlands & Mountains",
    "cao bang": "Northern Midlands & Mountains",
    "bac kan": "Northern Midlands & Mountains",
    "lang son": "Northern Midlands & Mountains",
    "tuyen quang": "Northern Midlands & Mountains",
    "thai nguyen": "Northern Midlands & Mountains",
    "phu tho": "Northern Midlands & Mountains",
    "yen bai": "Northern Midlands & Mountains",
    "lao cai": "Northern Midlands & Mountains",
    "dien bien": "Northern Midlands & Mountains",
    "lai chau": "Northern Midlands & Mountains",
    "son la": "Northern Midlands & Mountains",
    "hoa binh": "Northern Midlands & Mountains",
    "bac giang": "Northern Midlands & Mountains",
    "quang ninh": "Northern Midlands & Mountains",

    # North Central Coast (Central)
    "thanh hoa": "North Central Coast",
    "nghe an": "North Central Coast",
    "ha tinh": "North Central Coast",
    "quang binh": "North Central Coast",
    "quang tri": "North Central Coast",
    "thua thien hue": "North Central Coast",

    # South Central Coast (Central)
    "da nang": "South Central Coast",
    "quang nam": "South Central Coast",
    "quang ngai": "South Central Coast",
    "binh dinh": "South Central Coast",
    "phu yen": "South Central Coast",
    "khanh hoa": "South Central Coast",
    "ninh thuan": "South Central Coast",
    "binh thuan": "South Central Coast",

    # Central Highlands (Central)
    "kon tum": "Central Highlands",
    "gia lai": "Central Highlands",
    "dak lak": "Central Highlands",
    "dak nong": "Central Highlands",
    "lam dong": "Central Highlands",

    # Southeast (South)
    "ho chi minh": "Southeast",
    "ba ria vung tau": "Southeast",
    "binh duong": "Southeast",
    "binh phuoc": "Southeast",
    "dong nai": "Southeast",
    "tay ninh": "Southeast",

    # Mekong River Delta (South)
    "can tho": "Mekong River Delta",
    "an giang": "Mekong River Delta",
    "bac lieu": "Mekong River Delta",
    "ben tre": "Mekong River Delta",
    "ca mau": "Mekong River Delta",
    "dong thap": "Mekong River Delta",
    "hau giang": "Mekong River Delta",
    "kien giang": "Mekong River Delta",
    "long an": "Mekong River Delta",
    "soc trang": "Mekong River Delta",
    "tien giang": "Mekong River Delta",
    "tra vinh": "Mekong River Delta",
    "vinh long": "Mekong River Delta",
}

# Build broad region: North / Central / South
subregion_to_broad = {
    "Red River Delta": "North",
    "Northern Midlands & Mountains": "North",
    "North Central Coast": "Central",
    "South Central Coast": "Central",
    "Central Highlands": "Central",
    "Southeast": "South",
    "Mekong River Delta": "South",
}

# ---------- LOAD & CLEAN ----------
df = pd.read_csv(INPUT_CSV)
if COLUMN_REMAP:
    df = df.rename(columns=COLUMN_REMAP)

required_cols = ["province", "year_month", "DF_incidence"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Parse dates correctly - assuming format is dd/mm/YYYY
df['year_month'] = pd.to_datetime(df['year_month'], errors='coerce')

df["year"] = df["year_month"].dt.year
df["month"] = df["year_month"].dt.month

# Normalize province names and map to regions
df["province_norm"] = df["province"].astype(str).apply(normalize_str)
df["subregion"] = df["province_norm"].map(province_to_subregion)
df["region"] = df["subregion"].map(subregion_to_broad)

# Warn if any provinces unmapped
unmapped = df.loc[df["subregion"].isna(), "province"].drop_duplicates().tolist()
if unmapped:
    print("⚠️ Unmapped provinces (fix names or extend mapping):", unmapped)

# ---------- FIGURE 1: Yearly DF incidence boxplot per subregion ----------
# Calculate yearly incidence per province
yearly_incidence = (
    df.groupby(["region", "subregion", "province", "year"])["DF_incidence"]
    .mean().reset_index()
)

# Create a mapping of province to region for labeling
province_to_region = yearly_incidence[["province", "region"]].drop_duplicates().set_index("province")["region"].to_dict()

# Sort provinces by region for better visualization
regions_order = ["North", "Central", "South"]
yearly_incidence["region_order"] = pd.Categorical(yearly_incidence["region"], categories=regions_order, ordered=True)
yearly_incidence = yearly_incidence.sort_values(["region_order", "province"])

# Get the list of provinces in order
provinces_ordered = yearly_incidence["province"].unique()

# Create a color for each province based on its region
region_colors = {"North": "lightblue", "Central": "lightgreen", "South": "lightcoral"}
province_colors = [region_colors.get(province_to_region.get(province, "Unknown"), "gray") for province in provinces_ordered]

plt.figure(figsize=(16, 8))
# Create the boxplot with custom colors
boxplot = plt.boxplot([yearly_incidence[yearly_incidence["province"] == province]["DF_incidence"] for province in provinces_ordered],
                      tick_labels=provinces_ordered, patch_artist=True)

# Color each box according to its region
for i, box in enumerate(boxplot['boxes']):
    box.set_facecolor(province_colors[i])

plt.xlabel("Province")
plt.ylabel("DF incidence per 100,000")
plt.title("Yearly DF Incidence Rates by Province (1997-2016)\nColor indicates region: Blue=North, Green=Central, Red=South")
plt.xticks(rotation=90, ha='right')
plt.grid(True, alpha=0.2, axis='y')

# Add region separators - FIXED: Use plt.gca() to get the current axis
ax = plt.gca()
current_region = None
for i, province in enumerate(provinces_ordered):
    region = province_to_region.get(province, "Unknown")
    if region != current_region:
        if current_region is not None:
            ax.axvline(x=i+0.5, color='gray', linestyle='--', alpha=0.7)
        current_region = region

plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "yearly_df_incidence_by_province.png"), dpi=300)
plt.close()

# ---------- FIGURE 1B: Yearly Influenza incidence boxplot per province ----------
if "IF_incidence" in df.columns:
    # Calculate yearly influenza incidence per province
    yearly_if_incidence = (
        df.groupby(["region", "subregion", "province", "year"])["IF_incidence"]
        .mean().reset_index()
    )

    # Sort provinces by region for better visualization (using the same order as DF)
    yearly_if_incidence["region_order"] = pd.Categorical(yearly_if_incidence["region"], categories=regions_order,
                                                         ordered=True)
    yearly_if_incidence = yearly_if_incidence.sort_values(["region_order", "province"])

    # Use the same province order as the DF plot for consistency
    provinces_ordered_if = yearly_if_incidence["province"].unique()

    # Create the same color mapping for regions
    province_colors_if = [region_colors.get(province_to_region.get(province, "Unknown"), "gray") for province in
                          provinces_ordered_if]

    plt.figure(figsize=(16, 8))
    # Create the boxplot with custom colors
    boxplot_if = plt.boxplot(
        [yearly_if_incidence[yearly_if_incidence["province"] == province]["IF_incidence"] for province in
         provinces_ordered_if],
        tick_labels=provinces_ordered_if, patch_artist=True)

    # Color each box according to its region
    for i, box in enumerate(boxplot_if['boxes']):
        box.set_facecolor(province_colors_if[i])

    plt.xlabel("Province")
    plt.ylabel("Influenza incidence per 100,000")
    plt.title(
        "Yearly Influenza Incidence Rates by Province (1997-2016)\nColor indicates region: Blue=North, Green=Central, Red=South")
    plt.xticks(rotation=90, ha='right')
    plt.grid(True, alpha=0.2, axis='y')

    # Add region separators
    ax = plt.gca()
    current_region = None
    for i, province in enumerate(provinces_ordered_if):
        region = province_to_region.get(province, "Unknown")
        if region != current_region:
            if current_region is not None:
                ax.axvline(x=i + 0.5, color='gray', linestyle='--', alpha=0.7)
            current_region = region

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "yearly_influenza_incidence_by_province.png"), dpi=300)
    plt.close()
else:
    print("⚠️ Influenza incidence data not found. Skipping yearly influenza incidence boxplot.")
# ---------- FIGURE 2: 4-panel climate figure with monthly profiles by subregion ----------
# Choose variables to include
vars_for_monthly = CLIMATE_FOR_FIG[:4]

# Calculate monthly averages by subregion
monthly_subregion = (
    df.groupby(["subregion", "month"])[vars_for_monthly]
    .mean().reset_index()
)

# Calculate national monthly averages
monthly_national = (
    df.groupby(["month"])[vars_for_monthly]
    .mean().reset_index()
)
monthly_national["subregion"] = "National"

# Create 4-panel figure
n_panels = 4
fig, axes = plt.subplots(n_panels, 1, figsize=(14, 4 * n_panels), sharex=True)

# Define labels for each variable
labels = {
    "TRain": "Total Rainfall (mm)",
    "AvgTemp": "Average Temperature (°C)",
    "AvgHum": "Average Humidity (%)",
    "nSunHours": "Sunshine Hours (hours)",
    "TEva": "Total Evaporation (mm)"
}

# Define colors for each subregion
subregion_colors = {
    "Northern Midlands & Mountains": "blue",
    "Red River Delta": "red",
    "North Central Coast": "green",
    "South Central Coast": "orange",
    "Central Highlands": "purple",
    "Southeast": "brown",
    "Mekong River Delta": "pink",
    "National": "black"
}

# Plot each climate variable in its own panel
for i, var in enumerate(vars_for_monthly):
    ax = axes[i]

    # Plot each subregion
    for subregion in monthly_subregion["subregion"].unique():
        data = monthly_subregion[monthly_subregion["subregion"] == subregion]
        color = subregion_colors.get(subregion, "gray")
        ax.plot(data["month"], data[var], color=color, label=subregion, linewidth=2)

    # Plot national average
    ax.plot(monthly_national["month"], monthly_national[var], color="black",
            linewidth=3, linestyle="--", label="National")

    # Customize plot
    ax.set_ylabel(labels.get(var, var))
    ax.grid(True, alpha=0.3)

    # Add legend to first panel only
    if i == 0:
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    # Set x-axis labels for bottom panel only
    if i == n_panels - 1:
        ax.set_xlabel("Month")
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])

plt.suptitle("Monthly Climate Factors by Subregion (1997-2016)", fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.96])  # Make room for suptitle
plt.savefig(os.path.join(OUTDIR, "monthly_climate_profiles.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------- FIGURE 3: Monthly DF incidence by subregion ----------
# Calculate monthly DF incidence by subregion
monthly_df_subregion = (
    df.groupby(["subregion", "month"])["DF_incidence"]
    .mean().reset_index()
)

# Calculate national monthly DF incidence
monthly_df_national = (
    df.groupby(["month"])["DF_incidence"]
    .mean().reset_index()
)
monthly_df_national["subregion"] = "National"

plt.figure(figsize=(12, 6))
for subregion in monthly_df_subregion["subregion"].unique():
    data = monthly_df_subregion[monthly_df_subregion["subregion"] == subregion]
    color = subregion_colors.get(subregion, "gray")
    plt.plot(data["month"], data["DF_incidence"], color=color, label=subregion, linewidth=2)

# Plot national average
plt.plot(monthly_df_national["month"], monthly_df_national["DF_incidence"], color="black",
         linewidth=3, linestyle="--", label="National")

plt.xlabel("Month")
plt.ylabel("DF Incidence per 100,000")
plt.title("Monthly DF Incidence by Subregion (1997-2016)")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)
plt.xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "monthly_df_incidence_by_subregion.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------- FIGURE 4: Monthly Influenza incidence by subregion (if data exists) ----------
if "IF_incidence" in df.columns:
    # Calculate monthly influenza incidence by subregion
    monthly_if_subregion = (
        df.groupby(["subregion", "month"])["IF_incidence"]
        .mean().reset_index()
    )

    # Calculate national monthly influenza incidence
    monthly_if_national = (
        df.groupby(["month"])["IF_incidence"]
        .mean().reset_index()
    )
    monthly_if_national["subregion"] = "National"

    plt.figure(figsize=(12, 6))
    for subregion in monthly_if_subregion["subregion"].unique():
        data = monthly_if_subregion[monthly_if_subregion["subregion"] == subregion]
        color = subregion_colors.get(subregion, "gray")
        plt.plot(data["month"], data["IF_incidence"], color=color, label=subregion, linewidth=2)

    # Plot national average
    plt.plot(monthly_if_national["month"], monthly_if_national["IF_incidence"], color="black",
             linewidth=3, linestyle="--", label="National")

    plt.xlabel("Month")
    plt.ylabel("Influenza Incidence per 100,000")
    plt.title("Monthly Influenza Incidence by Subregion (1997-2016)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "monthly_influenza_incidence_by_subregion.png"), dpi=300, bbox_inches="tight")
    plt.close()
else:
    print("⚠️ Influenza incidence data not found. Skipping influenza plot.")

# ---------- SUMMARY: Peak rainfall month & range per subregion ----------
if "TRain" in df.columns:
    # monthly mean rainfall per subregion
    rain_sub = (
        df.groupby(["subregion", "month"])["TRain"]
        .mean().reset_index()
    )
    # Peak month per subregion
    peak_idx = rain_sub.groupby("subregion")["TRain"].idxmax()
    peaks = rain_sub.loc[peak_idx, ["subregion", "month", "TRain"]].rename(
        columns={"month": "peak_month", "TRain": "peak_TRain_mm"}
    )
    # Range over months (min & max of monthly means)
    ranges = rain_sub.groupby("subregion")["TRain"].agg(
        min_mm="min", max_mm="max"
    ).reset_index()
    rain_summary = pd.merge(peaks, ranges, on="subregion", how="left")
    # Add a short textual range like "33.8-491.7"
    rain_summary["range_mm"] = rain_summary["min_mm"].round(1).astype(str) + "-" + rain_summary["max_mm"].round(
        1).astype(str)
    rain_summary.to_csv(os.path.join(OUTDIR, "subregion_rainfall_peak_and_range.csv"), index=False)
    print("✅ Saved rainfall peak & range summary to subregion_rainfall_peak_and_range.csv")

# ---------- BONUS: Save a tidy table of monthly regional means (for appendix) ----------
# Save all monthly averages
monthly_subregion.to_csv(os.path.join(OUTDIR, "monthly_subregion_averages.csv"), index=False)
yearly_incidence.to_csv(os.path.join(OUTDIR, "yearly_df_incidence_by_province.csv"), index=False)

print("✅ All figures and tables saved to:", OUTDIR)
if unmapped:
    print("⚠️ Unmapped provinces (please extend mapping):", unmapped)