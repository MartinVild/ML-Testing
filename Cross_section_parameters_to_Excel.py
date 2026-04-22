import pandas as pd
from openpyxl import load_workbook
from pathlib import Path
from typing import Union, Tuple
from Functions import get_section_property

# === Step 1: Load IDEA Results (sheet "Random") ===
df = pd.read_excel("IDEA Results.xlsx", sheet_name="Random")
section_names = df.iloc[:, 5]  # Column F (0-based index)

# === Step 2: Load Cross-section data just once ===
# Skip row 2 (units), keep headers from row 1
cross_sections_df = pd.read_excel("Cross-sections.xlsx", skiprows=[1])

# Set first column (section names) as index for fast lookup
cross_sections_df.set_index(cross_sections_df.columns[0], inplace=True)

# Optional: load units from row 2
units_row = pd.read_excel("Cross-sections.xlsx", nrows=1, skiprows=[0])
units_map = dict(zip(units_row.columns[1:], units_row.iloc[0, 1:]))

# === Step 3 & 4: Fetch multiple properties and add columns ===
properties_to_fetch = ["B", "D", "tf", "tw", "rw"]  # Modify as needed

for prop in properties_to_fetch:
    values = []
    for section in section_names:
        try:
            value = cross_sections_df.loc[section, prop]
        except KeyError:
            value = None
        values.append(value)
    
    # Add values column
    df[f"{prop} [value]"] = values

    # Add unit column (optional)
    #unit = units_map.get(prop, "")
    #df[f"{prop} [unit]"] = unit

# === Step 5: Save results to new Excel file ===
output_path = "IDEA Results with Properties.xlsx"
df.to_excel(output_path, index=False)

print(f"Saved updated results to: {output_path}")