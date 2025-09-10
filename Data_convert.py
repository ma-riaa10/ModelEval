import pandas as pd
import os


def convert_file(file_name, input_path, output_path, output_format='csv'):
    # Construct full input path
    full_input_path = os.path.join(input_path, file_name)

    # Read Excel file
    city_data = pd.read_excel(full_input_path)

    # Convert 'year_month' column to datetime
    city_data['year_month'] = pd.to_datetime(city_data['year_month'], format='%Y%m')

    # Set 'year_month' as index
    city_data = city_data.set_index('year_month')

    # Create output file name
    base_name = os.path.splitext(file_name)[0].replace(" ", "")
    output_file = os.path.join(output_path, f"{base_name}.{output_format}")

    # Save to desired format
    if output_format == 'csv':
        city_data.to_csv(path_or_buf=output_file, index=True)
    elif output_format == 'xlsx':
        city_data.to_excel(output_file, index=True)
    else:
        raise ValueError("Unsupported output format. Use 'csv' or 'xlsx'.")

    print(f"✅ File saved as: {output_file}")
