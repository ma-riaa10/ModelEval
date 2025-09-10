import os
from Data_convert import convert_file

# Define input and output folders
input_folder = "C:/Users/jelje/OneDrive - Queen's University Belfast/ModelEval/Data/"
output_folder = "C:/Users/jelje/OneDrive - Queen's University Belfast/ModelEval/DF_csv/"

# Loop through all files in the input folder
for file_name in os.listdir(input_folder):
    # Check if the file is an Excel file
    if file_name.endswith(".xlsx"):
        try:
            convert_file(file_name, input_folder, output_folder)
        except Exception as e:
            print(f"❌ Error processing {file_name}: {e}")