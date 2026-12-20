from pathlib import Path
import subprocess
import sys

project = Path(__file__).resolve().parent
steps = ['prepare_source.py', 'standardize_categories.py', 'clean_numeric_dates.py', 'clean_companies_engines.py', 'clean_regions_transmission.py', 'market_eda.py', 'market_segment_eda.py', 'mercur_analysis.py']

if not (project / "outputs/autokz2019.csv").is_file():
    sys.exit("Place the original autokz2019.csv file in the outputs directory.")

for step in steps:
    print("Running", step, flush=True)
    subprocess.run([sys.executable, str(project / step)], cwd=project, check=True)
