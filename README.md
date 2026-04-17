# IPL 2026 Prediction Project

This project predicts the outcomes of IPL 2026 matches, including Match Winners and Projected First Innings Scores, using historical data and player forms.

## Project Structure

- `data/`: Folder to place your dataset CSV files (`matches.csv`, `deliveries.csv`, `orange_cap.csv`, `purple_cap.csv`).
- `src/`: Source code directory.
  - `ipl_predictor.py`: The main predictor script containing the machine learning pipelines.
  - `test_data_gen.py`: A utility script to generate dummy datasets if real ones are not available.
- `requirements.txt`: Python package dependencies.

## Installation

Ensure you have Python installed. Install all dependencies using:
```bash
pip install -r requirements.txt
```

## Running the Project

1. Place your data files into the **`data/`** directory.
2. If you don't have datasets yet and just want to test if the project runs, first generate dummy data by running:
```bash
cd src
python test_data_gen.py
# (Ensure you move the generated CSVs to the `data/` folder if you do this)
```

3. Update `src/ipl_predictor.py` path references to load from `../data/` if needed, or simply run the script in the directory where your CSV files are located. 

```bash
cd src
python ipl_predictor.py
```
