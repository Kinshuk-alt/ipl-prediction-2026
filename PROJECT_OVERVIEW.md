# IPL 2026 Prediction Project Overview

## 1. Purpose
This project is built to predict Indian Premier League (IPL) 2026 match outcomes and first-innings scores using historical match, delivery, and player form data. It combines data preparation, feature engineering, machine learning model training, and a simple web interface to generate match predictions.

## 2. Project Structure
- `data/`
  - Contains input CSV datasets: `matches.csv`, `deliveries.csv`, `orange_cap.csv`, `purple_cap.csv`, `predictions_2026.csv`.
- `frontend/`
  - Contains static web UI files: `index.html`, `app.js`, `style.css`.
- `src/`
  - `api.py`: FastAPI backend exposing an HTTP prediction endpoint and serving the frontend.
  - `train_and_predict.py`: Main ML pipeline that loads data, trains models, evaluates them, and exposes `predict_match()`.
  - `ipl_predictor.py`: A standalone predictor script with a separate workflow for training and example inference.
  - `test_data_gen.py`: Utility to generate dummy data for testing when real datasets are unavailable.
- `requirements.txt`
  - Python dependencies needed to run the project.
- `README.md`
  - Basic installation and run instructions.

## 3. Data Sources and Roles
### `matches.csv`
- Contains match-level metadata and results.
- Important columns: `match_id`, `date`, `venue`, `team1`, `team2`, `toss_winner`, `first_ings_score`, `match_winner`.

### `deliveries.csv`
- Contains ball-by-ball event data.
- Important columns: `match_no`, `batting_team`, `bowling_team`, `runs_of_bat`, `extras`, `wicket_type`.
- Used to compute team averages such as runs per over and wickets per match.

### `orange_cap.csv`
- Contains batting performance statistics.
- Important columns: `Team`, `Runs`, `Strike_rate`.
- Used to compute a batting team strength proxy.

### `purple_cap.csv`
- Contains bowling performance statistics.
- Important columns: `Team`, `Wickets`, `Economy_rate`.
- Used to compute a bowling team strength proxy.

## 4. Machine Learning Pipeline (`src/train_and_predict.py`)
### Data loading
- All datasets are loaded from `../data` relative to the `src` directory.
- Records missing `match_winner` or `first_ings_score` are removed.
- `date` values are parsed and sorted chronologically.

### Feature engineering
- Compute team-level features from deliveries:
  - average runs per over for batting teams
  - wickets per match for bowling teams
- Compute team strength indices from player form data:
  - batting TSI based on runs and strike rate
  - bowling TSI based on wickets and economy
- Construct match-level features for `team1` and `team2`.
- Determine venue home advantage by mapping the most frequent home team for each venue.
- Add a toss advantage indicator and whether `team1` won the toss.

### Encoding
- LabelEncode categorical columns: `team1`, `team2`, `venue`, `toss_winner`.
- Maintain encoders for prediction-time transformations.

### Targets
- Classification target: whether `team1` is the winner.
- Regression target: `first_ings_score`.

### Model training
- Train an `XGBClassifier` to predict the winner.
- Train a `RandomForestRegressor` to predict the first-innings score.
- The training split is chronological, with the first 80% of matches used for training and the remaining 20% for testing.

### Evaluation
- Logs classifier accuracy and precision.
- Logs regressor RMSE.

### Prediction helper
- `predict_match(team1, team2, venue, toss_winner)`
  - Normalizes team names and venues.
  - Encodes input values using trained label encoders.
  - Fills missing feature values with average metrics.
  - Returns predicted winner, projected score, and team win probabilities.

## 5. Backend API (`src/api.py`)
### FastAPI service
- Creates a REST API at `http://127.0.0.1:8000`.
- Loads the ML prediction function from `src/train_and_predict.py` on startup.

### Routes
- `POST /api/predict`
  - Accepts JSON body with `team1`, `team2`, `venue`, `toss_winner`.
  - Returns predicted winner, projected score, and win probabilities.
- `GET /`
  - Serves the frontend `index.html`.
- `GET /{filename}`
  - Serves static frontend files.

### CORS
- Configured to allow requests from common local development origins such as `127.0.0.1:5500` and `127.0.0.1:8000`.

## 6. Frontend (`frontend/app.js`)
### Purpose
- Presents a form to select team1, team2, venue, and toss winner.
- Sends the selected inputs to the backend API.
- Displays prediction results including winner, score, and confidence.

### Workflow
- Populates dropdowns with team and venue options.
- Updates toss winner options to only include chosen teams.
- Sends a POST request to `http://127.0.0.1:8000/api/predict`.
- Displays results in the result panel.

## 7. Running the project
### Install dependencies
```bash
python -m pip install -r requirements.txt
```

### Start the backend API
```bash
cd src
python api.py
```

### Open the frontend
- Open `frontend/index.html` in your browser.
- Or launch a local static server and visit the page.

### Use the app
- Select teams, venue, and toss winner.
- Click `Generate Prediction`.
- The UI calls the backend and displays the prediction.

## 8. Important notes
- The model depends on the specific dataset schema in `data/`.
- The frontend and backend must run together: the frontend calls the API at `127.0.0.1:8000`.
- The backend normalization layer matches common full team names and simplified venue inputs to the trained dataset values.

## 9. Current project behavior
- The backend is currently the main prediction entrypoint through `src/api.py` and `src/train_and_predict.py`.
- A standalone script `src/ipl_predictor.py` also exists for separate dataset experiments.
- A generated predictions file can appear at `data/predictions_2026.csv` after running the training/prediction module.
