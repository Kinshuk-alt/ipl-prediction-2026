import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

def main():
    print("Loading datasets...")
    try:
        matches = pd.read_csv('../data/matches.csv')
        deliveries = pd.read_csv('../data/deliveries.csv')
        orange_cap = pd.read_csv('../data/orange_cap.csv')
        purple_cap = pd.read_csv('../data/purple_cap.csv')
    except FileNotFoundError as e:
        print(f"Error loading datasets: {e}")
        print("Please ensure matches.csv, deliveries.csv, orange_cap.csv, and purple_cap.csv are in the current directory.")
        return

    # 1. Data Preparation & Merging
    print("Processing deliveries.csv for 'Average Runs per Over' and 'Wickets per Match'...")
    # Add total_runs from bat runs + extras
    deliveries['total_runs'] = deliveries['runs_of_bat'] + deliveries['extras']

    # Average Runs per Over
    balls_by_team = deliveries.groupby('batting_team').size()
    runs_by_team = deliveries.groupby('batting_team')['total_runs'].sum()
    avg_runs_per_over = (runs_by_team / (balls_by_team / 6.0)).rename('avg_runs_per_over')

    # Wickets per Match
    deliveries['is_wicket'] = deliveries['wicket_type'].notna().astype(int)
    wickets_by_team = deliveries.groupby('bowling_team')['is_wicket'].sum()
    matches_by_team = deliveries.groupby('bowling_team')['match_no'].nunique()
    wickets_per_match = (wickets_by_team / matches_by_team).rename('wickets_per_match')

    print("Incorporating player form from orange_cap.csv and purple_cap.csv...")
    orange_team = orange_cap.groupby('Team').agg({'Runs': 'sum', 'Strike_rate': 'mean'})
    orange_team.columns = ['team_total_runs', 'team_avg_strike_rate']

    purple_team = purple_cap.groupby('Team').agg({'Wickets': 'sum', 'Economy_rate': 'mean'})
    purple_team.columns = ['team_total_wickets', 'team_avg_economy']

    # Combine into Team Strength Index
    team_strength = pd.concat([avg_runs_per_over, wickets_per_match, orange_team, purple_team], axis=1).reset_index()
    team_strength.rename(columns={'index': 'team'}, inplace=True)
    # Fill any missing form info with average across teams
    team_strength = team_strength.fillna(team_strength.mean(numeric_only=True))

    print("Merging features into matches dataset...")
    matches = matches.merge(team_strength, left_on='team1', right_on='team', how='left').drop(columns=['team'])
    team1_cols = {col: f'team1_{col}' for col in team_strength.columns if col != 'team'}
    matches.rename(columns=team1_cols, inplace=True)

    matches = matches.merge(team_strength, left_on='team2', right_on='team', how='left').drop(columns=['team'])
    team2_cols = {col: f'team2_{col}' for col in team_strength.columns if col != 'team'}
    matches.rename(columns=team2_cols, inplace=True)

    # Fill NaNs with mean (for matches where team might not be in the form dataset)
    matches = matches.fillna(matches.mean(numeric_only=True))
    matches = matches.dropna(subset=['team1', 'team2', 'toss_winner', 'venue', 'match_winner', 'first_ings_score'])

    # 2. Feature Engineering
    print("Performing feature engineering...")
    le_team = LabelEncoder()
    le_venue = LabelEncoder()

    # Get all possible teams to fit encoder correctly
    all_teams = pd.concat([matches['team1'], matches['team2'], matches['toss_winner'], matches['match_winner']]).dropna().unique()
    le_team.fit(all_teams)
    # Get all venues
    le_venue.fit(matches['venue'].dropna())

    matches['team1_encoded'] = le_team.transform(matches['team1'])
    matches['team2_encoded'] = le_team.transform(matches['team2'])
    matches['toss_winner_encoded'] = le_team.transform(matches['toss_winner'])
    matches['venue_encoded'] = le_venue.transform(matches['venue'])

    # Target fields encoding
    matches = matches.dropna(subset=['match_winner', 'first_ings_score']) # Drop if targets are missing
    winner_encoder = LabelEncoder()
    matches['target_winner'] = winner_encoder.fit_transform(matches['match_winner'])

    # Base home venues logic mapping
    home_venues = {
        'Chennai Super Kings': ['Chennai', 'MA Chidambaram'], 'CSK': ['Chennai', 'MA Chidambaram'],
        'Mumbai Indians': ['Mumbai', 'Wankhede', 'Brabourne', 'DY Patil'], 'MI': ['Mumbai', 'Wankhede'],
        'Royal Challengers Bangalore': ['Bangalore', 'M Chinnaswamy'], 'RCB': ['Bangalore', 'M Chinnaswamy'],
        'Kolkata Knight Riders': ['Kolkata', 'Eden Gardens'], 'KKR': ['Kolkata', 'Eden Gardens'],
        'Delhi Capitals': ['Delhi', 'Arun Jaitley', 'Feroz Shah Kotla'], 'DC': ['Delhi', 'Arun Jaitley'],
        'Rajasthan Royals': ['Jaipur', 'Sawai Mansingh'], 'RR': ['Jaipur', 'Sawai Mansingh'],
        'Sunrisers Hyderabad': ['Hyderabad', 'Rajiv Gandhi'], 'SRH': ['Hyderabad', 'Rajiv Gandhi'],
        'Punjab Kings': ['Mohali', 'Punjab Cricket Association', 'Dharamsala'], 'PBKS': ['Mohali'],
        'Lucknow Super Giants': ['Lucknow', 'Ekana'], 'LSG': ['Lucknow', 'Ekana'],
        'Gujarat Titans': ['Ahmedabad', 'Narendra Modi', 'Motera'], 'GT': ['Ahmedabad', 'Narendra Modi']
    }

    def is_home(row):
        team_ven = home_venues.get(row['team1'], [])
        for v in team_ven:
            if v.lower() in str(row['venue']).lower():
                return 1
        return 0

    matches['is_home_team'] = matches.apply(is_home, axis=1)

    # Toss Factor: Historical win percentage when a team wins the toss
    toss_won_and_match_won = matches[matches['toss_winner'] == matches['match_winner']].groupby('toss_winner').size()
    toss_won_total = matches.groupby('toss_winner').size()
    hist_toss_conv = (toss_won_and_match_won / toss_won_total).to_dict()
    matches['toss_win_match_win'] = matches['toss_winner'].map(hist_toss_conv).fillna(0.5)

    # 3. Model Training
    print("Preparing data for training (80-20 split, chronological)...")
    if 'date' in matches.columns:
        matches['date'] = pd.to_datetime(matches['date'], errors='coerce')
        matches = matches.dropna(subset=['date'])
        matches = matches.sort_values(by='date')

    features = [
        'team1_encoded', 'team2_encoded', 'venue_encoded', 'toss_winner_encoded',
        'is_home_team', 'toss_win_match_win',
        'team1_avg_runs_per_over', 'team1_wickets_per_match', 'team1_team_total_runs', 'team1_team_avg_strike_rate', 'team1_team_total_wickets', 'team1_team_avg_economy',
        'team2_avg_runs_per_over', 'team2_wickets_per_match', 'team2_team_total_runs', 'team2_team_avg_strike_rate', 'team2_team_total_wickets', 'team2_team_avg_economy'
    ]

    X = matches[features]
    y_winner = matches['target_winner']
    y_score = matches['first_ings_score']

    split_idx = int(len(matches) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_win_train, y_win_test = y_winner.iloc[:split_idx], y_winner.iloc[split_idx:]
    y_score_train, y_score_test = y_score.iloc[:split_idx], y_score.iloc[split_idx:]

    print("Training Random Forest Classifier for Match Winner...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_win_train)

    print("Training Random Forest Regressor for First Innings Score...")
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train, y_score_train)

    # 4. Output Requirements
    win_preds = clf.predict(X_test)
    acc = accuracy_score(y_win_test, win_preds)
    prec = precision_score(y_win_test, win_preds, average='weighted', zero_division=0)

    score_preds = reg.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_score_test, score_preds))

    print("\n--- Model Evaluation ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"RMSE:      {rmse:.4f}\n")

    def predict_match(team1, team2, venue, toss_winner):
        class HandlingError(Exception): pass
        try:
            input_data = {
                'team1_encoded': le_team.transform([team1])[0] if team1 in le_team.classes_ else 0,
                'team2_encoded': le_team.transform([team2])[0] if team2 in le_team.classes_ else 0,
                'venue_encoded': le_venue.transform([venue])[0] if venue in le_venue.classes_ else 0,
                'toss_winner_encoded': le_team.transform([toss_winner])[0] if toss_winner in le_team.classes_ else 0,
                'is_home_team': 1 if any(v.lower() in venue.lower() for v in home_venues.get(team1, [])) else 0,
                'toss_win_match_win': hist_toss_conv.get(toss_winner, 0.5)
            }
        except Exception as e:
            print("Error encoding inputs:", e)
            return None

        # Add team strength features
        for f in features:
            if f not in input_data:
                team_key = team1 if 'team1' in f else team2
                suffix = f.replace('team1_', '').replace('team2_', '')
                
                if team_key in team_strength['team'].values:
                    val = team_strength[team_strength['team'] == team_key][suffix].values[0]
                else:
                    val = team_strength[suffix].mean()  # fallback to mean
                input_data[f] = val

        df_input = pd.DataFrame([input_data])[features]
        
        expected_score = reg.predict(df_input)[0]
        predicted_winner_encoded = clf.predict(df_input)[0]
        win_prob_array = clf.predict_proba(df_input)[0]
        
        predicted_winner = winner_encoder.inverse_transform([predicted_winner_encoded])[0]
        max_win_prob = max(win_prob_array)

        return {
            'Predicted Winner': predicted_winner,
            'Winning Probability': f"{max_win_prob*100:.2f}%",
            'Projected First Innings Score': round(expected_score)
        }

    # Example Prediction
    example_t1 = "Chennai Super Kings"
    example_t2 = "Mumbai Indians"
    example_venue = "Wankhede Stadium"
    example_toss = "Mumbai Indians"
    print(f"--- Example Match Prediction --- ({example_t1} vs {example_t2} at {example_venue})")
    
    # We pass random arguments just to check if code flows, 
    # but we will only print this if datasets were loaded earlier.
    res = predict_match(example_t1, example_t2, example_venue, example_toss)
    if res:
        print(f"Predicted Winner: {res['Predicted Winner']}")
        print(f"Winning Probability: {res['Winning Probability']}")
        print(f"Projected Score: {res['Projected First Innings Score']}")
        
    return predict_match

if __name__ == "__main__":
    main()
