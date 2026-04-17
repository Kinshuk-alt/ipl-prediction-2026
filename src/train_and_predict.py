import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, mean_squared_error
import warnings
import os

warnings.filterwarnings('ignore')

# Determine script directory
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, '..', 'data')

# 1. Load Data
try:
    matches_df = pd.read_csv(os.path.join(data_dir, 'matches.csv'))
    deliveries_df = pd.read_csv(os.path.join(data_dir, 'deliveries.csv'))
    orange_cap_df = pd.read_csv(os.path.join(data_dir, 'orange_cap.csv'))
    purple_cap_df = pd.read_csv(os.path.join(data_dir, 'purple_cap.csv'))
except Exception as e:
    print(f"Error loading datasets: {e}")
    exit(1)

# Preprocess matches
matches_df = matches_df.dropna(subset=['match_winner', 'first_ings_score'])

# Convert date for sorting assuming formats like 'Mar 22, 2025' or 'March 22,2025'
matches_df['date'] = pd.to_datetime(matches_df['date'], errors='coerce')
matches_df = matches_df.sort_values(by='date').reset_index(drop=True)

# 2. Team Averages from Deliveries
team_runs = deliveries_df.groupby('batting_team')['runs_of_bat'].sum() + deliveries_df.groupby('batting_team')['extras'].sum()
team_balls = deliveries_df.groupby('batting_team')['match_no'].count()
team_overs = team_balls / 6.0
avg_runs_per_over = (team_runs / team_overs).to_dict()

# Wickets per Match
wickets_df = deliveries_df.dropna(subset=['wicket_type'])
team_wickets = wickets_df.groupby('bowling_team')['wicket_type'].count()
team_matches = deliveries_df.groupby('bowling_team')['match_no'].nunique()
wickets_per_match = (team_wickets / team_matches).to_dict()

for col, new_col in [('team1', 'team1_avg_rpo'), ('team2', 'team2_avg_rpo')]:
    matches_df[new_col] = matches_df[col].map(avg_runs_per_over)
    
for col, new_col in [('team1', 'team1_wpm'), ('team2', 'team2_wpm')]:
    matches_df[new_col] = matches_df[col].map(wickets_per_match)

# 3. Team Strength Index
team_bat_runs = orange_cap_df.groupby('Team')['Runs'].sum()
team_bat_sr = orange_cap_df.groupby('Team')['Strike_rate'].mean()
batting_tsi = (team_bat_runs * team_bat_sr) / 100 

team_bowl_wkt = purple_cap_df.groupby('Team')['Wickets'].sum()
team_bowl_eco = purple_cap_df.groupby('Team')['Economy_rate'].mean()
bowling_tsi = team_bowl_wkt / team_bowl_eco

team_tsi = (batting_tsi + bowling_tsi * 100).to_dict()

for col, new_col in [('team1', 'team1_tsi'), ('team2', 'team2_tsi')]:
    matches_df[new_col] = matches_df[col].map(team_tsi).fillna(method='ffill')

matches_df.fillna(0, inplace=True)

# Filter numeric first_ings_score (removes 'super over' text rows)
matches_df['first_ings_score'] = pd.to_numeric(matches_df['first_ings_score'], errors='coerce')
matches_df = matches_df[matches_df['first_ings_score'].notna()].copy()

# 4. Feature Engineering
label_encoders = {}
cat_cols = ['team1', 'team2', 'venue', 'toss_winner']
for col in cat_cols:
    le = LabelEncoder()
    # Replace any unforeseen categories safely during prediction
    matches_df[col] = le.fit_transform(matches_df[col])
    label_encoders[col] = le
    
venue_map_df = matches_df.copy()
venue_map_df['team1_orig'] = label_encoders['team1'].inverse_transform(matches_df['team1'])
venue_map_df['venue_orig'] = label_encoders['venue'].inverse_transform(matches_df['venue'])
# Identify main home team per venue
home_teams = venue_map_df.groupby('venue_orig')['team1_orig'].agg(lambda x: x.value_counts().index[0]).to_dict()

def is_home(row):
    orig_venue = label_encoders['venue'].inverse_transform([int(row['venue'])])[0]
    orig_team1 = label_encoders['team1'].inverse_transform([int(row['team1'])])[0]
    return 1 if home_teams.get(orig_venue) == orig_team1 else 0

matches_df['is_home_team'] = matches_df.apply(is_home, axis=1)

matches_df['team1_toss_win'] = (matches_df['team1'] == matches_df['toss_winner']).astype(int)

# Target Variables
def determine_winner(r):
    try:
        t1 = label_encoders['team1'].inverse_transform([int(r['team1'])])[0]
        return 1 if r['match_winner'] == t1 else 0
    except:
        return 0

matches_df['winner_is_team1'] = matches_df.apply(determine_winner, axis=1)

X_cols = ['team1', 'team2', 'venue', 'toss_winner', 'team1_avg_rpo', 'team2_avg_rpo', 
          'team1_wpm', 'team2_wpm', 'team1_tsi', 'team2_tsi', 'is_home_team', 'team1_toss_win']

X = matches_df[X_cols]
y_clf = matches_df['winner_is_team1']
y_reg = matches_df['first_ings_score'].astype(float)

# Sequential Split (Chronological)
split_idx = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_clf_train, y_clf_test = y_clf.iloc[:split_idx], y_clf.iloc[split_idx:]
y_reg_train, y_reg_test = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]

# Ensure sizes
if len(X_train) == 0 or len(X_test) == 0:
    print("Not enough data to split.")
    exit(1)

# Model Training
clf = XGBClassifier(random_state=42, n_estimators=100)
clf.fit(X_train, y_clf_train)

reg = RandomForestRegressor(random_state=42, n_estimators=100)
reg.fit(X_train, y_reg_train)

# Evaluation
clf_preds = clf.predict(X_test)
acc = accuracy_score(y_clf_test, clf_preds)
prec = precision_score(y_clf_test, clf_preds, zero_division=0)

reg_preds = reg.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_reg_test, reg_preds))

print(f"--- Evaluation Metrics ---")
print(f"XGBoost Classifier:")
print(f"  Accuracy:  {acc:.4f}")
print(f"  Precision: {prec:.4f}")
print(f"Random Forest Regressor:")
print(f"  RMSE:      {rmse:.4f}\n")

TEAM_ALIASES = {
    'Chennai Super Kings': 'CSK',
    'Mumbai Indians': 'MI',
    'Royal Challengers Bangalore': 'RCB',
    'Kolkata Knight Riders': 'KKR',
    'Delhi Capitals': 'DC',
    'Rajasthan Royals': 'RR',
    'Sunrisers Hyderabad': 'SRH',
    'Punjab Kings': 'PBKS',
    'Lucknow Super Giants': 'LSG',
    'Gujarat Titans': 'GT',
    'CSK': 'CSK',
    'MI': 'MI',
    'RCB': 'RCB',
    'KKR': 'KKR',
    'DC': 'DC',
    'RR': 'RR',
    'SRH': 'SRH',
    'PBKS': 'PBKS',
    'LSG': 'LSG',
    'GT': 'GT'
}

VENUE_ALIASES = {
    'Wankhede Stadium': 'Wankhede Stadium, Mumbai',
    'M Chinnaswamy': 'M. Chinnaswamy Stadium, Bangalore',
    'MA Chidambaram': 'MA Chidambaram Stadium, Chennai',
    'Arun Jaitley': 'Arun Jaitley Stadium, Delhi',
    'Sawai Mansingh': 'Sawai Mansingh Stadium, Jaipur',
    'Rajiv Gandhi': 'Rajiv Gandhi International Stadium, Hyderabad',
    'Narendra Modi': 'Narendra Modi Stadium, Ahmedabad',
    'Ekana': 'Ekana Cricket Stadium, Lucknow',
    'HPCA Stadium': 'HPCA Stadium, Dharamsala',
    'ACA-VDCA': 'ACA-VDCA Cricket Stadium, Vishakhapatnam',
    'Eden Gardens': 'Eden Gardens, Kolkata',
    'Barsapara Stadium': 'Barsapara Stadium, Guwahati',
    'New PCA Cricket Stadium': 'New PCA Cricket Stadium, Mullanpur',
    'Wankhede Stadium, Mumbai': 'Wankhede Stadium, Mumbai',
    'M. Chinnaswamy Stadium, Bangalore': 'M. Chinnaswamy Stadium, Bangalore',
    'MA Chidambaram Stadium, Chennai': 'MA Chidambaram Stadium, Chennai',
    'Arun Jaitley Stadium, Delhi': 'Arun Jaitley Stadium, Delhi',
    'Sawai Mansingh Stadium, Jaipur': 'Sawai Mansingh Stadium, Jaipur',
    'Rajiv Gandhi International Stadium, Hyderabad': 'Rajiv Gandhi International Stadium, Hyderabad',
    'Narendra Modi Stadium, Ahmedabad': 'Narendra Modi Stadium, Ahmedabad',
    'Ekana Cricket Stadium, Lucknow': 'Ekana Cricket Stadium, Lucknow',
    'HPCA Stadium, Dharamsala': 'HPCA Stadium, Dharamsala',
    'ACA-VDCA Cricket Stadium, Vishakhapatnam': 'ACA-VDCA Cricket Stadium, Vishakhapatnam',
    'Eden Gardens, Kolkata': 'Eden Gardens, Kolkata',
    'Barsapara Stadium, Guwahati': 'Barsapara Stadium, Guwahati',
    'New PCA Cricket Stadium, Mullanpur': 'New PCA Cricket Stadium, Mullanpur'
}


def normalize_team(name):
    if name is None:
        return None
    name = str(name).strip()
    return TEAM_ALIASES.get(name, TEAM_ALIASES.get(name.title(), None))


def normalize_venue(name):
    if name is None:
        return None
    name = str(name).strip()
    if name in VENUE_ALIASES:
        return VENUE_ALIASES[name]
    for key, val in VENUE_ALIASES.items():
        if key.lower() in name.lower():
            return val
    return name


def predict_match(team1, team2, venue, toss_winner):
    """
    Predicts the match winner and first innings score.
    Outputs probabilistic predictions.
    """
    team1 = normalize_team(team1)
    team2 = normalize_team(team2)
    toss_winner = normalize_team(toss_winner)
    venue = normalize_venue(venue)

    try:
        t1_enc = label_encoders['team1'].transform([team1])[0]
        t2_enc = label_encoders['team2'].transform([team2])[0]
        v_enc = label_encoders['venue'].transform([venue])[0]
        tw_enc = label_encoders['toss_winner'].transform([toss_winner])[0]
    except ValueError as e:
        print(f"Warning: Unknown category encountered in input. {e}")
        return None

    t1_rpo = avg_runs_per_over.get(team1, np.mean(list(avg_runs_per_over.values())))
    t2_rpo = avg_runs_per_over.get(team2, np.mean(list(avg_runs_per_over.values())))
    t1_wpm = wickets_per_match.get(team1, np.mean(list(wickets_per_match.values())))
    t2_wpm = wickets_per_match.get(team2, np.mean(list(wickets_per_match.values())))

    t1_tsi = team_tsi.get(team1, np.mean(list(team_tsi.values())))
    t2_tsi = team_tsi.get(team2, np.mean(list(team_tsi.values())))

    home_val = 1 if home_teams.get(venue) == team1 else 0
    t1_toss_win = 1 if team1 == toss_winner else 0

    features = pd.DataFrame([{
        'team1': t1_enc,
        'team2': t2_enc,
        'venue': v_enc,
        'toss_winner': tw_enc,
        'team1_avg_rpo': t1_rpo,
        'team2_avg_rpo': t2_rpo,
        'team1_wpm': t1_wpm,
        'team2_wpm': t2_wpm,
        'team1_tsi': t1_tsi,
        'team2_tsi': t2_tsi,
        'is_home_team': home_val,
        'team1_toss_win': t1_toss_win
    }])

    win_prob = clf.predict_proba(features)[0]
    t1_prob = win_prob[1]
    t2_prob = win_prob[0]

    proj_score = reg.predict(features)[0]

    predicted_winner = team1 if t1_prob > 0.5 else team2
    return predicted_winner, int(proj_score), t1_prob, t2_prob

def predict_all_matches():
    print("\nPredicting winners for all 74 matches (using the historical match structure)...")
    schedule_df = pd.read_csv(os.path.join(data_dir, 'matches.csv'))
    results = []
    for idx, row in schedule_df.iterrows():
        t1 = row['team1']
        t2 = row['team2']
        venue = row['venue']
        toss = row['toss_winner']
        if pd.isna(toss): toss = t1 # Fallback
        res = predict_match(t1, t2, venue, toss)
        if res:
            winner, score, t1_p, t2_p = res
            results.append({
                'match_id': row.get('match_id', idx+1),
                'team1': t1,
                'team2': t2,
                'venue': venue,
                'toss_winner': toss,
                'predicted_winner': winner,
                'projected_first_ings_score': score,
                'team1_win_prob': round(t1_p, 4),
                'team2_win_prob': round(t2_p, 4)
            })
    
    res_df = pd.DataFrame(results)
    out_path = os.path.join(data_dir, 'predictions_2026.csv')
    res_df.to_csv(out_path, index=False)
    print(f"Predictions saved to {out_path} for {len(res_df)} matches.")
    
if __name__ == "__main__":
    predict_all_matches()
