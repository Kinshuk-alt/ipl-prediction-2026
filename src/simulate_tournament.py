import pandas as pd
import os
import sys

# We will import predict_match from train_and_predict
# Make sure stdout matches
import io
original_stdout = sys.stdout
sys.stdout = io.StringIO()
from train_and_predict import predict_match
sys.stdout = original_stdout

script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, '..', 'data')

preds_df = pd.read_csv(os.path.join(data_dir, 'predictions_2026.csv'))
matches_df = pd.read_csv(os.path.join(data_dir, 'matches.csv'))

# 'stage' column contains 'League' for league matches
league_matches = matches_df[matches_df['stage'].str.lower().str.contains('league', na=False)]
if league_matches.empty:
    league_matches = matches_df.iloc[:70]

# Tally the wins
standings = {}
# Using index matching to grab corresponding rows in predictions
for idx, row in league_matches.iterrows():
    # predict matches output has match_id roughly mapping to idx + 1
    pred_row = preds_df[preds_df['match_id'] == (idx + 1)]
    if not pred_row.empty:
        winner = pred_row.iloc[0]['predicted_winner']
        standings[winner] = standings.get(winner, 0) + 2

sorted_standings = sorted(standings.items(), key=lambda x: x[1], reverse=True)
print("--- League Stage Simulated Standings (Top 4) ---")
for i, (team, points) in enumerate(sorted_standings):
    print(f"{i+1}. {team} - {points} points")

top4 = [team for team, pts in sorted_standings[:4]]

print("\n--- Playoff Simulation ---")
playoff_venue = 'Narendra Modi Stadium, Ahmedabad'

# Qualifier 1: Rank 1 vs Rank 2
team1, team2 = top4[0], top4[1]
print(f"Qualifier 1: {team1} vs {team2}")
# Suppress standard output from predict_match
sys.stdout = io.StringIO()
q1_res = predict_match(team1, team2, playoff_venue, team1)
sys.stdout = original_stdout
q1_winner, q1_score, _, _ = q1_res
q1_loser = team2 if q1_winner == team1 else team1
print(f" -> Winner: {q1_winner} (Advances directly to Finals)")

# Eliminator: Rank 3 vs Rank 4
team3, team4 = top4[2], top4[3]
print(f"Eliminator: {team3} vs {team4}")
sys.stdout = io.StringIO()
elim_res = predict_match(team3, team4, playoff_venue, team3)
sys.stdout = original_stdout
elim_winner, elim_score, _, _ = elim_res
print(f" -> Winner: {elim_winner} (Advances to Qualifier 2)")

# Qualifier 2: Loser of Q1 vs Winner of Eliminator
print(f"Qualifier 2: {q1_loser} vs {elim_winner}")
sys.stdout = io.StringIO()
q2_res = predict_match(q1_loser, elim_winner, playoff_venue, q1_loser)
sys.stdout = original_stdout
q2_winner, q2_score, _, _ = q2_res
print(f" -> Winner: {q2_winner} (Advances to Finals)")

print("\n" + "="*50)
print(f" PROJECTED finalists FOR IPL 2026: ")
print(f"          {q1_winner}   vs   {q2_winner} ")
print("="*50)
