import pandas as pd
import numpy as np
import random

# Create dummy matches.csv
teams = ['CSK', 'MI', 'RCB', 'KKR']
venues = ['Chepauk', 'Wankhede', 'Chinnaswamy', 'Eden Gardens']
dates = pd.date_range(start='2024-03-01', periods=100)

matches = pd.DataFrame({
    'match_id': range(1, 101),
    'date': dates,
    'team1': [random.choice(teams) for _ in range(100)],
    'team2': [random.choice(teams) for _ in range(100)],
    'venue': [random.choice(venues) for _ in range(100)],
    'toss_winner': [random.choice(teams) for _ in range(100)],
    'winner': [random.choice(teams) for _ in range(100)],
    'first_ings_score': [random.randint(140, 220) for _ in range(100)]
})
# Make sure team1 != team2
for i in range(len(matches)):
    while matches.loc[i, 'team1'] == matches.loc[i, 'team2']:
        matches.loc[i, 'team2'] = random.choice(teams)
matches.to_csv('../data/matches.csv', index=False)

# Create dummy deliveries.csv
deliveries = pd.DataFrame({
    'match_id': np.repeat(range(1, 101), 240),
    'batting_team': [random.choice(teams) for _ in range(24000)],
    'bowling_team': [random.choice(teams) for _ in range(24000)],
    'over': np.tile(np.repeat(range(1, 21), 6), 200),
    'total_runs': [random.randint(0, 6) for _ in range(24000)],
    'is_wicket': [random.choice([0, 0, 0, 0, 0, 0, 0, 0, 0, 1]) for _ in range(24000)]
})
deliveries.to_csv('../data/deliveries.csv', index=False)

# Create dummy orange_cap.csv
orange = pd.DataFrame({
    'player': ['P' + str(i) for i in range(1, 41)],
    'team': [teams[i % 4] for i in range(40)],
    'Total Runs': [random.randint(200, 800) for _ in range(40)],
    'Strike Rate': [random.uniform(110.0, 170.0) for _ in range(40)]
})
orange.to_csv('../data/orange_cap.csv', index=False)

# Create dummy purple_cap.csv
purple = pd.DataFrame({
    'player': ['P' + str(i) for i in range(41, 81)],
    'team': [teams[i % 4] for i in range(40)],
    'Wickets': [random.randint(5, 30) for _ in range(40)],
    'Economy': [random.uniform(6.0, 10.0) for _ in range(40)]
})
purple.to_csv('../data/purple_cap.csv', index=False)

print("Dummy data generated.")
