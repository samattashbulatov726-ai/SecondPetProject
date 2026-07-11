import pandas as pd
import joblib
import numpy as np
import pip
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, accuracy_score,classification_report
from xgboost import XGBClassifier
from sklearn.metrics import RocCurveDisplay

df = pd.read_csv('nhl_games_2023.csv')


vaz = [
    'id',
    'date',
    'teams.home.name',
    'teams.away.name',
    'scores.home',
    'scores.away',
]

dfl = df[vaz].copy()
dfl['winner'] = np.where(dfl['scores.home'] > dfl['scores.away'], dfl['teams.home.name'],dfl['teams.away.name'])

dfl["date"] = pd.to_datetime(dfl["date"])

def get_win_rate(team_name, before_date, df, window=5):
    past_matches = df[df['date'] < before_date]
    team_history = past_matches[
        (past_matches['teams.home.name'] == team_name) | (past_matches['teams.away.name'] == team_name)
    ]
    team_history = team_history.tail(window)
    if len(team_history) == 0:
        return 0.5
    az = (team_history['winner'] == team_name).sum()
    av = az / len(team_history)
    return av

def get_goals_stats(team_name, before_date, df, window=5):
    past_matches = df[df['date'] < before_date]
    team_history = past_matches[
        (past_matches['teams.home.name'] == team_name) | (past_matches['teams.away.name'] == team_name)
        ]
    team_history = team_history.tail(window)
    if len(team_history) == 0:
        return 2.5, 2.5
    scored = np.where(team_history['teams.home.name'] == team_name,team_history['scores.home'],team_history['scores.away'])
    mean_scored = scored.mean()
    conceded = np.where(team_history['teams.home.name'] == team_name, team_history['scores.away'],
                      team_history['scores.home'])
    mean_conceded = conceded.mean()
    return mean_scored, mean_conceded

def home_team_win_rate_at_home(team_name, before_date, df, window=5):
    past_matches = df[df["date"] < before_date]
    team_history = past_matches[past_matches['teams.home.name'] == team_name]
    team_history = team_history.tail(window)
    if len(team_history) == 0:
        return 0.5
    az = (team_history['winner'] == team_name).sum()
    av = az / len(team_history)
    return av
def get_days_off(team_name, before_date, df):
    past_matches = df[df['date'] < before_date]
    team_history = past_matches[
        (past_matches['teams.home.name'] == team_name) | (past_matches['teams.away.name'] == team_name)
        ]
    team_history = team_history.tail(1)
    if len(team_history) == 0:
        return 7
    last_day = team_history['date'].iloc[0]
    days_off = (before_date - last_day).days
    return days_off

dfl["home_win_rate"] = dfl.apply(
    lambda row: get_win_rate(row["teams.home.name"],row["date"],dfl), axis=1

)
dfl["away_win_rate"] = dfl.apply(
    lambda row: get_win_rate(row["teams.away.name"],row["date"],dfl), axis=1
)

dfl[["home_goals_scored_mean_5" , "home_goals_conceded_mean_5"]] = dfl.apply(
    lambda row: get_goals_stats(row["teams.home.name"],row["date"],dfl),axis=1,
    result_type = 'expand'
)

dfl[["away_goals_scored_mean_5" , "away_goals_conceded_mean_5"]] = dfl.apply(
    lambda row: get_goals_stats(row["teams.away.name"],row["date"],dfl),axis=1,
    result_type = 'expand'
)

dfl["home_team_win_rate_at_home"] = dfl.apply(
    lambda row: home_team_win_rate_at_home(row["teams.home.name"],row["date"],dfl),axis=1,
)

dfl["home_days_off"] = dfl.apply(
    lambda row: get_days_off(row["teams.home.name"],row["date"],dfl), axis=1
)

dfl["away_days_off"] = dfl.apply(
    lambda row: get_days_off(row["teams.away.name"],row["date"],dfl), axis=1
)


plt.figure(figsize=(10,6))
sns.scatterplot(dfl,x = 'home_win_rate', y = 'home_days_off')
plt.show()

dfl.groupby("teams.home.name")["scores.home"].mean().plot(
    kind="bar", figsize=(15, 5), color="skyblue"
)
plt.show()

dfl.groupby("teams.away.name")["scores.away"].mean().plot(
    kind="bar", figsize=(15, 5), color="skyblue"
)
plt.show()

plt.figure(figsize=(10,6))
sns.scatterplot(dfl, x = "home_goals_scored_mean_5" , y = "home_goals_conceded_mean_5")
plt.show()

plt.figure(figsize=(10,6))
sns.scatterplot(dfl, x = "away_goals_scored_mean_5" , y = "away_goals_conceded_mean_5")
plt.show()

dfl['target'] = (dfl['scores.home'] > dfl['scores.away']).astype(int)

x = dfl[[
    'home_win_rate',
    'away_win_rate',
    "home_goals_scored_mean_5",
    "away_goals_scored_mean_5",
    "home_days_off",
    "away_days_off",
    "home_team_win_rate_at_home"
]]
y = dfl['target']

xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size = 0.2, random_state = 42, stratify = y)

pipeline1 = Pipeline([
    ("StandardScaler",StandardScaler()),
    ("model", XGBClassifier())
])


pipeline2 = Pipeline([
    ("StandardScaler",StandardScaler()),
    ("model", RandomForestClassifier())
])

pipeline1.fit(xtrain, ytrain)
pipeline2.fit(xtrain, ytrain)
ypred1 = pipeline1.predict(xtest)
ypred2 = pipeline2.predict(xtest)

print('XGBClassifier:', ypred1)
print('Accuracy:', accuracy_score(ytest, ypred1),'Classification report:', classification_report(ytest, ypred1))
print('RandomForestClassifier:', ypred2)
print('Accuracy:', accuracy_score(ytest, ypred2),'Classification report:', classification_report(ytest, ypred2))

param_grid2 = {
    "model__n_estimators": [50, 100, 150, 200],
    "model__max_depth": [3,5,10,None],
    "model__min_samples_split": [2,3,4,5]
}

param_grid1 = {
    "model__n_estimators": [50, 100, 150, 200],
    "model__max_depth": [3,5,10,25],
    "model__learning_rate": [0.1,0.2,0.3],
    "model__min_child_weight": [0.25,0.5,0.75,1]
}

grid1 = GridSearchCV(
    pipeline1,
    param_grid1,
    cv = 5,
    n_jobs=-1
)

grid2 = GridSearchCV(
    pipeline2,
    param_grid2,
    cv = 5,
    n_jobs=-1
)

grid1.fit(xtrain, ytrain)
grid2.fit(xtrain, ytrain)

print('XGBClassifier:', grid1.best_params_,grid1.best_score_)
print('RandomForestClassifier:', grid2.best_params_,grid2.best_score_)

print(grid1.score(xtest, ytest))
print(grid2.score(xtest, ytest))

bestmodel1 = grid1.best_estimator_
bestmodel2 = grid2.best_estimator_

final_pred_xgb = bestmodel1.predict(xtest)
final_pred_rf = bestmodel2.predict(xtest)

importancesxgb = bestmodel1.named_steps['model'].feature_importances_
importancesrf = bestmodel2.named_steps['model'].feature_importances_

featurenames = xtrain.columns

importancesdfxgb = pd.DataFrame({
    "feature": featurenames,
    "importance": importancesxgb,
})

importancesdfrf = pd.DataFrame({
    "feature": featurenames,
    "importance": importancesrf,
})

importancesdfxgb = importancesdfxgb.sort_values('importance', ascending = False)
importancesdfrf = importancesdfrf.sort_values('importance', ascending = False)

print('\n=== Топ 5важных признаков для XGBoost ===')
print(importancesdfxgb.head(5))

print('\n=== Топ 5 важным признаков для RandomForest ===')
print(importancesdfrf.head(5))

fig, ax = plt.subplots(figsize=(10, 10))
RocCurveDisplay.from_estimator(bestmodel1,xtest,ytest, ax=ax,name="XGBoost")
RocCurveDisplay.from_estimator(bestmodel2,xtest,ytest,ax=ax,name="RandomForest")
plt.title("Сравнение ROC-кривых")
plt.grid(True)
plt.legend()
plt.show()

if grid1.best_score_ > grid2.best_score_:
    bestpipline = bestmodel1
    model_name = 'XGBoost'
else:
    bestpipline = bestmodel2
    model_name = 'RandomForest'
print(f'\n Сохраняется лучшая модель {model_name}')
joblib.dump(bestpipline, 'nhlgames2023.joblib')
print('Лучшая модель сохранена в файл nhlgames2023.joblib')
