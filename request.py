import requests
import pandas as pd
url = "https://v1.hockey.api-sports.io/games"

headers = {
    "X-RapidAPI-Key": "d9c36bf8cc982eef75a7aa9d2392c3ba",
}

query_params = {"league": "57", "season": "2023"}

print("Делаю запрос к API...")
response = requests.get(url, headers=headers, params=query_params)

if response.status_code == 200:
    data = response.json()
    raw_games = data.get("response", [])

    if not raw_games:
        print("API вернул пустой список. Проверь ID лиги или сезон.")
    else:
        df = pd.json_normalize(raw_games)
        df.to_csv("nhl_games_2023.csv", index=False, encoding="utf-8")
        print(f"\nУспех! Сохранено {len(df)} матчей в 'nhl_games_2023.csv'")

else:
    print(f"Ошибка: {response.status_code}")
    print(response.text)
