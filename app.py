import streamlit as st
import pandas as pd
import joblib
import os


st.set_page_config(page_title='Футбольный прогноз', layout='centered')
@st.cache_resource
def load_nhl_model():
    # Находим папку, в которой лежит ТЕКУЩИЙ файл скрипта Streamlit
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "nhlgames2023.joblib")

    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_nhl_model()

st.title("⚽ Прогноз футбольного матча")
st.write("Заполните необходимые данные")
if model is None:
    st.error("Файл 'nhlgames2023.joblib' не найден! Сначала запустите скрипт обучения `main.py`.")
else:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Хозяева поля")
        home_win_rate = st.slider("Общий процент побед хозяев за последние 5 игр", 0.0,1.0,0.5,0.01)
        home_team_win_rate_at_home = st.slider("Винрейт хозяев играя дома", 0.0, 1.0, 0.50, 0.01)
        home_goals_scored_mean_5 = st.number_input("Ср. забитых голов хозяевами", min_value=0.0, max_value=10.0, value=3.0, step=0.1)
        home_days_off = st.number_input("Дней отдыхов у хозяев",min_value=0.0, max_value=30.0, value=2.0)
    with col2:
        st.subheader("Гости")
        away_win_rate = st.slider("Общий процент побед гостей за последние 5 игр", 0.0,1.0,0.5,0.01)
        away_goals_scored_mean_5 = st.number_input("Ср. забитых голов гостями", min_value=0.0, max_value=10.0, value=3.0, step=0.1)
        away_days_off = st.number_input("Дней отдыхов у гостей",min_value=0.0, max_value=30.0, value=2.0)
    if st.button("🚀 Рассчитать вероятность победы", use_container_width=True):
        input_data = pd.DataFrame(
            [
                {
                    "home_win_rate": home_win_rate,
                    "away_win_rate": away_win_rate,
                    "home_goals_scored_mean_5": home_goals_scored_mean_5,
                    "away_goals_scored_mean_5": away_goals_scored_mean_5,
                    "home_days_off": home_days_off,
                    "away_days_off": away_days_off,
                    "home_team_win_rate_at_home": home_team_win_rate_at_home,
                }
            ]
        )
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        st.markdown("----")
        st.subheader("Прогноз нейросети:")
        if prediction == 1:
          st.success(f'Победит **Команда хозяев** (Вероятность:{probabilities[1]:.2%})')
        else:
          st.success(f'Победит **Команда гостей** (Вероятность:{probabilities[0]:.2%})')