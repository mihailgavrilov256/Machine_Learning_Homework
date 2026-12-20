from pathlib import Path

import pickle
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

MODEL_PATH = Path(__file__).parent / "model.pickle"

DATA_URL = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


if not MODEL_PATH.exists():
    st.error("Нет файла model.pickle. Сначала выполните ячейку с сохранением модели в ноутбуке.")
    st.stop()

model = load_model()
features = list(model.feature_names_in_)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_URL)
    for col in ['mileage', 'engine', 'max_power']:
        df[col] = df[col].str.extract(r'(\d+\.?\d*)').astype(float)
    df = df.drop(columns='torque')
    df = df.dropna()
    return df


df = load_data()

st.title("Прогнозирование продажной стоимости автомобиля")
st.caption("Ridge-регрессия с OneHot-кодированием категориальных признаков. При проектировании Streamlit было принято решение включить стандартизацию в модель (в ноутбуке согласно заданию модель была обучена на нестандартизированных данных)")

# ---------- 1. EDA ----------
st.subheader("Основные графики EDA")

left, right = st.columns(2)
with left:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df['selling_price'], bins=50, color='#4C72B0')
    ax.set_title("Распределение цен")
    st.pyplot(fig)
with right:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df['year'], df['selling_price'], s=3, alpha=0.4)
    ax.set_title("Цена от года выпуска")
    st.pyplot(fig)

fig, ax = plt.subplots(figsize=(8, 4))
sns.boxplot(data=df, x='fuel', y='selling_price', showfliers=False, palette='Set2')
ax.set_title("Цена по типу топлива")
st.pyplot(fig)

# ---------- 2. Прогноз для одной машины ----------
st.subheader("Прогноз для одной машины")

with st.form("car"):
    left, right = st.columns(2)
    with left:
        year = st.number_input("Год выпуска", min_value=1983, max_value=2022, value=2016)
        km_driven = st.number_input("Пробег, км", min_value=0, max_value=1_000_000, value=60_000)
        mileage = st.number_input("Расход, км/л", min_value=0.0, max_value=50.0, value=19.0)
        engine = st.number_input("Объём двигателя, CC", min_value=500, max_value=5_000, value=1_248)
        max_power = st.number_input("Мощность, bhp", min_value=0.0, max_value=500.0, value=85.0)
    with right:
        seats = st.number_input("Число мест", min_value=2, max_value=14, value=5)
        fuel = st.selectbox("Топливо", ["Petrol", "Diesel", "CNG", "LPG"])
        seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
        transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
        owner = st.selectbox("Владельцы", ["First Owner", "Second Owner", "Third Owner",
                                           "Fourth & Above Owner", "Test Drive Car"])
    submitted = st.form_submit_button("Предсказать")

if submitted:
    car = pd.DataFrame([{
        "year": year,
        "km_driven": km_driven,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
    }])
    pred = model.predict(car)[0]

    st.metric("Прогноз цены", f"{pred:,.0f}")
    if pred < 0:
        st.warning("Прогноз отрицательный: линейная модель экстраполирует на "
                   "нехарактерной комбинации признаков — это известное ограничение "
                   "линейной регрессии, а не ошибка.")
    else:
        st.success("Прогноз готов: модель учла и числовые, и категориальные признаки.")

# ---------- 3. Прогноз по файлу ----------
st.subheader("Прогноз по файлу")
uploaded = st.file_uploader("CSV с автомобилями для прогнозирования цены", type="csv")  # пока файла нет – None
if uploaded is None:
    st.info("Предлагается загрузить CSV с признаками модели")
else:
    batch = pd.read_csv(uploaded)
    missing = [column for column in features if column not in batch.columns]
    if missing:
        st.error(f"В файле нет колонок: {', '.join(missing)}")
    else:
        pred = model.predict(batch[features])
        batch = batch.copy()
        batch["pred_price"] = pred
        st.dataframe(batch, hide_index=True)
        st.download_button(
            "Скачать прогнозы",
            data=batch.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
            on_click="ignore"
        )

# ---------- 4. Веса модели ----------
st.subheader("Веса модели")

raw = model.named_steps['preprocessing'].get_feature_names_out()
coefs = model.named_steps['model'].coef_

names = [n.split('__')[-1] for n in raw]
groups = [n.split('__')[0] for n in raw]

group_ru = {
    'numerial':  'числовой',
    'categorial': 'категориальный',
    'categoril':  'категориальный',
}
labels = [f'{name} ({group_ru.get(grp, grp)})' for name, grp in zip(names, groups)]

order = sorted(range(len(coefs)), key=lambda i: abs(coefs[i]), reverse=True)[:10]
imp = pd.Series([coefs[i] for i in order], index=[labels[i] for i in order])

fig, ax = plt.subplots(figsize=(8, 4))
imp.plot(kind='barh', ax=ax, color='#4C72B0')
ax.set_title("Топ-10 признаков по модулю веса")
st.pyplot(fig)