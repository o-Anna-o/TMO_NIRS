
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

st.set_page_config(layout="wide", page_title="Рекомендательная система квартир")

@st.cache_data
def load_data():
    df = pd.read_csv('flats_moscow.csv', encoding='ISO-8859-1')
    
    df = df.drop_duplicates()
    df = df.dropna()

    df = df[
        (df['price'] > 0) &
        (df['total_area_sqm'] > 10) &
        (df['kitchen_area_sqm'] > 0)
    ]
    
    return df

df = load_data()

features = [
    'price',
    'total_area_sqm',
    'kitchen_area_sqm',
    'distance_from_center_km',
    'distance_to_metro_min'
]

X = df[features]

# Масштабирование
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Модель (KNN)
knn = NearestNeighbors(n_neighbors=5)
knn.fit(X_scaled)

# Функция рекомендаций
def recommend(user_input, top_n=5):
    user_scaled = scaler.transform([user_input])
    distances, indices = knn.kneighbors(user_scaled, n_neighbors=top_n)
    result = df.iloc[indices[0]].copy()
    
    result['similarity_score'] = np.round(1 / (1 + distances[0]), 3)
    
    display_cols = ['price', 'total_area_sqm', 'kitchen_area_sqm', 
                    'distance_from_center_km', 'distance_to_metro_min', 'similarity_score']
    
    return result[display_cols]

st.title("Рекомендательная система квартир в Москве")
st.markdown("---")

st.sidebar.header(" Параметры поиска")

price = st.sidebar.slider("Цена (млн ₽)", 50, 500, 150)
area = st.sidebar.slider("Общая Площадь квартиры (м²)", 20, 150, 50)
kitchen = st.sidebar.slider("Площадь кухни (м²)", 5, 30, 10)
center = st.sidebar.slider("Расстояние центра (км)", 0, 30, 5)
metro = st.sidebar.slider("До метро (мин)", 0, 30, 5)

if st.sidebar.button("Найти квартиры", type="primary", use_container_width=True):
    
    result = recommend([price, area, kitchen, center, metro])
    
    column_names = {
        'price': 'Цена (млн ₽)',
        'total_area_sqm': 'Площадь квартиры (м²)',
        'kitchen_area_sqm': 'Площадь кухни (м²)',
        'distance_from_center_km': 'Расстояние центра (км)',
        'distance_to_metro_min': 'Расстояние до метро (мин)',
        'similarity_score': 'Сходство'
    }
    
    result = result.rename(columns=column_names)
    
    st.write("### Найденные квартиры:")
    
    st.dataframe(
        result,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Цена (млн ₽)": st.column_config.NumberColumn(format="%.2f"),
            "Площадь квартиры (м²)": st.column_config.NumberColumn(format="%.1f м²"),
            "Площадь кухни (м²)": st.column_config.NumberColumn(format="%.1f м²"),
            "Расстояние центра (км)": st.column_config.NumberColumn(format="%.1f км"),
            "Расстояние до метро (мин)": st.column_config.NumberColumn(format="%.1f мин"),
            "Сходство": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")
        }
    )
    
    st.markdown("---")
else:
    st.info("Настройте параметры в боковой панели и нажмите «Найти квартиры»")
