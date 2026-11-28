import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# 1. Configuración de la página
st.set_page_config(
    page_title="Visualizador Big Five",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Clasificador y Radar de Personalidad: Big Five")
st.write("Ingresa tus puntuaciones para asignarte un cluster y comparar tu perfil con el promedio de tu grupo.")

# 2. Cargar recursos del modelo
@st.cache_resource
def cargar_recursos():
    try:
        model = joblib.load('kmeans_bigFive_model.joblib')
        scaler = joblib.load('scaler_bigFive.joblib')
        return model, scaler
    except Exception as e:
        st.error(f"Error al cargar los archivos del modelo: {e}")
        return None, None

kmeans, scaler = cargar_recursos()

# Promedios precalculados de los rasgos en escala original para cada uno de los 5 clusters (0 a 4)
# El orden es: [op, co, ex, ag, ne]
cluster_profiles = {
    0: [36.49, 18.27, 47.77, 32.43, 6.88],
    1: [58.87, 21.33, 28.95, 15.16, 5.46],
    2: [49.74, 22.84, 42.09, 18.44, 6.34],
    3: [47.04, 31.67, 35.46, 16.70, 9.21],
    4: [41.88, 23.26, 39.01, 23.15, 10.74]
}

if kmeans is not None and scaler is not None:
    st.sidebar.header("Introduce tus Resultados")
    op_user = st.sidebar.slider("Apertura (op)", 0.0, 80.0, 45.0, 0.1)
    co_user = st.sidebar.slider("Conciencia (co)", 0.0, 60.0, 25.0, 0.1)
    ex_user = st.sidebar.slider("Extroversión (ex)", 0.0, 70.0, 40.0, 0.1)
    ag_user = st.sidebar.slider("Amabilidad (ag)", 0.0, 50.0, 25.0, 0.1)
    ne_user = st.sidebar.slider("Neuroticismo (ne)", 0.0, 70.0, 15.0, 0.1)

    # Crear DataFrame para la predicción
    user_df = pd.DataFrame([[op_user, co_user, ex_user, ag_user, ne_user]], columns=['op', 'co', 'ex', 'ag', 'ne'])
    
    # Escalar y predecir
    user_scaled = scaler.transform(user_df)
    user_cluster = kmeans.predict(user_scaled)[0]
    
    # Mostrar el cluster asignado
    st.subheader(f"🎯 Cluster Asignado: **Cluster {user_cluster}**")
    
    # 3. Gráfico de radar
    labels = ['Apertura (op)', 'Conciencia (co)', 'Extroversión (ex)', 'Amabilidad (ag)', 'Neuroticismo (ne)']
    num_vars = len(labels)
    
    # Obtener valores del cluster y del usuario
    cluster_vals = cluster_profiles[user_cluster]
    user_vals = [op_user, co_user, ex_user, ag_user, ne_user]
    
    # Cerrar el círculo del gráfico de radar
    cluster_radar = np.concatenate((cluster_vals, [cluster_vals[0]]))
    user_radar = np.concatenate((user_vals, [user_vals[0]]))
    
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    
    # Graficar promedio del cluster
    ax.plot(angles, cluster_radar, color='#1f77b4', linewidth=2, label=f'Promedio Cluster {user_cluster}')
    ax.fill(angles, cluster_radar, color='#1f77b4', alpha=0.25)
    
    # Graficar puntuación del usuario
    ax.plot(angles, user_radar, color='#d62728', linewidth=2, linestyle='--', label='Mis Resultados')
    ax.fill(angles, user_radar, color='#d62728', alpha=0.15)
    
    # Ajustes visuales
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    
    plt.xticks(angles[:-1], labels, fontsize=10, weight='bold')
    ax.set_rlabel_position(0)
    
    # Límites máximos ajustados dinámicamente
    max_limit = max(max(user_vals), max(cluster_vals)) + 10
    plt.ylim(0, max_limit)
    
    plt.legend(loc='upper right', bbox_to_anchor=(1.2, 1.15))
    plt.title(f'Comparación: Mi Perfil vs. Cluster {user_cluster}', size=13, weight='bold', y=1.1)
    
    st.pyplot(fig)
else:
    st.info("Por favor, asegúrate de tener los archivos 'kmeans_bigFive_model.joblib' y 'scaler_bigFive.joblib' en el mismo directorio de ejecución.")
