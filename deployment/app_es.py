import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import os
import sys
import pandas as pd

sys.path.append('..')
from leaderboard_backend import LeaderboardBackend

# Nombres de clases CIFAR-10
CIFAR10_CLASSES = [
    'avión', 'automóvil', 'pájaro', 'gato', 'ciervo',
    'perro', 'rana', 'caballo', 'barco', 'camión'
]

# CSS personalizado para tema oscuro
def load_custom_css():
    st.markdown("""
    <style>
    /* Fondo principal de la aplicación */
    .main .block-container {
        background-color: #0e1117;
        color: #fafafa;
    }
    
    /* Estilo de la barra lateral */
    .css-1d391kg {
        background-color: #262730;
    }
    
    /* Encabezados */
    h1, h2, h3 {
        color: #fafafa !important;
    }
    
    /* Cajas de éxito/info/error tema oscuro */
    .stAlert > div {
        background-color: #1e2124;
        border: 1px solid #40444b;
    }
    
    .stSuccess > div {
        background-color: #2d5a27;
        border: 1px solid #4caf50;
        color: #ffffff;
    }
    
    .stInfo > div {
        background-color: #1a365d;
        border: 1px solid #2196f3;
        color: #ffffff;
    }
    
    .stError > div {
        background-color: #5d1a1a;
        border: 1px solid #f44336;
        color: #ffffff;
    }
    
    /* Cargador de archivos tema oscuro */
    .stFileUploader > div > div {
        background-color: #262730;
        border: 2px dashed #40444b;
    }
    
    /* Estilo de botones */
    .stButton > button {
        background-color: #2d5a87;
        color: white;
        border: none;
        border-radius: 8px;
    }
    
    .stButton > button:hover {
        background-color: #1e3a5f;
    }
    
    /* Barra de progreso */
    .stProgress .st-bo {
        background-color: #40444b;
    }
    
    /* Texto Markdown */
    .stMarkdown {
        color: #fafafa;
    }
    
    /* Contenido de la barra lateral */
    .css-17eq0hr {
        color: #fafafa;
    }
    
    /* Estilo de tabla */
    .dataframe {
        background-color: #262730;
        color: #fafafa;
    }
    
    /* Estilo oscuro personalizado para resultados de predicción */
    .prediction-card {
        background-color: #1e2124;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #40444b;
        margin: 10px 0;
    }
    
    .top-prediction {
        background: linear-gradient(135deg, #2d5a87, #1e3a5f);
        color: white;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
        border: 1px solid #4caf50;
    }
    
    .prediction-item {
        background-color: #262730;
        padding: 8px 15px;
        margin: 5px 0;
        border-radius: 5px;
        border-left: 3px solid #40444b;
    }
    
    .medal-gold { border-left-color: #ffd700 !important; }
    .medal-silver { border-left-color: #c0c0c0 !important; }
    .medal-bronze { border-left-color: #cd7f32 !important; }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Cargar el modelo CIFAR-10 entrenado"""
    try:
        # Intentar cargar el mejor modelo primero
        if os.path.exists('models/best_cifar10_model.keras'):
            model = tf.keras.models.load_model('models/best_cifar10_model.keras')
            model_name = "Mejor Modelo CIFAR-10"
        elif os.path.exists('models/cifar10_cnn_final_model.keras'):
            model = tf.keras.models.load_model('models/cifar10_cnn_final_model.keras')
            model_name = "Modelo Final CIFAR-10 (Keras)"
        elif os.path.exists('models/cifar10_cnn_final_model.h5'):
            model = tf.keras.models.load_model('models/cifar10_cnn_final_model.h5')
            model_name = "Modelo Final CIFAR-10 (H5)"
        else:
            # Cargar desde arquitectura y pesos
            with open('models/cifar10_cnn_architecture.json', 'r') as json_file:
                model_json = json_file.read()
            model = tf.keras.models.model_from_json(model_json)
            model.load_weights('models/cifar10_cnn_weights.weights.h5')
            model_name = "Modelo CIFAR-10 (Arquitectura + Pesos)"
        
        return model, model_name
    except Exception as e:
        st.error(f"Error al cargar el modelo: {str(e)}")
        return None, None

def preprocess_image(image):
    """Preprocesar la imagen cargada para predicción CIFAR-10"""
    # Convertir imagen PIL a array numpy
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Asegurar formato RGB
    if len(image.shape) == 3 and image.shape[2] == 4:  # RGBA
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    elif len(image.shape) == 3 and image.shape[2] == 1:  # Escala de grises
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Redimensionar a 32x32 (tamaño de entrada CIFAR-10)
    image_resized = cv2.resize(image, (32, 32))
    
    # Normalizar valores de píxeles a [0, 1]
    image_normalized = image_resized.astype(np.float32) / 255.0
    
    # Agregar dimensión de lote
    image_batch = np.expand_dims(image_normalized, axis=0)
    
    return image_batch

def predict_image(model, image):
    """Hacer predicción en la imagen preprocesada"""
    try:
        predictions = model.predict(image, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        
        return predicted_class, confidence, predictions[0]
    except Exception as e:
        st.error(f"Error al hacer predicción: {str(e)}")
        return None, None, None

def display_prediction_results(predicted_class, confidence, all_predictions):
    """Mostrar resultados de predicción con estilo de tema oscuro"""
    
    # Predicción principal con estilo personalizado
    st.markdown(f"""
    <div class="top-prediction">
        <h3>🎯 Clase Predicha: {CIFAR10_CLASSES[predicted_class]}</h3>
        <h4>Confianza: {confidence:.2%}</h4>
    </div>
    """, unsafe_allow_html=True)
    
    # Mostrar barra de confianza
    st.progress(float(confidence))
    
    # Mostrar todas las probabilidades de clase
    st.markdown("### 📊 Todas las Probabilidades de Clase")
    
    # Crear un dataframe para mejor visualización
    prob_data = []
    for i, prob in enumerate(all_predictions):
        prob_data.append({
            'Clase': CIFAR10_CLASSES[i],
            'Probabilidad': prob,
            'Porcentaje': f"{prob:.2%}"
        })
    
    # Ordenar por probabilidad (descendente)
    prob_data.sort(key=lambda x: x['Probabilidad'], reverse=True)
    
    # Mostrar con estilo personalizado
    for i, data in enumerate(prob_data):
        class_name = "medal-gold" if i == 0 else "medal-silver" if i == 1 else "medal-bronze" if i == 2 else ""
        emoji = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else "  "
        
        st.markdown(f"""
        <div class="prediction-item {class_name}">
            {emoji} <strong>{data['Clase']}</strong>: {data['Porcentaje']}
        </div>
        """, unsafe_allow_html=True)

def show_leaderboard_page():
    """Mostrar la tabla de clasificación de la competencia"""
    st.title("🏆 Tabla de Clasificación de la Competencia")
    st.markdown("### ¡Mira quién tiene el mejor modelo CIFAR-10!")
    
    # Inicializar tabla de clasificación
    leaderboard = LeaderboardBackend(data_file='../leaderboard_data.json')
    
    # Obtener datos de la tabla de clasificación
    leaderboard_data = leaderboard.get_leaderboard()
    
    if not leaderboard_data:
        st.info("🎯 ¡Aún no hay envíos! ¡Sé el primero en enviar los resultados de tu modelo!")
        st.markdown("""
        <div class="prediction-card">
            <h3>Cómo Enviar:</h3>
            <ol>
                <li>Entrena tu modelo en el notebook de Jupyter</li>
                <li>Ejecuta la celda de envío al final</li>
                <li>¡Tus resultados aparecerán aquí!</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
        return
    
    # Mostrar top 3 con medallas
    st.markdown("### 🥇 Top 3 Campeones")
    
    top_3 = leaderboard_data[:3]
    medals = ["🥇", "🥈", "🥉"]
    medal_colors = ["medal-gold", "medal-silver", "medal-bronze"]
    
    for i, entry in enumerate(top_3):
        st.markdown(f"""
        <div class="prediction-item {medal_colors[i]}">
            <h3>{medals[i]} Rango #{entry['rank']}: {entry['student_name']} ({entry['team_name']})</h3>
            <p><strong>Puntuación:</strong> {entry['score']:.2f}% | 
               <strong>Precisión Val:</strong> {entry['val_accuracy']:.2%} | 
               <strong>Precisión Top-3:</strong> {entry['val_top3_accuracy']:.2%}</p>
            <p><strong>Parámetros del Modelo:</strong> {entry['model_params']:,} | 
               <strong>Épocas:</strong> {entry['epochs_trained']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 📊 Tabla de Clasificación Completa")
    
    # Crear DataFrame para tabla de clasificación completa
    df_data = []
    for entry in leaderboard_data:
        df_data.append({
            'Rango': entry['rank'],
            'Estudiante': entry['student_name'],
            'Equipo': entry['team_name'],
            'Puntuación': f"{entry['score']:.2f}%",
            'Precisión Val': f"{entry['val_accuracy']:.2%}",
            'Pérdida Val': f"{entry['val_loss']:.4f}",
            'Prec Top-3': f"{entry['val_top3_accuracy']:.2%}",
            'Parámetros': f"{entry['model_params']:,}",
            'Épocas': entry['epochs_trained']
        })
    
    df = pd.DataFrame(df_data)
    st.dataframe(df, use_container_width=True, height=400)
    
    # Estadísticas
    st.markdown("---")
    st.markdown("### 📈 Estadísticas de la Competencia")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total de Envíos", len(leaderboard_data))
    
    with col2:
        avg_score = sum(e['score'] for e in leaderboard_data) / len(leaderboard_data)
        st.metric("Puntuación Promedio", f"{avg_score:.2f}%")
    
    with col3:
        best_score = leaderboard_data[0]['score']
        st.metric("Mejor Puntuación", f"{best_score:.2f}%")
    
    with col4:
        total_teams = len(set(e['team_name'] for e in leaderboard_data))
        st.metric("Equipos Compitiendo", total_teams)

def show_classifier_page():
    """Mostrar la página del clasificador de imágenes"""
    st.title("🖼️ Clasificador de Imágenes CIFAR-10")
    st.markdown("¡Sube una imagen para clasificarla en una de las 10 categorías de CIFAR-10!")
    
    # Cargar modelo
    with st.spinner("Cargando modelo..."):
        model, model_name = load_model()
    
    if model is None:
        st.error("No se pudo cargar el modelo. Asegúrate de que los archivos del modelo estén en el mismo directorio que este script.")
        st.stop()
    
    st.success(f"✅ Modelo cargado exitosamente: {model_name}")
    
    # Barra lateral con información
    with st.sidebar:
        st.markdown("### 📋 Clases CIFAR-10")
        
        # Mostrar clases con estilo de tema oscuro
        for i, class_name in enumerate(CIFAR10_CLASSES):
            st.markdown(f"""
            <div class="prediction-item">
                <strong>{i}</strong>: {class_name}
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### ℹ️ Acerca de")
        st.markdown("""
        <div class="prediction-card">
        Esta aplicación usa un modelo CNN entrenado en el conjunto de datos CIFAR-10 para clasificar imágenes en 10 categorías.
        
        <strong>Requisitos de imagen:</strong>
        • Cualquier formato (JPG, PNG, etc.)
        • Se redimensionará a 32x32 píxeles
        • Mejores resultados con objetos claros y centrados
        </div>
        """, unsafe_allow_html=True)
    
    # Área de contenido principal
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📤 Subir Imagen")
        uploaded_file = st.file_uploader(
            "Elige un archivo de imagen",
            type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
            help="Sube una imagen para clasificar"
        )
        
        if uploaded_file is not None:
            # Mostrar imagen subida
            image = Image.open(uploaded_file)
            st.image(image, caption="Imagen Subida", use_column_width=True)
            
            # Agregar botón de predicción
            if st.button("🔍 Clasificar Imagen", type="primary"):
                with st.spinner("Analizando imagen..."):
                    # Preprocesar imagen
                    processed_image = preprocess_image(image)
                    
                    # Hacer predicción
                    predicted_class, confidence, all_predictions = predict_image(model, processed_image)
                    
                    if predicted_class is not None:
                        # Almacenar resultados en estado de sesión
                        st.session_state.prediction_results = {
                            'predicted_class': predicted_class,
                            'confidence': confidence,
                            'all_predictions': all_predictions
                        }
    
    with col2:
        st.markdown("### 🎯 Resultados de Predicción")
        
        if hasattr(st.session_state, 'prediction_results'):
            results = st.session_state.prediction_results
            predicted_class = results['predicted_class']
            confidence = results['confidence']
            all_predictions = results['all_predictions']
            
            # Mostrar resultados de predicción con tema oscuro
            display_prediction_results(predicted_class, confidence, all_predictions)
            
        else:
            st.markdown("""
            <div class="prediction-card">
                Sube una imagen y haz clic en 'Clasificar Imagen' para ver los resultados de predicción.
            </div>
            """, unsafe_allow_html=True)
    
    # Información adicional
    st.markdown("---")
    st.markdown("### 🔧 Información del Modelo")
    if model is not None:
        try:
            total_params = model.count_params()
            st.markdown(f"""
            <div class="prediction-card">
                <strong>Parámetros Totales:</strong> {total_params:,}<br>
                <strong>Forma de Entrada:</strong> {model.input_shape}<br>
                <strong>Forma de Salida:</strong> {model.output_shape}
            </div>
            """, unsafe_allow_html=True)
        except Exception:
            st.markdown("""
            <div class="prediction-card">
                Información del modelo no disponible
            </div>
            """, unsafe_allow_html=True)

def main():
    st.set_page_config(
        page_title="Taller de IA CIFAR-10",
        page_icon="🖼️",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Cargar CSS personalizado para tema oscuro
    load_custom_css()
    
    # Navegación de la barra lateral
    with st.sidebar:
        st.title("🎓 Taller de IA")
        st.markdown("---")
        page = st.radio(
            "Navegar a:",
            ["🖼️ Clasificador de Imágenes", "🏆 Tabla de Clasificación de la Competencia"],
            label_visibility="collapsed"
        )
        st.markdown("---")
        st.markdown("""
        <div class="prediction-card">
            <h4>Acerca de Este Taller</h4>
            <p>¡Aprende a construir y entrenar redes neuronales con CIFAR-10!</p>
            <ul>
                <li>Entrena tu modelo en Jupyter</li>
                <li>Envía a la tabla de clasificación</li>
                <li>¡Compite por premios!</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Mostrar página seleccionada
    if page == "🖼️ Clasificador de Imágenes":
        show_classifier_page()
    elif page == "🏆 Tabla de Clasificación de la Competencia":
        show_leaderboard_page()

if __name__ == "__main__":
    main()
