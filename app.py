import streamlit as st
import requests
from bs4 import BeautifulSoup
from transformers import pipeline

st.set_page_config(
    page_title="Plataforma de Analítica de Sentimientos", 
    layout="wide"
)

st.title("Sistema de Análisis de Sentimientos Multilingüe")
st.subheader("Módulo de Extracción y Clasificación Automatizada de Opiniones")
st.markdown("---")

@st.cache_resource
def cargar_modelo():
    return pipeline("sentiment-analysis", model="lxyuan/distilbert-base-multilingual-cased-sentiments-student")

clasificador = cargar_modelo()

def extraer_texto_de_url(entrada):
    if isinstance(entrada, str) and (entrada.startswith("http://") or entrada.startswith("https://")):
        try:
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            respuesta = requests.get(entrada, headers=headers, timeout=10)
            soup = BeautifulSoup(respuesta.text, 'html.parser')
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            texto_limpio = soup.get_text(separator=" ", strip=True)
            return texto_limpio[:500]
        except Exception:
            return entrada
    return entrada

entrada_usuario = st.text_input(
    "Introduzca el texto o la URL de la plataforma de opiniones a evaluar:",
    placeholder="Ejemplo: https://www.ejemplo.com/resena o texto directo del cliente..."
)

if st.button("Ejecutar Análisis"):
    if entrada_usuario:
        with st.spinner("Procesando datos y ejecutando inferencia del modelo..."):
            texto_limpio = extraer_texto_de_url(entrada_usuario)
            resultado = clasificador(texto_limpio)[0]
            
            sentimiento = resultado['label'].lower()
            confianza = resultado['score']
            
            st.markdown("### Resultados del Diagnóstico")
            
            col1, col2 = st.columns(2)
            with col1:
                if "posit" in sentimiento or "pos" in sentimiento:
                    st.info(f"Categoría Determinada: POSITIVO")
                elif "negat" in sentimiento or "neg" in sentimiento:
                    st.error(f"Categoría Determinada: NEGATIVO")
                else:
                    st.warning(f"Categoría Determinada: NEUTRAL")
                    
            with col2:
                st.metric(label="Nivel de Confianza Estadística", value=f"{confianza:.2%}")
    else:
        st.warning("Aviso: El campo de entrada se encuentra vacío. Por favor, ingrese un registro válido.")