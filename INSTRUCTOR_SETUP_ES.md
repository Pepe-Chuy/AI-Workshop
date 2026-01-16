# 🎓 Guía de Configuración para Instructores - Tabla de Clasificación Compartida en Vivo

Esta guía te ayudará a configurar el sistema de tabla de clasificación compartida en vivo para la competencia del Taller de IA.

## 📋 Descripción General

El sistema consiste en:
- **Servidor Flask** (Puerto 5000): Acepta envíos de estudiantes a través de la red
- **Aplicación Streamlit** (Puerto 8501): Muestra la tabla de clasificación en vivo en TV/proyector
- **Notebooks de Estudiantes**: Envían resultados a tu servidor central

## 🚀 Inicio Rápido

### 1. Instalar Dependencias

```bash
pip install -r requirements.txt
```

### 2. Encontrar Tu Dirección IP

Los estudiantes necesitan la dirección IP de tu computadora para enviar sus resultados.

**Windows:**
```bash
ipconfig
```
Busca "Dirección IPv4" bajo tu adaptador de red activo (ej., `192.168.1.100`)

**Mac/Linux:**
```bash
ifconfig
# o
ip addr
```

### 3. Iniciar el Servidor de Tabla de Clasificación

Abre una terminal y ejecuta:

```bash
python leaderboard_server_es.py
```

Deberías ver:
```
============================================================
🏆 SERVIDOR DE TABLA DE CLASIFICACIÓN DEL TALLER DE IA
============================================================

📡 Iniciando servidor...

⚠️  IMPORTANTE: Comparte esta URL con los estudiantes:
   http://<TU_DIRECCIÓN_IP>:5000

💡 Para encontrar tu dirección IP:
   Windows: ipconfig
   Mac/Linux: ifconfig o ip addr

🎯 Los estudiantes enviarán a este servidor
🖥️  Ver tabla de clasificación en Streamlit (puerto 8501)
============================================================
```

**¡Mantén esta ventana de terminal abierta durante la competencia!**

### 4. Iniciar la Visualización de Tabla de Clasificación en Streamlit

Abre una **segunda terminal** y ejecuta:

```bash
cd deployment
streamlit run app_es.py --server.address 0.0.0.0
```

Esto:
- Iniciará la aplicación Streamlit en el puerto 8501
- La hará accesible a cualquiera en tu red
- Mostrará la URL (ej., `http://localhost:8501`)

### 5. Proyectar la Tabla de Clasificación en la TV

1. Abre tu navegador web
2. Navega a `http://localhost:8501`
3. Haz clic en **"🏆 Tabla de Clasificación de la Competencia"** en la barra lateral
4. Proyecta tu pantalla en la TV/proyector
5. ¡La tabla de clasificación se actualizará automáticamente cuando los estudiantes envíen!

## 📢 Qué Decirles a los Estudiantes

Comparte esta información con tus estudiantes:

### URL del Servidor
```
http://<TU_DIRECCIÓN_IP>:5000
```
Ejemplo: `http://192.168.1.100:5000`

### Instrucciones para Estudiantes

1. **Abrir el notebook**: `playground/model.ipynb`
2. **Entrenar tu modelo**: Sigue las instrucciones del notebook
3. **Actualizar celda de envío**:
   - Cambia `STUDENT_NAME` a tu nombre
   - Cambia `TEAM_NAME` al nombre de tu equipo
   - Cambia `SERVER_URL` a la URL del instructor
4. **Ejecutar la celda de envío**: ¡Tus resultados aparecerán en la TV!

### Ejemplo de Celda de Envío

Los estudiantes deben actualizar estas líneas:
```python
STUDENT_NAME = "Alice Smith"  # Cambiar esto
TEAM_NAME = "Equipo Alpha"    # Cambiar esto
SERVER_URL = "http://192.168.1.100:5000"  # URL de tu servidor
```

## 🔧 Solución de Problemas

### Los Estudiantes No Pueden Conectarse

**Problema**: Los estudiantes reciben error "No se puede conectar al servidor"

**Soluciones**:
1. **Verificar firewall**: Asegúrate de que el Firewall de Windows permita Python en el puerto 5000
   - Windows: Configuración → Seguridad de Windows → Firewall y Protección de Red → Permitir una aplicación
   - Agrega Python a las aplicaciones permitidas
2. **Verificar misma red**: Los estudiantes deben estar en la misma WiFi/red que tú
3. **Probar conexión**: Desde la computadora del estudiante, abre el navegador y ve a `http://<TU_IP>:5000`
   - Debería ver la página "Servidor de Tabla de Clasificación del Taller de IA"
4. **Verificar dirección IP**: Asegúrate de haber dado a los estudiantes la IP correcta

### La Tabla de Clasificación No Se Actualiza

**Problema**: Los envíos funcionan pero la tabla de clasificación no se actualiza

**Soluciones**:
1. **Refrescar Streamlit**: Haz clic en el botón de refrescar en la aplicación Streamlit
2. **Verificar archivo**: Verifica que `leaderboard_data.json` existe en el directorio raíz
3. **Reiniciar Streamlit**: Detén y reinicia la aplicación Streamlit

### Puerto Ya En Uso

**Problema**: Error "Dirección ya en uso"

**Soluciones**:
```bash
# Windows - Matar proceso en puerto 5000
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# Mac/Linux - Matar proceso en puerto 5000
lsof -ti:5000 | xargs kill -9
```

## 🎯 Gestión de la Competencia

### Ver Envíos en Tiempo Real

La tabla de clasificación se actualiza automáticamente. Puedes:
- Ver todos los envíos en la TV
- Ver los 3 mejores campeones con medallas
- Monitorear estadísticas de la competencia

### Limpiar Tabla de Clasificación (Opcional)

Para empezar de nuevo:
1. Detén el servidor Flask (Ctrl+C)
2. Elimina `leaderboard_data.json`
3. Reinicia el servidor

### Envío Manual (Si Es Necesario)

Si un estudiante tiene problemas de conexión, puedes agregar manualmente su envío:

```python
from leaderboard_backend import LeaderboardBackend

lb = LeaderboardBackend()
lb.submit_score(
    student_name="Nombre del Estudiante",
    team_name="Nombre del Equipo",
    val_accuracy=0.6945,  # Como decimal (0-1)
    val_loss=0.8599,
    val_top3_accuracy=0.9265,
    train_accuracy=0.6865,
    train_loss=0.8959,
    epochs_trained=50,
    model_params=34346
)
```

## 📊 Configuración de Red

### Puertos Predeterminados
- **Servidor Flask**: 5000
- **Aplicación Streamlit**: 8501

### Reglas de Firewall Necesarias
- Permitir conexiones **entrantes** en el puerto 5000 (Flask)
- Permitir conexiones **entrantes** en el puerto 8501 (Streamlit - opcional, para visualización remota)

### Requisitos de Red
- Todas las computadoras deben estar en la **misma red local**
- Los estudiantes necesitan la **dirección IP local** del instructor (no IP pública)

## 🔒 Notas de Seguridad

- Este sistema está diseñado para **uso en red local solamente**
- No expongas a internet sin seguridad adecuada
- El servidor acepta cualquier envío (sin autenticación)
- Adecuado para entornos de aula/taller

## 📝 Consejos para Ejecutar la Competencia

1. **Prueba antes de que lleguen los estudiantes**: Inicia ambos servidores y prueba con un envío de prueba
2. **Escribe tu IP en el pizarrón**: Hazlo fácil para que los estudiantes la encuentren
3. **Mantén las terminales visibles**: Monitorea errores durante la competencia
4. **Ten un respaldo**: Mantén el antiguo sistema de archivo local como alternativa
5. **Anuncia actualizaciones**: ¡Cuando alguien tome el liderazgo, hazlo emocionante!

## 🎉 ¡Buena Suerte!

La tabla de clasificación en vivo crea una atmósfera competitiva y atractiva. ¡A los estudiantes les encanta ver sus resultados aparecer instantáneamente en la pantalla grande!

---

**¿Necesitas Ayuda?** Consulta el `COMPETITION_GUIDE.md` principal para documentación orientada a estudiantes.
