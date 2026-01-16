# 🎓 Guía de Configuración para Estudiantes - Envío a la Competencia

## 🎯 Inicio Rápido

### 1. Obtén la URL del Servidor de Tu Instructor

Tu instructor te proporcionará una URL que se ve así:
```
http://192.168.1.100:5000
```

¡Anótala o guárdala en algún lugar!

### 2. Entrena Tu Modelo

1. Abre el notebook de Jupyter: `playground/model.ipynb`
2. Ejecuta todas las celdas para entrenar tu modelo CNN
3. ¡Experimenta con la arquitectura para mejorar tu puntuación!

### 3. Envía Tus Resultados

Encuentra la **última celda** en el notebook con este encabezado:
```
=== 🏆 ENVIAR A LA TABLA DE CLASIFICACIÓN DE LA COMPETENCIA 🏆 ===
```

Actualiza estas tres líneas:
```python
STUDENT_NAME = "Tu Nombre"  # ← Cambia esto a tu nombre real
TEAM_NAME = "Nombre del Equipo"     # ← Cambia esto al nombre de tu equipo
SERVER_URL = "http://192.168.1.100:5000"  # ← Usa la URL de tu instructor
```

**Ejemplo:**
```python
STUDENT_NAME = "Alice Smith"
TEAM_NAME = "Equipo Alpha"
SERVER_URL = "http://192.168.1.100:5000"
```

### 4. Ejecuta la Celda de Envío

Ejecuta la celda y deberías ver:
```
✅ ¡El servidor es accesible!
✅ ¡Puntuación enviada exitosamente! Tu rango: 1/1
🎯 Tu Puntuación: 69.45%
🏅 Rango Actual: #1 de 1 envíos
```

### 5. Revisa la Tabla de Clasificación

¡Mira la TV/proyector para ver tu nombre en la tabla de clasificación!

## 🔧 Solución de Problemas

### ❌ "No se puede conectar al servidor"

**Verifica estas cosas:**

1. **¿URL correcta?**
   - Asegúrate de haber copiado la URL del instructor exactamente
   - Incluye `http://` al principio
   - Incluye `:5000` al final

2. **¿Misma red?**
   - Debes estar en la misma WiFi que el instructor
   - Pregunta a tu instructor a qué red unirse

3. **¿Servidor funcionando?**
   - Pregunta a tu instructor si el servidor está funcionando
   - Deberían tener una ventana de terminal abierta

4. **Prueba la conexión:**
   - Abre tu navegador web
   - Ve a la URL del servidor (ej., `http://192.168.1.100:5000`)
   - Deberías ver una página que dice "Servidor de Tabla de Clasificación del Taller de IA"

### ❌ Error "Falta el campo requerido"

Asegúrate de:
- Entrenar tu modelo primero (ejecutar todas las celdas anteriores)
- Tener un objeto `history` del entrenamiento
- No saltarte ninguna celda

### ❌ El nombre no aparece en la tabla de clasificación

1. Verifica que actualizaste `STUDENT_NAME` y `TEAM_NAME`
2. Asegúrate de que la celda de envío se ejecutó exitosamente
3. Pide al instructor que refresque la aplicación Streamlit

## 💡 Consejos para Mejorar Tu Rango

### Mejoras de Arquitectura
- Agrega más capas convolucionales (descomenta los bloques comentados)
- Experimenta con diferentes tamaños de filtro
- Prueba diferentes estrategias de pooling

### Estrategias de Entrenamiento
- Entrena por más épocas (cambia `epochs=50` a un número mayor)
- Ajusta la tasa de aprendizaje
- Prueba diferentes optimizadores

### Regularización
- Ajusta tasas de dropout (actualmente 0.25 y 0.5)
- Usa aumento de datos
- Agrega más capas de BatchNormalization

## 🏆 Reglas de la Competencia

1. **Trabajo Original**: Entrena tu propio modelo
2. **Sin Trampas**: No edites manualmente archivos ni hackees el sistema
3. **Múltiples Intentos**: ¡Puedes enviar tantas veces como quieras!
4. **Diviértete**: ¡El objetivo es aprender!

## 📊 Cómo Funciona la Puntuación

Tu puntuación se basa en la **precisión de validación**:
- Mayor precisión de validación = Mayor puntuación
- La puntuación se muestra como porcentaje (0-100%)
- Las clasificaciones se actualizan en tiempo real

## 🎉 ¡Buena Suerte!

¡Que gane el mejor modelo! 🚀

---

**¿Necesitas más ayuda?** Pregunta a tu instructor o consulta `COMPETITION_GUIDE.md`
