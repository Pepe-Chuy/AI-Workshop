# 🏆 Sistema de Tabla de Clasificación Compartida en Vivo - Versión en Español

## 🎯 ¿Qué Hay de Nuevo?

¡La tabla de clasificación ahora está **en vivo y compartida** en todas las computadoras de los estudiantes! Los estudiantes envían sus resultados a través de la red a tu servidor central, y la tabla de clasificación se actualiza en tiempo real en la TV/proyector.

## 🚀 Inicio Rápido para Instructores

### Opción 1: Usar el Lanzador (Windows)

Haz doble clic en `start_leaderboard_es.bat` - ¡iniciará ambos servidores automáticamente!

### Opción 2: Inicio Manual

**Terminal 1 - Servidor Flask:**
```bash
python leaderboard_server_es.py
```

**Terminal 2 - Visualización Streamlit:**
```bash
cd deployment
streamlit run app_es.py --server.address 0.0.0.0
```

### Obtener Tu Dirección IP

**Windows:**
```bash
ipconfig
```
Busca "Dirección IPv4" (ej., `192.168.1.100`)

**Mac/Linux:**
```bash
ifconfig
```

### Compartir con Estudiantes

Da a los estudiantes esta URL:
```
http://<TU_DIRECCIÓN_IP>:5000
```

Ejemplo: `http://192.168.1.100:5000`

## 📋 Qué Deben Hacer Los Estudiantes

1. **Abrir** `playground/model.ipynb`
2. **Entrenar** su modelo
3. **Actualizar** la celda de envío:
   ```python
   STUDENT_NAME = "Alice Smith"
   TEAM_NAME = "Equipo Alpha"
   SERVER_URL = "http://192.168.1.100:5000"  # Tu IP
   ```
4. **Ejecutar** la celda de envío
5. **Ver** su nombre aparecer en la TV!

## 📁 Archivos en Español

### Archivos del Sistema
- `leaderboard_server_es.py` - Servidor Flask en español
- `playground/submit_to_leaderboard_es.py` - Ayudante de envío en español
- `deployment/app_es.py` - Aplicación Streamlit en español
- `start_leaderboard_es.bat` - Script de lanzador en español

### Documentación
- `INSTRUCTOR_SETUP_ES.md` - Guía detallada para instructores
- `STUDENT_SETUP_ES.md` - Instrucciones para estudiantes
- `README_SPANISH.md` - Este archivo

## 🔧 Arquitectura del Sistema

```
┌─────────────────┐
│  PC Estudiante 1│──┐
└─────────────────┘  │
                     │
┌─────────────────┐  │    ┌──────────────────┐
│  PC Estudiante 2│──┼───→│ PC Instructor    │
└─────────────────┘  │    │                  │
                     │    │ Servidor Flask   │
┌─────────────────┐  │    │ (Puerto 5000)    │
│  PC Estudiante 3│──┘    │                  │
└─────────────────┘       │ App Streamlit    │
                          │ (Puerto 8501)    │
                          └────────┬─────────┘
                                   │
                                   ▼
                          ┌─────────────────┐
                          │   TV/Proyector  │
                          │ Tabla de Clasif.│
                          └─────────────────┘
```

## 🎓 Cómo Funciona

1. **Los estudiantes entrenan** sus modelos en notebooks de Jupyter
2. **Los estudiantes envían** resultados vía HTTP POST a tu servidor Flask
3. **El servidor Flask** guarda envíos en `leaderboard_data.json`
4. **La app Streamlit** lee el archivo JSON y muestra la tabla de clasificación
5. **La TV muestra** clasificaciones en tiempo real mientras los estudiantes compiten!

## ✨ Características

- ✅ Actualizaciones en tiempo real en TV/proyector
- ✅ Todos los estudiantes ven la misma tabla de clasificación global
- ✅ Clasificación y puntuación automática
- ✅ Top 3 campeones con medallas
- ✅ Estadísticas de la competencia
- ✅ Múltiples envíos permitidos
- ✅ Basado en red (sin compartir archivos manualmente)

## 🔒 Requisitos de Red

- Todas las computadoras deben estar en la **misma red local** (WiFi/LAN)
- El firewall del instructor debe permitir Python en el **puerto 5000**
- Los estudiantes necesitan la **dirección IP local** del instructor

## 📖 Documentación

- **`INSTRUCTOR_SETUP_ES.md`** - Guía completa de configuración para instructores
- **`STUDENT_SETUP_ES.md`** - Instrucciones simples para estudiantes
- **`COMPETITION_GUIDE.md`** - Documentación original de la competencia (inglés)

## 🆘 Solución de Problemas

### ¿Los estudiantes no pueden conectarse?
1. Verificar configuración del firewall
2. Verificar misma red
3. Probar abriendo `http://<TU_IP>:5000` en el navegador

### ¿La tabla de clasificación no se actualiza?
1. Refrescar la aplicación Streamlit
2. Verificar que existe `leaderboard_data.json`
3. Reiniciar Streamlit

### ¿Puerto ya en uso?
```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F
```

## 🎉 Consejos para el Éxito

1. **Prueba antes de que lleguen los estudiantes** - Inicia servidores y haz un envío de prueba
2. **Escribe la IP en el pizarrón** - Hazla visible para todos
3. **Mantén las terminales abiertas** - Monitorea errores durante la competencia
4. **Anuncia líderes** - ¡Hazlo emocionante cuando cambien las clasificaciones!
5. **¡Diviértete!** - La tabla de clasificación en vivo crea gran energía

## 🌐 Versiones Disponibles

- **Inglés**: Usa `leaderboard_server.py`, `app.py`, `INSTRUCTOR_SETUP.md`
- **Español**: Usa `leaderboard_server_es.py`, `app_es.py`, `INSTRUCTOR_SETUP_ES.md`

Ambas versiones usan el mismo archivo `leaderboard_data.json`, por lo que puedes mezclar idiomas si es necesario.

---

**¿Listo para comenzar?** ¡Consulta `INSTRUCTOR_SETUP_ES.md` para instrucciones detalladas!
