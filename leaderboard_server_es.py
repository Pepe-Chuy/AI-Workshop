"""
Servidor Flask para envíos centralizados de la tabla de clasificación
Ejecuta esto en la computadora del instructor para aceptar envíos de estudiantes
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
from leaderboard_backend import LeaderboardBackend

app = Flask(__name__)
CORS(app)  # Permitir solicitudes de origen cruzado desde computadoras de estudiantes

# Inicializar backend de tabla de clasificación
leaderboard = LeaderboardBackend(data_file='leaderboard_data.json')

@app.route('/api/submit', methods=['POST'])
def submit_score():
    """Aceptar envíos de puntuación de estudiantes"""
    try:
        data = request.get_json()
        
        # Validar campos requeridos
        required_fields = [
            'student_name', 'team_name', 'val_accuracy', 'val_loss',
            'val_top3_accuracy', 'train_accuracy', 'train_loss',
            'epochs_trained', 'model_params'
        ]
        
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'status': 'error',
                    'message': f'Falta el campo requerido: {field}'
                }), 400
        
        # Enviar a la tabla de clasificación
        result = leaderboard.submit_score(
            student_name=data['student_name'],
            team_name=data['team_name'],
            val_accuracy=data['val_accuracy'],
            val_loss=data['val_loss'],
            val_top3_accuracy=data['val_top3_accuracy'],
            train_accuracy=data['train_accuracy'],
            train_loss=data['train_loss'],
            epochs_trained=data['epochs_trained'],
            model_params=data['model_params']
        )
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/leaderboard', methods=['GET'])
def get_leaderboard():
    """Obtener clasificaciones actuales de la tabla"""
    try:
        leaderboard_data = leaderboard.get_leaderboard()
        return jsonify({
            'status': 'success',
            'data': leaderboard_data
        }), 200
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Punto de verificación de salud"""
    return jsonify({
        'status': 'ok',
        'message': 'El servidor de tabla de clasificación está funcionando'
    }), 200

@app.route('/', methods=['GET'])
def home():
    """Página de inicio con información del servidor"""
    return """
    <html>
    <head><title>Servidor de Tabla de Clasificación del Taller de IA</title></head>
    <body style="font-family: Arial; padding: 40px; background: #0e1117; color: #fafafa;">
        <h1>🏆 Servidor de Tabla de Clasificación del Taller de IA</h1>
        <p>¡El servidor está funcionando y aceptando envíos!</p>
        <h2>Endpoints:</h2>
        <ul>
            <li><code>POST /api/submit</code> - Enviar puntuaciones</li>
            <li><code>GET /api/leaderboard</code> - Obtener datos de la tabla</li>
            <li><code>GET /api/health</code> - Verificación de salud</li>
        </ul>
        <h2>Estado:</h2>
        <p style="color: #4caf50;">✅ El servidor está operativo</p>
    </body>
    </html>
    """

if __name__ == '__main__':
    print("=" * 60)
    print("🏆 SERVIDOR DE TABLA DE CLASIFICACIÓN DEL TALLER DE IA")
    print("=" * 60)
    print("\n📡 Iniciando servidor...")
    print("\n⚠️  IMPORTANTE: Comparte esta URL con los estudiantes:")
    print("   http://<TU_DIRECCIÓN_IP>:5000")
    print("\n💡 Para encontrar tu dirección IP:")
    print("   Windows: ipconfig")
    print("   Mac/Linux: ifconfig o ip addr")
    print("\n🎯 Los estudiantes enviarán a este servidor")
    print("🖥️  Ver tabla de clasificación en Streamlit (puerto 8501)")
    print("=" * 60)
    print()
    
    # Ejecutar en todas las interfaces de red para que los estudiantes puedan conectarse
    app.run(host='0.0.0.0', port=5000, debug=False)
