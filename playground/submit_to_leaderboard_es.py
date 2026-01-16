"""
Ayudante de envío de estudiantes para tabla de clasificación basada en red
Esto reemplaza el envío de archivo local con solicitudes HTTP al servidor central
"""
import requests

def submit_to_leaderboard(
    server_url,
    student_name,
    team_name,
    val_accuracy,
    val_loss,
    val_top3_accuracy,
    train_accuracy,
    train_loss,
    epochs_trained,
    model_params
):
    """
    Enviar puntuaciones al servidor central de tabla de clasificación
    
    Args:
        server_url: URL del servidor de tabla de clasificación del instructor (ej., "http://192.168.1.100:5000")
        student_name: Tu nombre
        team_name: Nombre de tu equipo
        val_accuracy: Precisión de validación (0-1)
        val_loss: Pérdida de validación
        val_top3_accuracy: Precisión top-3 de validación (0-1)
        train_accuracy: Precisión de entrenamiento (0-1)
        train_loss: Pérdida de entrenamiento
        epochs_trained: Número de épocas entrenadas
        model_params: Número total de parámetros del modelo
    
    Returns:
        Diccionario con estado de envío y rango
    """
    
    # Preparar datos de envío
    submission_data = {
        'student_name': student_name,
        'team_name': team_name,
        'val_accuracy': float(val_accuracy),
        'val_loss': float(val_loss),
        'val_top3_accuracy': float(val_top3_accuracy),
        'train_accuracy': float(train_accuracy),
        'train_loss': float(train_loss),
        'epochs_trained': int(epochs_trained),
        'model_params': int(model_params)
    }
    
    try:
        # Enviar solicitud POST al servidor
        response = requests.post(
            f"{server_url}/api/submit",
            json=submission_data,
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            return result
        else:
            error_msg = response.json().get('message', 'Error desconocido')
            return {
                'status': 'error',
                'message': f'Error del servidor: {error_msg}'
            }
            
    except requests.exceptions.ConnectionError:
        return {
            'status': 'error',
            'message': f'No se puede conectar al servidor en {server_url}. Asegúrate de que el servidor esté funcionando y la URL sea correcta.'
        }
    except requests.exceptions.Timeout:
        return {
            'status': 'error',
            'message': 'Tiempo de espera agotado. El servidor puede estar ocupado o inaccesible.'
        }
    except Exception as e:
        return {
            'status': 'error',
            'message': f'Envío fallido: {str(e)}'
        }

def check_server_status(server_url):
    """
    Verificar si el servidor de tabla de clasificación está funcionando
    
    Args:
        server_url: URL del servidor de tabla de clasificación del instructor
    
    Returns:
        Booleano indicando si el servidor es accesible
    """
    try:
        response = requests.get(f"{server_url}/api/health", timeout=5)
        return response.status_code == 200
    except Exception:
        return False
