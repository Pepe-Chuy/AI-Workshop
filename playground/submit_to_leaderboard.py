"""
Student submission helper for network-based leaderboard
This replaces the local file submission with HTTP requests to the central server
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
    Submit scores to the central leaderboard server
    
    Args:
        server_url: URL of the instructor's leaderboard server (e.g., "http://192.168.1.100:5000")
        student_name: Your name
        team_name: Your team name
        val_accuracy: Validation accuracy (0-1)
        val_loss: Validation loss
        val_top3_accuracy: Top-3 validation accuracy (0-1)
        train_accuracy: Training accuracy (0-1)
        train_loss: Training loss
        epochs_trained: Number of epochs trained
        model_params: Total number of model parameters
    
    Returns:
        Dictionary with submission status and rank
    """
    
    # Prepare submission data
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
        # Send POST request to server
        response = requests.post(
            f"{server_url}/api/submit",
            json=submission_data,
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            return result
        else:
            error_msg = response.json().get('message', 'Unknown error')
            return {
                'status': 'error',
                'message': f'Server error: {error_msg}'
            }
            
    except requests.exceptions.ConnectionError:
        return {
            'status': 'error',
            'message': f'Cannot connect to server at {server_url}. Make sure the server is running and the URL is correct.'
        }
    except requests.exceptions.Timeout:
        return {
            'status': 'error',
            'message': 'Request timed out. Server may be busy or unreachable.'
        }
    except Exception as e:
        return {
            'status': 'error',
            'message': f'Submission failed: {str(e)}'
        }

def check_server_status(server_url):
    """
    Check if the leaderboard server is running
    
    Args:
        server_url: URL of the instructor's leaderboard server
    
    Returns:
        Boolean indicating if server is reachable
    """
    try:
        response = requests.get(f"{server_url}/api/health", timeout=5)
        return response.status_code == 200
    except Exception:
        return False
