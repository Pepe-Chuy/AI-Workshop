"""
Flask server for centralized leaderboard submissions
Run this on the instructor's computer to accept submissions from students
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
from leaderboard_backend import LeaderboardBackend

app = Flask(__name__)
CORS(app)  # Allow cross-origin requests from student computers

# Initialize leaderboard backend
leaderboard = LeaderboardBackend(data_file='leaderboard_data.json')

@app.route('/api/submit', methods=['POST'])
def submit_score():
    """Accept score submissions from students"""
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = [
            'student_name', 'team_name', 'val_accuracy', 'val_loss',
            'val_top3_accuracy', 'train_accuracy', 'train_loss',
            'epochs_trained', 'model_params'
        ]
        
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'status': 'error',
                    'message': f'Missing required field: {field}'
                }), 400
        
        # Submit to leaderboard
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
    """Get current leaderboard standings"""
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
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'message': 'Leaderboard server is running'
    }), 200

@app.route('/', methods=['GET'])
def home():
    """Home page with server info"""
    return """
    <html>
    <head><title>AI Workshop Leaderboard Server</title></head>
    <body style="font-family: Arial; padding: 40px; background: #0e1117; color: #fafafa;">
        <h1>🏆 AI Workshop Leaderboard Server</h1>
        <p>Server is running and accepting submissions!</p>
        <h2>Endpoints:</h2>
        <ul>
            <li><code>POST /api/submit</code> - Submit scores</li>
            <li><code>GET /api/leaderboard</code> - Get leaderboard data</li>
            <li><code>GET /api/health</code> - Health check</li>
        </ul>
        <h2>Status:</h2>
        <p style="color: #4caf50;">✅ Server is operational</p>
    </body>
    </html>
    """

if __name__ == '__main__':
    print("=" * 60)
    print("🏆 AI WORKSHOP LEADERBOARD SERVER")
    print("=" * 60)
    print("\n📡 Starting server...")
    print("\n⚠️  IMPORTANT: Share this URL with students:")
    print("   http://<YOUR_IP_ADDRESS>:5000")
    print("\n💡 To find your IP address:")
    print("   Windows: ipconfig")
    print("   Mac/Linux: ifconfig or ip addr")
    print("\n🎯 Students will submit to this server")
    print("🖥️  View leaderboard on Streamlit (port 8501)")
    print("=" * 60)
    print()
    
    # Run on all network interfaces so students can connect
    app.run(host='0.0.0.0', port=5000, debug=False)
