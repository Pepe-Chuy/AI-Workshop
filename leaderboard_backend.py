import json
import os
from datetime import datetime
from typing import Dict, List, Optional

class LeaderboardBackend:
    """Simple JSON-based leaderboard backend for the AI Workshop competition"""
    
    def __init__(self, data_file: str = "leaderboard_data.json"):
        self.data_file = data_file
        self._ensure_file_exists()
    
    def _ensure_file_exists(self):
        """Create the data file if it doesn't exist"""
        if not os.path.exists(self.data_file):
            with open(self.data_file, 'w') as f:
                json.dump([], f)
    
    def submit_score(self, 
                     student_name: str,
                     team_name: str,
                     val_accuracy: float,
                     val_loss: float,
                     val_top3_accuracy: float,
                     train_accuracy: float,
                     train_loss: float,
                     epochs_trained: int,
                     model_params: int) -> Dict:
        """
        Submit a score to the leaderboard
        
        Args:
            student_name: Name of the student
            team_name: Name of the team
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
        # Load existing data
        with open(self.data_file, 'r') as f:
            data = json.load(f)
        
        # Create submission entry
        submission = {
            'student_name': student_name,
            'team_name': team_name,
            'val_accuracy': round(val_accuracy, 4),
            'val_loss': round(val_loss, 4),
            'val_top3_accuracy': round(val_top3_accuracy, 4),
            'train_accuracy': round(train_accuracy, 4),
            'train_loss': round(train_loss, 4),
            'epochs_trained': epochs_trained,
            'model_params': model_params,
            'timestamp': datetime.now().isoformat(),
            'score': round(val_accuracy * 100, 2)  # Primary score for ranking
        }
        
        # Add to data
        data.append(submission)
        
        # Save updated data
        with open(self.data_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        # Calculate rank
        sorted_data = sorted(data, key=lambda x: x['score'], reverse=True)
        rank = next(i for i, entry in enumerate(sorted_data, 1) 
                   if entry['timestamp'] == submission['timestamp'])
        
        return {
            'status': 'success',
            'message': f'Score submitted successfully! Your rank: {rank}/{len(data)}',
            'rank': rank,
            'total_submissions': len(data),
            'score': submission['score']
        }
    
    def get_leaderboard(self, top_n: Optional[int] = None) -> List[Dict]:
        """
        Get the leaderboard sorted by score
        
        Args:
            top_n: Number of top entries to return (None for all)
        
        Returns:
            List of leaderboard entries with ranks
        """
        with open(self.data_file, 'r') as f:
            data = json.load(f)
        
        # Sort by score (descending)
        sorted_data = sorted(data, key=lambda x: x['score'], reverse=True)
        
        # Add ranks
        for i, entry in enumerate(sorted_data, 1):
            entry['rank'] = i
        
        # Return top N if specified
        if top_n:
            return sorted_data[:top_n]
        return sorted_data
    
    def get_student_submissions(self, student_name: str) -> List[Dict]:
        """Get all submissions for a specific student"""
        with open(self.data_file, 'r') as f:
            data = json.load(f)
        
        return [entry for entry in data if entry['student_name'] == student_name]
    
    def clear_leaderboard(self):
        """Clear all leaderboard data (admin function)"""
        with open(self.data_file, 'w') as f:
            json.dump([], f)
