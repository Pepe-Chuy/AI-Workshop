# 🏆 AI Workshop Competition Guide

## Overview
This AI Workshop includes a competition feature where students can train their neural networks and compete for prizes based on their model's performance!

## How It Works

### 1. Train Your Model
- Open the Jupyter notebook: `playground/model.ipynb`
- Follow the instructions to build and train your CNN model on CIFAR-10
- Experiment with different architectures, hyperparameters, and training strategies
- Monitor your validation accuracy, loss, and top-3 accuracy

### 2. Submit Your Results
After training your model, find the **"SUBMIT TO COMPETITION LEADERBOARD"** cell in the notebook:

```python
# IMPORTANT: Update these with your information
STUDENT_NAME = "Your Name"  # Change this to your name
TEAM_NAME = "Team Name"     # Change this to your team name
```

**Steps:**
1. Replace `"Your Name"` with your actual name
2. Replace `"Team Name"` with your team name
3. Run the cell to submit your results

The system will automatically:
- Extract your model's performance metrics
- Calculate your competition score
- Submit to the leaderboard
- Show your current rank

### 3. View the Leaderboard
To see the competition standings:

1. Navigate to the `deployment` folder
2. Run the Streamlit app:
   ```bash
   cd deployment
   streamlit run app.py
   ```
3. Click on **"🏆 Competition Leaderboard"** in the sidebar

## Scoring System

Your competition score is based on:
- **Primary Metric**: Validation Accuracy (0-100%)
- **Additional Metrics Tracked**:
  - Validation Loss
  - Top-3 Accuracy
  - Training Accuracy
  - Number of Epochs
  - Model Parameters

**Rankings are determined by validation accuracy** - the higher, the better!

## Leaderboard Features

### Top 3 Champions
- 🥇 Gold Medal - 1st Place
- 🥈 Silver Medal - 2nd Place
- 🥉 Bronze Medal - 3rd Place

### Full Leaderboard Table
View all submissions with:
- Rank
- Student Name
- Team Name
- Score (%)
- Validation Accuracy
- Validation Loss
- Top-3 Accuracy
- Model Parameters
- Epochs Trained

### Competition Statistics
- Total Submissions
- Average Score
- Best Score
- Number of Teams Competing

## Tips to Improve Your Rank

1. **Architecture Improvements**
   - Add more convolutional layers
   - Experiment with different filter sizes
   - Try different pooling strategies
   - Use GlobalAveragePooling2D to reduce parameters

2. **Regularization Techniques**
   - Adjust dropout rates (0.25-0.5)
   - Use BatchNormalization
   - Implement data augmentation

3. **Training Strategies**
   - Train for more epochs (but watch for overfitting)
   - Use learning rate scheduling
   - Implement early stopping
   - Try different optimizers (Adam, SGD, RMSprop)

4. **Hyperparameter Tuning**
   - Experiment with learning rates
   - Try different batch sizes
   - Adjust the number of filters per layer

## Technical Details

### Backend System
- **Storage**: JSON file (`leaderboard_data.json`)
- **Location**: Root directory of the project
- **Format**: Structured JSON with all submission data

### Data Tracked Per Submission
```json
{
  "student_name": "Student Name",
  "team_name": "Team Name",
  "val_accuracy": 0.6945,
  "val_loss": 0.8599,
  "val_top3_accuracy": 0.9265,
  "train_accuracy": 0.6865,
  "train_loss": 0.8959,
  "epochs_trained": 50,
  "model_params": 34346,
  "timestamp": "2025-01-15T12:00:00",
  "score": 69.45
}
```

### Multiple Submissions
- Students can submit multiple times
- All submissions are recorded
- Leaderboard shows all entries (not just best per student)
- Improve your model and resubmit to climb the rankings!

## Troubleshooting

### Submission Issues

**Problem**: Import error when running submission cell
**Solution**: Make sure you're running the notebook from the `playground` folder

**Problem**: File not found error for leaderboard_data.json
**Solution**: The file will be created automatically on first submission

**Problem**: Name not appearing on leaderboard
**Solution**: 
1. Check that you updated STUDENT_NAME and TEAM_NAME
2. Verify the submission cell ran successfully
3. Refresh the Streamlit app

### Leaderboard Display Issues

**Problem**: Leaderboard shows "No submissions yet"
**Solution**: 
1. Make sure you ran the submission cell in the notebook
2. Check that `leaderboard_data.json` exists in the root directory
3. Verify the file contains valid JSON data

**Problem**: Streamlit app won't start
**Solution**:
```bash
# Install dependencies
pip install -r requirements.txt

# Run from deployment folder
cd deployment
streamlit run app.py
```

## Fair Play Rules

1. **Original Work**: Train your own model
2. **No Cheating**: Don't manually edit the leaderboard JSON file
3. **Team Collaboration**: Work together, but submit under your team name
4. **Multiple Attempts**: Encouraged! Learn and improve
5. **Have Fun**: The goal is to learn about neural networks!

## Support

If you encounter any issues:
1. Check this guide first
2. Review the error messages
3. Ask your instructor for help
4. Check the notebook documentation

## Good Luck! 🚀

May the best model win! Remember, the journey of learning is more important than the destination. Experiment, learn from failures, and keep improving!
