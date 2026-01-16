# 🎓 Student Setup Guide - Competition Submission

## 🎯 Quick Start

### 1. Get the Server URL from Your Instructor

Your instructor will provide you with a URL that looks like:
```
http://192.168.1.100:5000
```

Write it down or save it somewhere!

### 2. Train Your Model

1. Open the Jupyter notebook: `playground/model.ipynb`
2. Run all cells to train your CNN model
3. Experiment with the architecture to improve your score!

### 3. Submit Your Results

Find the **last cell** in the notebook with this header:
```
=== 🏆 SUBMIT TO COMPETITION LEADERBOARD 🏆 ===
```

Update these three lines:
```python
STUDENT_NAME = "Your Name"  # ← Change this to your actual name
TEAM_NAME = "Team Name"     # ← Change this to your team name
SERVER_URL = "http://192.168.1.100:5000"  # ← Use the URL from your instructor
```

**Example:**
```python
STUDENT_NAME = "Alice Smith"
TEAM_NAME = "Team Alpha"
SERVER_URL = "http://192.168.1.100:5000"
```

### 4. Run the Submission Cell

Run the cell and you should see:
```
✅ Server is reachable!
✅ Score submitted successfully! Your rank: 1/1
🎯 Your Score: 69.45%
🏅 Current Rank: #1 out of 1 submissions
```

### 5. Check the Leaderboard

Look at the TV/projector to see your name on the leaderboard!

## 🔧 Troubleshooting

### ❌ "Cannot connect to server"

**Check these things:**

1. **Correct URL?**
   - Make sure you copied the instructor's URL exactly
   - Include `http://` at the beginning
   - Include `:5000` at the end

2. **Same network?**
   - You must be on the same WiFi as the instructor
   - Ask your instructor which network to join

3. **Server running?**
   - Ask your instructor if the server is running
   - They should have a terminal window open

4. **Test the connection:**
   - Open your web browser
   - Go to the server URL (e.g., `http://192.168.1.100:5000`)
   - You should see a page that says "AI Workshop Leaderboard Server"

### ❌ "Missing required field" error

Make sure you:
- Trained your model first (ran all previous cells)
- Have a `history` object from training
- Didn't skip any cells

### ❌ Name not appearing on leaderboard

1. Check that you updated `STUDENT_NAME` and `TEAM_NAME`
2. Make sure the submission cell ran successfully
3. Ask the instructor to refresh the Streamlit app

## 💡 Tips to Improve Your Rank

### Architecture Improvements
- Add more convolutional layers (uncomment the commented blocks)
- Experiment with different filter sizes
- Try different pooling strategies

### Training Strategies
- Train for more epochs (change `epochs=50` to a higher number)
- Adjust the learning rate
- Try different optimizers

### Regularization
- Adjust dropout rates (currently 0.25 and 0.5)
- Use data augmentation
- Add more BatchNormalization layers

## 🏆 Competition Rules

1. **Original Work**: Train your own model
2. **No Cheating**: Don't manually edit files or hack the system
3. **Multiple Attempts**: You can submit as many times as you want!
4. **Have Fun**: The goal is to learn!

## 📊 How Scoring Works

Your score is based on **validation accuracy**:
- Higher validation accuracy = Higher score
- Score is shown as a percentage (0-100%)
- Rankings update in real-time

## 🎉 Good Luck!

May the best model win! 🚀

---

**Need more help?** Ask your instructor or check `COMPETITION_GUIDE.md`
