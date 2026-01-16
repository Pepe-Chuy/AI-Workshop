# 🎓 Instructor Setup Guide - Live Shared Leaderboard

This guide will help you set up the live, shared leaderboard system for the AI Workshop competition.

## 📋 Overview

The system consists of:
- **Flask Server** (Port 5000): Accepts student submissions over the network
- **Streamlit App** (Port 8501): Displays the live leaderboard on TV/projector
- **Student Notebooks**: Submit results to your central server

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Find Your IP Address

Students need your computer's IP address to submit their results.

**Windows:**
```bash
ipconfig
```
Look for "IPv4 Address" under your active network adapter (e.g., `192.168.1.100`)

**Mac/Linux:**
```bash
ifconfig
# or
ip addr
```

### 3. Start the Leaderboard Server

Open a terminal and run:

```bash
python leaderboard_server.py
```

You should see:
```
============================================================
🏆 AI WORKSHOP LEADERBOARD SERVER
============================================================

📡 Starting server...

⚠️  IMPORTANT: Share this URL with students:
   http://<YOUR_IP_ADDRESS>:5000

💡 To find your IP address:
   Windows: ipconfig
   Mac/Linux: ifconfig or ip addr

🎯 Students will submit to this server
🖥️  View leaderboard on Streamlit (port 8501)
============================================================
```

**Keep this terminal window open during the competition!**

### 4. Start the Streamlit Leaderboard Display

Open a **second terminal** and run:

```bash
cd deployment
streamlit run app.py --server.address 0.0.0.0
```

This will:
- Start the Streamlit app on port 8501
- Make it accessible to anyone on your network
- Display the URL (e.g., `http://localhost:8501`)

### 5. Project the Leaderboard on TV

1. Open your web browser
2. Navigate to `http://localhost:8501`
3. Click **"🏆 Competition Leaderboard"** in the sidebar
4. Project your screen on the TV/projector
5. The leaderboard will update automatically as students submit!

## 📢 What to Tell Students

Share this information with your students:

### Server URL
```
http://<YOUR_IP_ADDRESS>:5000
```
Example: `http://192.168.1.100:5000`

### Instructions for Students

1. **Open the notebook**: `playground/model.ipynb`
2. **Train your model**: Follow the notebook instructions
3. **Update submission cell**:
   - Change `STUDENT_NAME` to your name
   - Change `TEAM_NAME` to your team name
   - Change `SERVER_URL` to the instructor's URL
4. **Run the submission cell**: Your results will appear on the TV!

### Example Submission Cell

Students should update these lines:
```python
STUDENT_NAME = "Alice Smith"  # Change this
TEAM_NAME = "Team Alpha"      # Change this
SERVER_URL = "http://192.168.1.100:5000"  # Your server URL
```

## 🔧 Troubleshooting

### Students Can't Connect

**Problem**: Students get "Cannot connect to server" error

**Solutions**:
1. **Check firewall**: Make sure Windows Firewall allows Python on port 5000
   - Windows: Settings → Windows Security → Firewall & Network Protection → Allow an app
   - Add Python to allowed apps
2. **Verify same network**: Students must be on the same WiFi/network as you
3. **Test connection**: From student computer, open browser and go to `http://<YOUR_IP>:5000`
   - Should see "AI Workshop Leaderboard Server" page
4. **Check IP address**: Make sure you gave students the correct IP

### Leaderboard Not Updating

**Problem**: Submissions work but leaderboard doesn't update

**Solutions**:
1. **Refresh Streamlit**: Click the refresh button in the Streamlit app
2. **Check file**: Verify `leaderboard_data.json` exists in the root directory
3. **Restart Streamlit**: Stop and restart the Streamlit app

### Port Already in Use

**Problem**: "Address already in use" error

**Solutions**:
```bash
# Windows - Kill process on port 5000
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# Mac/Linux - Kill process on port 5000
lsof -ti:5000 | xargs kill -9
```

## 🎯 Competition Management

### View Submissions in Real-Time

The leaderboard updates automatically. You can:
- See all submissions on the TV
- View top 3 champions with medals
- Monitor competition statistics

### Clear Leaderboard (Optional)

To start fresh:
1. Stop the Flask server (Ctrl+C)
2. Delete `leaderboard_data.json`
3. Restart the server

### Manual Submission (If Needed)

If a student has connection issues, you can manually add their submission:

```python
from leaderboard_backend import LeaderboardBackend

lb = LeaderboardBackend()
lb.submit_score(
    student_name="Student Name",
    team_name="Team Name",
    val_accuracy=0.6945,  # As decimal (0-1)
    val_loss=0.8599,
    val_top3_accuracy=0.9265,
    train_accuracy=0.6865,
    train_loss=0.8959,
    epochs_trained=50,
    model_params=34346
)
```

## 📊 Network Configuration

### Default Ports
- **Flask Server**: 5000
- **Streamlit App**: 8501

### Firewall Rules Needed
- Allow **incoming** connections on port 5000 (Flask)
- Allow **incoming** connections on port 8501 (Streamlit - optional, for remote viewing)

### Network Requirements
- All computers must be on the **same local network**
- Students need the instructor's **local IP address** (not public IP)

## 🔒 Security Notes

- This system is designed for **local network use only**
- Do not expose to the internet without proper security
- The server accepts any submissions (no authentication)
- Suitable for classroom/workshop environments

## 📝 Tips for Running the Competition

1. **Test before students arrive**: Start both servers and test with a dummy submission
2. **Write your IP on the board**: Make it easy for students to find
3. **Keep terminals visible**: Monitor for errors during the competition
4. **Have a backup**: Keep the old local-file system as fallback
5. **Announce updates**: When someone takes the lead, make it exciting!

## 🎉 Good Luck!

The live leaderboard creates an engaging, competitive atmosphere. Students love seeing their results appear instantly on the big screen!

---

**Need Help?** Check the main `COMPETITION_GUIDE.md` for student-facing documentation.
