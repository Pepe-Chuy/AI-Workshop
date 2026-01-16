# 🏆 Live Shared Leaderboard System

## 🎯 What's New?

The leaderboard is now **live and shared** across all student computers! Students submit their results over the network to your central server, and the leaderboard updates in real-time on the TV/projector.

## 🚀 Quick Start for Instructors

### Option 1: Use the Launcher (Windows)

Double-click `start_leaderboard.bat` - it will start both servers automatically!

### Option 2: Manual Start

**Terminal 1 - Flask Server:**
```bash
python leaderboard_server.py
```

**Terminal 2 - Streamlit Display:**
```bash
cd deployment
streamlit run app.py --server.address 0.0.0.0
```

### Get Your IP Address

**Windows:**
```bash
ipconfig
```
Look for "IPv4 Address" (e.g., `192.168.1.100`)

**Mac/Linux:**
```bash
ifconfig
```

### Share with Students

Give students this URL:
```
http://<YOUR_IP_ADDRESS>:5000
```

Example: `http://192.168.1.100:5000`

## 📋 What Students Need to Do

1. **Open** `playground/model.ipynb`
2. **Train** their model
3. **Update** the submission cell:
   ```python
   STUDENT_NAME = "Alice Smith"
   TEAM_NAME = "Team Alpha"
   SERVER_URL = "http://192.168.1.100:5000"  # Your IP
   ```
4. **Run** the submission cell
5. **Watch** their name appear on the TV!

## 📁 New Files

- `leaderboard_server.py` - Flask server that accepts submissions
- `playground/submit_to_leaderboard.py` - Student submission helper
- `INSTRUCTOR_SETUP.md` - Detailed instructor guide
- `STUDENT_SETUP.md` - Student instructions
- `start_leaderboard.bat` - Windows launcher script

## 🔧 System Architecture

```
┌─────────────────┐
│  Student PC #1  │──┐
└─────────────────┘  │
                     │
┌─────────────────┐  │    ┌──────────────────┐
│  Student PC #2  │──┼───→│ Instructor PC    │
└─────────────────┘  │    │                  │
                     │    │ Flask Server     │
┌─────────────────┐  │    │ (Port 5000)      │
│  Student PC #3  │──┘    │                  │
└─────────────────┘       │ Streamlit App    │
                          │ (Port 8501)      │
                          └────────┬─────────┘
                                   │
                                   ▼
                          ┌─────────────────┐
                          │   TV/Projector  │
                          │   Leaderboard   │
                          └─────────────────┘
```

## 🎓 How It Works

1. **Students train** their models in Jupyter notebooks
2. **Students submit** results via HTTP POST to your Flask server
3. **Flask server** saves submissions to `leaderboard_data.json`
4. **Streamlit app** reads the JSON file and displays the leaderboard
5. **TV shows** real-time rankings as students compete!

## ✨ Features

- ✅ Real-time updates on TV/projector
- ✅ All students see the same global leaderboard
- ✅ Automatic ranking and scoring
- ✅ Top 3 champions with medals
- ✅ Competition statistics
- ✅ Multiple submissions allowed
- ✅ Network-based (no manual file sharing)

## 🔒 Network Requirements

- All computers must be on the **same local network** (WiFi/LAN)
- Instructor's firewall must allow Python on **port 5000**
- Students need the instructor's **local IP address**

## 📖 Documentation

- **`INSTRUCTOR_SETUP.md`** - Complete setup guide for instructors
- **`STUDENT_SETUP.md`** - Simple instructions for students
- **`COMPETITION_GUIDE.md`** - Original competition documentation

## 🆘 Troubleshooting

### Students can't connect?
1. Check firewall settings
2. Verify same network
3. Test by opening `http://<YOUR_IP>:5000` in browser

### Leaderboard not updating?
1. Refresh the Streamlit app
2. Check `leaderboard_data.json` exists
3. Restart Streamlit

### Port already in use?
```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F
```

## 🎉 Tips for Success

1. **Test before students arrive** - Start servers and do a test submission
2. **Write IP on whiteboard** - Make it visible to everyone
3. **Keep terminals open** - Monitor for errors during competition
4. **Announce leaders** - Make it exciting when rankings change!
5. **Have fun!** - The live leaderboard creates great energy

---

**Ready to start?** See `INSTRUCTOR_SETUP.md` for detailed instructions!
