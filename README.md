# AI-Workshop
Hands-on beginner workshop for students to explore AI and neural networks using python and Keras. Learn core concepts, build and deploy simple models, and experiment with real image datasets.

## 🏆 Competition Feature
This workshop includes a **competition leaderboard** where students can submit their trained model results and compete for prizes! Train your neural network, submit your results, and see how you rank against other participants.

## Features
- 📚 **Interactive Jupyter Notebook** - Step-by-step guide to building CNNs
- 🖼️ **Image Classifier App** - Streamlit web app to test your trained models
- 🏆 **Competition Leaderboard** - Submit results and compete with classmates
- 📊 **Real-time Rankings** - See live competition standings
- 🎯 **CIFAR-10 Dataset** - Train on 60,000 real images across 10 categories

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Your Model
Open and run the Jupyter notebook:
```bash
cd playground
jupyter notebook model.ipynb
```

### 3. Submit to Competition
After training, update your name in the submission cell and run it to submit your results to the leaderboard!

### 4. View Leaderboard
Launch the Streamlit app to see rankings:
```bash
cd deployment
streamlit run app.py
```

## Competition Guide
See [COMPETITION_GUIDE.md](COMPETITION_GUIDE.md) for detailed instructions on:
- How to submit your results
- Scoring system
- Tips to improve your rank
- Troubleshooting

## Project Structure
```
AI-Workshop-lv/
├── playground/
│   ├── model.ipynb              # Main training notebook
│   └── doc_eng/                 # Documentation and cheatsheets
├── deployment/
│   ├── app.py                   # Streamlit web app
│   └── models/                  # Trained model files
├── leaderboard_backend.py       # Competition backend system
├── leaderboard_data.json        # Competition data (auto-created)
├── COMPETITION_GUIDE.md         # Detailed competition instructions
└── requirements.txt             # Python dependencies
```

## What You'll Learn
- Building Convolutional Neural Networks (CNNs)
- Training models on image data
- Regularization techniques (Dropout, BatchNorm)
- Model evaluation and optimization
- Deploying ML models as web apps
- **Competing in ML competitions!**

## Good Luck! 🚀
Train hard, experiment often, and may the best model win!
