# Supervision-style Localhost Web App

This project is a local web app (not Jupyter Notebook) inspired by `supervision` workflows.

## Pages
- `/image` - upload image and get annotated output.
- `/video` - upload video and get annotated output video.
- `/annotation` - draw bounding boxes and save clear JSON annotations.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open: `http://localhost:8000`
