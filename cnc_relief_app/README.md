# Photo to CNC Wood Relief

## Run on your computer (Python 3.11)
    pip install -r requirements.txt
    python cnc_relief_app.py
Open http://127.0.0.1:7860

## Deploy on Render
1. Unzip and upload these files to the root of a GitHub repository.
2. Render: New > Web Service, connect the repository.
3. Build command: pip install -r requirements.txt
4. Start command: python cnc_relief_app.py
5. Environment variable: PYTHON_VERSION = 3.11.9
If it runs out of memory, also set DEPTH_SIZE = 280.
