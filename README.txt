PREDICTKICK / STADIUM + ELITE ANALYTICS

Extract the ZIP. Copy your original E0.csv beside App.py. Double-click Launch_PredictKick.bat on Windows. Python must be installed. First launch may require internet to install packages. Keep the launcher window open. If your browser does not open, visit http://localhost:8501 (or the URL printed in the window).

Manual launch: python -m pip install -r requirements.txt
python -m streamlit run App.py

Online: upload App.py, requirements.txt, E0.csv and .streamlit/config.toml to a GitHub repository (ensure you have permission to redistribute the dataset). At https://share.streamlit.io/ choose the repository and App.py as entrypoint, then deploy. This package is not already hosted.

The prediction pipeline is unchanged from the previous Dark edition. The displayed scores are calculated using your dataset. The deployment model is fitted on all historical data; the reported metrics are from an earlier chronological 80/20 evaluation. Predictions are hypothetical, not live. Keep your original experiment scripts and results separately. Stadium artwork is an original vector illustration embedded in App.py.
