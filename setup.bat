@echo off
echo Setting up ANN Project...

REM Create virtual environment using Python 3.10
"C:\Users\tirup\AppData\Local\Programs\Python\Python310\python.exe" -m venv ann_env

REM Activate environment
call ann_env\Scripts\activate

REM Upgrade pip
python -m pip install --upgrade pip

REM Install required libraries
pip install streamlit pandas numpy scikit-learn joblib matplotlib tensorflow

echo Setup Complete!
pause