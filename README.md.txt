# Auxetic Metamaterial Property Prediction

This repository contains the data and code accompanying the paper:

**"Auxetics Article"

## Authors
Bilal Usanmaz, Mehmet Özyazýcýoðlu, Ayþe Gül, Süleyman N. Orhan

## Contents
- `training_data.csv` – 192 FEA-generated samples with 11 inputs and 2 outputs
- `train_models.py` – Python script to train ANN, Random Forest, Gradient Boosting, and Linear Regression
- `web_app.py` – Streamlit web application for interactive predictions
- `requirements.txt` – Required Python packages

## Requirements
Install dependencies using:

pip install -r requirements.txt


## Usage
1. Train models: `python train_models.py`
2. Launch web app: `streamlit run web_app.py`

## Web Application
The model is also available online at: https://annauxmat.streamlit.app

## License
MIT License