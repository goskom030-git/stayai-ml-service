import joblib
import pandas as pd
import numpy as np
import logging
import ctypes
import os

# Загружаем OpenMP библиотеку линукса динамически, чтобы не падало импортирование LightGBM
current_dir = os.path.dirname(os.path.realpath(__file__))
if hasattr(ctypes, 'RTLD_GLOBAL'):
    for libgomp_path in [
        os.path.join(current_dir, 'libgomp.so.1'),
        '/opt/airflow/dags/repo/dags/libgomp.so.1',
    ]:
        if os.path.exists(libgomp_path):
            try:
                logging.info(f"Loading libgomp: {libgomp_path}")
                ctypes.CDLL(libgomp_path, mode=ctypes.RTLD_GLOBAL)
                logging.info("libgomp loaded successfully.")
                break
            except Exception as e:
                logging.warning(f"Failed to load libgomp: {e}")

def run_inference(X_aligned, df_raw, model_local_path, default_threshold=0.79):
    """ Загрузка модели и предсказание классов """
    logging.info(f"Loading model from {model_local_path}...")
    model_artifact = joblib.load(model_local_path)
    
    # Достаем саму модель и порог
    model = model_artifact["model"]
    threshold = model_artifact.get("threshold", default_threshold)
    
    logging.info(f"Running predictions (threshold = {threshold:.2f})...")
    
    # Получаем вероятности
    y_probs = model.predict_proba(X_aligned)[:, 1]
    
    # Бинаризуем по порогу
    y_classes = (y_probs >= threshold).astype(int)
    
    df_preds = pd.DataFrame({
        'id': df_raw['id'].values,
        'score': y_probs,
        'predict_class': y_classes
    })
    
    pos_pct = (y_classes.sum() / len(y_classes)) * 100.0
    logging.info(f"Done. Predictions: {len(df_preds)} rows, Positive class: {y_classes.sum()} ({pos_pct:.2f}%)")
    
    return df_preds
