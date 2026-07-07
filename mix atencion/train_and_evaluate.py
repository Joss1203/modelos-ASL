# train_and_evaluate.py
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from dataset.loader import SignDataLoader
from model.train import SignTrainer
from model.predict import SignPredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    # 1. Cargar datos
    loader = SignDataLoader()
    df = loader.load_and_preprocess()
    X, y, video_ids = loader.create_sequences()
    
    # 2. Dividir datos
    data_split = loader.split_data(X, y, video_ids)
    loader.save_processed_data(data_split)
    
    # 3. Entrenar modelo
    trainer = SignTrainer()
    input_shape = (data_split['X_train'].shape[1], data_split['X_train'].shape[2])
    num_classes = len(np.unique(y))
    
    trainer.build_model(input_shape, num_classes)
    trainer.compile_model()
    
    history = trainer.train(
        data_split['X_train'], data_split['y_train'],
        data_split['X_val'], data_split['y_val']
    )
    
    trainer.save_model("model/best_model.keras")
    
    # 4. Evaluar
    predictor = SignPredictor("model/best_model.keras", "data/processed/label_encoder.pkl")
    
    metrics = predictor.evaluate(
        data_split['X_test'], 
        data_split['y_test']
    )
    
    # 5. Guardar reporte
    logger.info("\n" + "="*50)
    logger.info("REPORTE DE EVALUACIÓN")
    logger.info("="*50)
    logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"F1-Score (macro): {metrics['f1_macro']:.4f}")
    logger.info(f"F1-Score (weighted): {metrics['f1_weighted']:.4f}")
    
    # Mostrar matriz de confusión
    predictor.plot_confusion_matrix(metrics, save_path="confusion_matrix.png")
    
    logger.info("Evaluación completada. Gráficos guardados.")

if __name__ == "__main__":
    main()