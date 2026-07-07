# dataset/loader.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib
import yaml
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SignDataLoader:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_path = self.config['data']['raw_path']
        self.max_seq_len = self.config['data']['max_sequence_length']
        self.random_state = self.config['data']['random_state']
        
        self.label_encoder = LabelEncoder()
        self.data = None
        
    def load_and_preprocess(self):
        """Carga y preprocesa los datos"""
        logger.info(f"Cargando datos desde {self.data_path}")
        df = pd.read_csv(self.data_path)
        
        # Crear identificador único por video
        df['video_id'] = df['video'] + '_' + df['hand_index'].astype(str)
        
        # Codificar glosas
        df['label_encoded'] = self.label_encoder.fit_transform(df['glosa'])
        
        self.data = df
        logger.info(f"Datos cargados: {len(df)} frames, {len(self.label_encoder.classes_)} clases")
        
        return df
    
    def create_sequences(self, df=None):
        """Crea secuencias temporales por video"""
        if df is None:
            df = self.data
            
        sequences = []
        labels = []
        video_ids = []
        
        # Columnas KPCA (0-149)
        kpca_cols = [f'kpca_{i}' for i in range(150)]
        
        for video_id, group in df.groupby('video_id'):
            group = group.sort_values('frame')
            features = group[kpca_cols].values
            label = group['label_encoded'].iloc[0]
            
            sequences.append(features)
            labels.append(label)
            video_ids.append(video_id)
        
        # Padding
        sequences_padded = pad_sequences(
            sequences,
            maxlen=self.max_seq_len,
            padding='post',
            dtype='float32',
            value=0.0
        )
        
        logger.info(f"Secuencias creadas: {len(sequences_padded)} videos")
        
        return np.array(sequences_padded), np.array(labels), video_ids
    
    def split_data(self, X, y, video_ids=None):
        """Divide datos en train/val/test"""
        test_size = self.config['data']['test_size']
        val_size = self.config['data']['val_size']
        
        #test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, 
            stratify=y, random_state=self.random_state
        )
        
        # train
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, 
            test_size=val_ratio,
            stratify=y_train_val, 
            random_state=self.random_state
        )
        
        logger.info(f"División completada:")
        logger.info(f"  Train: {len(X_train)} muestras")
        logger.info(f"  Val: {len(X_val)} muestras")
        logger.info(f"  Test: {len(X_test)} muestras")
        
        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test
        }
    
    def save_processed_data(self, data_split):
        """Guarda datos procesados"""
        save_path = Path(self.config['data']['processed_path'])
        save_path.mkdir(parents=True, exist_ok=True)
        
        for key, value in data_split.items():
            np.save(save_path / f"{key}.npy", value)
        
        # Guardar label encoder
        joblib.dump(self.label_encoder, save_path / 'label_encoder.pkl')
        
        logger.info(f"Datos procesados guardados en {save_path}")