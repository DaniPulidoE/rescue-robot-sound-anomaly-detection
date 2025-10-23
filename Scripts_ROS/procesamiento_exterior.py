#!/usr/bin/env python3
# coding=utf-8
import sounddevice as sd
import numpy as np
import librosa, math, queue
import pandas as pd
import tensorflow as tf
import rospy, pytz
from std_msgs.msg import String
from datetime import datetime
import time
import noisereduce as nr

# PARÁMETROS GLOBALES
SAMPLE_RATE = 22050  # sample rate usada en el entrenamiento
BUFFER_SIZE = SAMPLE_RATE   # número de samples por cada chunk procesado por el callback (1 segundo)
HOP_LENGTH = 128 # el usado al calcular los MFCCs

# medias y desviaciones típicas de los datos de entrenamiento 
MEAN_TRAIN_MFCC = -5.257755
STD_TRAIN_MFCC = 79.06149

# thresholds de cada modelo
THRESHOLD_MFCC = 0.027
    
# Carga de modelos
def load_mfcc_model():
    """
        Función que lee y retorna el modelo usado para el análisis de los coeficientes MFCC del audio.

    Returns:
        tf.keras.models: modelo para el análisis de los coeficientes MFCC del audio
    """
    return tf.keras.models.load_model('./modelos/autoencoder_mfcc0AUX.keras')

def apply_zscore(x, mean, std):
    """
        Función que normaliza un valor, dada una media y una desviación típica

    Args:
        x (float): valor a normalizar
        mean (float): media
        std (float): desviación típica

    Returns:
        float: valor normalizado
    """
    return (x-mean)/std

def zscore_df(df, mean=None, std=None):
    """
        Función que normaliza un dataframe en función de la media y desviación típica global 
        (o la que se le pasa como argumento)

    Args:
        df (pd.DataFrame): dataframe a normalizar
        mean (float, optional): media. Defaults to None.
        std (float, optional): desviación típica. Defaults to None.

    Returns:
        pd.DataFrame: dataframe normalizado
    """
    if mean is None:
        mean = np.nanmean(df)
        
    if std is None:
        std = np.nanstd(df)
    return df.applymap(apply_zscore, mean=mean, std=std)
    
def create_timeseries(X, time_steps, salto):
    """
        Función que convierte un dataframe a formato de serie temporal,
        con timesteps muestras por serie y un salto entre series.

    Args:
        X (pd.DataFrame): dataframe a convertir a serie temporal
        time_steps (int): número de muestras por serie
        salto (int): número de muestras entre series consecutivas

    Returns:
        np.array: dataframe en formato de serie temporal
    """
    Xs, ys = [], []
    n_mfccs = len(X) - time_steps
    for i in range(0, n_mfccs, salto): # bucle que genera las series temporales 
        v = X.iloc[i:(i + time_steps)].values
        Xs.append(v)

    # último caso (para que no queden MFCCs sin coger al final)
    if i != n_mfccs - 1:
        i = n_mfccs - 1
        v = X.iloc[i:(i + time_steps)].values
        Xs.append(v)
    return np.array(Xs)

def anomalia_mfcc(array_mae, threshold):
    """
        Función que detecta anomalías MFCC en una ventana de audio, en función de los errores de reconstrucción.

    Args:
        array_mae (np.array): array con los errores de reconstrucción de cada serie temporal de la ventana
        threshold (float): umbral de detección de anomalías

    Returns:
        bool: True si anomalía, False en caso contrario.
    """
    len_array = len(array_mae)
    threshold_list = [threshold]*len_array
    anomalias = [array_mae[i] > threshold_list[i] for i in range(len_array)] # array indicando si cada serie temporal es anómala o no
    return np.array(anomalias).any() # devuelve true si hay alguna anomalía en la ventana


def callback(indata, frames, time, status):
    """
        Método llamado cada vez que InputStream recibe audio del micrófono. Este método añade los datos de audio a la cola de procesamiento.

    Args:
        indata: audio recibido
        status: indica si ha ocurrido algún error
    """
    if status:
        print(status)
    audio_queue.put(indata[:, 0].copy())  # guardar audio en una cola
        
# Función para monitorizar el audio en tiempo real
def monitor_audio(mfcc_model):
    """
        Método encargado de la gestión del audio y la detección de anomalías.

    Args:
        mfcc_model (tf.keras.model): modelo MFCC
    """
    print("Monitoring audio...")

    # calculamos datos de relevancia 
    mfcc_sec = SAMPLE_RATE/HOP_LENGTH # número de mfccs calculados por segundo
    time_steps = math.floor(mfcc_sec/2) # series de medio segundo (time_steps guarda el número de mfcc por serie temporal)
    salto = 5 # salto de 5 mfccs entre series temporales
    
    # definimos ruido
    y_noise, sr = librosa.load('./TFG_RUIDO.wav', sr=None)
    noise_clip = y_noise[2*sr:4*sr]

    with sd.InputStream(callback=callback, samplerate=SAMPLE_RATE, blocksize=BUFFER_SIZE, channels=1):
        print("Recording... Press Ctrl+C to stop.")
        audio_buffer = np.zeros(0)  # buffer vacío para guardar el audio a procesar

        while True:
            if not audio_queue.empty():
                chunk = audio_queue.get()
                audio_buffer = np.append(audio_buffer, chunk)  # añadir datos al buffer

            if len(audio_buffer) >= SAMPLE_RATE: # procesar audio al almacenar un segundo en el buffer
                start_time = time.time()
                process_audio = audio_buffer[:SAMPLE_RATE]  # coger un segundo de audio
                audio_buffer = audio_buffer[SAMPLE_RATE//2:]  # quitar la primera mitad de segundo de audio (para tener ventanas solapadas)
                
                # filtrado del audio
                y = nr.reduce_noise(
                    y=process_audio,   # señal completa
                    y_noise=noise_clip,# perfil de ruido
                    sr=sr,             # sample rate
                    prop_decrease=0.6  # 1.0 = máxima reducción
                )
    
                # cálculo de los coeficientes MFCC
                mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_fft=512, hop_length=128, n_mfcc=35)
                df_mfcc = pd.DataFrame(mfcc).T
                df_mfcc_norm = zscore_df(df_mfcc, MEAN_TRAIN_MFCC, STD_TRAIN_MFCC)
                df_mfcc_ts = create_timeseries(X=df_mfcc_norm, time_steps=time_steps, salto=salto)
                        
                # predicción de los coeficientes MFCC
                reconstructions_mfcc = mfcc_model.predict(df_mfcc_ts)
                # error de reconstrucción de los coeficientes MFCC
                mae_per_sample_mfcc = np.mean(np.abs(df_mfcc_ts- reconstructions_mfcc), axis=(1, 2))
                        
                if anomalia_mfcc(mae_per_sample_mfcc, THRESHOLD_MFCC):
                    # si hay una anomalía, publicarla al topic de ros
                    ros_time = rospy.get_time()
                    tz = pytz.timezone('Europe/Madrid')
                    timestamp = datetime.fromtimestamp(ros_time, tz=tz)
                    formatted_time = timestamp.strftime('%Y-%m-%d %H:%M:%S')
                    anomaly_str = "Anomalia " + formatted_time
                    print(anomaly_str)
                    pub.publish(anomaly_str)
                
if __name__ == "__main__":
    # cola para guardar el audio
    audio_queue = queue.Queue()

    try:
        # configuramos el nodo de ROS para que publique los resultados del análisis de audio
        pub = rospy.Publisher('/audio/anomalies', String, queue_size=10)
        rospy.init_node('anomaly_detector', anonymous=True)

        # cargamos los modelos de IA
        mfcc_model = load_mfcc_model()
    
        monitor_audio(mfcc_model)
    except Exception as e:
        print(e)
    