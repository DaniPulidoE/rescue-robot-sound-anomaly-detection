import keras
import librosa
import pandas as pd
import math
import numpy as np
import os
import pickle
import sys
import noisereduce as nr

# Funciones de normalización
def apply_zscore(x, mean, std):
    return (x-mean)/std

def zscore_df(df, mean=None, std=None):
    if mean is None:
        mean = np.nanmean(df)
    
    if std is None:
        std = np.nanstd(df)

    return df.map(apply_zscore, mean=mean, std=std)

# listado audios entrenamiento, prueba y combinados
ruta_entrenamiento = './TFG-audio/ENTRENAMIENTO/'
ruta_prueba = './TFG-audio/TEST/'
audios_entrenamiento = os.listdir(ruta_entrenamiento)
audios_prueba = os.listdir(ruta_prueba)

if len(sys.argv) > 1:
    n_mfcc = int(sys.argv[1])

file_path = ruta_entrenamiento + '/TFG_MOVIMIENTO_ROBOT.wav'
y_noise, sr = librosa.load(file_path, sr=None)
noise_clip = y_noise[2*sr:4*sr]

# calculo coeficientes mfcc entrenamiento
audios_dict_train = dict()
audios_dict_test = dict()
for nombre_audio in audios_entrenamiento:
    y, sr = librosa.load(ruta_entrenamiento + nombre_audio)

    y = nr.reduce_noise(
        y=y,               # señal completa
        y_noise=noise_clip,# perfil de ruido
        sr=sr,             # sample rate
        prop_decrease=0.6  # 1.0 = máxima reducción
    )
    
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_fft=512, hop_length=128, n_mfcc=n_mfcc)
    df_mfcc = pd.DataFrame(mfcc).T
    df_mfcc.drop(df_mfcc.index[:30], inplace=True)
    df_mfcc_train = df_mfcc.iloc[:math.ceil(0.8*len(df_mfcc))]
    df_mfcc_test = df_mfcc.iloc[math.ceil(0.8*len(df_mfcc)):]
    audios_dict_train[nombre_audio] = df_mfcc_train
    audios_dict_test[nombre_audio] = df_mfcc_test

# normalización audios entrenamiento
audios_train = np.concatenate([audio for audio in audios_dict_train.values()], axis=0)
# imprimimos por pantalla la media y la desviación típica de los datos de entrenamiento
mean_train = np.nanmean(audios_train)
std_train = np.nanstd(audios_train)
print("Mean train")
print(mean_train)
print("Std train")
print(std_train)
# normalizamos audios entrenamiento y validación
for audio in audios_dict_train:
    df_mfcc_norm = zscore_df(audios_dict_train[audio], mean_train, std_train)
    audios_dict_train[audio] = df_mfcc_norm
    
for audio in audios_dict_test:
    df_mfcc_norm = zscore_df(audios_dict_test[audio], mean_train, std_train)
    audios_dict_test[audio] = df_mfcc_norm

# conversión a serie temporal
hop_length = 128 # el usado al calcular los MFCCs
mfcc_sec = sr/hop_length # número de mfccs calculados por segundo
time_steps = math.floor(mfcc_sec/2) # series de medio segundo (time_steps guarda el número de mfcc por serie temporal)
salto = 5 # salto de 5 mfccs entre series temporales

# método de conversión a serie temporal
def create_timeseries(X, time_steps=time_steps, salto=salto):
    Xs, ys = [], []
    n_mfccs = len(X) - time_steps # donde empezar la última serie temporal
    for i in range(0, n_mfccs, salto): 
        v = X.iloc[i:(i + time_steps)].values
        Xs.append(v)

    # último caso (para que no queden MFCCs sin coger al final)
    if i != n_mfccs - 1:
        i = n_mfccs - 1
        v = X.iloc[i:(i + time_steps)].values
        Xs.append(v)
    return np.array(Xs)

# conversión a serie temporal de los audios de entrenamiento y validación
for audio in audios_dict_train:
    df_mfcc_ts = create_timeseries(X=audios_dict_train[audio])
    audios_dict_train[audio] = df_mfcc_ts
    print(df_mfcc_ts.shape)
    
for audio in audios_dict_test:
    df_mfcc_ts = create_timeseries(X=audios_dict_test[audio])
    audios_dict_test[audio] = df_mfcc_ts

# fusionamos todos los audios de entrenamiento y de validación
audios_train = np.concatenate([audio for audio in audios_dict_train.values()], axis=0)
audios_test = np.concatenate([audio for audio in audios_dict_test.values()], axis=0)

# guardamos los datos de entrenamiento y validación en formato .pickle
train_filename = './pickles/audio_train' + str(n_mfcc) +'_confiltro.pickle'
test_filename = './pickles/audio_test' + str(n_mfcc) +'_confiltro.pickle'

with open(train_filename, 'wb') as f:
    pickle.dump(audios_train, f, protocol=pickle.HIGHEST_PROTOCOL)
    
with open(test_filename, 'wb') as f:
    pickle.dump(audios_test, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    
    
# PROCESAMIENTO TEST
audios_dict = dict()
# calculamos coeficientes mfcc
for nombre_audio in audios_prueba:
    y, sr = librosa.load(ruta_prueba + nombre_audio)
    
    y = nr.reduce_noise(
        y=y,               # señal completa
        y_noise=noise_clip,# perfil de ruido
        sr=sr,             # sample rate
        prop_decrease=0.6  # 1.0 = máxima reducción
    )
    
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_fft=512, hop_length=128, n_mfcc=n_mfcc)
    df_mfcc = pd.DataFrame(mfcc).T
    df_mfcc.drop(df_mfcc.index[:30], inplace=True)
    audios_dict[nombre_audio] = df_mfcc

# normalizamos
for audio in audios_dict:
    df_mfcc_norm = zscore_df(audios_dict[audio], mean_train, std_train)
    audios_dict[audio] = df_mfcc_norm

# convertimos a serie temporal
for audio in audios_dict:
    df_mfcc_ts = create_timeseries(X=audios_dict[audio])
    audios_dict[audio] = df_mfcc_ts
    #print(df_mfcc_ts.shape)

# fusionamos todos los audios de test (en vd no se usa esto)
audios_prueba = np.concatenate([audio for audio in audios_dict.values()], axis=0)

# guardamos en formato .pickle el diccionario
prueba_filename = './pickles/audio_prueba' + str(n_mfcc) +'_confiltro.pickle'
with open(prueba_filename, 'wb') as f:
    pickle.dump(audios_dict, f, protocol=pickle.HIGHEST_PROTOCOL)