import keras
from keras.layers import LSTM, Dense
from keras.models import Sequential
import librosa
import pandas as pd
import math
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import tensorflow as tf
import time
import os
import pickle

ruta_entrenamiento = './TFG-audio/ENTRENAMIENTO/'
ruta_prueba = './TFG-audio/PRUEBA/'
audios_entrenamiento = os.listdir(ruta_entrenamiento)
audios_prueba = os.listdir(ruta_prueba)

audios_dict_train = dict()
audios_dict_test = dict()
for nombre_audio in audios_entrenamiento:
    y, sr = librosa.load(ruta_entrenamiento + nombre_audio)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=128)[0]
    df_rms = pd.DataFrame(rms)
    df_rms.drop(df_rms.index[:15], inplace=True)
    df_rms_train = df_rms.iloc[:math.ceil(0.8*len(df_rms))]
    df_rms_test = df_rms.iloc[math.ceil(0.8*len(df_rms)):]
    audios_dict_train[nombre_audio] = df_rms_train
    audios_dict_test[nombre_audio] = df_rms_test
    
audios_train = np.concatenate([audio for audio in audios_dict_train.values()], axis=0)
mean_train = audios_train.mean()
std_train = audios_train.std()

print(mean_train, std_train)

for audio in audios_dict_train:
    df_rms_norm = (audios_dict_train[audio] - mean_train)/std_train
    audios_dict_train[audio] = df_rms_norm
    
for audio in audios_dict_test:
    df_rms_norm = (audios_dict_test[audio] - mean_train)/std_train
    audios_dict_test[audio] = df_rms_norm
    
hop_length = 128# el usado al calcular los MFCCs
rms_sec = sr/hop_length
time_steps = math.floor(rms_sec/2)
salto = 5
time_steps, salto


def create_timeseries(X, time_steps=time_steps, salto=salto):
    Xs, ys = [], []
    n_mfccs = len(X) - time_steps
    for i in range(0, n_mfccs, salto): 
        v = X.iloc[i:(i + time_steps)].values
        Xs.append(v)

    # último caso (para que no queden MFCCs sin coger al final)
    if i != n_mfccs - 1:
        i = n_mfccs - 1
        v = X.iloc[i:(i + time_steps)].values
        Xs.append(v)
    return np.array(Xs)

for audio in audios_dict_train:
    df_mfcc_ts = create_timeseries(X=audios_dict_train[audio])
    audios_dict_train[audio] = df_mfcc_ts
    print(df_mfcc_ts.shape)
    
for audio in audios_dict_test:
    df_mfcc_ts = create_timeseries(X=audios_dict_test[audio])
    audios_dict_test[audio] = df_mfcc_ts
    
    
audios_train = np.concatenate([audio for audio in audios_dict_train.values()], axis=0)
audios_test = np.concatenate([audio for audio in audios_dict_test.values()], axis=0)
audios_train.shape, audios_test.shape

with open('./datos/audio_train_rms.pickle', 'wb') as f:
    pickle.dump(audios_train, f, protocol=pickle.HIGHEST_PROTOCOL)
    
with open('./datos/audio_test_rms.pickle', 'wb') as f:
    pickle.dump(audios_test, f, protocol=pickle.HIGHEST_PROTOCOL)
    

audios_dict_prueba = dict()
audios_dict_prueba_aux = dict()

for nombre_audio in audios_prueba:
    y, sr = librosa.load(ruta_prueba + nombre_audio)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=128)[0]
    df_rms = pd.DataFrame(rms)
    df_rms.drop(df_rms.index[:15], inplace=True)
    audios_dict_prueba[nombre_audio] = df_rms

for audio in audios_dict_prueba:
    df_rms_norm = (audios_dict_prueba[audio] - mean_train)/std_train
    audios_dict_prueba_aux[audio] = df_rms_norm
    
for audio in audios_dict_prueba:
    df_rms_ts = create_timeseries(X=audios_dict_prueba_aux[audio])
    audios_dict_prueba[audio] = df_rms_ts

with open('./datos/audio_prueba_rms.pickle', 'wb') as f:
    pickle.dump(audios_dict_prueba, f, protocol=pickle.HIGHEST_PROTOCOL)