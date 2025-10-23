#!/usr/bin/env python

import rospy, threading, wave
from audio_common_msgs.msg import AudioData

SAMPLE_RATE = 22050  # sample rate usada en el entrenamiento

def save_array(msg):
    """
        Método callback del suscriptor de ROS, llamado cada vez que lee datos del tópico

    Args:
        msg (AudioData): datos de audio recibidos
    """
    with lock:
        audio_array.extend(msg.data)  # añade el audio al vector de datos
    
def save_file():
    """ 
        Método que salva el audio leido en un archivo .wav
    """
    wf = wave.open("./audios/prueba3.wav", "wb") # creación del archivo
    try:
        wf.setnchannels(1) # un canal
        wf.setframerate(SAMPLE_RATE) # frecuencia de muestreo
        wf.setsampwidth(1) # 8 bytes por muestra
        wf.writeframes(audio_array) # escribe los datos
    finally:
        wf.close()
        rospy.loginfo("Audio guardado")


if __name__ == '__main__':
    try:
        audio_array = bytearray() # vector de datos
        lock = threading.Lock() # semáforo para evitar condiciones de carrera
        # inicia nodo suscriptor
        rospy.init_node('audio_saver')
        rospy.Subscriber('audio/publish', AudioData, save_array)
        rospy.on_shutdown(save_file) # al cerrar el programa (Ctrl+C), salvar los datos en un fichero
        rospy.spin() # espera inactiva
    except Exception as e:
        print(e)
