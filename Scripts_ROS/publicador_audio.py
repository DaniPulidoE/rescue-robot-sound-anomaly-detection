#!/usr/bin/env python3
# coding=utf-8
import sounddevice as sd
import numpy as np
import queue
import rospy
from audio_common_msgs.msg import AudioData

# PARÁMETROS GLOBALES
SAMPLE_RATE = 22050  # sample rate usada en el entrenamiento
BUFFER_SIZE = SAMPLE_RATE   # número de samples por cada chunk procesado por el callback (1 segundo)
DTYPE = 'uint8' # AudioData envía datos en el formato uint8[]

def callback(indata, frames, time, status):
    """
        Método llamado cada vez que el micrófono recibe 1 segundo de datos de audio

    Args:
        indata: datos de audio
        status: indica si ha ocurrido algún error
    """
    if status: 
        rospy.logwarn("Sounddevice input status: %s", status)

    # creación del mensaje de tipo AudioData() para publicar en el topic
    audio_msg = AudioData() 
    audio_msg.data = indata[:, 0].tolist()
    pub.publish(audio_msg)

if __name__ == "__main__":
    dispositivos = sd.query_devices()
    for i, dispositivo in enumerate(dispositivos):
        if dispositivo['max_input_channels'] > 0:
            print(str(dispositivo["name"]))

    # creación del nodo publicador
    pub = rospy.Publisher('/audio/publish', AudioData, queue_size=10)
    rospy.init_node('audio_publisher', anonymous=True)
    try:
        # procesamiento de audio
        with sd.InputStream(callback=callback, samplerate=SAMPLE_RATE, blocksize=BUFFER_SIZE, dtype=DTYPE, channels=1):
            rospy.loginfo("Grabando y publicando audio...")
            rospy.spin()
    except Exception as e:
        print(e)