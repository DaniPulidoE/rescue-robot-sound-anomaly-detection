# Real-Time Sound Anomaly Detection System for Rescue Robots

### BSc Computer Science Thesis | Universidad Autónoma de Madrid | 2024-2025 | Grade: 9.6/10

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Tech Stack & Hardware](#2-tech-stack--hardware)
- [3. Methodology & Scenarios](#3-methodology--scenarios)
- [4. Model Architecture: LSTM-Autoencoder](#4-model-architecture-lstm-autoencoder)
- [5. Key Results](#5-key-results)
- [6. Environment & Deployment](#6-environment--deployment)
- [7. Publication Status](#7-publication-status)

---

## 1. Project Overview

In emergency situations or search and rescue operations, the use of autonomous robots can enhance the efficiency and the safety of interventions. It is essential that these systems are able to analyze their surrounding environment in order to react apporpriately to unexpected situations and notify the relevant personnel. This project focuses on the application of artificial intelligence to analyze a specific feature of the robot’s environment, such as the sound it captures.

## 2. Tech Stack & Hardware

- **Model implementation and data processing:** Python, TensorFlow (Keras), Librosa (for audio processing), Pandas, NumPy.
- **Robotic Integration:** Robot Operating System (ROS 1).

## 3. Methodology & Scenarios

To achieve this goal, a Robotnik Summit XL-HL mobile robotic platform, equipped with a Røde Videomic Go II microphone, was used. Several machine learning models were developed to process the audio in search of anomalies. Prior to that, various audio processing techniques were applied to extract relevant features that can be used as input to the models.

The project considers two scenarios: one in an indoor environment and the other one in a traffic setting. Dedicated anomaly detection systems were implemented for each case. In the indoor scenario, both the MFCC and the RMS of the audio were calculated, and independent models were trained for each type of feature. In the second scenario, due to the high levels of noise, a noise reduction filter was applied, and only the MFCCs could be used as input to the model.

## 4. Model Architecture: LSTM-AutoEncoder.

The model selected for this project is the LSTM-AutoEncoder, which is a type of AutoEncoder in which the hidden layers are LSTMs. This kind of model combines the anomaly detection capability of the AutoEncoder with the time series analysis of the LSTM, perfect for the task of detecting anoamlies in time series data such as an audio signal.

For each scenario, the performance of different LSTM-AutoEncoder architectures was compared, and the models with the best results were selected. These models were trained exclusively on non-anomalous data, with the aim of learning to reconstruct normal data as accurately as possible. When
an anomaly takes place, the reconstruction becomes less precise. Therefore, an audio segment is classified as anomalous if its reconstruction error exceeds a predefined theshold.

## 5. Key Results

- **Performance:** The model achieved **>80% anomaly detection accuracy** on real-world test datasets.
- **Real-Time:** The system was designed and tested for real-time processing within a ROS 1 framework.

## 6. Environment & Deployment

This project requires a specific environment due to relying on an older version of Robot Operating System (ROS 1), which requires specific OS and Python versions. To manage this dependencies and create a reproducible development environment, **this project was developed locally using a ROS 1 Melodic docker container**. However, the testing was performed both in the robotic platform and in the containerized development environment, by reproducing the deployment conditions in the container.

### Development Environment (local)

* **Container:** A Docker container running **ROS 1 Melodic** (which is based on Ubuntu 20.04).
* **Python Version:** **Python 3.8**. (This specific version is a dependency for ROS 1 Melodic compatibility.)
* **Host OS:** The container was run on a host machine with Ubuntu 22.04.

### Target Deployment Environment (Robot)

* **Platform:** Robotnik Summit XL-HL
* **Robot OS:** **Ubuntu 18.04 (running ROS 1 Melodic)**

## 7. Publication Status

This thesis is part of a larger body of research. The findings are being integrated into a research paper titled, "Integrating the Latest Trends in Artificial Intelligence into Disaster Robotics" (in preparation).
