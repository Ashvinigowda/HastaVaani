<div align="center">

<img src="banner.png" width="100%" alt="HastaVaani Project Banner"/>

<sub>Concept illustration — wearable hardware integration is under development.</sub>

</div>


<div align="center">

<img src="https://img.shields.io/badge/Python-343A40?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/PyTorch-879589?style=for-the-badge&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/MediaPipe-65776A?style=for-the-badge&logo=mediapipe&logoColor=white"/>
<img src="https://img.shields.io/badge/OpenCV-8795A1?style=for-the-badge&logo=opencv&logoColor=white"/>
<img src="https://img.shields.io/badge/ESP32-343A40?style=for-the-badge&logo=espressif&logoColor=white"/>

<br>

<img src="https://img.shields.io/badge/Domain-Assistive_Technology-A3B1A4?style=flat-square"/>
<img src="https://img.shields.io/badge/Architecture-BiGRU_+_Attention-879589?style=flat-square"/>
<img src="https://img.shields.io/badge/Status-In_Development-8795A1?style=flat-square"/>

</div>

# HastaVaani

### AI-Powered Two-Way Indian Sign Language Communication System

HastaVaani is an assistive communication system designed to bridge the communication gap between Indian Sign Language (ISL) users and people who do not understand sign language.

The system combines computer vision, wearable sensors, artificial intelligence, speech recognition and text-to-speech technology.

## Project at a Glance

| Metric | Result |
| :--- | :---: |
| Word Categories | **141** |
| Alphabet & Number Categories | **35** |
| Word Model Test Accuracy | **80.47%** |
| Accepted Prediction Accuracy | **92.89%** |
| Accepted Prediction Coverage | **66.57%** |

> These are preliminary experimental results.
> Real-world validation and physical wearable
> integration remain under development.

## Contents

- [1. Features](#1-features)
- [2. Technology Stack](#2-technology-stack)
- [3. System Architecture](#3-system-architecture)
- [4. Installation](#4-installation)
- [5. Required Model and Media Files](#5-required-model-and-media-files)
- [6. Run the Application](#6-run-the-application)
- [7. Hardware Requirements](#7-hardware-requirements)
- [8. Hardware Testing and Integration](#8-hardware-testing-and-integration)
- [9. Preliminary Evaluation Results](#9-preliminary-evaluation-results)
- [10. Project Structure](#10-project-structure)
- [11. Potential Applications](#11-potential-applications)
- [12. Development Status](#12-development-status)
- [13. Known Limitations](#13-known-limitations)
- [14. Dataset Acknowledgements](#14-dataset-acknowledgements)

## 1. Features

### Sign to Speech
- Real-time hand tracking using MediaPipe.
- Recognition of 141 word categories.
- Recognition of 26 alphabets and 9 numbers.
- Confidence-based prediction filtering.
- Unknown gesture rejection.
- Basic rule-based sentence formation.
- Text-to-speech conversion.

### Speech to Sign
- Speech recognition using OpenAI Whisper.
- Basic grammar correction.
- Sign video playback.
- Alphabet fingerspelling for unavailable words.

### Text to Sign
- Converts typed text into sign videos.
- Supports 150 word categories and 35 alphabet/number categories.
- Playback controls including pause, resume, replay, previous, next and speed adjustment.

### Smart Glove
- ESP32-based wearable hardware.
- Five flex sensors for finger bending.
- MPU6050 accelerometer and gyroscope.
- USB serial communication.
- Camera-only, glove-only and sensor fusion model architecture.

Real glove integration is currently under development.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Computer vision | OpenCV, MediaPipe |
| AI architecture | BiGRU with attention |
| Sensor fusion | Gated multimodal fusion |
| Speech recognition | Whisper |
| Text-to-speech | Windows SAPI |
| User interface | CustomTkinter |
| Microcontroller | ESP32 |
| Motion sensor | MPU6050 |
| Communication | USB Serial |

## 3. System Architecture

Sign to Speech:

Camera + Smart Glove → Feature Extraction → AI Recognition → Confidence Filtering → Sentence Formation → Speech Output

Speech to Sign:

Microphone → Whisper → Basic Grammar Correction → Sign Library → Video Playback

Text to Sign:

Text Input → Word Matching → Sign Videos / Fingerspelling

```mermaid
flowchart TD

    subgraph S1["SIGN TO SPEECH"]
        A["Camera Input"] --> C["Feature Extraction"]
        B["ESP32 Smart Glove - Planned"] -.-> C
        C --> D["BiGRU + Attention"]
        D --> E["Confidence Filtering"]
        E --> F["Sentence Formation"]
        F --> G["Text and Speech Output"]
    end

    subgraph S2["SPEECH TO SIGN"]
        H["Microphone Input"] --> I["Whisper Speech Recognition"]
        I --> J["Text Processing"]
        J --> K["Basic Grammar Correction"]
        K --> L["Sign Library"]
        L --> M["Sign Video Output"]
    end

    subgraph S3["TEXT TO SIGN"]
        P["Text Input"] --> Q["Word Matching"]
        Q --> R["Sign Videos or Fingerspelling"]
    end

    R --> N
    G --> N["Accessible Communication"]
    M --> N

    classDef input fill:#D6D0C6,stroke:#879589,color:#343A40
    classDef process fill:#E4E8E1,stroke:#879589,color:#343A40
    classDef output fill:#A3B1A4,stroke:#65776A,color:#343A40
    classDef planned fill:#F5F3EF,stroke:#879589,stroke-dasharray:5 5,color:#343A40
    classDef final fill:#343A40,stroke:#343A40,color:#FFFFFF

    class A,H,P input
    class B planned
    class C,D,E,F,I,J,K,L,Q process
    class G,M,R output
    class N final
```

> The physical ESP32 smart glove is under development; the diagram includes the intended integration.

## 4. Installation

### Prerequisites

- Windows 10 or 11
- Python 3.12
- Git
- Webcam
- Microphone
- Speaker
- Arduino IDE for hardware development

### Clone the repository

Copy the repository URL from GitHub and run:

```bash
git clone https://github.com/Ashvinigowda/HastaVaani.git
cd HastaVaani
```

### Create a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check
```

The requirements file reflects the original development environment. Installation on a fresh computer still needs verification.

## 5. Required Model and Media Files

The trained model checkpoints, raw datasets and sign media are not included in this repository.

The following model files are required for camera recognition:

```text
models/
    camera.pt
    camera_words_v3.pt
```

The portable media library uses the following structure:

```text
media/
    alphabets/
    words/

data/
    portable_sign_library.json
```

The portable library contains:

- 35 alphabet and number categories.
- 150 word categories.
- 185 selected media files.
- Approximately 1.02 GB of media.

Model checkpoints and media must be obtained separately from authorized sources, subject to applicable dataset and redistribution permissions.

## 6. Run the Application

After installing dependencies and obtaining the required model and media files:

```powershell
python app.py
```

The graphical interface provides three modes:

1. Sign to Speech
2. Speech to Sign
3. Text to Sign

Whisper may require an internet connection during its initial model download. Subsequent recognition can operate locally.

## 7. Hardware Requirements

| Component | Quantity |
|---|---:|
| ESP32 DevKit V1 | 1 |
| Flex sensors | 5 |
| MPU6050 | 1 |
| Voltage divider resistors | 5 |
| Fabric glove | 1 |
| USB data cable | 1 |
| Connecting wires | As required |
| Prototype PCB | 1 |
| Velcro straps | As required |
| Protective enclosure | 1 |

### Component Placement

- Flex sensors: Back of each finger.
- MPU6050: Centre of the back of the hand.
- ESP32: Wrist-mounted enclosure.
- Resistors: Near the ESP32.
- Wires: Along the back of the glove.

Keep the palm unobstructed and insulate exposed connections. Verify sensor specifications and firmware pin assignments before assembly. Test the electronics off the hand first.

## 8. Hardware Testing and Integration

The firmware is available at:

```text
firmware/glove.ino
```

### Stage 1: ESP32 Testing

- Configure the ESP32 board in Arduino IDE.
- Verify USB communication.
- Review the firmware pin assignments.
- Upload the firmware after checking the wiring.

### Stage 2: Sensor Testing

Verify the five flex sensor readings and six MPU6050 motion readings.

The expected software input consists of 11 sensor values:

- Five finger bending values.
- Three accelerometer values.
- Three gyroscope values.

Confirm the actual serial format against the firmware and Python serial reader.

### Stage 3: Glove Calibration

Replace COM3 with the actual ESP32 serial port.

```powershell
python calibrate.py --port COM3
```

### Stage 4: Real Data Collection

```powershell
python record.py --signer signer01 --glove serial --port COM3
```

Collect synchronized camera and glove data from multiple participants performing verified ISL signs.

### Stage 5: Model Training

```powershell
python build_dataset.py
python train.py
```

The existing training pipeline supports camera-only, glove-only and fusion models. Confirm vocabulary and dataset compatibility before training.

### Stage 6: Live Hardware Testing

After training compatible models:

```powershell
python live.py --glove serial --port COM3
```

Real glove integration and fusion model validation are pending. The current graphical application is primarily a camera-based prototype.

## 9. Preliminary Evaluation Results

### Word Recognition Model

| Metric | Result |
|---|---:|
| Number of classes | 141 |
| Total dataset samples | 2,289 |
| Training samples | 1,613 |
| Validation samples | 338 |
| Test samples | 338 |
| Validation accuracy | 79.59% |
| Test accuracy | 80.47% |
| Test macro F1-score | 77.28% |
| Confidence threshold | 80% |
| Accuracy among accepted predictions | 92.89% |
| Prediction coverage | 66.57% |
| Rejection of fresh candidate unknown gestures | 93.33% |

### Alphabet and Number Recognition Model

| Metric | Result |
|---|---:|
| Number of classes | 35 |
| Total dataset samples | 7,000 |
| Reconstructed test accuracy | 99.81% |
| Confidence threshold | 95% |
| Rejection of fresh candidate unknown gestures | 96.67% |

These results are preliminary dataset-based measurements. They are not signer-independent evaluations or guarantees of real-world recognition accuracy.

The alphabet test split was reconstructed using the original training script defaults. The unknown gesture samples were not independently verified as non-signs.

Real-world evaluation with ISL users and synchronized glove data remains necessary.


<div align="center">

<h3>Model Performance</h3>

<img src="hastavaani-evaluation.png" width="90%" alt="Word Recognition Model Evaluation"/>

<br><br>

<h3>Dataset Distribution</h3>

<img src="hastavaani-dataset.png" width="75%" alt="Training Validation and Testing Dataset Distribution"/>

<br><br>

<sub>Preliminary experimental results. Real-world validation remains pending.</sub>

</div>


## 10. Project Structure

```text
HastaVaani/
    app.py
    recognition_engine.py
    sign_player.py
    speech_grammar.py
    sentence.py
    speech.py
    speech_to_sign.py
    sign_library.py
    prepare_media.py
    camera.py
    features.py
    models.py
    train.py
    config.py
    glove_io.py
    calibrate.py
    record.py
    build_dataset.py
    firmware/
        glove.ino
    models/
    data/
    evaluation/
    requirements.txt
    README.md
    .gitignore
```

## 11. Potential Applications

- Hospitals and healthcare reception desks.
- Schools and educational institutions.
- Banks and public service counters.
- Government offices.
- Workplaces.
- Everyday communication.

The long-term goal is an accessible communication station equipped with a camera, microphone, display and speaker, with optional wearable sensor assistance.

The system is not a replacement for qualified ISL interpreters, particularly in medical, legal or emergency situations.

## 12. Development Status

- [x] Camera-based word recognition
- [x] Alphabet and number recognition
- [x] Text-to-speech
- [x] Speech recognition
- [x] Text-to-sign conversion
- [x] Speech-to-sign conversion
- [x] Graphical user interface
- [x] Basic sentence formation
- [x] Confidence-based prediction filtering
- [x] Portable sign media library
- [x] Sign playback controls
- [x] Preliminary model evaluation
- [ ] Fresh installation verification
- [ ] Smart glove assembly and calibration
- [ ] Real synchronized sensor data collection
- [ ] Real sensor fusion training
- [ ] Hardware integration with GUI
- [ ] Validation with ISL users

## 13. Known Limitations

- Recognition is limited to the trained vocabulary.
- Continuous ISL sentence recognition is not yet implemented.
- Basic grammar rules do not represent complete ISL grammar.
- High prediction confidence does not guarantee correctness.
- Dataset-based results may not generalize to unseen signers.
- The current prototype uses one planned sensor glove while the camera tracks both hands.
- Static alphabet images cannot represent all movement-based signs.
- Real glove and fusion performance have not yet been established.

## 14. Dataset Acknowledgements

The project uses Indian Sign Language datasets, including INCLUDE, isolated ISL word datasets and alphabet image datasets.

The original dataset creators retain their respective rights. Dataset licenses and redistribution permissions must be verified before sharing associated media or trained checkpoints.

---

**HastaVaani — Bridging communication through technology.**
