🌙 DreamCatcher: AI-Driven Sleep Sound Classification

📌 Project Overview

Diagnosing sleep disorders like Apnea or Bruxism typically requires expensive and intrusive overnight clinical monitoring (Polysomnography). This project explores an accessible alternative: automatically classifying distinct sleep events using an in-ear wearable microphone during natural sleep at home.

Developed during the SURAJ-2026 Internship at IIT Jodhpur, this project successfully built an end-to-end Machine Learning and Deep Learning pipeline that parses through hundreds of hours of nighttime audio to identify specific sleep events with state-of-the-art accuracy.

🏆 Key Achievements

Overcame Data Scarcity & Leakage: Implemented a strict Subject-Independent split ("Honest Evaluation") to ensure the AI learned the generic sound of sleep events rather than memorizing individual voices. Used SpecAugment for data augmentation.

Beat Academic Baselines: Fine-tuned a pre-trained Audio Spectrogram Transformer (AST) which achieved a 0.650 Macro-F1 score, successfully surpassing the baseline results (0.30–0.55) published in the original NeurIPS 2024 DreamCatcher paper.

📊 Dataset & Classes

The models were trained on the massive NeurIPS 2024 DreamCatcher Dataset, featuring over 400 hours of multi-sleeper audio data.

Target Classes (8):
Quiet, Non-Wearer, Bruxism (Teeth Grinding), Swallow, Somniloquy (Sleep Talking), Breathe, Snore, and Movements. (Note: 'Cough' was dropped due to extreme natural scarcity).

⚙️ Methodology & Pipeline

Feature Engineering: Extracted Mel-Frequency Cepstral Coefficients (MFCCs) using librosa to capture the "acoustic fingerprint" of events.

Traditional Baseline: Built a Random Forest Classifier on flattened features (0.52 Macro-F1). Missed temporal sequence patterns.

Deep Learning Evolution:

Custom CNN (Failed due to data scarcity / overfitting).

ImageNet-Pretrained EfficientNet-B0 (Failed due to domain mismatch).

AudioSet-Pretrained AST (Success): Treated Mel-spectrograms as images and fine-tuned a transformer built specifically for audio, yielding optimal results.

📁 Repository Structure

├── notebooks/          # Jupyter notebooks for EDA, data visualization, and model training
├── src/                # Python scripts for feature extraction and data processing
├── .gitignore          # Ignores heavy datasets, environments, and model weights
└── README.md           # Project documentation


Note on Data & Models: Due to GitHub's size limitations and data privacy, the raw audio datasets (data/) and the heavy trained .pth / .joblib model weights (models/) are not included in this repository.

🚀 Future Work

Multimodal Fusion: Engineering a custom classification head to fuse the 7-channel IMU kinematic data with the audio embeddings to better distinguish wearer-generated events from background partner noise.

Stereo Audio Processing: Utilizing both left and right microphone channels instead of mathematical averaging to detect low-intensity internal sounds.

Created by Divya Kumari as part of the SURAJ-2026 Research Internship Program at the Department of Computer Science and Engineering , IIT Jodhpur.