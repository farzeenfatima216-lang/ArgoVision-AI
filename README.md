#  AgroVision AI – Smart Crop Health & Disease Intelligence System

**An AI-powered Computer Vision application for detecting plant diseases using leaf images.**

AgroVision AI is a Deep Learning-based crop disease detection system that uses a Convolutional Neural Network (CNN) to identify plant diseases from uploaded leaf images. It aims to support smarter agriculture by providing disease predictions, confidence scores, preventive recommendations, and inspection analytics through an interactive Streamlit dashboard.

##  Project Overview

Plant diseases can significantly affect agricultural productivity. Early identification can help farmers take timely preventive measures.

AgroVision AI uses image classification to analyze plant leaf images and predict their health condition or possible disease.

The system is developed using Python, TensorFlow, Keras, Computer Vision, and Streamlit.

## ✨ Key Features

-  **Plant Disease Detection:** Identifies plant diseases from uploaded leaf images.
-  **CNN-Based Classification:** Uses a Convolutional Neural Network for image classification.
-  **38 Classes:** Supports 38 plant disease and healthy-leaf categories.
-  **Prediction Confidence:** Displays the model's prediction confidence.
-  **Leaf Analysis:** Provides an approximate visual severity estimation.
-  **Disease Recommendations:** Displays disease-related prevention and treatment suggestions.
-  **Interactive Dashboard:** Presents inspection statistics and analytics.
-  **Inspection History:** Saves previous inspection records.
-  **CSV Export:** Allows users to download inspection history.

##  Machine Learning Model

The project uses a custom Convolutional Neural Network (CNN) architecture.

**Model Architecture:**
- Input Image Size: 224 × 224 × 3
- Rescaling Layer: 1/255
- Convolutional Layers: 32, 64, and 128 filters
- Max Pooling Layers
- Flatten Layer
- Dense Layer: 128 neurons
- Dropout: 0.5
- Output Layer: Softmax activation with 38 classes

**Model Configuration:**
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Evaluation Metric: Accuracy

**Validation Accuracy: 70.6%**

The trained model is saved in Keras format and managed through Git LFS.

## Dataset

The model was trained using the **PlantVillage Dataset**.

Dataset characteristics:
- Plant leaf images
- Healthy and diseased plant categories
- 38 classification classes
- Color images used for model training

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| TensorFlow | Deep Learning Framework |
| Keras | CNN Model Development |
| OpenCV | Image Processing |
| NumPy | Numerical Operations |
| Pandas | Data Management |
| Streamlit | Web Application |
| Plotly | Interactive Visualizations |
| Pillow | Image Handling |
| Git & GitHub | Version Control |

##  Project Structure

```text
AgroVision-AI/
│
├── assets/
├── data/
├── models/
│   ├── agrovision_cnn.keras
│   └── class_names.json
│
├── notebooks/
│   └── AgroVision_Model.ipynb
│
├── reports/
│   └── inspection_history.csv
│
├── utils/
│
├── app.py
├── train.py
├── requirements.txt
├── run.bat
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/farzeenfatima216-lang/ArgoVision-AI.git
```

### 2. Navigate to Project Directory

```bash
cd ArgoVision-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install streamlit tensorflow numpy pandas opencv-python pillow plotly
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

##  How to Use

1. Run the Streamlit application.
2. Open the AgroVision AI dashboard.
3. Navigate to the leaf inspection section.
4. Upload a plant leaf image.
5. Analyze the uploaded image.
6. View the predicted disease and confidence score.
7. Explore disease-related recommendations.
8. Review inspection history and analytics.

##  Model Performance

The trained CNN model achieved:

- **Validation Accuracy:** 70.6%
- **Number of Classes:** 38
- **Input Resolution:** 224 × 224 pixels

Model performance may vary depending on image quality, lighting, background, and plant leaf conditions.

## Limitations

- Predictions depend on image quality and similarity to the training dataset.
- The model is trained on PlantVillage images and may not generalize equally well to all real-world field conditions.
- Severity estimation is based on image color analysis and is not a trained segmentation model.
- Disease recommendations are general guidance and should not replace professional agricultural advice.

## Future Improvements

- Improve classification accuracy through model optimization.
- Add support for more plant species and diseases.
- Develop advanced disease severity analysis.
- Integrate real-time camera-based detection.
- Explore mobile application deployment.
- Improve recommendations using agricultural knowledge resources.

##  Developer

**Farzeen Fatima**

BS Artificial Intelligence Student

Interested in Artificial Intelligence, Machine Learning, Deep Learning, and Computer Vision.

##  Acknowledgement

This project was developed as a Computer Vision and Deep Learning project using the PlantVillage dataset.

---

**AgroVision AI – Empowering Smarter Agriculture Through Artificial Intelligence.** 🌱
