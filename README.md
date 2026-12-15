# ♻️ EcoSort – AI-Powered Waste Classification and Segregation

**Smart Waste Classification for a Greener Tomorrow**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://ecosort-lkzkhpsedujfmpcgu7fkuy.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

## 🌱 Overview

EcoSort is an AI-powered waste classification system that uses deep learning to identify waste materials from uploaded images and recommend appropriate waste segregation methods.

The application classifies waste into **12 categories** and maps the predicted category to one of three disposal bins:

- 🟢 **Wet Waste** – Biodegradable and organic waste.
- 🔵 **Dry Waste** – Recyclable and ordinary dry waste.
- ⚫ **Special Care Waste** – Waste requiring specialised handling.

EcoSort aims to make waste identification and segregation easier through an interactive web application built using Streamlit and TensorFlow.

## 🚀 Live Application

Try EcoSort here:

**[https://ecosort-lkzkhpsedujfmpcgu7fkuy.streamlit.app/](https://ecosort-lkzkhpsedujfmpcgu7fkuy.streamlit.app/)**

## ✨ Features

- **AI-Based Waste Classification:** Identifies waste materials from uploaded images using a trained deep learning model.
- **12 Waste Categories:** Recognises different types of waste, including organic, recyclable, electronic and biomedical waste.
- **Three-Bin Segregation:** Recommends the appropriate wet, dry or special care waste bin.
- **Confidence Score:** Displays the model's confidence in its prediction.
- **Disposal Guidance:** Provides information explaining why the predicted waste belongs in the recommended bin.
- **Treatment Recommendations:** Displays the suggested treatment or processing method.
- **Disposal Tips:** Provides practical instructions for responsible waste disposal.
- **Interactive Interface:** Provides an image-upload interface with a green-themed design.

## 🗂️ Waste Classification Categories

EcoSort classifies images into the following 12 categories:

| No. | Waste Category | Recommended Bin |
|---:|---|---|
| 1 | Battery | Special Care Waste |
| 2 | Biological | Wet Waste |
| 3 | Glass | Dry Waste |
| 4 | Cardboard | Dry Waste |
| 5 | Clothes | Dry Waste |
| 6 | Metal | Dry Waste |
| 7 | Paper | Dry Waste |
| 8 | Plastic | Dry Waste |
| 9 | Shoes | Dry Waste |
| 10 | Trash | Dry Waste |
| 11 | E-Waste | Special Care Waste |
| 12 | Biomedical | Special Care Waste |

*Note: The application withholds automatic bin recommendations when model confidence is below 50%. General trash classification also requires manual verification.*

## 📊 Dataset Information

The EcoSort model was developed using images selected from three datasets.

### Source Datasets

| Dataset | Kaggle Dataset Identifier |
|---|---|
| Garbage Classification V2 | `sumn2u/garbage-classification-v2` |
| Pharmaceutical and Biomedical Waste | `engineeringubu/pharmaceutical-and-biomedical-waste` |
| E-Waste Image Dataset | `akshat103/e-waste-image-dataset` |

### Selected Dataset Distribution

A total of **7,053 images** were selected across the 12 waste categories.

| Waste Category | Selected Images |
|---|---:|
| Battery | 600 |
| Biological | 600 |
| Glass | 600 |
| Cardboard | 600 |
| Clothes | 600 |
| Metal | 600 |
| Paper | 600 |
| Plastic | 600 |
| Shoes | 600 |
| Trash | 453 |
| E-Waste | 600 |
| Biomedical | 600 |
| **Total** | **7,053** |

### Dataset Splitting

The selected images were divided into three subsets:

- **Training:** Used for model training.
- **Validation:** Used for validation during model development.
- **Testing:** Used for model evaluation.

The split distribution is shown below.

| Waste Category | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| Battery | 400 | 100 | 100 | 600 |
| Biological | 400 | 100 | 100 | 600 |
| Glass | 400 | 100 | 100 | 600 |
| Cardboard | 400 | 100 | 100 | 600 |
| Clothes | 400 | 100 | 100 | 600 |
| Metal | 400 | 100 | 100 | 600 |
| Paper | 400 | 100 | 100 | 600 |
| Plastic | 400 | 100 | 100 | 600 |
| Shoes | 400 | 100 | 100 | 600 |
| Trash | 302 | 75 | 76 | 453 |
| E-Waste | 400 | 100 | 100 | 600 |
| Biomedical | 400 | 100 | 100 | 600 |
| **Total** | **4,702** | **1,175** | **1,176** | **7,053** |

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning model loading and inference |
| NumPy | Image array processing and numerical operations |
| Pillow (PIL) | Image loading, conversion and resizing |
| Streamlit | Interactive web application |
| HTML & CSS | Custom interface styling |

## ⚙️ How It Works

1. **Upload an Image:** The user uploads an image of a waste item in JPG, JPEG, PNG or WEBP format.
2. **Image Preprocessing:** The uploaded image is converted to RGB and resized to 224 × 224 pixels.
3. **AI Classification:** The trained TensorFlow model processes the image and predicts one of the 12 waste categories.
4. **Confidence Calculation:** The application extracts the predicted category and its confidence score.
5. **Bin Recommendation:** The predicted category is mapped to the appropriate wet, dry or special care waste bin.
6. **Disposal Guidance:** The application displays the recommended bin, explanation, treatment method and disposal tips.

## 📁 Project Structure

```text
EcoSort/
│
├── app.py
│   └── Main Streamlit application
│
├── class_names.json
│   └── Names of the 12 classification categories
│
├── waste_sorter_model_12class.keras
│   └── Trained TensorFlow model
│
├── requirements.txt
│   └── Project dependencies
│
├── imgs/
│   └── Project image assets
│
└── .gitignore
```

## 💻 Installation and Setup

Follow these steps to run EcoSort locally.

### 1. Clone the Repository

```bash
git clone https://github.com/aditii-07/EcoSort.git
```

### 2. Navigate to the Project Directory

```bash
cd EcoSort
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

The project dependencies listed in `requirements.txt` are:

- Streamlit
- TensorFlow
- NumPy
- Pillow

### 4. Run the Application

```bash
streamlit run app.py
```

### 5. Open the Application

Streamlit will provide a local URL in the terminal. Open that URL in your browser to access EcoSort.

## 📌 Important Notes

- The trained model file `waste_sorter_model_12class.keras` must be available in the project directory.
- The `class_names.json` file must contain the 12 classification labels in the correct model-output order.
- The application uses a confidence threshold of 50% for automatic bin recommendations.
- AI predictions are estimates and do not guarantee the exact material composition of an item.
- Always verify disposal recommendations and follow applicable local waste-management instructions.

## 🔗 Project Links

| Resource | Link |
|---|---|
| Live Application | [EcoSort – Streamlit](https://ecosort-lkzkhpsedujfmpcgu7fkuy.streamlit.app/) |
| GitHub Repository | [aditii-07/EcoSort](https://github.com/aditii-07/EcoSort) |

## 🌍 Project Goal

EcoSort aims to simplify waste identification and promote proper waste segregation through artificial intelligence.

By helping users identify waste categories and understand their appropriate disposal methods, the project supports more responsible waste-management practices.

**Small actions. Cleaner surroundings. A greener future.**

---

**EcoSort – AI-Powered Waste Classification and Segregation**  
