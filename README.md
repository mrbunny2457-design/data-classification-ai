# Data Classification Using AI

A complete, beginner-friendly supervised machine learning classification project using the famous **Iris Flower Dataset**. This project demonstrates the end-to-end machine learning pipeline from loading data to evaluating models and building an interactive prediction system.

---

## Project Description

In machine learning, **classification** is a supervised learning task where the model learns from labeled training data to predict the category or class of new, unseen data. 

This project implements a system to classify Iris flowers into one of three species based on four physical measurements:
1. **Sepal Length** (in cm)
2. **Sepal Width** (in cm)
3. **Petal Length** (in cm)
4. **Petal Width** (in cm)

The target species are:
- **Setosa**
- **Versicolor**
- **Virginica**

---

## Features

- **End-to-End Machine Learning Workflow**: Covers dataset loading, data understanding, preprocessing, visualization, splitting, training, evaluation, and prediction.
- **Data Visualizations**: Includes feature distribution histograms, scatter plots, boxplots, and a correlation matrix heatmap.
- **Model Comparison**: Implements and evaluates three distinct classification algorithms:
  - **Logistic Regression**
  - **Decision Tree Classifier**
  - **K-Nearest Neighbors (KNN)**
- **Interactive Prediction System**: A command-line utility where users can input custom flower dimensions to receive real-time predictions.
- **Clean and Documented Code**: Designed to be beginner-friendly with extensive code comments.

---

## How the AI Models Work

### 1. Logistic Regression
Despite its name, Logistic Regression is a classification algorithm. It estimates the probability of a data point belonging to a class using a logistic (sigmoid) function. It works best when classes are linearly separable.

### 2. Decision Tree Classifier
A Decision Tree makes classifications by splitting the data based on simple decision rules learned from the training features. It functions like a flow-chart of "if-then" questions, making it highly interpretable.

### 3. K-Nearest Neighbors (KNN)
KNN is a distance-based algorithm. It classifies a new data point by finding the $K$ closest points in the training set (using Euclidean distance) and assigning the class that is most common among those neighbors.

---

## Technologies Used

- **Programming Language**: Python 3.13+
- **Data Manipulation**: Pandas, NumPy
- **Visualizations**: Matplotlib, Seaborn
- **Machine Learning**: Scikit-learn
- **Model Serialization**: Pickle

---

## Folder Structure

```
Data-Classification-AI/
│
├── dataset/
│   └── iris.csv               # The raw Iris dataset
│
├── notebooks/
│   └── classification_model.ipynb # Jupyter Notebook with visual workflow
│
├── src/
│   └── model.py               # Modular production script with interactive CLI
│
├── requirements.txt           # Python dependencies
│
├── LICENSE                    # MIT Open-source License
│
└── README.md                  # Project documentation (this file)
```

---

## Installation Steps

Follow these steps to set up the project locally:

### 1. Clone or Download the Project
Download the project folder or clone the repository to your local machine:
```bash
git clone https://github.com/your-username/Data-Classification-AI.git
cd Data-Classification-AI
```

### 2. Set Up a Virtual Environment (Recommended)
Creating a virtual environment ensures that the project libraries do not conflict with your global Python installation.

**On Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
Install all required libraries using the `requirements.txt` file:
```bash
pip install -r requirements.txt
```

---

## How to Run

### Run the Command Line Tool
Execute the Python script to display the statistics, train the models, save the best-performing model, and launch the interactive prediction system:
```bash
python src/model.py
```

### Run the Interactive Web Application
You can interact with the classifier in your web browser (runs client-side KNN in JavaScript):
1. Serve the `web/` folder using Python's server:
   ```bash
   python -m http.server 8000
   ```
2. Open [http://localhost:8000](http://localhost:8000) in your web browser.
3. You can also open the `web/index.html` file directly in any web browser.

### Run the Jupyter Notebook
If you want to view the visual step-by-step workflow with feature distributions and scatter plots:
1. Launch Jupyter Notebook or Jupyter Lab:
   ```bash
   jupyter notebook
   ```
2. Navigate to `notebooks/` and open `classification_model.ipynb`.
3. Run all cells to see the plots and comparison metrics.

---

## Model Evaluation Results

After splitting the dataset into **80% training data** (120 samples) and **20% testing data** (30 samples), the models achieved the following classification accuracies:

| Model | Accuracy Score | Status |
| :--- | :---: | :---: |
| **K-Nearest Neighbors (KNN)** | **100.00%** | **Best Performer** |
| **Logistic Regression** | **96.67%** | Strong Performer |
| **Decision Tree Classifier** | **93.33%** | Moderate Performer |

### K-Nearest Neighbors Evaluation Metrics:
* **Precision**: 1.00 (All predicted instances of each species were correct)
* **Recall**: 1.00 (All actual instances of each species were correctly found)
* **F1-Score**: 1.00 (Harmonic mean of precision and recall)

---

## Sample Prediction

Use the interactive prediction prompt to classify a sample flower:

```text
==================================================
         AI PREDICTION SYSTEM (INTERACTIVE)         
==================================================
Enter flower measurements in cm to classify the Iris flower.
To exit, type 'exit' or use Ctrl+C.

Enter Sepal Length (cm) [or 'exit']: 5.1
Enter Sepal Width (cm): 3.5
Enter Petal Length (cm): 1.4
Enter Petal Width (cm): 0.2

======================================
Predicted Species: SETOSA
======================================
```

---

## Future Improvements

1. **Feature Engineering**: Create new features such as the ratio of petal length to width to see if it improves model robusteness.
2. **Hyperparameter Tuning**: Use `GridSearchCV` to optimize the parameters (like the value of $K$ in KNN) to fine-tune the classifiers.
3. **Web API Deployment**: Build a Flask or FastAPI microservice to serve the predictions over HTTP.
4. **Interactive Dashboard**: Build a Streamlit or Gradio web app for a more visual and user-friendly prediction GUI.

---

## GitHub Upload Instructions

To upload this project to your own GitHub repository:

1. Log in to your [GitHub account](https://github.com) and click **New Repository**.
2. Name the repository `Data-Classification-AI`, keep it Public, and do **not** initialize it with a README, `.gitignore`, or License (as we have already created them). Click **Create repository**.
3. Open your terminal in the `Data-Classification-AI` root folder and run:
   ```bash
   # Initialize git
   git init

   # Create a .gitignore to prevent committing the virtual environment and cached files
   echo ".venv/" >> .gitignore
   echo "__pycache__/" >> .gitignore
   echo "*.pkl" >> .gitignore
   echo ".ipynb_checkpoints/" >> .gitignore

   # Add files to tracking and commit
   git add .
   git commit -m "Initial commit: Complete Iris classification project"

   # Rename branch to main
   git branch -M main

   # Link to your remote GitHub repository
   git remote add origin https://github.com/your-username/Data-Classification-AI.git

   # Push code to GitHub
   git push -u origin main
   ```
   *(Make sure to replace `your-username` with your actual GitHub username!)*

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
