import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def load_data(filepath):
    """
    Loads the Iris dataset from a CSV file.
    
    Parameters:
        filepath (str): The path to the CSV file.
        
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully. Shape: {df.shape}")
    return df

def explore_data(df):
    """
    Prints basic statistical information about the dataset.
    
    Parameters:
        df (pd.DataFrame): The dataset.
    """
    print("\n" + "="*50)
    print("             DATA UNDERSTANDING & STATS             ")
    print("="*50)
    print("\n--- First 5 Records ---")
    print(df.head())
    
    print("\n--- Dataset Shape ---")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    
    print("\n--- Statistical Description ---")
    print(df.describe())
    
    print("\n--- Class Distribution (Target) ---")
    counts = df['species'].value_counts()
    for category, count in counts.items():
        print(f"  {category.capitalize()}: {count} samples")

def preprocess_and_split(df):
    """
    Separates features and target, and splits into train/test sets.
    
    Parameters:
        df (pd.DataFrame): The dataset.
        
    Returns:
        tuple: X_train, X_test, y_train, y_test split datasets.
    """
    # Features: Sepal Length, Sepal Width, Petal Length, Petal Width
    X = df.drop(columns=['species'])
    
    # Target: Species (Setosa, Versicolor, Virginica)
    y = df['species']
    
    # 80% training data, 20% testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("\n" + "="*50)
    print("                 DATA SPLITTING                 ")
    print("="*50)
    print(f"Training Features Shape: {X_train.shape} (80%)")
    print(f"Testing Features Shape:  {X_test.shape} (20%)")
    return X_train, X_test, y_train, y_test

def train_and_evaluate(X_train, X_test, y_train, y_test):
    """
    Trains and compares three models: Logistic Regression, Decision Tree, and KNN.
    
    Parameters:
        X_train, X_test, y_train, y_test: Train and test sets.
        
    Returns:
        tuple: (best_model_object, best_model_name)
    """
    # Initialize the models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
        "Decision Tree Classifier": DecisionTreeClassifier(random_state=42),
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5)
    }
    
    trained_models = {}
    accuracies = {}
    
    print("\n" + "="*50)
    print("             MODEL TRAINING & EVALUATION            ")
    print("="*50)
    
    for name, model in models.items():
        # Train the model
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate accuracy
        acc = accuracy_score(y_test, y_pred)
        accuracies[name] = acc
        
        print(f"\n>>> {name} <<<")
        print(f"Accuracy Score: {acc * 100:.2f}%")
        
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        
    # Compare model performance
    print("\n" + "="*50)
    print("               MODEL COMPARISON SUMMARY             ")
    print("="*50)
    for name, acc in accuracies.items():
        print(f"{name:<30} | Accuracy: {acc * 100:.2f}%")
        
    best_model_name = max(accuracies, key=accuracies.get)
    print(f"\n--> Best Performing Model: {best_model_name} ({accuracies[best_model_name] * 100:.2f}% Accuracy)")
    
    return trained_models[best_model_name], best_model_name

def save_model(model, filepath):
    """
    Saves the trained model to a pickle file.
    
    Parameters:
        model: Trained model object.
        filepath (str): Destination file path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"\n[INFO] Saved the best model to: {filepath}")

def prediction_cli(model):
    """
    Runs an interactive command-line interface for predictions on new data.
    
    Parameters:
        model: Trained classifier model.
    """
    print("\n" + "="*50)
    print("         AI PREDICTION SYSTEM (INTERACTIVE)         ")
    print("="*50)
    print("Enter flower measurements in cm to classify the Iris flower.")
    print("To exit, type 'exit' or use Ctrl+C.\n")
    
    while True:
        try:
            val = input("Enter Sepal Length (cm) [or 'exit']: ").strip()
            if val.lower() == 'exit':
                break
            sepal_length = float(val)
            
            sepal_width = float(input("Enter Sepal Width (cm): "))
            petal_length = float(input("Enter Petal Length (cm): "))
            petal_width = float(input("Enter Petal Width (cm): "))
            
            # Predict
            features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
            prediction = model.predict(features)[0]
            
            # Output class capitalization
            print(f"\n======================================")
            print(f"Predicted Species: {prediction.upper()}")
            print(f"======================================\n")
            
        except ValueError:
            print("\n[ERROR] Invalid input. Please enter valid numerical values.")
            print("-" * 50 + "\n")
            continue
        
        choice = input("Do you want to predict another flower? (y/n): ").strip().lower()
        if choice != 'y':
            print("\nThank you for using the AI Classification system! Goodbye!")
            break

def main():
    # Setup filepaths relative to the location of this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.abspath(os.path.join(script_dir, '..', 'dataset', 'iris.csv'))
    model_save_path = os.path.abspath(os.path.join(script_dir, '..', 'models', 'best_model.pkl'))
    
    # Run the machine learning workflow
    df = load_data(dataset_path)
    explore_data(df)
    X_train, X_test, y_train, y_test = preprocess_and_split(df)
    best_model, best_name = train_and_evaluate(X_train, X_test, y_train, y_test)
    save_model(best_model, model_save_path)
    
    # Run the prediction prompt
    prediction_cli(best_model)

if __name__ == '__main__':
    main()
