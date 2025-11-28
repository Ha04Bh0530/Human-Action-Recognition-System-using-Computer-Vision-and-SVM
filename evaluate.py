import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import config
import os

def plot_confusion_matrix(y_true, y_pred, classes):
    """
    Generates and saves a heatmap confusion matrix.
    
    Args:
        y_true (numpy.ndarray): True labels.
        y_pred (numpy.ndarray): Predicted labels.
        classes (list): List of class names.
    """
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        xticklabels=classes, 
        yticklabels=classes
    )
    plt.title('Confusion Matrix: Human Action Recognition')
    plt.xlabel('Predicted Action')
    plt.ylabel('Actual Action')
    plt.tight_layout()
    
    # Save the plot so it can be inserted into the report.
    save_path = os.path.join(config.OUTPUT_PATH, "confusion_matrix.png")
    plt.savefig(save_path)
    print(f"Confusion matrix saved to {save_path}.")
    plt.show()

def main():
    """
    Main pipeline for evaluating the trained model.
    """
    print("--- Starting Evaluation Pipeline ---")

    # 1. Load Resources.
    model_path = os.path.join(config.OUTPUT_PATH, "svm_action_model.pkl")
    X_test_path = os.path.join(config.OUTPUT_PATH, "X_test.npy")
    y_test_path = os.path.join(config.OUTPUT_PATH, "y_test.npy")

    if not os.path.exists(model_path) or not os.path.exists(X_test_path):
        print("Error: Model or Test data not found. Please run 'train_model.py' first.")
        return

    print("Loading model and test data...")
    model = joblib.load(model_path)
    X_test = np.load(X_test_path)
    y_test = np.load(y_test_path)

    # 2. Prediction.
    print(f"Running predictions on {len(X_test)} samples...")
    y_pred = model.predict(X_test)

    # 3. Accuracy Calculation.
    accuracy = accuracy_score(y_test, y_pred)
    print("-" * 30)
    print(f"OVERALL MODEL ACCURACY: {accuracy * 100:.2f}%")
    print("-" * 30)

    # 4. Detailed Classification Report.
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=config.CLASSES))

    # 5. Generate Confusion Matrix.
    print("Generating confusion matrix...")
    plot_confusion_matrix(y_test, y_pred, config.CLASSES)

    print("--- Evaluation Complete ---")

if __name__ == "__main__":
    main()