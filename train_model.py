import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
import features
import config
import os

def main():
    """
    Main pipeline for training the SVM model.
    
    Steps:
    1. Load Features (from disk or scratch).
    2. Split Data into Training and Test sets.
    3. Train the LinearSVM.
    4. Save the Model and Test Data.
    """
    print("--- Starting Training Pipeline ---")

    # 1. Load Data.
    feature_file = os.path.join(config.OUTPUT_PATH, "X_features.npy")
    label_file = os.path.join(config.OUTPUT_PATH, "y_labels.npy")

    # Check if cache exists.
    if os.path.exists(feature_file) and os.path.exists(label_file):
        print("Loading cached features from disk...")
        X = np.load(feature_file)
        y = np.load(label_file)
    else:
        print("Extracting features from scratch...")
        X, y = features.load_dataset_features()
        np.save(feature_file, X)
        np.save(label_file, y)

    # 2. Split Data.
    print("Splitting data into Training and Test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Train SVM (Optimized).
    print("Initializing LinearSVM...")
    model = LinearSVC(dual="auto", random_state=42, max_iter=5000)
    
    print("Training model... (This should be fast).")
    model.fit(X_train, y_train)

    # Quick check on training accuracy.
    train_preds = model.predict(X_train)
    train_acc = accuracy_score(y_train, train_preds)
    print(f"Training finished. Training Set Accuracy: {train_acc * 100:.2f}%.")

    # 4. Save Model.
    model_path = os.path.join(config.OUTPUT_PATH, "svm_action_model.pkl")
    joblib.dump(model, model_path)
    
    # Also save the test set for the evaluation script to use later.
    np.save(os.path.join(config.OUTPUT_PATH, "X_test.npy"), X_test)
    np.save(os.path.join(config.OUTPUT_PATH, "y_test.npy"), y_test)

    print(f"Model saved to {model_path}.")
    print("--- Training Complete ---")

if __name__ == "__main__":
    main()