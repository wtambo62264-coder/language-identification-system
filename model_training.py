import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from scipy.sparse import load_npz
import pickle
import os
import time

class ModelTrainer:
    """
    Phase 5: Model Training
    Trains multiple machine learning models for language identification
    """

    def __init__(self, features_dir='extracted_features'):
        """Initialize model trainer"""
        self.features_dir = features_dir
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.results = {}
        self.training_times = {}

    def load_features(self, feature_type='tfidf'):
        """
        Load features from extracted_features directory
        feature_type: 'bow', 'tfidf', 'bigrams', 'trigrams'
        """
        print(f"\n✓ Loading {feature_type.upper()} features...")

        try:
            X = load_npz(f'{self.features_dir}/{feature_type}_features.npz')
            labels = np.load(f'{self.features_dir}/labels.npy', allow_pickle=True)

            print(f"   Shape: {X.shape}")
            print(f"   Labels: {len(labels)}")

            return X, labels
        except FileNotFoundError as e:
            print(f"✗ Error: {e}")
            return None, None

    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        print(f"\n📊 Splitting data...")
        print(f"   Test size: {test_size*100:.0f}%")
        print(f"   Train size: {(1-test_size)*100:.0f}%")

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"   Train samples: {self.X_train.shape[0]}")
        print(f"   Test samples: {self.X_test.shape[0]}")

        return self.X_train, self.X_test, self.y_train, self.y_test

    def train_naive_bayes(self):
        """Train Multinomial Naive Bayes classifier"""
        print("\n" + "="*60)
        print("🤖 TRAINING: MULTINOMIAL NAIVE BAYES")
        print("="*60)

        start_time = time.time()

        model = MultinomialNB(alpha=1.0)
        model.fit(self.X_train, self.y_train)

        elapsed_time = time.time() - start_time
        self.training_times['Naive Bayes'] = elapsed_time

        print(f"✓ Training complete in {elapsed_time:.2f}s")

        self.models['Naive Bayes'] = model
        return model

    def train_svm(self):
        """Train Support Vector Machine classifier"""
        print("\n" + "="*60)
        print("🤖 TRAINING: SUPPORT VECTOR MACHINE (SVM)")
        print("="*60)

        start_time = time.time()

        model = SVC(kernel='linear', random_state=42, probability=True)
        model.fit(self.X_train, self.y_train)

        elapsed_time = time.time() - start_time
        self.training_times['SVM'] = elapsed_time

        print(f"✓ Training complete in {elapsed_time:.2f}s")

        self.models['SVM'] = model
        return model

    def train_random_forest(self):
        """Train Random Forest classifier"""
        print("\n" + "="*60)
        print("🤖 TRAINING: RANDOM FOREST")
        print("="*60)

        start_time = time.time()

        model = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        )
        model.fit(self.X_train, self.y_train)

        elapsed_time = time.time() - start_time
        self.training_times['Random Forest'] = elapsed_time

        print(f"✓ Training complete in {elapsed_time:.2f}s")

        self.models['Random Forest'] = model
        return model

    def train_logistic_regression(self):
        """Train Logistic Regression classifier"""
        print("\n" + "="*60)
        print("🤖 TRAINING: LOGISTIC REGRESSION")
        print("="*60)

        start_time = time.time()

        # n_jobs may be ignored on newer sklearn versions; leaving it out avoids warnings
        model = LogisticRegression(
            max_iter=2000,
            random_state=42
        )
        model.fit(self.X_train, self.y_train)

        elapsed_time = time.time() - start_time
        self.training_times['Logistic Regression'] = elapsed_time

        print(f"✓ Training complete in {elapsed_time:.2f}s")

        self.models['Logistic Regression'] = model
        return model

    def evaluate_model(self, model_name):
        """Evaluate a trained model"""
        print(f"\n📈 Evaluating {model_name}...")

        model = self.models[model_name]

        # Make predictions
        y_pred_train = model.predict(self.X_train)
        y_pred_test = model.predict(self.X_test)

        # Calculate metrics
        train_accuracy = accuracy_score(self.y_train, y_pred_train)
        test_accuracy = accuracy_score(self.y_test, y_pred_test)

        precision = precision_score(self.y_test, y_pred_test, average='weighted', zero_division=0)
        recall = recall_score(self.y_test, y_pred_test, average='weighted', zero_division=0)
        f1 = f1_score(self.y_test, y_pred_test, average='weighted', zero_division=0)

        # Store results
        self.results[model_name] = {
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'y_pred': y_pred_test,
            'confusion_matrix': confusion_matrix(self.y_test, y_pred_test)
        }

        print(f"\n   Train Accuracy: {train_accuracy:.4f}")
        print(f"   Test Accuracy:  {test_accuracy:.4f}")
        print(f"   Precision:      {precision:.4f}")
        print(f"   Recall:         {recall:.4f}")
        print(f"   F1-Score:       {f1:.4f}")

        return self.results[model_name]

    def evaluate_all_models(self):
        """Evaluate all trained models"""
        print("\n" + "="*60)
        print("📊 MODEL EVALUATION")
        print("="*60)

        for model_name in self.models.keys():
            self.evaluate_model(model_name)

    def compare_models(self):
        """Compare all models side by side"""
        print("\n" + "="*60)
        print("🏆 MODEL COMPARISON")
        print("="*60)

        print("\n" + "─" * 120)
        print(f"{'Model':<25} {'Train Acc':<15} {'Test Acc':<15} {'Precision':<15} {'Recall':<15} {'F1-Score':<15} {'Time (s)':<10}")
        print("─" * 120)

        for model_name in self.models.keys():
            result = self.results[model_name]
            train_acc = result['train_accuracy']
            test_acc = result['test_accuracy']
            precision = result['precision']
            recall = result['recall']
            f1 = result['f1']
            training_time = self.training_times[model_name]

            print(f"{model_name:<25} {train_acc:<15.4f} {test_acc:<15.4f} {precision:<15.4f} {recall:<15.4f} {f1:<15.4f} {training_time:<10.2f}")

        print("─" * 120)

        # Find best model
        best_model = max(self.results, key=lambda x: self.results[x]['test_accuracy'])
        best_accuracy = self.results[best_model]['test_accuracy']

        print(f"\n🥇 BEST MODEL: {best_model} (Test Accuracy: {best_accuracy:.4f})")
        return best_model

    def show_classification_report(self, model_name):
        """Show detailed classification report"""
        print(f"\n" + "="*60)
        print(f"📋 CLASSIFICATION REPORT: {model_name}")
        print("="*60)

        y_pred = self.results[model_name]['y_pred']
        print("\n" + classification_report(self.y_test, y_pred, target_names=np.unique(self.y_test)))

    def save_models(self, output_dir='trained_models', best_model_name=None):
        """Save trained models"""
        print("\n" + "="*60)
        print("💾 SAVING TRAINED MODELS")
        print("="*60)

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"\n✓ Created directory: {output_dir}")

        for model_name, model in self.models.items():
            filename = f'{output_dir}/{model_name.lower().replace(" ", "_")}.pkl'
            with open(filename, 'wb') as f:
                pickle.dump(model, f)
            print(f"✓ Saved: {model_name}")

        # Save best model as a stable name for deployment
        if best_model_name is not None:
            best_model = self.models[best_model_name]
            best_path = f"{output_dir}/best_model.pkl"
            with open(best_path, "wb") as f:
                pickle.dump(best_model, f)
            print("✓ Saved: best_model.pkl")

        # Save test labels
        np.save(f'{output_dir}/test_labels.npy', self.y_test, allow_pickle=True)
        print(f"✓ Saved: test_labels.npy")

    def generate_training_report(self, feature_type='tfidf', output_file='Phase5_Model_Training_Report.txt'):
        """Generate model training report"""
        print("\n" + "="*60)
        print("📄 GENERATING MODEL TRAINING REPORT")
        print("="*60)

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("LANGUAGE IDENTIFICATION SYSTEM\n")
            f.write("Phase 5: Model Training Report\n")
            f.write("="*60 + "\n\n")

            f.write("1. TRAINING OVERVIEW\n")
            f.write("-" * 60 + "\n")
            f.write(f"Feature Type: {feature_type.upper()}\n")
            f.write(f"Total Samples: {len(self.y_train) + len(self.y_test)}\n")
            f.write(f"Training Samples: {len(self.y_train)}\n")
            f.write(f"Testing Samples: {len(self.y_test)}\n")
            f.write(f"Test Size: 20%\n")
            f.write(f"Languages: {len(np.unique(self.y_train))}\n\n")

            f.write("2. MODELS TRAINED\n")
            f.write("-" * 60 + "\n")
            for model_name in self.models.keys():
                f.write(f"✓ {model_name}\n")

            f.write("\n3. MODEL PERFORMANCE\n")
            f.write("-" * 60 + "\n")

            for model_name in self.models.keys():
                result = self.results[model_name]
                training_time = self.training_times[model_name]

                f.write(f"\n{model_name}:\n")
                f.write(f"   Train Accuracy: {result['train_accuracy']:.4f}\n")
                f.write(f"   Test Accuracy:  {result['test_accuracy']:.4f}\n")
                f.write(f"   Precision:      {result['precision']:.4f}\n")
                f.write(f"   Recall:         {result['recall']:.4f}\n")
                f.write(f"   F1-Score:       {result['f1']:.4f}\n")
                f.write(f"   Training Time:  {training_time:.2f}s\n")

            f.write("\n4. BEST MODEL\n")
            f.write("-" * 60 + "\n")
            best_model = max(self.results, key=lambda x: self.results[x]['test_accuracy'])
            best_accuracy = self.results[best_model]['test_accuracy']
            f.write(f"Model: {best_model}\n")
            f.write(f"Test Accuracy: {best_accuracy:.4f}\n")

            f.write("\n" + "="*60 + "\n")
            f.write("MODEL TRAINING STATUS: ✓ COMPLETE\n")
            f.write("Models are ready for evaluation and deployment.\n")
            f.write("="*60 + "\n")

        print(f"✓ Report saved to: {output_file}")
        return output_file


def main():
    """Main execution"""
    print("\n" + "="*60)
    print("🌐 LANGUAGE IDENTIFICATION SYSTEM")
    print("Phase 5: Model Training")
    print("="*60)

    # IMPORTANT: train with TF-IDF (which we changed to char 3-5 grams in Phase 4)
    feature_type = "tfidf"

    trainer = ModelTrainer(features_dir='extracted_features')

    print("\n" + "="*60)
    print("📂 LOADING FEATURES")
    print("="*60)
    X, y = trainer.load_features(feature_type=feature_type)

    if X is None:
        print("✗ Failed to load features!")
        return

    print("\n" + "="*60)
    print("🔀 DATA SPLITTING")
    print("="*60)
    trainer.split_data(X, y, test_size=0.2, random_state=42)

    print("\n" + "="*60)
    print("🚀 TRAINING MODELS")
    print("="*60)
    trainer.train_naive_bayes()
    trainer.train_svm()
    trainer.train_random_forest()
    trainer.train_logistic_regression()

    trainer.evaluate_all_models()
    best_model_name = trainer.compare_models()

    for model_name in trainer.models.keys():
        trainer.show_classification_report(model_name)

    trainer.save_models(output_dir='trained_models', best_model_name=best_model_name)
    trainer.generate_training_report(feature_type=feature_type, output_file='Phase5_Model_Training_Report.txt')

    print("\n" + "="*60)
    print("✅ PHASE 5 COMPLETE: MODEL TRAINING")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()