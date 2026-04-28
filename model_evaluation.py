import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from scipy.sparse import load_npz
import pickle
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")

class ModelEvaluator:
    """
    Phase 6: Model Evaluation & Testing
    """
    
    def __init__(self, models_dir='trained_models', features_dir='extracted_features'):
        """Initialize evaluator"""
        self.models_dir = models_dir
        self.features_dir = features_dir
        self.models = {}
        self.X_test = None
        self.y_test = None
        self.predictions = {}
        self.metrics = {}
        print("✓ ModelEvaluator initialized")
        
    def load_models(self):
        """Load all trained models"""
        print("\n" + "="*60)
        print("📂 LOADING TRAINED MODELS")
        print("="*60)
        
        model_files = {
            'Naive Bayes': 'naive_bayes.pkl',
            'SVM': 'svm.pkl',
            'Random Forest': 'random_forest.pkl',
            'Logistic Regression': 'logistic_regression.pkl'
        }
        
        for model_name, filename in model_files.items():
            filepath = f'{self.models_dir}/{filename}'
            try:
                with open(filepath, 'rb') as f:
                    self.models[model_name] = pickle.load(f)
                print(f"✓ Loaded: {model_name}")
            except FileNotFoundError:
                print(f"✗ Error: {filename} not found at {filepath}")
            except Exception as e:
                print(f"✗ Error loading {model_name}: {e}")
        
        print(f"\n✓ Total models loaded: {len(self.models)}")
        return self.models
    
    def load_test_data(self):
        """Load test features and labels"""
        print("\n" + "="*60)
        print("📂 LOADING TEST DATA")
        print("="*60)
        
        try:
            features_file = f'{self.features_dir}/bow_features.npz'
            labels_file = f'{self.features_dir}/labels.npy'
            
            print(f"Loading features from: {features_file}")
            self.X_test = load_npz(features_file)
            
            print(f"Loading labels from: {labels_file}")
            self.y_test = np.load(labels_file, allow_pickle=True)
            
            print(f"✓ Test data loaded")
            print(f"   Features shape: {self.X_test.shape}")
            print(f"   Labels shape: {self.y_test.shape}")
            print(f"   Unique languages: {np.unique(self.y_test)}")
            
            return self.X_test, self.y_test
        except FileNotFoundError as e:
            print(f"✗ Error: File not found - {e}")
            return None, None
        except Exception as e:
            print(f"✗ Error loading test data: {e}")
            return None, None
    
    def evaluate_model(self, model_name):
        """Evaluate a single model"""
        print(f"\n📊 Evaluating {model_name}...")
        
        try:
            model = self.models[model_name]
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            self.predictions[model_name] = y_pred
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
            
            # Store metrics
            self.metrics[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'confusion_matrix': confusion_matrix(self.y_test, y_pred),
                'y_pred': y_pred
            }
            
            print(f"   ✓ Accuracy:  {accuracy:.4f}")
            print(f"   ✓ Precision: {precision:.4f}")
            print(f"   ✓ Recall:    {recall:.4f}")
            print(f"   ✓ F1-Score:  {f1:.4f}")
            
            return self.metrics[model_name]
        except Exception as e:
            print(f"✗ Error evaluating {model_name}: {e}")
            return None
    
    def evaluate_all_models(self):
        """Evaluate all models"""
        print("\n" + "="*60)
        print("📊 EVALUATING ALL MODELS")
        print("="*60)
        
        for model_name in self.models.keys():
            self.evaluate_model(model_name)
    
    def detailed_evaluation(self, model_name):
        """Detailed evaluation for a single model"""
        print(f"\n" + "="*60)
        print(f"🔍 DETAILED EVALUATION: {model_name}")
        print("="*60)
        
        try:
            y_pred = self.predictions[model_name]
            labels = np.unique(self.y_test)
            
            print(f"\n📋 Classification Report:")
            print(classification_report(self.y_test, y_pred, target_names=labels))
        except Exception as e:
            print(f"✗ Error in detailed evaluation: {e}")
    
    def create_confusion_matrix_plot(self, model_name, save_path='evaluation_plots'):
        """Create confusion matrix heatmap"""
        try:
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            
            cm = self.metrics[model_name]['confusion_matrix']
            labels = np.unique(self.y_test)
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=labels, yticklabels=labels, cbar_kws={'label': 'Count'})
            plt.title(f'Confusion Matrix - {model_name}', fontsize=16, fontweight='bold')
            plt.ylabel('True Label', fontsize=12)
            plt.xlabel('Predicted Label', fontsize=12)
            plt.tight_layout()
            
            filename = f'{save_path}/confusion_matrix_{model_name.lower().replace(" ", "_")}.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {filename}")
            plt.close()
        except Exception as e:
            print(f"✗ Error creating confusion matrix plot: {e}")
    
    def create_comparison_plot(self, save_path='evaluation_plots'):
        """Create model comparison plot"""
        try:
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            
            model_names = list(self.metrics.keys())
            accuracies = [self.metrics[m]['accuracy'] for m in model_names]
            precisions = [self.metrics[m]['precision'] for m in model_names]
            recalls = [self.metrics[m]['recall'] for m in model_names]
            f1_scores = [self.metrics[m]['f1'] for m in model_names]
            
            x = np.arange(len(model_names))
            width = 0.2
            
            fig, ax = plt.subplots(figsize=(12, 6))
            
            ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', alpha=0.8)
            ax.bar(x - 0.5*width, precisions, width, label='Precision', alpha=0.8)
            ax.bar(x + 0.5*width, recalls, width, label='Recall', alpha=0.8)
            ax.bar(x + 1.5*width, f1_scores, width, label='F1-Score', alpha=0.8)
            
            ax.set_xlabel('Models', fontsize=12, fontweight='bold')
            ax.set_ylabel('Score', fontsize=12, fontweight='bold')
            ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(model_names, rotation=45, ha='right')
            ax.legend()
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)
            
            plt.tight_layout()
            filename = f'{save_path}/model_comparison.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {filename}")
            plt.close()
        except Exception as e:
            print(f"✗ Error creating comparison plot: {e}")
    
    def create_all_plots(self):
        """Create all evaluation plots"""
        print("\n" + "="*60)
        print("📊 CREATING EVALUATION PLOTS")
        print("="*60)
        
        try:
            # Confusion matrices
            print("\n📈 Creating confusion matrices...")
            for model_name in self.models.keys():
                self.create_confusion_matrix_plot(model_name)
            
            # Model comparison
            print("\n📈 Creating model comparison plot...")
            self.create_comparison_plot()
            
            print("\n✓ All plots created successfully!")
        except Exception as e:
            print(f"✗ Error creating plots: {e}")
    
    def generate_evaluation_report(self, output_file='Phase6_Model_Evaluation_Report.txt'):
        """Generate comprehensive evaluation report"""
        print("\n" + "="*60)
        print("📄 GENERATING EVALUATION REPORT")
        print("="*60)
        
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("="*60 + "\n")
                f.write("LANGUAGE IDENTIFICATION SYSTEM\n")
                f.write("Phase 6: Model Evaluation & Testing Report\n")
                f.write("="*60 + "\n\n")
                
                f.write("1. EVALUATION OVERVIEW\n")
                f.write("-" * 60 + "\n")
                f.write(f"Total Test Samples: {len(self.y_test)}\n")
                f.write(f"Languages: {len(np.unique(self.y_test))}\n")
                f.write(f"Models Evaluated: {len(self.models)}\n\n")
                
                f.write("2. MODEL PERFORMANCE SUMMARY\n")
                f.write("-" * 60 + "\n")
                f.write(f"{'Model':<25} {'Accuracy':<15} {'Precision':<15} {'Recall':<15} {'F1-Score':<15}\n")
                f.write("-" * 60 + "\n")
                
                for model_name in self.models.keys():
                    metric = self.metrics[model_name]
                    f.write(f"{model_name:<25} {metric['accuracy']:<15.4f} {metric['precision']:<15.4f} {metric['recall']:<15.4f} {metric['f1']:<15.4f}\n")
                
                f.write("\n3. BEST MODEL\n")
                f.write("-" * 60 + "\n")
                best_model = max(self.metrics, key=lambda x: self.metrics[x]['accuracy'])
                best_accuracy = self.metrics[best_model]['accuracy']
                f.write(f"Model: {best_model}\n")
                f.write(f"Accuracy: {best_accuracy:.4f}\n\n")
                
                f.write("4. DETAILED CLASSIFICATION REPORTS\n")
                f.write("-" * 60 + "\n")
                
                for model_name in self.models.keys():
                    y_pred = self.predictions[model_name]
                    labels = np.unique(self.y_test)
                    
                    f.write(f"\n{model_name}:\n")
                    f.write(classification_report(self.y_test, y_pred, target_names=labels))
                
                f.write("\n" + "="*60 + "\n")
                f.write("MODEL EVALUATION STATUS: ✓ COMPLETE\n")
                f.write("All plots saved in 'evaluation_plots' directory.\n")
                f.write("="*60 + "\n")
            
            print(f"✓ Report saved to: {output_file}")
        except Exception as e:
            print(f"✗ Error generating report: {e}")
    
    def print_summary(self):
        """Print evaluation summary"""
        print("\n" + "="*60)
        print("📊 EVALUATION SUMMARY")
        print("="*60)
        
        if not self.metrics:
            print("✗ No metrics available!")
            return
        
        print("\n" + "─" * 100)
        print(f"{'Model':<25} {'Accuracy':<15} {'Precision':<15} {'Recall':<15} {'F1-Score':<15}")
        print("─" * 100)
        
        for model_name in self.models.keys():
            if model_name in self.metrics:
                metric = self.metrics[model_name]
                print(f"{model_name:<25} {metric['accuracy']:<15.4f} {metric['precision']:<15.4f} {metric['recall']:<15.4f} {metric['f1']:<15.4f}")
        
        print("─" * 100)
        
        # Best model
        if self.metrics:
            best_model = max(self.metrics, key=lambda x: self.metrics[x]['accuracy'])
            print(f"\n🥇 BEST MODEL: {best_model}")


def main():
    """Main execution"""
    print("\n" + "="*60)
    print("🌐 LANGUAGE IDENTIFICATION SYSTEM")
    print("Phase 6: Model Evaluation & Testing")
    print("="*60)
    
    try:
        # Initialize evaluator
        evaluator = ModelEvaluator(
            models_dir='trained_models',
            features_dir='extracted_features'
        )
        
        # Load models and test data
        evaluator.load_models()
        evaluator.load_test_data()
        
        if not evaluator.models or evaluator.X_test is None:
            print("✗ Failed to load required data!")
            return
        
        # Evaluate all models
        evaluator.evaluate_all_models()
        
        # Detailed evaluation
        for model_name in evaluator.models.keys():
            evaluator.detailed_evaluation(model_name)
        
        # Print summary
        evaluator.print_summary()
        
        # Create plots
        evaluator.create_all_plots()
        
        # Generate report
        evaluator.generate_evaluation_report(output_file='Phase6_Model_Evaluation_Report.txt')
        
        print("\n" + "="*60)
        print("✅ PHASE 6 COMPLETE: MODEL EVALUATION & TESTING")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()