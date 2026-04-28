import numpy as np
import pickle
import os
import warnings

warnings.filterwarnings('ignore')


class LanguagePredictor:
    """
    Phase 7: Deployment
    Language Identification Predictor System
    Ready for production use
    """

    def __init__(
        self,
        model_name='Best Model (SVM)',
        models_dir='trained_models',
        features_dir='extracted_features',
        model_filename='best_model.pkl',
        vectorizer_filename='tfidf_vectorizer.pkl'
    ):
        """Initialize predictor"""
        self.model_name = model_name
        self.models_dir = models_dir
        self.features_dir = features_dir

        self.model_filename = model_filename
        self.vectorizer_filename = vectorizer_filename

        self.model = None
        self.vectorizer = None
        self.confidence_threshold = 0.5

        print("\n" + "=" * 60)
        print("🌐 LANGUAGE IDENTIFICATION SYSTEM")
        print("Phase 7: Deployment - Language Predictor")
        print("=" * 60)

    def load_model(self):
        """Load the trained model"""
        print("\n📂 Loading model...")

        model_file = os.path.join(self.models_dir, self.model_filename)

        try:
            with open(model_file, 'rb') as f:
                self.model = pickle.load(f)
            print(f"✓ Model loaded: {self.model_filename}")
            return self.model
        except FileNotFoundError:
            print(f"✗ Model file not found: {model_file}")
            return None
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            return None

    def load_vectorizer(self):
        """Load the feature vectorizer"""
        print("📂 Loading vectorizer...")

        vectorizer_file = os.path.join(self.features_dir, self.vectorizer_filename)

        try:
            with open(vectorizer_file, 'rb') as f:
                self.vectorizer = pickle.load(f)
            print(f"✓ Vectorizer loaded: {self.vectorizer_filename}")
            return self.vectorizer
        except FileNotFoundError:
            print(f"✗ Vectorizer file not found: {vectorizer_file}")
            return None
        except Exception as e:
            print(f"✗ Error loading vectorizer: {e}")
            return None

    def setup(self):
        """Setup predictor by loading model and vectorizer"""
        print("\n" + "=" * 60)
        print("⚙️ INITIALIZING PREDICTOR")
        print("=" * 60)

        if not self.load_model():
            return False

        if not self.load_vectorizer():
            return False

        print("\n✓ Predictor ready!")
        return True

    def preprocess_text(self, text):
        """Preprocess input text (keep it simple; char n-grams work best with minimal changes)"""
        if not isinstance(text, str):
            text = str(text)

        text = text.lower()
        text = ' '.join(text.split())
        return text

    # --------------------------
    # Code-mixed support (TOP 2)
    # --------------------------
    def _chunk_text(self, text, window_words=5, step_words=3):
        """
        Split text into overlapping word windows.
        Example: window=5, step=3 gives chunks like:
        words[0:5], words[3:8], words[6:11], ...
        """
        processed = self.preprocess_text(text)
        words = processed.split()

        if not words:
            return []

        # If very short, treat as one chunk
        if len(words) <= window_words:
            return [processed]

        chunks = []
        for start in range(0, len(words) - window_words + 1, step_words):
            chunk = " ".join(words[start:start + window_words])
            chunks.append(chunk)

        # Ensure last part is included
        if chunks and chunks[-1].split()[-1] != words[-1]:
            chunks.append(" ".join(words[-window_words:]))

        return chunks

    def predict_code_mixed_top2(self, text, window_words=5, step_words=3, second_min_share=0.25):
        """
        Predict if text is code-mixed and return TOP 2 languages only.
        second_min_share: if 2nd language share >= this value, mark as code-mixed.
        """
        chunks = self._chunk_text(text, window_words=window_words, step_words=step_words)

        if not chunks:
            return {
                "is_code_mixed": False,
                "top1_language": None,
                "top2_language": None,
                "top1_share": 0.0,
                "top2_share": 0.0,
                "chunks": [],
            }

        preds = []
        for c in chunks:
            r = self.predict(c)
            if r:
                preds.append(r["language"])

        if not preds:
            return {
                "is_code_mixed": False,
                "top1_language": None,
                "top2_language": None,
                "top1_share": 0.0,
                "top2_share": 0.0,
                "chunks": chunks,
            }

        counts = {}
        for p in preds:
            counts[p] = counts.get(p, 0) + 1

        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        total = sum(counts.values())

        top1_lang, top1_count = ranked[0]
        top2_lang, top2_count = (ranked[1] if len(ranked) > 1 else (None, 0))

        top1_share = top1_count / total
        top2_share = (top2_count / total) if top2_lang else 0.0

        is_code_mixed = bool(top2_lang) and (top2_share >= second_min_share)

        return {
            "is_code_mixed": is_code_mixed,
            "top1_language": top1_lang,
            "top2_language": top2_lang,
            "top1_share": top1_share,
            "top2_share": top2_share,
            "chunks": chunks,
        }

    def predict(self, text):
        """Predict language for a given text"""
        try:
            processed_text = self.preprocess_text(text)

            # Vectorize
            X = self.vectorizer.transform([processed_text])

            # Predict
            prediction = self.model.predict(X)[0]

            # Confidence (if available)
            confidence = None
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(X)[0]
                confidence = float(np.max(probabilities))

            return {
                'language': prediction,
                'confidence': confidence,
                'text_length': len(text),
                'word_count': len(processed_text.split())
            }
        except Exception as e:
            print(f"✗ Error during prediction: {e}")
            return None

    def predict_batch(self, texts):
        """Predict languages for multiple texts"""
        results = []
        for i, text in enumerate(texts, 1):
            result = self.predict(text)
            if result:
                result['index'] = i
                result['text'] = text
                results.append(result)
        return results

    def display_result(self, text, result):
        """Display prediction result nicely"""
        if not result:
            print("✗ Prediction failed!")
            return

        print("\n" + "=" * 60)
        print("📊 PREDICTION RESULT")
        print("=" * 60)
        print(f"\n📝 Input Text:")
        print(f"   \"{text}\"")
        print(f"\n🎯 Predicted Language: {result['language']}")

        if result.get('confidence') is not None:
            confidence_pct = result['confidence'] * 100
            print(f"📈 Confidence: {confidence_pct:.2f}%")

            bar_length = int(confidence_pct / 5)
            bar_length = max(0, min(bar_length, 20))
            bar = "█" * bar_length + "░" * (20 - bar_length)
            print(f"   [{bar}]")

        print(f"\n📏 Statistics:")
        print(f"   Text Length: {result['text_length']} characters")
        print(f"   Word Count: {result['word_count']} words")
        print("\n" + "=" * 60)

    def interactive_mode(self):
        """Interactive prediction mode"""
        print("\n" + "=" * 60)
        print("💬 INTERACTIVE PREDICTION MODE")
        print("=" * 60)
        print("\nInstructions:")
        print("  • Type text in any language to identify it")
        print("  • Type 'exit' to quit")
        print("  • Type 'batch' to upload multiple texts")
        print("  • Type 'clear' to clear history")
        print("\n" + "=" * 60)

        history = []

        while True:
            print("\n")
            user_input = input("🌐 Enter text to identify (or 'exit'): ").strip()

            if user_input.lower() == 'exit':
                print("\n✓ Thank you for using Language Identifier!")
                break
            elif user_input.lower() == 'clear':
                history = []
                print("✓ History cleared")
                continue
            elif user_input.lower() == 'batch':
                self.batch_prediction_mode(history)
                continue
            elif user_input.lower() == 'codemix':
                self.codemix_interactive()
                continue
            elif not user_input:
                print("⚠️ Please enter some text!")
                continue

            result = self.predict(user_input)
            self.display_result(user_input, result)

            history.append({
                'text': user_input,
                'result': result
            })

        return history

    def codemix_interactive(self):
        """Interactive code-mixed check"""
        print("\n" + "=" * 60)
        print("🧩 CODE-MIXED CHECK (TOP 2 LANGUAGES)")
        print("=" * 60)
        print("Type a sentence that may contain more than one language.")
        print("Type 'back' to return.\n")

        while True:
            text = input(">> ").strip()
            if text.lower() == "back":
                return
            if not text:
                print("⚠️ Please enter some text!")
                continue

            mix = self.predict_code_mixed_top2(text)
            if mix["top1_language"] is None:
                print("Not enough text to analyze.")
                continue

            top1 = mix["top1_language"]
            top2 = mix["top2_language"]
            s1 = mix["top1_share"] * 100
            s2 = mix["top2_share"] * 100

            if mix["is_code_mixed"] and top2 is not None:
                print(f"✓ Code-mixed: {top1} + {top2}")
            else:
                print(f"✓ Mostly: {top1}")

            if top2 is not None:
                print(f"  Top 1: {top1} ({s1:.1f}%)")
                print(f"  Top 2: {top2} ({s2:.1f}%)")
            else:
                print(f"  Top 1: {top1} ({s1:.1f}%)")

    def batch_prediction_mode(self, history):
        """Batch prediction mode"""
        print("\n" + "=" * 60)
        print("📋 BATCH PREDICTION MODE")
        print("=" * 60)
        print("\nEnter texts (one per line):")
        print("Type 'done' when finished\n")

        texts = []
        while True:
            text = input(">> ").strip()
            if text.lower() == 'done':
                break
            if text:
                texts.append(text)

        if not texts:
            print("⚠️ No texts provided!")
            return

        results = self.predict_batch(texts)

        print("\n" + "=" * 60)
        print("📊 BATCH PREDICTION RESULTS")
        print("=" * 60)
        print(f"\n{'#':<5} {'Text':<40} {'Language':<15} {'Confidence':<12}")
        print("─" * 75)

        for r in results:
            text_preview = str(r.get('text', ''))
            if len(text_preview) > 40:
                text_preview = text_preview[:37] + "..."

            confidence_str = f"{r['confidence']*100:.1f}%" if r.get('confidence') is not None else "N/A"
            print(f"{r.get('index', '?'):<5} {text_preview:<40} {r['language']:<15} {confidence_str:<12}")

        print("─" * 75)

    def test_with_samples(self):
        """Test with sample texts"""
        print("\n" + "=" * 60)
        print("🧪 TESTING WITH SAMPLE TEXTS")
        print("=" * 60)

        samples = {
            'English': "Hello, how are you doing today?",
            'French': "Bonjour, comment allez-vous?",
            'Portuguese': "Olá, como você está?",
            'Swahili': "Habari, habari yako?",
            'Kikuyu': "Wĩ mwega, wĩ mwega?",
            'Sheng': "Habari njo, habari njo?",
            'Mixed': "Hello habari gani"
        }

        print("\n")
        for language, text in samples.items():
            result = self.predict(text)

            if result:
                confidence_str = f"{result['confidence']*100:.1f}%" if result.get('confidence') is not None else "N/A"
                status = "✓" if result['language'].lower() == language.lower() else "✗"
                print(f"{status} {language:<15} → Predicted: {result['language']:<15} (Confidence: {confidence_str})")
            else:
                print(f"✗ {language:<15} → Prediction failed")

    def generate_deployment_report(self, output_file='Phase7_Deployment_Report.txt'):
        """Generate deployment report"""
        print("\n" + "=" * 60)
        print("📄 GENERATING DEPLOYMENT REPORT")
        print("=" * 60)

        model_file = os.path.join(self.models_dir, self.model_filename)
        vectorizer_file = os.path.join(self.features_dir, self.vectorizer_filename)

        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("=" * 60 + "\n")
                f.write("LANGUAGE IDENTIFICATION SYSTEM\n")
                f.write("Phase 7: Deployment Report\n")
                f.write("=" * 60 + "\n\n")

                f.write("1. DEPLOYMENT OVERVIEW\n")
                f.write("-" * 60 + "\n")
                f.write(f"Model: {self.model_name}\n")
                f.write(f"Status: ✓ READY FOR PRODUCTION\n")
                f.write(f"Languages Supported: 6\n")
                f.write("  • English\n")
                f.write("  • French\n")
                f.write("  • Kikuyu\n")
                f.write("  • Portuguese\n")
                f.write("  • Sheng\n")
                f.write("  • Swahili\n\n")

                f.write("2. MODEL SPECIFICATIONS\n")
                f.write("-" * 60 + "\n")
                f.write(f"Algorithm: {self.model_name}\n")
                f.write("Feature Type: TF-IDF (char n-grams 3-5)\n")
                f.write('Vectorizer: TfidfVectorizer(analyzer="char", ngram_range=(3,5))\n')
                f.write("Max Features: 5000\n")
                f.write("Input Format: Text (string)\n")
                f.write("Output Format: Language prediction (optionally with confidence)\n\n")

                f.write("3. USAGE INSTRUCTIONS\n")
                f.write("-" * 60 + "\n")
                f.write("A. Interactive Mode:\n")
                f.write("   predictor = LanguagePredictor()\n")
                f.write("   predictor.setup()\n")
                f.write("   predictor.interactive_mode()\n\n")
                f.write("   Tip: type 'codemix' for code-mixed check (Top 2 languages)\n\n")

                f.write("B. Single Prediction:\n")
                f.write("   result = predictor.predict('Your text here')\n")
                f.write("   print(result['language'])\n\n")

                f.write("C. Code-mixed (Top 2):\n")
                f.write("   mix = predictor.predict_code_mixed_top2('Hello habari gani')\n")
                f.write("   print(mix)\n\n")

                f.write("4. RETURNED FIELDS\n")
                f.write("-" * 60 + "\n")
                f.write("• language: Predicted language\n")
                f.write("• confidence: Confidence score (0-1), only if model supports predict_proba\n")
                f.write("• text_length: Number of characters\n")
                f.write("• word_count: Number of words\n\n")

                f.write("5. PERFORMANCE METRICS\n")
                f.write("-" * 60 + "\n")
                f.write("Model Accuracy: see Phase5_Model_Training_Report.txt (depends on best model)\n\n")

                f.write("6. FILES REQUIRED\n")
                f.write("-" * 60 + "\n")
                f.write(f"• {model_file}\n")
                f.write(f"• {vectorizer_file}\n\n")

                f.write("7. SYSTEM REQUIREMENTS\n")
                f.write("-" * 60 + "\n")
                f.write("• Python 3.9+\n")
                f.write("• scikit-learn\n")
                f.write("• numpy\n")
                f.write("• scipy\n\n")

                f.write("=" * 60 + "\n")
                f.write("DEPLOYMENT STATUS: ✓ COMPLETE\n")
                f.write("System is ready for production use.\n")
                f.write("=" * 60 + "\n")

            print(f"✓ Report saved to: {output_file}")
        except Exception as e:
            print(f"✗ Error generating report: {e}")


def main():
    """Main execution"""
    print("\n" + "=" * 60)
    print("🌐 LANGUAGE IDENTIFICATION SYSTEM")
    print("Phase 7: Deployment")
    print("=" * 60)

    # Use best model saved by Phase 5 (trained_models/best_model.pkl)
    predictor = LanguagePredictor(
        model_name='Best Model (from Phase 5)',
        model_filename='best_model.pkl',
        vectorizer_filename='tfidf_vectorizer.pkl'
    )

    if not predictor.setup():
        print("✗ Failed to setup predictor!")
        return

    predictor.test_with_samples()
    predictor.generate_deployment_report(output_file='Phase7_Deployment_Report.txt')

    print("\n" + "=" * 60)
    print("🚀 STARTING INTERACTIVE PREDICTION SYSTEM")
    print("=" * 60)
    print("Tip: type 'codemix' to check code-mixed text (Top 2 languages)")

    history = predictor.interactive_mode()

    print(f"\n✓ Total predictions made: {len(history)}")
    print("\n" + "=" * 60)
    print("✅ PHASE 7 COMPLETE: DEPLOYMENT")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()