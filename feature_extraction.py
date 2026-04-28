import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import pickle
import os

class FeatureExtractor:
    """
    Phase 4: Feature Extraction
    Extracts Bag of Words, TF-IDF, and n-grams from preprocessed text
    """
    
    def __init__(self, csv_path='language_dataset_phase3_preprocessed.csv'):
        """Initialize feature extractor"""
        self.csv_path = csv_path
        self.data = None
        self.bow_vectorizer = None
        self.tfidf_vectorizer = None
        self.bow_features = None
        self.tfidf_features = None
        self.bigram_features = None
        self.trigram_features = None
        
    def load_data(self):
        """Load preprocessed dataset"""
        try:
            self.data = pd.read_csv(self.csv_path, encoding='utf-8')
            print(f"✓ Dataset loaded: {len(self.data)} samples")
            print(f"✓ Languages: {self.data['Language'].nunique()}")
            
            # Replace NaN with empty string
            self.data['text_cleaned'] = self.data['text_cleaned'].fillna('')
            self.data['text_cleaned'] = self.data['text_cleaned'].astype(str)
            
            # Remove rows with empty text
            initial_count = len(self.data)
            self.data = self.data[self.data['text_cleaned'].str.len() > 0]
            removed_count = initial_count - len(self.data)
            
            if removed_count > 0:
                print(f"⚠️ Removed {removed_count} samples with empty text")
            
            print(f"✓ Final samples: {len(self.data)}")
            
            return self.data
        except FileNotFoundError:
            print(f"✗ Error: File {self.csv_path} not found")
            return None
    
    def extract_bag_of_words(self, max_features=100):
        """
        Extract Bag of Words features
        Counts frequency of each word
        """
        print("\n" + "="*60)
        print("📊 BAG OF WORDS (BoW) EXTRACTION")
        print("="*60)
        
        # Use cleaned text for feature extraction
        texts = self.data['text_cleaned'].values
        
        # Ensure all texts are strings and not NaN
        texts = np.array([str(t) if pd.notna(t) else '' for t in texts])
        
        # Remove empty strings
        mask = np.array([len(t.strip()) > 0 for t in texts])
        texts = texts[mask]
        
        print(f"   Processing {len(texts)} non-empty texts...")
        
        # Create BoW vectorizer
        self.bow_vectorizer = CountVectorizer(
            max_features=max_features,
            lowercase=True,
            stop_words=None,
            token_pattern=r'\b\w+\b'
        )
        
        # Fit and transform
        self.bow_features = self.bow_vectorizer.fit_transform(texts)
        
        print(f"\n✓ BoW Features extracted")
        print(f"   Shape: {self.bow_features.shape}")
        print(f"   Max features: {max_features}")
        print(f"   Vocabulary size: {len(self.bow_vectorizer.get_feature_names_out())}")
        print(f"   Sparsity: {(1 - self.bow_features.nnz / (self.bow_features.shape[0] * self.bow_features.shape[1])) * 100:.2f}%")
        
        # Get feature names
        feature_names = self.bow_vectorizer.get_feature_names_out()
        print(f"\n   Top 20 features:")
        for i, feature in enumerate(feature_names[:20], 1):
            print(f"      {i}. {feature}")
        
        return self.bow_features
    
    def extract_tfidf(self, max_features=100):
        """
        Extract TF-IDF (Term Frequency-Inverse Document Frequency) features
        Weighs words by their importance
        """
        print("\n" + "="*60)
        print("📊 TF-IDF EXTRACTION")
        print("="*60)
        
        texts = self.data['text_cleaned'].values
        
        # Ensure all texts are strings and not NaN
        texts = np.array([str(t) if pd.notna(t) else '' for t in texts])
        
        # Remove empty strings
        mask = np.array([len(t.strip()) > 0 for t in texts])
        texts = texts[mask]
        
        print(f"   Processing {len(texts)} non-empty texts...")
        
        # Create TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            max_features=5000,
            lowercase=True
        )
        
        # Fit and transform
        self.tfidf_features = self.tfidf_vectorizer.fit_transform(texts)
        
        print(f"\n✓ TF-IDF Features extracted")
        print(f"   Shape: {self.tfidf_features.shape}")
        print(f"   Max features: {max_features}")
        print(f"   Vocabulary size: {len(self.tfidf_vectorizer.get_feature_names_out())}")
        print(f"   Sparsity: {(1 - self.tfidf_features.nnz / (self.tfidf_features.shape[0] * self.tfidf_features.shape[1])) * 100:.2f}%")
        
        # Get feature names
        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        print(f"\n   Top 20 features:")
        for i, feature in enumerate(feature_names[:20], 1):
            print(f"      {i}. {feature}")
        
        return self.tfidf_features
    
    def extract_ngrams(self, n=2, max_features=50):
        """
        Extract n-gram features
        n=2 for bigrams, n=3 for trigrams
        """
        print("\n" + "="*60)
        print(f"📊 {n}-GRAM EXTRACTION")
        print("="*60)
        
        texts = self.data['text_cleaned'].values
        
        # Ensure all texts are strings and not NaN
        texts = np.array([str(t) if pd.notna(t) else '' for t in texts])
        
        # Remove empty strings
        mask = np.array([len(t.strip()) > 0 for t in texts])
        texts = texts[mask]
        
        print(f"   Processing {len(texts)} non-empty texts...")
        
        # Create n-gram vectorizer
        ngram_vectorizer = CountVectorizer(
            ngram_range=(n, n),
            max_features=max_features,
            lowercase=True,
            stop_words=None,
            token_pattern=r'\b\w+\b'
        )
        
        # Fit and transform
        ngram_features = ngram_vectorizer.fit_transform(texts)
        
        print(f"\n✓ {n}-gram Features extracted")
        print(f"   Shape: {ngram_features.shape}")
        print(f"   Max features: {max_features}")
        print(f"   Vocabulary size: {len(ngram_vectorizer.get_feature_names_out())}")
        
        # Get feature names
        feature_names = ngram_vectorizer.get_feature_names_out()
        print(f"\n   Top 20 {n}-grams:")
        for i, feature in enumerate(feature_names[:20], 1):
            print(f"      {i}. {feature}")
        
        return ngram_features, ngram_vectorizer
    
    def extract_all_features(self, bow_max=100, tfidf_max=100, ngram_max=50):
        """Extract all features"""
        print("\n" + "="*60)
        print("🌐 LANGUAGE IDENTIFICATION SYSTEM")
        print("Phase 4: Feature Extraction")
        print("="*60)
        
        # Extract BoW
        self.extract_bag_of_words(max_features=bow_max)
        
        # Extract TF-IDF
        self.extract_tfidf(max_features=tfidf_max)
        
        # Extract Bigrams
        self.bigram_features, self.bigram_vectorizer = self.extract_ngrams(n=2, max_features=ngram_max)
        
        # Extract Trigrams
        self.trigram_features, self.trigram_vectorizer = self.extract_ngrams(n=3, max_features=ngram_max)
        
        return {
            'bow': self.bow_features,
            'tfidf': self.tfidf_features,
            'bigrams': self.bigram_features,
            'trigrams': self.trigram_features
        }
    
    def get_feature_statistics(self):
        """Get statistics about extracted features"""
        print("\n" + "="*60)
        print("📊 FEATURE STATISTICS")
        print("="*60)
        
        print(f"\n🎯 Bag of Words:")
        print(f"   Total features: {self.bow_features.shape[1]}")
        print(f"   Non-zero values: {self.bow_features.nnz}")
        print(f"   Average features per sample: {self.bow_features.nnz / self.bow_features.shape[0]:.2f}")
        
        print(f"\n🎯 TF-IDF:")
        print(f"   Total features: {self.tfidf_features.shape[1]}")
        print(f"   Non-zero values: {self.tfidf_features.nnz}")
        print(f"   Average features per sample: {self.tfidf_features.nnz / self.tfidf_features.shape[0]:.2f}")
        
        print(f"\n🎯 Bigrams:")
        print(f"   Total features: {self.bigram_features.shape[1]}")
        print(f"   Non-zero values: {self.bigram_features.nnz}")
        print(f"   Average features per sample: {self.bigram_features.nnz / self.bigram_features.shape[0]:.2f}")
        
        print(f"\n🎯 Trigrams:")
        print(f"   Total features: {self.trigram_features.shape[1]}")
        print(f"   Non-zero values: {self.trigram_features.nnz}")
        print(f"   Average features per sample: {self.trigram_features.nnz / self.trigram_features.shape[0]:.2f}")
    
    def save_features(self, output_dir='extracted_features'):
        """Save extracted features and vectorizers"""
        print("\n" + "="*60)
        print("💾 SAVING FEATURES")
        print("="*60)
        
        # Create directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"\n✓ Created directory: {output_dir}")
        
        # Save as sparse matrices
        from scipy.sparse import save_npz
        
        save_npz(f'{output_dir}/bow_features.npz', self.bow_features)
        print(f"✓ Saved: bow_features.npz")
        
        save_npz(f'{output_dir}/tfidf_features.npz', self.tfidf_features)
        print(f"✓ Saved: tfidf_features.npz")
        
        save_npz(f'{output_dir}/bigram_features.npz', self.bigram_features)
        print(f"✓ Saved: bigram_features.npz")
        
        save_npz(f'{output_dir}/trigram_features.npz', self.trigram_features)
        print(f"✓ Saved: trigram_features.npz")
        
        # Save vectorizers
        with open(f'{output_dir}/bow_vectorizer.pkl', 'wb') as f:
            pickle.dump(self.bow_vectorizer, f)
        print(f"✓ Saved: bow_vectorizer.pkl")
        
        with open(f'{output_dir}/tfidf_vectorizer.pkl', 'wb') as f:
            pickle.dump(self.tfidf_vectorizer, f)
        print(f"✓ Saved: tfidf_vectorizer.pkl")
        
        with open(f'{output_dir}/bigram_vectorizer.pkl', 'wb') as f:
            pickle.dump(self.bigram_vectorizer, f)
        print(f"✓ Saved: bigram_vectorizer.pkl")
        
        with open(f'{output_dir}/trigram_vectorizer.pkl', 'wb') as f:
            pickle.dump(self.trigram_vectorizer, f)
        print(f"✓ Saved: trigram_vectorizer.pkl")
        
        # Save labels
        labels = self.data['Language'].values
        np.save(f'{output_dir}/labels.npy', labels)
        print(f"✓ Saved: labels.npy ({len(labels)} samples)")
    
    def generate_extraction_report(self, output_file='Phase4_Feature_Extraction_Report.txt'):
        """Generate feature extraction report"""
        print("\n" + "="*60)
        print("📄 GENERATING FEATURE EXTRACTION REPORT")
        print("="*60)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("LANGUAGE IDENTIFICATION SYSTEM\n")
            f.write("Phase 4: Feature Extraction Report\n")
            f.write("="*60 + "\n\n")
            
            f.write("1. FEATURE EXTRACTION OVERVIEW\n")
            f.write("-" * 60 + "\n")
            f.write(f"Total Samples: {len(self.data)}\n")
            f.write(f"Languages: {self.data['Language'].nunique()}\n\n")
            
            f.write("2. EXTRACTED FEATURES\n")
            f.write("-" * 60 + "\n")
            
            f.write(f"\nA. BAG OF WORDS (BoW)\n")
            f.write(f"   Shape: {self.bow_features.shape}\n")
            f.write(f"   Vocabulary size: {self.bow_features.shape[1]}\n")
            f.write(f"   Non-zero values: {self.bow_features.nnz}\n")
            f.write(f"   Sparsity: {(1 - self.bow_features.nnz / (self.bow_features.shape[0] * self.bow_features.shape[1])) * 100:.2f}%\n")
            f.write(f"   Top features: {', '.join(self.bow_vectorizer.get_feature_names_out()[:10])}\n")
            
            f.write(f"\nB. TF-IDF\n")
            f.write(f"   Shape: {self.tfidf_features.shape}\n")
            f.write(f"   Vocabulary size: {self.tfidf_features.shape[1]}\n")
            f.write(f"   Non-zero values: {self.tfidf_features.nnz}\n")
            f.write(f"   Sparsity: {(1 - self.tfidf_features.nnz / (self.tfidf_features.shape[0] * self.tfidf_features.shape[1])) * 100:.2f}%\n")
            f.write(f"   Top features: {', '.join(self.tfidf_vectorizer.get_feature_names_out()[:10])}\n")
            
            f.write(f"\nC. BIGRAMS (2-grams)\n")
            f.write(f"   Shape: {self.bigram_features.shape}\n")
            f.write(f"   Vocabulary size: {self.bigram_features.shape[1]}\n")
            f.write(f"   Non-zero values: {self.bigram_features.nnz}\n")
            f.write(f"   Top bigrams: {', '.join(self.bigram_vectorizer.get_feature_names_out()[:10])}\n")
            
            f.write(f"\nD. TRIGRAMS (3-grams)\n")
            f.write(f"   Shape: {self.trigram_features.shape}\n")
            f.write(f"   Vocabulary size: {self.trigram_features.shape[1]}\n")
            f.write(f"   Non-zero values: {self.trigram_features.nnz}\n")
            f.write(f"   Top trigrams: {', '.join(self.trigram_vectorizer.get_feature_names_out()[:10])}\n")
            
            f.write("\n3. FILES GENERATED\n")
            f.write("-" * 60 + "\n")
            f.write("Extracted Features (in 'extracted_features' directory):\n")
            f.write("  - bow_features.npz\n")
            f.write("  - tfidf_features.npz\n")
            f.write("  - bigram_features.npz\n")
            f.write("  - trigram_features.npz\n")
            f.write("  - bow_vectorizer.pkl\n")
            f.write("  - tfidf_vectorizer.pkl\n")
            f.write("  - bigram_vectorizer.pkl\n")
            f.write("  - trigram_vectorizer.pkl\n")
            f.write("  - labels.npy\n")
            
            f.write("\n" + "="*60 + "\n")
            f.write("FEATURE EXTRACTION STATUS: ✓ COMPLETE\n")
            f.write("Features are ready for model training.\n")
            f.write("="*60 + "\n")
        
        print(f"✓ Report saved to: {output_file}")
        return output_file


def main():
    """Main execution"""
    print("\n" + "="*60)
    print("🌐 LANGUAGE IDENTIFICATION SYSTEM")
    print("Phase 4: Feature Extraction")
    print("="*60 + "\n")
    
    # Initialize extractor
    extractor = FeatureExtractor(csv_path='language_dataset_phase3_preprocessed.csv')
    
    # Load data
    extractor.load_data()
    
    # Extract all features
    features = extractor.extract_all_features(
        bow_max=100,
        tfidf_max=100,
        ngram_max=50
    )
    
    # Get statistics
    extractor.get_feature_statistics()
    
    # Save features
    extractor.save_features(output_dir='extracted_features')
    
    # Generate report
    extractor.generate_extraction_report(output_file='Phase4_Feature_Extraction_Report.txt')
    
    print("\n" + "="*60)
    print("✅ PHASE 4 COMPLETE: FEATURE EXTRACTION")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()