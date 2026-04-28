import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem.snowball import SnowballStemmer
import string
import os
import unicodedata

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class DataPreprocessor:
    """
    Phase 3: Data Preprocessing
    Cleans and prepares text data for feature extraction
    Handles multiple languages with accent preservation
    """
    
    def __init__(self, csv_path='language_dataset_phase2_labelled.csv'):
        """Initialize preprocessor"""
        self.csv_path = csv_path
        self.data = None
        
        # Stemmer para cada idioma
        self.stemmers = {
            'english': SnowballStemmer('english'),
            'portuguese': SnowballStemmer('portuguese'),
            'french': SnowballStemmer('french'),
            'swahili': SnowballStemmer('english'),
            'kikuyu': SnowballStemmer('english'),
            'sheng': SnowballStemmer('english')
        }
        
    def load_data(self):
        """Load labelled dataset with UTF-8 encoding"""
        try:
            self.data = pd.read_csv(self.csv_path, encoding='utf-8')
            print(f"✓ Dataset loaded: {len(self.data)} samples")
            print(f"✓ Encoding: UTF-8")
            return self.data
        except FileNotFoundError:
            print(f"✗ Error: File {self.csv_path} not found")
            return None
    
    def remove_urls_emails(self, text):
        """Remove URLs and email addresses"""
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        return text
    
    def remove_numbers(self, text):
        """Remove digits but keep letters with accents"""
        text = re.sub(r'\d+', '', text)
        return text
    
    def remove_extra_whitespace(self, text):
        """Remove extra whitespace"""
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def remove_special_characters(self, text):
        """Remove special characters but preserve accents and language-specific chars"""
        # Manter letras, acentos, espaços e apóstrofos
        text = re.sub(r"[^\w\s\-\']", "", text, flags=re.UNICODE)
        return text
    
    def remove_punctuation_preserve_accents(self, text):
        """Remove punctuation while preserving accents"""
        # Lista de pontuação
        punct = "!\"#$%&'()*+,./:;<=>?@[\\]^_`{|}~"
        for p in punct:
            text = text.replace(p, " ")
        return text
    
    def convert_lowercase(self, text):
        """Convert text to lowercase while preserving accents"""
        return text.lower()
    
    def tokenize(self, text):
        """Tokenize text into words"""
        try:
            tokens = word_tokenize(text)
        except:
            # Fallback para tokenização simples
            tokens = text.split()
        return tokens
    
    def remove_stopwords(self, tokens, language='english'):
        """Remove common stopwords for the language"""
        # Mapeamento de idiomas
        lang_map = {
            'english': 'english',
            'portuguese': 'portuguese',
            'french': 'french',
            'swahili': 'english',
            'kikuyu': 'english',
            'sheng': 'english'
        }
        
        lang_stopwords = lang_map.get(language, 'english')
        
        try:
            stop_words = set(stopwords.words(lang_stopwords))
        except:
            print(f"⚠️ Stopwords not available for {lang_stopwords}")
            stop_words = set(stopwords.words('english'))
        
        # Remove stopwords mas manter palavras com acentos
        filtered_tokens = [
            token for token in tokens 
            if token.lower() not in stop_words and len(token) > 1
        ]
        return filtered_tokens
    
    def stemming(self, tokens, language='english'):
        """Apply stemming to tokens (language-specific)"""
        stemmer = self.stemmers.get(language, self.stemmers['english'])
        try:
            stemmed = [stemmer.stem(token) for token in tokens]
        except:
            stemmed = tokens
        return stemmed
    
    def preprocess_text(self, text, language='english', remove_stopwords=True, apply_stemming=False):
        """
        Complete preprocessing pipeline
        """
        # Step 1: Remove URLs and emails
        text = self.remove_urls_emails(text)
        
        # Step 2: Remove numbers
        text = self.remove_numbers(text)
        
        # Step 3: Remove punctuation (preserve accents)
        text = self.remove_punctuation_preserve_accents(text)
        
        # Step 4: Remove special characters (preserve accents)
        text = self.remove_special_characters(text)
        
        # Step 5: Remove extra whitespace
        text = self.remove_extra_whitespace(text)
        
        # Step 6: Convert to lowercase
        text = self.convert_lowercase(text)
        
        # Step 7: Tokenization
        tokens = self.tokenize(text)
        
        # Step 8: Remove stopwords
        if remove_stopwords:
            tokens = self.remove_stopwords(tokens, language)
        
        # Step 9: Stemming (optional)
        if apply_stemming:
            tokens = self.stemming(tokens, language)
        
        # Rejoin tokens
        processed_text = ' '.join(tokens)
        return processed_text, tokens
    
    def preprocess_dataset(self, remove_stopwords=True, apply_stemming=False):
        """
        Preprocess entire dataset with language-specific handling
        """
        print("\n" + "="*60)
        print("🔧 DATA PREPROCESSING")
        print("="*60)
        
        self.data['text_original'] = self.data['Text'].copy()
        self.data['text_cleaned'] = ""
        self.data['tokens'] = ""
        self.data['token_count'] = 0
        
        print(f"\n📝 Processing {len(self.data)} samples...")
        print(f"   Remove stopwords: {remove_stopwords}")
        print(f"   Apply stemming: {apply_stemming}")
        print(f"   Encoding: UTF-8")
        print(f"   Preserve accents: YES\n")
        
        for idx, row in self.data.iterrows():
            text = row['Text']
            language = row['Language'].lower()
            
            # Preprocess
            cleaned_text, tokens = self.preprocess_text(
                text, 
                language=language,
                remove_stopwords=remove_stopwords,
                apply_stemming=apply_stemming
            )
            
            self.data.at[idx, 'text_cleaned'] = cleaned_text
            self.data.at[idx, 'tokens'] = str(tokens)
            self.data.at[idx, 'token_count'] = len(tokens)
            
            if (idx + 1) % 50 == 0:
                print(f"   ✓ Processed {idx + 1} samples")
        
        print(f"\n✓ Preprocessing complete!")
        return self.data
    
    def show_preprocessing_examples(self, n_samples=10):
        """Display before/after preprocessing examples"""
        print("\n" + "="*60)
        print("📋 PREPROCESSING EXAMPLES")
        print("="*60)
        
        sample_data = self.data.sample(n=min(n_samples, len(self.data)))
        
        for idx, (i, row) in enumerate(sample_data.iterrows(), 1):
            print(f"\n{idx}. 🌐 Language: {row['Language']}")
            print(f"   BEFORE: {row['text_original']}")
            print(f"   AFTER:  {row['text_cleaned']}")
            print(f"   TOKENS: {row['tokens']}")
    
    def get_statistics(self):
        """Get preprocessing statistics"""
        print("\n" + "="*60)
        print("📊 PREPROCESSING STATISTICS")
        print("="*60)
        
        self.data['original_length'] = self.data['text_original'].str.len()
        self.data['cleaned_length'] = self.data['text_cleaned'].str.len()
        self.data['original_words'] = self.data['text_original'].str.split().str.len()
        self.data['cleaned_words'] = self.data['text_cleaned'].str.split().str.len()
        
        print(f"\n📏 Text Length (characters):")
        print(f"   Original - Min: {self.data['original_length'].min()}, Max: {self.data['original_length'].max()}, Avg: {self.data['original_length'].mean():.2f}")
        print(f"   Cleaned  - Min: {self.data['cleaned_length'].min()}, Max: {self.data['cleaned_length'].max()}, Avg: {self.data['cleaned_length'].mean():.2f}")
        
        print(f"\n📝 Word Count:")
        print(f"   Original - Min: {self.data['original_words'].min()}, Max: {self.data['original_words'].max()}, Avg: {self.data['original_words'].mean():.2f}")
        print(f"   Cleaned  - Min: {self.data['cleaned_words'].min()}, Max: {self.data['cleaned_words'].max()}, Avg: {self.data['cleaned_words'].mean():.2f}")
        
        # Reduction statistics
        avg_reduction = ((self.data['original_length'].mean() - self.data['cleaned_length'].mean()) / self.data['original_length'].mean()) * 100
        print(f"\n📉 Text Reduction: {avg_reduction:.2f}% (on average)")
        
        # By language
        print(f"\n🌐 By Language:")
        for lang in sorted(self.data['Language'].unique()):
            lang_data = self.data[self.data['Language'] == lang]
            avg_tokens = lang_data['token_count'].mean()
            print(f"   {lang:15} - Avg tokens: {avg_tokens:.2f}")
        
        return self.data
    
    def save_preprocessed_data(self, output_file='language_dataset_phase3_preprocessed.csv'):
        """Save preprocessed dataset"""
        save_columns = ['Text', 'Language', 'text_original', 'text_cleaned', 'tokens']
        output_data = self.data[save_columns].copy()
        
        output_data.to_csv(output_file, index=False, encoding='utf-8')
        print(f"✓ Preprocessed dataset saved to: {output_file}")
        return output_file
    
    def generate_preprocessing_report(self, output_file='Phase3_Preprocessing_Report.txt'):
        """Generate preprocessing report"""
        print("\n" + "="*60)
        print("📄 GENERATING PREPROCESSING REPORT")
        print("="*60)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("LANGUAGE IDENTIFICATION SYSTEM\n")
            f.write("Phase 3: Data Preprocessing Report\n")
            f.write("="*60 + "\n\n")
            
            f.write("1. PREPROCESSING OVERVIEW\n")
            f.write("-" * 60 + "\n")
            f.write(f"Total Samples Processed: {len(self.data)}\n")
            f.write(f"Languages: {', '.join(sorted(self.data['Language'].unique()))}\n")
            f.write(f"Encoding: UTF-8\n")
            f.write(f"Accents Preserved: YES\n\n")
            
            f.write("2. PREPROCESSING STEPS APPLIED\n")
            f.write("-" * 60 + "\n")
            f.write("✓ Remove URLs and email addresses\n")
            f.write("✓ Remove numbers\n")
            f.write("✓ Remove punctuation (preserve accents)\n")
            f.write("✓ Remove special characters (preserve accents)\n")
            f.write("✓ Remove extra whitespace\n")
            f.write("✓ Convert to lowercase\n")
            f.write("✓ Tokenization\n")
            f.write("✓ Remove stopwords (language-specific)\n\n")
            
            f.write("3. TEXT STATISTICS\n")
            f.write("-" * 60 + "\n")
            f.write(f"Original Text Length - Min: {self.data['original_length'].min()}, Max: {self.data['original_length'].max()}, Avg: {self.data['original_length'].mean():.2f}\n")
            f.write(f"Cleaned Text Length  - Min: {self.data['cleaned_length'].min()}, Max: {self.data['cleaned_length'].max()}, Avg: {self.data['cleaned_length'].mean():.2f}\n")
            f.write(f"Original Word Count  - Min: {self.data['original_words'].min()}, Max: {self.data['original_words'].max()}, Avg: {self.data['original_words'].mean():.2f}\n")
            f.write(f"Cleaned Word Count   - Min: {self.data['cleaned_words'].min()}, Max: {self.data['cleaned_words'].max()}, Avg: {self.data['cleaned_words'].mean():.2f}\n\n")
            
            f.write("4. SAMPLE EXAMPLES\n")
            f.write("-" * 60 + "\n")
            for idx, row in self.data.head(10).iterrows():
                f.write(f"\nSample {idx + 1} ({row['Language']}):\n")
                f.write(f"  Original: {row['text_original']}\n")
                f.write(f"  Cleaned:  {row['text_cleaned']}\n")
                f.write(f"  Tokens:   {row['tokens']}\n")
            
            f.write("\n" + "="*60 + "\n")
            f.write("PREPROCESSING STATUS: ✓ COMPLETE\n")
            f.write("Data is now ready for feature extraction.\n")
            f.write("="*60 + "\n")
        
        print(f"✓ Report saved to: {output_file}")
        return output_file


def main():
    """Main execution"""
    print("\n" + "="*60)
    print("🌐 LANGUAGE IDENTIFICATION SYSTEM")
    print("Phase 3: Data Preprocessing")
    print("="*60 + "\n")
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(csv_path='language_dataset_phase2_labelled.csv')
    
    # Load data
    preprocessor.load_data()
    
    # Preprocess dataset
    preprocessor.preprocess_dataset(remove_stopwords=True, apply_stemming=False)
    
    # Show examples
    preprocessor.show_preprocessing_examples(n_samples=10)
    
    # Get statistics
    preprocessor.get_statistics()
    
    # Generate report
    preprocessor.generate_preprocessing_report(output_file='Phase3_Preprocessing_Report.txt')
    
    # Save preprocessed data
    preprocessor.save_preprocessed_data(output_file='language_dataset_phase3_preprocessed.csv')
    
    print("\n" + "="*60)
    print("✅ PHASE 3 COMPLETE: DATA PREPROCESSING")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()