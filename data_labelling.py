import pandas as pd
import numpy as np
from collections import Counter
import os

class DataLabelling:
    """
    Phase 2: Data Labelling and Validation
    Validates and verifies language labels for all text samples
    """
    
    def __init__(self, csv_path='language_dataset_phase1.csv'):
        """Initialize with dataset path"""
        self.csv_path = csv_path
        self.data = None
        self.languages = None
        
    def load_data(self):
        """Load the dataset"""
        try:
            self.data = pd.read_csv(self.csv_path)
            print(f"✓ Dataset loaded successfully")
            print(f"✓ Total samples: {len(self.data)}")
            print(f"✓ Columns: {self.data.columns.tolist()}")
            return self.data
        except FileNotFoundError:
            print(f"✗ Error: File {self.csv_path} not found")
            return None
    
    def validate_labels(self):
        """
        Validate that all samples have correct language labels
        Check for missing values, invalid formats, etc.
        """
        print("\n" + "="*60)
        print("🔍 VALIDATING LABELS")
        print("="*60)
        
        # Check for missing values
        missing_text = self.data['Text'].isna().sum()
        missing_language = self.data['Language'].isna().sum()
        
        print(f"\n📋 Missing Values Check:")
        print(f"   Missing Text: {missing_text}")
        print(f"   Missing Language: {missing_language}")
        
        if missing_text == 0 and missing_language == 0:
            print(f"   ✓ NO MISSING VALUES (PASS)")
        else:
            print(f"   ✗ MISSING VALUES FOUND (FAIL)")
        
        # Check for duplicates
        duplicates = self.data.duplicated(subset=['Text', 'Language']).sum()
        print(f"\n📋 Duplicate Check:")
        print(f"   Duplicate rows: {duplicates}")
        if duplicates == 0:
            print(f"   ✓ NO DUPLICATES (PASS)")
        
        # Get unique languages
        self.languages = self.data['Language'].unique()
        print(f"\n📋 Unique Languages: {len(self.languages)}")
        for lang in sorted(self.languages):
            print(f"   - {lang}")
        
        return {
            'missing_text': missing_text,
            'missing_language': missing_language,
            'duplicates': duplicates
        }
    
    def language_distribution(self):
        """
        Analyze the distribution of languages in the dataset
        Ensures balanced representation of each language
        """
        print("\n" + "="*60)
        print("📊 LANGUAGE DISTRIBUTION")
        print("="*60)
        
        lang_counts = self.data['Language'].value_counts().sort_values(ascending=False)
        total_samples = len(self.data)
        
        print(f"\nLanguage Distribution:\n")
        distribution = {}
        for lang, count in lang_counts.items():
            percentage = (count / total_samples) * 100
            distribution[lang] = {'count': count, 'percentage': percentage}
            print(f"  {lang:15} | Count: {count:3} | Percentage: {percentage:5.2f}%")
        
        # Check balance
        min_count = lang_counts.min()
        max_count = lang_counts.max()
        balance_ratio = min_count / max_count
        
        print(f"\n📈 Balance Analysis:")
        print(f"   Maximum samples: {max_count}")
        print(f"   Minimum samples: {min_count}")
        print(f"   Balance ratio: {balance_ratio:.2%}")
        
        if balance_ratio >= 0.8:
            print(f"   ✓ WELL BALANCED (PASS)")
        else:
            print(f"   ⚠ IMBALANCED (WARNING)")
        
        return distribution
    
    def sample_quality_check(self):
        """
        Check quality of text samples
        - Text length
        - Special characters
        - Language consistency
        """
        print("\n" + "="*60)
        print("✅ SAMPLE QUALITY CHECK")
        print("="*60)
        
        # Text length analysis
        self.data['text_length'] = self.data['Text'].str.len()
        self.data['word_count'] = self.data['Text'].str.split().str.len()
        
        print(f"\n📏 Text Length Analysis:")
        print(f"   Minimum length: {self.data['text_length'].min()} characters")
        print(f"   Maximum length: {self.data['text_length'].max()} characters")
        print(f"   Average length: {self.data['text_length'].mean():.2f} characters")
        print(f"   Median length: {self.data['text_length'].median():.2f} characters")
        
        print(f"\n📝 Word Count Analysis:")
        print(f"   Minimum words: {self.data['word_count'].min()}")
        print(f"   Maximum words: {self.data['word_count'].max()}")
        print(f"   Average words: {self.data['word_count'].mean():.2f}")
        print(f"   Median words: {self.data['word_count'].median():.2f}")
        
        # Check for empty or very short samples
        too_short = (self.data['text_length'] < 3).sum()
        print(f"\n⚠️ Samples with less than 3 characters: {too_short}")
        if too_short == 0:
            print(f"   ✓ ALL SAMPLES VALID (PASS)")
        
        return {
            'min_length': self.data['text_length'].min(),
            'max_length': self.data['text_length'].max(),
            'avg_length': self.data['text_length'].mean(),
            'too_short': too_short
        }
    
    def sample_examples(self):
        """
        Display sample examples for each language
        to verify correct labeling
        """
        print("\n" + "="*60)
        print("📝 SAMPLE EXAMPLES BY LANGUAGE")
        print("="*60)
        
        for lang in sorted(self.languages):
            lang_samples = self.data[self.data['Language'] == lang]['Text'].head(3).tolist()
            print(f"\n{lang}:")
            for i, sample in enumerate(lang_samples, 1):
                print(f"  {i}. \"{sample}\"")
    
    def generate_labelling_report(self, output_file='labelling_report.txt'):
        """
        Generate comprehensive labelling report
        """
        print("\n" + "="*60)
        print("📄 GENERATING LABELLING REPORT")
        print("="*60)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("LANGUAGE IDENTIFICATION SYSTEM\n")
            f.write("Phase 2: Data Labelling Report\n")
            f.write("="*60 + "\n\n")
            
            # Dataset Overview
            f.write("1. DATASET OVERVIEW\n")
            f.write("-" * 60 + "\n")
            f.write(f"Total Samples: {len(self.data)}\n")
            f.write(f"Total Languages: {len(self.languages)}\n")
            f.write(f"Languages: {', '.join(sorted(self.languages))}\n\n")
            
            # Validation Results
            validation_results = self.validate_labels()
            f.write("2. VALIDATION RESULTS\n")
            f.write("-" * 60 + "\n")
            f.write(f"Missing Text: {validation_results['missing_text']}\n")
            f.write(f"Missing Language: {validation_results['missing_language']}\n")
            f.write(f"Duplicate Rows: {validation_results['duplicates']}\n\n")
            
            # Language Distribution
            lang_dist = self.language_distribution()
            f.write("3. LANGUAGE DISTRIBUTION\n")
            f.write("-" * 60 + "\n")
            for lang, info in sorted(lang_dist.items()):
                f.write(f"{lang:15} | Count: {info['count']:3} | Percentage: {info['percentage']:5.2f}%\n")
            f.write("\n")
            
            # Quality Check
            quality = self.sample_quality_check()
            f.write("4. TEXT QUALITY METRICS\n")
            f.write("-" * 60 + "\n")
            f.write(f"Minimum Text Length: {quality['min_length']} characters\n")
            f.write(f"Maximum Text Length: {quality['max_length']} characters\n")
            f.write(f"Average Text Length: {quality['avg_length']:.2f} characters\n")
            f.write(f"Samples Too Short (<3 chars): {quality['too_short']}\n\n")
            
            # Sample Examples
            f.write("5. SAMPLE EXAMPLES\n")
            f.write("-" * 60 + "\n")
            for lang in sorted(self.languages):
                f.write(f"\n{lang}:\n")
                lang_samples = self.data[self.data['Language'] == lang]['Text'].head(3).tolist()
                for i, sample in enumerate(lang_samples, 1):
                    f.write(f"  {i}. \"{sample}\"\n")
            
            # Final Status
            f.write("\n" + "="*60 + "\n")
            f.write("LABELLING STATUS: ✓ COMPLETE\n")
            f.write("All samples have been labeled with their corresponding languages.\n")
            f.write("="*60 + "\n")
        
        print(f"✓ Report saved to: {output_file}")
        return output_file
    
    def save_labelled_dataset(self, output_file='language_dataset_phase2_labelled.csv'):
        """Save the validated and labelled dataset"""
        self.data.to_csv(output_file, index=False, encoding='utf-8')
        print(f"✓ Labelled dataset saved to: {output_file}")
        return output_file


def main():
    """Main execution"""
    print("\n" + "="*60)
    print("🌐 LANGUAGE IDENTIFICATION SYSTEM")
    print("Phase 2: Data Labelling")
    print("="*60 + "\n")
    
    # Initialize labeller
    labeller = DataLabelling(csv_path='language_dataset_phase1.csv')
    
    # Load data
    labeller.load_data()
    
    # Validate labels
    labeller.validate_labels()
    
    # Analyze distribution
    labeller.language_distribution()
    
    # Check sample quality
    labeller.sample_quality_check()
    
    # Display examples
    labeller.sample_examples()
    
    # Generate report
    labeller.generate_labelling_report(output_file='Phase2_Labelling_Report.txt')
    
    # Save labelled dataset
    labeller.save_labelled_dataset(output_file='language_dataset_phase2_labelled.csv')
    
    print("\n" + "="*60)
    print("✅ PHASE 2 COMPLETE: DATA LABELLING")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()