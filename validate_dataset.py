# -*- coding: utf-8 -*-
import pandas as pd
import os

# Load dataset
csv_file = 'language_dataset_phase1.csv'

if not os.path.exists(csv_file):
    print(f"ERROR: File {csv_file} not found!")
    exit()

df = pd.read_csv(csv_file, encoding='utf-8-sig')

print("=" * 70)
print("PHASE 1: DATA COLLECTION - DATASET VALIDATION REPORT")
print("=" * 70)

# 1. Basic Statistics
print("\n1. BASIC STATISTICS:")
print(f"   Total samples: {len(df)}")
print(f"   Columns: {list(df.columns)}")
print(f"   Memory usage: {df.memory_usage(deep=True).sum() / 1024:.2f} KB")

# 2. Language Distribution
print("\n2. LANGUAGE DISTRIBUTION:")
language_counts = df['Language'].value_counts().sort_values(ascending=False)
for lang, count in language_counts.items():
    percentage = (count / len(df)) * 100
    print(f"   {lang:15} | {count:3} samples | {percentage:5.1f}%")

# 3. Check for duplicates
print("\n3. DUPLICATE CHECK:")
total_duplicates = df.duplicated(subset=['Text']).sum()
print(f"   Total duplicates: {total_duplicates}")
if total_duplicates > 0:
    print("   WARNING: Found duplicate text samples!")
    duplicates_df = df[df.duplicated(subset=['Text'], keep=False)].sort_values('Text')
    print(duplicates_df.to_string(index=False))
else:
    print("   No duplicates found!")

# 4. Text Length Analysis
print("\n4. TEXT LENGTH ANALYSIS:")
df['Text_Length'] = df['Text'].str.len()
df['Word_Count'] = df['Text'].str.split().str.len()

print(f"   Average text length: {df['Text_Length'].mean():.1f} characters")
print(f"   Min text length: {df['Text_Length'].min()} characters")
print(f"   Max text length: {df['Text_Length'].max()} characters")
print(f"   Average word count: {df['Word_Count'].mean():.1f} words")

# 5. Sample Examples from Each Language
print("\n5. SAMPLE EXAMPLES FROM EACH LANGUAGE:")
for language in sorted(df['Language'].unique()):
    sample = df[df['Language'] == language]['Text'].iloc[0]
    print(f"\n   {language}:")
    print(f"   \"{sample}\"")

# 6. Encoding Check
print("\n6. ENCODING CHECK:")
special_chars_count = 0
for text in df['Text']:
    if any(ord(char) > 127 for char in text):
        special_chars_count += 1

print(f"   Samples with special characters: {special_chars_count}")
print(f"   Percentage: {(special_chars_count/len(df))*100:.1f}%")

# 7. Missing Values Check
print("\n7. MISSING VALUES CHECK:")
missing_text = df['Text'].isnull().sum()
missing_language = df['Language'].isnull().sum()
print(f"   Missing 'Text' values: {missing_text}")
print(f"   Missing 'Language' values: {missing_language}")
if missing_text == 0 and missing_language == 0:
    print("   No missing values!")

# 8. Data Quality Score
print("\n8. DATA QUALITY SCORE:")
quality_score = 100
if total_duplicates > 0:
    quality_score -= 10
if missing_text > 0 or missing_language > 0:
    quality_score -= 20

print(f"   Quality Score: {quality_score}/100")
if quality_score >= 90:
    print("   EXCELLENT - Dataset is ready for next phase!")
elif quality_score >= 70:
    print("   GOOD - Minor issues to address")
else:
    print("   POOR - Significant issues need fixing")

# 9. Summary Table
print("\n9. FINAL SUMMARY:")
print("-" * 70)
print(f"{'Language':<15} {'Samples':<10} {'Percentage':<12} {'Status':<20}")
print("-" * 70)
for lang in sorted(df['Language'].unique()):
    count = len(df[df['Language'] == lang])
    percentage = (count / len(df)) * 100
    status = "Balanced" if 48 <= count <= 52 else "Check"
    print(f"{lang:<15} {count:<10} {percentage:<12.1f}% {status:<20}")
print("-" * 70)

# 10. Save validation report
print("\n10. SAVING VALIDATION REPORT:")
report_file = 'validation_report.txt'

with open(report_file, 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("PHASE 1: DATA COLLECTION - DATASET VALIDATION REPORT\n")
    f.write("=" * 70 + "\n\n")
    
    f.write(f"Total samples: {len(df)}\n")
    f.write(f"Total duplicates: {total_duplicates}\n")
    f.write(f"Missing values (Text): {missing_text}\n")
    f.write(f"Missing values (Language): {missing_language}\n")
    f.write(f"Data Quality Score: {quality_score}/100\n\n")
    
    f.write("Language Distribution:\n")
    for lang, count in language_counts.items():
        percentage = (count / len(df)) * 100
        f.write(f"  {lang}: {count} samples ({percentage:.1f}%)\n")

print(f"   Report saved as: {report_file}")

print("\n" + "=" * 70)
print("VALIDATION COMPLETE!")
print("=" * 70)