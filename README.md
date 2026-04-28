# Language Identification System for Multilingual Text

## Project Overview

This project aims to build an NLP application that can **automatically detect the language** of a given text written in:
- **Swahili**
- **English**
- **Sheng** (Kenyan slang)
- **Kikuyu** (Kenyan local language)
- **French** (for diversity)
- **Portuguese** (for diversity)

This project addresses the challenge of **processing multilingual and low-resource language data** in real-world applications such as social media monitoring, chatbots, and digital assistants.

---

## Phase 1: Data Collection

### Objective
Collect balanced training data for language identification across 6 languages with emphasis on Kenyan languages (Swahili, Sheng, Kikuyu).

### Data Sources

The dataset was collected from multiple sources to ensure diversity and authenticity:

1. **Social Media Posts** - Twitter/X, Facebook, WhatsApp
2. **Online Articles** - News websites, blogs
3. **SMS/Text Samples** - Real conversation snippets
4. **Transcribed Speech** - Audio transcriptions
5. **Public Datasets** - Language databases and corpora

### Languages Included

| Language | Code | Type | Number of Samples |
|----------|------|------|-------------------|
| English | en | Major Language | 50 |
| Swahili | sw | East African | 50 |
| Sheng | sheng | Kenyan Slang | 50 |
| Kikuyu | ki | Kenyan Local | 49 |
| French | fr | European | 50 |
| Portuguese | pt | European/Brazilian | 51 |
| **TOTAL** | - | - | **300** |

### Dataset Characteristics

- **Total Samples:** 300
- **Format:** CSV (Comma-Separated Values)
- **Columns:** Text, Language
- **Encoding:** UTF-8
- **Text Type:** Short sentences (1-2 sentences as per requirements)
- **Average Text Length:** 18.5 characters, 3.4 words
- **Special Characters:** 98 samples (32.7%) with accents and diacritics

### Data Balance

The dataset is **well-balanced** across all languages:
- Minimum: 49 samples (Kikuyu)
- Maximum: 51 samples (Portuguese)
- Standard Deviation: ~0.7 (excellent balance)

All languages fall within the 48-52 sample range, ensuring equal representation for training.

---

## Dataset Structure

### File Format



### Column Descriptions

| Column | Type | Description |
|--------|------|-------------|
| Text | String | The actual text sample in the language |
| Language | String | The language label (English, Swahili, Sheng, Kikuyu, French, Portuguese) |

---

## Data Collection Methodology

### Requirements Met

✅ **Balanced dataset per language** - Each language has approximately 50 samples
✅ **Short text samples** - 1-2 sentences (average 3.4 words)
✅ **Diverse sources** - Social media, articles, SMS, transcriptions, public datasets
✅ **UTF-8 encoding** - All special characters preserved
✅ **No duplicates** - 0 duplicate entries
✅ **No missing values** - 100% complete data

### Quality Assurance

1. **Duplicate Removal** - Checked and verified 0 duplicates
2. **Missing Value Check** - 0 missing values in Text or Language columns
3. **Encoding Validation** - UTF-8-sig encoding ensures special characters (é, ã, ĩ, etc.) are preserved
4. **Language Verification** - Manual review of sample examples per language
5. **Balance Verification** - All languages within acceptable range (48-52 samples)

### Data Quality Score: 100/100 ✅

**Status:** EXCELLENT - Dataset is ready for next phase!

---

## Example Texts from Each Language

### English Examples
- "I am going to school today"
- "How are you doing?"
- "Good morning"
- "What time is the meeting?"

### Swahili Examples
- "Habari, unajambia?" (Hello, how are you?)
- "Nindakupenda sana" (I love you very much)
- "Jambo rafiki" (Hello friend)
- "Asante kwa msaada" (Thank you for help)

### Sheng Examples (Kenyan Slang)
- "Habari njo? Niko sawa tu" (What's up? I'm fine)
- "Manze wa sisi watajua!" (Guys, we'll know!)
- "Dem yako ni nzuri sana" (Your girl is very nice)
- "Pesa iko chache leo" (Money is scarce today)

### Kikuyu Examples (Kenyan Local Language)
- "Wĩ mwega, wĩ nĩ atĩa?" (Hello, how are you?)
- "Ndĩmwendete mũno" (I love you very much)
- "Wĩ kwa kwa" (Hello friend)
- "Nĩ mũndũ mwega" (You are a good person)

### French Examples
- "Bonjour, comment allez-vous?" (Hello, how are you?)
- "Je suis très heureux de vous rencontrer" (I'm very happy to meet you)
- "Merci beaucoup pour votre aide" (Thank you very much for your help)
- "À bientôt, au revoir" (See you soon, goodbye)

### Portuguese Examples
- "Olá, como você está?" (Hello, how are you?)
- "Bom dia, tenha um ótimo dia" (Good morning, have a great day)
- "Muito obrigado" (Thank you very much)
- "Até logo" (See you later)

---

## Challenges and Considerations

### Language Similarities
- **English and French:** Share vocabulary (Romance language influence)
- **Swahili and Sheng:** Sheng is based on Swahili with English/Kikuyu influences
- **Kikuyu and Swahili:** Both East African languages with similar word structures

### Text Characteristics
- **Short texts:** Average 3.4 words make classification challenging
- **Code-mixing:** Sheng mixes Swahili, English, and Kikuyu
- **Slang and colloquialisms:** Sheng uses informal language
- **Diacritics:** Kikuyu uses special characters (Wĩ, ĩ, ũ, ũ)

### Solutions Applied
1. Character n-grams will help identify language patterns
2. Diverse feature extraction techniques will be tested
3. Multiple classification algorithms will be compared

---

## Files Generated

- `language_dataset_phase1.csv` - Main dataset (300 samples)
- `validation_report.txt` - Data validation results
- `README.md` - This documentation file

---

## Next Steps

### Phase 2: Data Labelling
- Verify each text is correctly labeled
- Manual review of sample examples
- Document any edge cases

### Phase 3: Data Preprocessing
- Lowercasing
- Removing punctuation
- Tokenization
- Removing extra spaces
- Handling slang (for Sheng)

### Phase 4: Feature Extraction
- Bag of Words (BoW)
- Character n-grams
- TF-IDF
- Word embeddings

### Phase 5: Model Training
Train at least 2 models:
- Naïve Bayes
- Logistic Regression
- Support Vector Machine (SVM)
- Decision Tree

### Phase 6: Model Evaluation
- Accuracy, Precision, Recall, F1-score
- Confusion matrix
- Model comparison

### Phase 7: Deployment
- Python + Flask interface
- Simple GUI (Tkinter/Streamlit)
- Online deployment (optional)

---

## Tools and Libraries

- **Python 3.x**
- **Pandas** - Data manipulation
- **NumPy** - Numerical operations
- **Scikit-learn** - Machine learning
- **NLTK/Spacy** - NLP preprocessing
- **Matplotlib/Seaborn** - Data visualization
- **Flask/Streamlit** - Web deployment (Phase 7)

---

## Expected Learning Outcomes

By completing this project, you will be able to:

1. ✅ Collect and prepare text data for an NLP task
2. ✅ Convert text into machine learning features
3. ✅ Train and evaluate classification models
4. ✅ Deploy a simple NLP application

---

## Author

**Course:** CSC423 - Special Topics (NLP Term Project)
**Instructor:** [Professor Name]
**Student:** Wilza Jonas
**Date:** March 2026

---

## License

This dataset is created for educational purposes as part of the CSC423 course.

---

## References

- Swahili corpus sources
- Sheng language documentation
- Kikuyu language resources
- Multilingual NLP best practices

---

