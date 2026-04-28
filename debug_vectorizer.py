import joblib

text = "I will review the notes again before the test"

vec_path = r"extracted_features\bow_vectorizer.pkl"
vec = joblib.load(vec_path)

X = vec.transform([text.lower()])

print("Vectorizer file:", vec_path)
print("Vectorizer type:", type(vec).__name__)
print("X shape:", X.shape)
print("Non-zero features (nnz):", X.nnz)

if X.nnz == 0:
    print("WARNING: text produced ZERO features -> model will guess.")
else:
    inv = {v: k for k, v in vec.vocabulary_.items()}
    idx = X.nonzero()[1]
    tokens = [inv[i] for i in idx[:30]]
    print("Matched tokens (first 30):", tokens)