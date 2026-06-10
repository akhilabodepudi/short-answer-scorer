import pandas as pd
from sentence_transformers import SentenceTransformer, util
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr, spearmanr

# Load the SBERT model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load your CSV file
df = pd.read_csv('answers.csv')

# Lists to store scores
y_true = []
y_pred = []

# Score each pair of answers
for _, row in df.iterrows():
    ref = row['reference_answer']
    stu = row['student_answer']
    true_score = row['human_score']
    
    # Embed and calculate similarity
    emb1 = model.encode(ref, convert_to_tensor=True)
    emb2 = model.encode(stu, convert_to_tensor=True)
    similarity = util.pytorch_cos_sim(emb1, emb2).item()
    pred_score = round(similarity * 10, 2)
    
    y_true.append(true_score)
    y_pred.append(pred_score)

# Evaluate
mse = mean_squared_error(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)
pearson_corr, _ = pearsonr(y_true, y_pred)
spearman_corr, _ = spearmanr(y_true, y_pred)

# Output
print("\n=== Evaluation Results ===")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Pearson Correlation: {pearson_corr:.2f}")
print(f"Spearman Correlation: {spearman_corr:.2f}")