import joblib, pandas as pd
# Classifier quick test
clf = joblib.load("clf_model.pkl")
df = pd.read_csv("merged_training.csv")
x = df[clf["features"]].iloc[[0]]
print("Classifier:", int(clf["model"].predict(x)[0]))

# Dosage quick test
dos = joblib.load("dosage_model.pkl")
mat = dos["materials"][0] if dos["materials"] else "alum"
sample = pd.DataFrame([[0]*len(dos["features"])], columns=dos["features"])
print(f"Dosage ({mat}):", float(dos['models'][mat].predict(sample)[0]), "mg/L")
