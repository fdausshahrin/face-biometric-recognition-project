import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
data = pd.read_csv("data.csv")

# Display dataset
print("Face Biometric Recognition Dataset")
print(data)

# Add recognition status
data["RecognitionStatus"] = (
    data["ActualIdentity"] == data["PredictedIdentity"]
)

# Calculate accuracy
accuracy = accuracy_score(
    data["ActualIdentity"],
    data["PredictedIdentity"]
)

print("\nRecognition Accuracy:")
print(round(accuracy * 100, 2), "%")

# Display results
print("\nRecognition Result:")
print(
    data[
        [
            "SampleID",
            "ActualIdentity",
            "PredictedIdentity",
            "SimilarityScore",
            "RecognitionStatus"
        ]
    ]
)

# Confusion matrix
print("\nConfusion Matrix:")
print(
    confusion_matrix(
        data["ActualIdentity"],
        data["PredictedIdentity"]
    )
)

# Classification report
print("\nClassification Report:")
print(
    classification_report(
        data["ActualIdentity"],
        data["PredictedIdentity"]
    )
)

# Average similarity score
average_score = data["SimilarityScore"].mean()

print("\nAverage Similarity Score:")
print(round(average_score, 2))

# Interpretation
if accuracy >= 0.90:
    interpretation = "The face biometric recognition system has high accuracy."
elif accuracy >= 0.70:
    interpretation = "The face biometric recognition system has moderate accuracy."
else:
    interpretation = "The face biometric recognition system has low accuracy."

print("\nInterpretation:")
print(interpretation)

# Save result file
data.to_csv(
    "recognition_result.csv",
    index=False
)

# Create chart
plt.bar(
    data["SampleID"],
    data["SimilarityScore"]
)

plt.title("Face Recognition Similarity Score")
plt.xlabel("Sample ID")
plt.ylabel("Similarity Score")
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "similarity_score_chart.png"
)

plt.show()