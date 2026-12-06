def DetectOutliersWithLOF(data, nNeighbors=20, contamination=0.1):
  # Import the required module.
  from sklearn.neighbors import LocalOutlierFactor
  import numpy as np
  # Convert data to numpy array and ensure 2D.
  X = np.asarray(data)
  if (X.ndim == 1):
    X = X.reshape(-1, 1)
  # Fit LOF model.
  lof = LocalOutlierFactor(
    n_neighbors=nNeighbors,
    contamination=contamination,
    novelty=False
  )
  # Predict outlier labels (-1 for outlier, 1 for inlier).
  labels = lof.fit_predict(X)
  # Extract LOF scores (negative; more negative = more anomalous).
  lofScores = -lof.negative_outlier_factor_
  # Identify outliers.
  outlierMask = labels == -1
  outlierIndices = np.where(outlierMask)[0]
  # Return results.
  return {
    "LOFScores"     : lofScores.tolist(),
    "OutlierLabels" : labels.tolist(),
    "OutlierIndices": outlierIndices.tolist(),
    "OutlierCount"  : int(np.sum(outlierMask)),
    "Contamination" : contamination,
    "nNeighbors"    : nNeighbors
  }


# Example: multivariate accuracy + loss data.
multivariateData = [
  [0.82, 0.18], [0.85, 0.15], [0.81, 0.19], [0.84, 0.16],
  [0.83, 0.17], [0.79, 0.21], [0.86, 0.14], [0.80, 0.20],
  [0.82, 0.18], [0.50, 0.50]  # Outlier: low accuracy, high loss.
]

# Run LOF detection.
lofResult = DetectOutliersWithLOF(
  multivariateData, nNeighbors=5, contamination=0.1
)

# Print results.
print("LOF Outlier Detection Results:")
print("- Outlier Count:", lofResult["OutlierCount"])
print("- Outlier Indices:", lofResult["OutlierIndices"])
print("- LOF Scores (higher = more anomalous):")
for i, score in enumerate(lofResult["LOFScores"]):
  marker = " <-- OUTLIER" if (i in lofResult["OutlierIndices"]) else ""
  print(f"  {i}: {score:.4f}{marker}")
