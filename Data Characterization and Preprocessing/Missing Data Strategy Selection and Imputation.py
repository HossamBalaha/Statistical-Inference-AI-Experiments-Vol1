import numpy as np


def HandleMissingDataManually(
  observations, strategy="exclude", method="median"
):
  # Convert to numpy array.
  data = np.asarray(observations)
  # Identify missing values (NaN).
  missingMask = np.isnan(data)
  missingCount = np.sum(missingMask)
  totalCount = len(data)
  missingProportion = (
    missingCount / totalCount
    if (totalCount > 0) else 0.0
  )
  # Initialize results dictionary.
  results = {}
  results["MissingCount"] = missingCount
  results["MissingProportion"] = missingProportion
  results["Strategy"] = strategy
  # Apply strategy based on selection.
  if (strategy == "exclude"):
    processedData = data[~missingMask]
    results["ProcessedData"] = processedData
    results["FinalCount"] = len(processedData)
  elif (strategy == "impute"):
    if (method == "median"):
      fillValue = np.nanmedian(data)
    elif (method == "mean"):
      fillValue = np.nanmean(data)
    elif (method == "knn"):
      # Apply simple KNN imputation (k=3) for demonstration.
      from sklearn.impute import KNNImputer
      imputer = KNNImputer(n_neighbors=3)
      processedData = imputer.fit_transform(data.reshape(-1, 1)).flatten()
      results["ProcessedData"] = processedData
      results["FinalCount"] = len(processedData)
      results["ImputedValue"] = "KNN Imputation Applied"
      return results
    else:
      raise ValueError(
        "Imputation method must be median, mean, or knn."
      )
    # Create copy and fill missing values.
    processedData = data.copy()
    processedData[missingMask] = fillValue
    results["ProcessedData"] = processedData
    results["FinalCount"] = totalCount
    results["ImputedValue"] = fillValue
  else:
    raise ValueError("Strategy must be exclude or impute.")
  # Return results.
  return results


# Define example trial results with missing values (NaN).
trialResults = [
  0.82, 0.85, np.nan, 0.81, 0.84,
  np.nan, 0.79, 0.86, 0.80, 0.82
]

# Apply exclusion strategy.
excludeResult = HandleMissingDataManually(
  trialResults, strategy="exclude"
)
print("Exclusion Strategy (Exclude Missing Values):")
print("- Missing Proportion: {:.2f}%".format(
  excludeResult["MissingProportion"] * 100))
print("- Final Count: {}".format(excludeResult["FinalCount"]))

# Apply the available imputation strategies.
for method in ["mean", "median", "knn"]:
  imputeResult = HandleMissingDataManually(
    trialResults, strategy="impute", method=method
  )
  print("\n{} Imputation Strategy:".format(method.capitalize()))
  if (method in ["mean", "median"]):
    print("- Imputed Value:", round(imputeResult["ImputedValue"], 4))
  else:
    print("- Imputed Value: {}".format(imputeResult["ImputedValue"]))
  print("- Processed Data: {}".format([
    round(x, 4) for x in imputeResult["ProcessedData"]
  ]))
