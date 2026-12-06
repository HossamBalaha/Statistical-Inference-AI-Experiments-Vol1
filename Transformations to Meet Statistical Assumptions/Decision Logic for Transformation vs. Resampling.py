def DecideTransformationVsResampling(
  skewness, kurtosis, sampleSize,
  outlierProp, isMultimodal,
  interpretabilityParamount
):
  decision = {} # Initialize the decision dictionary.
  # Store the diagnostic values in the dictionary.
  decision["Skewness"] = skewness
  decision["Kurtosis"] = kurtosis
  decision["SampleSize"] = sampleSize
  decision["OutlierProportion"] = outlierProp
  decision["IsMultimodal"] = isMultimodal
  decision["InterpretabilityParamount"] = interpretabilityParamount

  # Check condition: Interpretability is paramount.
  if (interpretabilityParamount):
    # Recommend reporting raw data for stakeholders.
    decision["Recommendation"] = (
      "Report Raw Data + Non-Parametric Tests"
    )
    decision["Rationale"] = (
      "Raw scale reporting preferred for stakeholders"
    )
  # Check condition: Multimodal distributions.
  elif (isMultimodal):
    # Recommend non-parametric tests for multimodal data.
    decision["Recommendation"] = (
      "Non-Parametric Tests (Mann-Whitney, Kruskal-Wallis)"
    )
    decision["Rationale"] = (
      "Unimodal transformations cannot resolve distinct modes"
    )
  # Check condition: Small sample size.
  elif (sampleSize < 20):
    # Recommend resampling for small samples.
    decision["Recommendation"] = "Resampling or Exact Tests"
    decision["Rationale"] = (
      "Small sample limits transformation reliability"
    )
  # Check condition: High outlier proportion.
  elif (outlierProp > 0.05):
    # Recommend robust methods for high outliers.
    decision["Recommendation"] = "Robust Methods (Trimmed Mean, Welch's t)"
    decision["Rationale"] = (
      "High outlier proportion resistant to transformation"
    )
  # Check condition: Severe skewness.
  elif (abs(skewness) > 2.0):
    # Recommend resampling for severe skewness.
    decision["Recommendation"] = "Resampling Methods (Bootstrap)"
    decision["Rationale"] = (
      "Severe skewness may over-distort with power transformations"
    )
  # Check condition: Moderate skewness.
  elif (abs(skewness) > 0.5):
    # Recommend transformation for moderate skewness.
    decision["Recommendation"] = "Apply Transformation (Log, Box-Cox)"
    decision["Rationale"] = (
      "Moderate skewness responsive to power transformations"
    )
  # Check condition: Approximate normality.
  else:
    # No transformation needed for normal data.
    decision["Recommendation"] = "No Transformation Needed"
    decision["Rationale"] = "Distribution approximately normal"

  # Return the populated decision dictionary.
  return decision


# Scenario 1: Small sample with severe skewness.
decisionResult1 = DecideTransformationVsResampling(
  skewness=2.4, kurtosis=6.5, sampleSize=15,
  outlierProp=0.02, isMultimodal=False,
  interpretabilityParamount=False
)
print("Scenario 1: Small Sample with Severe Skewness")
print("- Skewness:", decisionResult1["Skewness"])
print("- Sample Size:", decisionResult1["SampleSize"])
print("- Recommendation:", decisionResult1["Recommendation"])
print("- Rationale:", decisionResult1["Rationale"])

# Scenario 2: Moderate skewness with adequate sample size.
decisionResult2 = DecideTransformationVsResampling(
  skewness=0.8, kurtosis=3.0, sampleSize=50,
  outlierProp=0.01, isMultimodal=False,
  interpretabilityParamount=False
)
print("\nScenario 2: Moderate Skewness with Adequate Sample Size")
print("- Skewness:", decisionResult2["Skewness"])
print("- Sample Size:", decisionResult2["SampleSize"])
print("- Recommendation:", decisionResult2["Recommendation"])
print("- Rationale:", decisionResult2["Rationale"])

# Scenario 3: Multimodal distribution.
decisionResult3 = DecideTransformationVsResampling(
  skewness=0.1, kurtosis=2.0, sampleSize=100,
  outlierProp=0.01, isMultimodal=True,
  interpretabilityParamount=False
)
print("\nScenario 3: Multimodal Distribution")
print("- Is Multimodal:", decisionResult3["IsMultimodal"])
print("- Recommendation:", decisionResult3["Recommendation"])
print("- Rationale:", decisionResult3["Rationale"])
