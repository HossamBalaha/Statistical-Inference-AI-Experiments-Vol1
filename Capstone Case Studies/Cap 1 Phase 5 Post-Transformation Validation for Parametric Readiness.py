# Import the numpy module for the variance-collapse check.
import numpy as np
# Import the scipy stats module for normality testing.
from scipy.stats import shapiro


# Define the function to validate parametric assumptions.
def ValidateParametricAssumptions(rawGroups):
  validationResults = {}  # Initialize the results' dictionary.
  # Initialize a list to store the Shapiro-Wilk p-values.
  shapiroPValues = []
  # Initialize a list to store groups whose variance collapsed.
  degenerateGroups = []
  # Iterate through each raw group to test normality.
  for groupName, scores in rawGroups.items():
    # Flag the group when its transformed spread is numerically zero.
    if (np.ptp(scores) < 1e-12):
      # Record the degenerate group name for the audit trail.
      degenerateGroups.append(groupName)
    # Compute the Shapiro-Wilk test statistic and p-value.
    stat, pValue = shapiro(scores)
    shapiroPValues.append(pValue)  # Store the p-value in the list.
    # Store the individual Shapiro-Wilk p-value.
    validationResults[f"{groupName}_Shapiro_p"] = pValue
  # Store the degenerate group names.
  validationResults["DegenerateGroups"] = degenerateGroups
  # Require non-significant normality tests and no degenerate group.
  normalityMet = all((p > 0.05) for p in shapiroPValues) and (
      len(degenerateGroups) == 0
  )
  # Store the overall readiness flag for Welch's ANOVA.
  validationResults["ReadyForWelchANOVA"] = normalityMet
  return validationResults  # Return the results' dictionary.


# Results are the four-decimal display values reported by Phase 4.
baselineTransformed = {
  "TransformedScores": [
    0.0403910734, 0.0403923862, 0.0403894975, 0.0403934812, 0.0403910734,
    0.0403943958, 0.0403923862, 0.0403951605, 0.0403967881, 0.0403974851
  ]
}
resnetTransformed = {
  "TransformedScores": [
    0.0179317838, 0.0179317838, 0.0179317838, 0.0179317838, 0.0179317838,
    0.0179317838, 0.0179317838, 0.0179317838, 0.0179317838, 0.0179317838
  ]
}
vitTransformed = {
  "TransformedScores": [
    0.736065373, 0.7536009929, 0.7448386317, 0.7623525303, 0.7448386317,
    0.7536009929, 0.736065373, 0.7623525303, 0.7448386317, 0.7536009929
  ]
}

# Group the transformed scores for validation.
transformedGroups = {
  "Baseline": baselineTransformed["TransformedScores"],
  "ResNet"  : resnetTransformed["TransformedScores"],
  "ViT"     : vitTransformed["TransformedScores"]
}
# Validate the parametric assumptions.
validationResultsPhase5 = ValidateParametricAssumptions(
  transformedGroups
)
# Print the validation results.
print("Case 1 - Phase 5: Post-Transformation Validation")
print(
  "- Baseline Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase5["Baseline_Shapiro_p"])
)
print(
  "- ResNet Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase5["ResNet_Shapiro_p"])
)
print(
  "- ViT Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase5["ViT_Shapiro_p"])
)
print(
  "- Degenerate Groups: {}"
  .format(", ".join(validationResultsPhase5["DegenerateGroups"]))
)
print(
  "- Ready for Welchs ANOVA: {}"
  .format(validationResultsPhase5["ReadyForWelchANOVA"])
)
