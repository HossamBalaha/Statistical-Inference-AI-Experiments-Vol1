# Import the numpy module for the variance-collapse check.
import numpy as np
# Import the scipy stats module for normality testing.
from scipy.stats import shapiro


# Define the function to validate parametric assumptions.
def ValidateParametricAssumptions(rawGroups):
  validationResults = {}  # Initialize the validation results dictionary.
  shapiroPValues = []  # A list to store the Shapiro-Wilk p-values.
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
    # Store the p-value in the list.
    shapiroPValues.append(pValue)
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


# Define the transformed PPO scores from Phase 4.
ppoTransformed = {
  "TransformedScores": [
    443.94137723, 505.50053614, 476.55452529, 526.40298579, 493.049195,
    464.26514493, 518.01967889, 484.78643705, 472.45022915, 534.81575152
  ]
}

# Define the transformed SAC scores from Phase 4.
sacTransformed = {
  "TransformedScores": [
    0.16190614, 0.16190614, 0.16190614, 0.16190614, 0.16190614,
    0.16190614, 0.16190614, 0.16190614, 0.16190614, 0.16190614
  ]
}

# Group the transformed scores for validation.
transformedGroups = {
  "PPO": ppoTransformed["TransformedScores"],
  "SAC": sacTransformed["TransformedScores"]
}

# Validate the parametric assumptions.
validationResultsPhase5 = ValidateParametricAssumptions(transformedGroups)

print("Case 2 - Phase 5: Post-Transformation Validation")
print(
  "- PPO Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase5["PPO_Shapiro_p"])
)
print(
  "- SAC Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase5["SAC_Shapiro_p"])
)
print(
  "- Degenerate Groups: {}"
  .format(", ".join(validationResultsPhase5["DegenerateGroups"]))
)
print(
  "- Ready for Welchs ANOVA: {}"
  .format(validationResultsPhase5["ReadyForWelchANOVA"])
)
