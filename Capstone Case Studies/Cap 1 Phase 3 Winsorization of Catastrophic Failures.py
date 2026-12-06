# Import the numpy module.
import numpy as np
# Import the scipy stats module for Winsorization.
from scipy.stats import mstats


# Define the function to apply Winsorization.
def ApplyWinsorization(
    rawScores, lowerPercentile=0.10, upperPercentile=0.90
):
  preprocessingResults = {}  # Initialize the results' dictionary.
  # Apply the Winsorization using scipy's mstats.
  winsorizedScores = mstats.winsorize(
    rawScores,
    limits=[lowerPercentile, 1 - upperPercentile]
  )
  # Store the original minimum value.
  preprocessingResults["OriginalMin"] = np.min(rawScores)
  # Store the Winsorized minimum value.
  preprocessingResults["WinsorizedMin"] = np.min(winsorizedScores)
  # Store the Winsorized scores.
  preprocessingResults["WinsorizedScores"] = np.array(winsorizedScores)
  return preprocessingResults  # Return the results' dictionary.


# Define explicit raw scores from Table 6.1.
resnetScores = np.array(
  [0.72, 0.74, 0.71, 0.73, 0.75, 0.72, 0.74, 0.05, 0.02, 0.08]
)

# Apply Winsorization to the ResNet-50 scores to handle the
# catastrophic failures. Cap the lower 30% (three failed trials)
# and leave the upper tail untouched.
resnetPreprocessed = ApplyWinsorization(
  resnetScores,
  lowerPercentile=0.30,
  upperPercentile=1.0
)
# Print the preprocessing results.
print("Case 1 - Phase 3: Winsorization of ResNet-50 Failures")
print(
  "- Original Minimum Score: {:.4f}"
  .format(resnetPreprocessed["OriginalMin"])
)
print(
  "- Winsorized Minimum Score: {:.4f}"
  .format(resnetPreprocessed["WinsorizedMin"])
)
print(
  "- Winsorized Scores: {}"
  .format(resnetPreprocessed["WinsorizedScores"])
)
