# Import the numpy module.
import numpy as np
# Import the scipy stats module for Winsorization.
from scipy.stats import mstats


# Define the function to apply Winsorization.
def ApplyWinsorization(rawScores, lowerLimit=0.10, upperLimit=0.20):
  preprocessingResults = {}  # Initialize the results' dictionary.
  # Apply the Winsorization using scipy's mstats.
  winsorizedScores = mstats.winsorize(
    rawScores,
    limits=[lowerLimit, upperLimit]
  )
  # Store the original maximum value.
  preprocessingResults["OriginalMax"] = np.max(rawScores)
  # Store the Winsorized maximum value.
  preprocessingResults["WinsorizedMax"] = np.max(winsorizedScores)
  # Store the Winsorized scores.
  preprocessingResults["WinsorizedScores"] = np.array(winsorizedScores)
  return preprocessingResults  # Return the results' dictionary.


# Define explicit raw perplexity scores from Table 6.3.
prexPpl = np.array([22, 25, 24, 26, 23, 25, 24, 27, 15000.0, 22000.0])

# Apply Winsorization to the perplexity scores to handle degenerate loops.
prexPreprocessed = ApplyWinsorization(
  prexPpl, lowerLimit=0.10, upperLimit=0.20
)

# Print the preprocessing results header.
print("Case 3 - Phase 3: Winsorization of LLM Degenerate Loops")
print(
  "- LLM Original Maximum: {:.2f}"
  .format(prexPreprocessed["OriginalMax"])
)
print(
  "- LLM Winsorized Maximum: {:.2f}"
  .format(prexPreprocessed["WinsorizedMax"])
)
print(
  "- LLM Winsorized Scores: {}"
  .format(prexPreprocessed["WinsorizedScores"])
)
