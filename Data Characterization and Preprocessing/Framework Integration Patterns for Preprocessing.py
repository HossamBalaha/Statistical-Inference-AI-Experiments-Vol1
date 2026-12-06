import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from OutlierDetectionHelper import OutlierDetectionHelper


class ScikitPreprocessingWrapper(BaseEstimator, TransformerMixin):
  """
  Wrap outlier detection and transformation for scikit-learn pipelines.
  """

  def __init__(self, detectionMethod="modifiedZ", threshold=3.5):
    # Store hyperparameters for pipeline cloning.
    self.detectionMethod = detectionMethod
    self.threshold = threshold
    self.helper_ = OutlierDetectionHelper()

  def fit(self, x, y=None):
    # Store training data statistics for consistent transformation.
    self.trainMean_ = np.mean(x)
    self.trainStd_ = np.std(x, ddof=1)
    return self

  def transform(self, x):
    # Apply preprocessing using training statistics to prevent leakage.
    x = np.asarray(x)
    standardizedX = (x - self.trainMean_) / self.trainStd_
    # Flag outliers based on training thresholds.
    outlierFlags = np.zeros_like(x, dtype=bool)
    if (self.detectionMethod == "z"):
      outlierFlags = np.abs(standardizedX) > self.threshold
    elif (self.detectionMethod == "modifiedZ"):
      madValue = np.median(np.abs(standardizedX))
      modifiedZ = (
        0.6745 * standardizedX / madValue
        if (madValue > 0) else 0
      )
      outlierFlags = np.abs(modifiedZ) > self.threshold
    # Replace outliers with training median.
    processedX = x.copy()
    processedX[outlierFlags] = np.median(x)
    return processedX


class PytorchTrainingCallback(object):
  """PyTorch callback for real-time metric preprocessing and logging."""

  def __init__(self, logInterval=1, detectionMethod="iqr"):
    # Store callback configuration.
    self.logInterval = logInterval
    self.detectionMethod = detectionMethod
    self.helper_ = OutlierDetectionHelper()
    self.history_ = []

  def onEpochEnd(self, epoch, metrics):
    # Process metrics after each epoch.
    if (epoch % self.logInterval == 0):
      self.history_.append(metrics)
      # Detect outliers in recent metric window.
      recentMetrics = np.array(
        [h["accuracy"] for h in self.history_[-5:]]
      )
      if (len(recentMetrics) >= 3):
        outlierResult = self.helper_.IQRMethod(recentMetrics)
        metrics["outlierDetected"] = len(outlierResult["Outliers"]) > 0
    # Return updated metrics dictionary.
    return metrics


# Example usage with scikit-learn pipeline.
# Create pipeline with preprocessing wrapper.
preprocessingPipeline = Pipeline([
  ("preprocess", ScikitPreprocessingWrapper(
    detectionMethod="modifiedZ", threshold=3.5)),
  ("classifier", LogisticRegression())
])
# Fit pipeline to example data.
exampleFeatures = np.array([[0.82], [0.85], [0.81], [0.84], [0.83]])
exampleLabels = np.array([1, 1, 0, 1, 0])
preprocessingPipeline.fit(exampleFeatures, exampleLabels)
print("Scikit-learn Pipeline Integration: Complete")

# Example usage with PyTorch callback.
pytorchCallback = PytorchTrainingCallback(logInterval=1)
epochMetrics = {"accuracy": 0.82, "loss": 0.45}
updatedMetrics = pytorchCallback.onEpochEnd(0, epochMetrics)
print("PyTorch Callback Integration: {}".format(updatedMetrics))
