// Package environment provides dynamic environment complexity assessment,
// detection parameter adaptation, and real-time occlusion detection.
package environment

import (
	"math"

	"github.com/fall-detection/lightweight-temporal-system/internal/models"
)

// DynamicEnvironmentAdaptation assesses environment complexity and adapts
// detection parameters accordingly. Considers light intensity, uniformity,
// motion sparsity, and occlusion area ratio.
func DynamicEnvironmentAdaptation(
	lightIntensity, lightUniformity, motionSparsity, occlusionAreaRatio float32,
	currentParams map[string]float32,
) map[string]float32 {
	if currentParams == nil {
		currentParams = models.DefaultConfig()
	}

	// Compute environment complexity index
	// Light contribution: worse lighting = higher complexity
	lightContribution := float32(0.0)
	if lightIntensity < 20.0 {
		lightContribution = (20.0 - lightIntensity) / 20.0 * 0.4
	}

	// Uniformity contribution: less uniform = higher complexity
	uniformityContribution := (1.0 - lightUniformity) * 0.2

	// Occlusion contribution
	occlusionContribution := occlusionAreaRatio * 0.3

	// Motion sparsity contribution
	motionContribution := (1.0 - motionSparsity) * 0.1

	complexity := lightContribution + uniformityContribution + occlusionContribution + motionContribution
	complexity = float32(math.Max(0.0, math.Min(1.0, float64(complexity))))

	// Adapt parameters based on complexity
	adjustedParams := make(map[string]float32)
	for k, v := range currentParams {
		adjustedParams[k] = v
	}

	// 1. Adjust temporal window length
	baseWindow := currentParams["window_length"]
	adjustedWindow := baseWindow * (1.0 + complexity*0.5)
	adjustedParams["window_length"] = float32(math.Min(90.0, math.Max(30.0, float64(adjustedWindow))))

	// 2. Adjust enhancement strength
	baseStrength := currentParams["enhance_strength"]
	if lightIntensity < 30.0 {
		adjustedStrength := baseStrength * (1.0 + (30.0-lightIntensity)/30.0*0.8)
		adjustedParams["enhance_strength"] = float32(math.Min(2.5, math.Max(1.0, float64(adjustedStrength))))
	}

	// 3. Adjust fall detection confidence threshold
	baseThreshold := currentParams["confidence_threshold"]
	adjustedThreshold := baseThreshold * (1.0 + complexity*0.15)
	adjustedParams["confidence_threshold"] = float32(math.Min(0.85, math.Max(0.55, float64(adjustedThreshold))))

	// 4. Adjust keypoint tolerance
	baseTolerance := currentParams["keypoint_tolerance"]
	adjustedTolerance := baseTolerance * (1.0 - complexity*0.3)
	adjustedParams["keypoint_tolerance"] = float32(math.Max(0.1, math.Min(0.5, float64(adjustedTolerance))))

	// Attach complexity metrics
	adjustedParams["env_complexity"] = complexity
	adjustedParams["light_level"] = lightIntensity

	return adjustedParams
}

// SystemParameterDynamicOptimization dynamically optimizes system parameters
// based on running conditions: luminance, occlusion ratio, and motion blur.
func SystemParameterDynamicOptimization(
	avgLuminance float64,
	staticOcclusionRatio float64,
	motionBlurMetric float64,
	currentWindowSize int,
	currentConfidenceThreshold float64,
) (int, float64, string) {
	// Optimize window size
	recommendedWindowSize := currentWindowSize

	if motionBlurMetric > 0.7 || avgLuminance < 0.1 {
		recommendedWindowSize = int(float64(currentWindowSize) * 1.5)
		if recommendedWindowSize > 60 {
			recommendedWindowSize = 60
		}
	} else if motionBlurMetric > 0.4 && motionBlurMetric <= 0.7 {
		recommendedWindowSize = int(float64(currentWindowSize) * 1.2)
		if recommendedWindowSize > 45 {
			recommendedWindowSize = 45
		}
	} else if avgLuminance >= 0.1 && avgLuminance < 0.3 {
		recommendedWindowSize = int(float64(currentWindowSize) * 1.3)
	} else {
		recommendedWindowSize = 30
	}

	// Optimize confidence threshold
	recommendedConfidenceThreshold := currentConfidenceThreshold

	if staticOcclusionRatio > 0.4 {
		recommendedConfidenceThreshold = currentConfidenceThreshold * 0.75
		if recommendedConfidenceThreshold < 0.3 {
			recommendedConfidenceThreshold = 0.3
		}
	} else if staticOcclusionRatio > 0.2 && staticOcclusionRatio <= 0.4 {
		recommendedConfidenceThreshold = currentConfidenceThreshold * 0.9
	} else if staticOcclusionRatio <= 0.2 && motionBlurMetric < 0.3 {
		recommendedConfidenceThreshold = 0.65
	} else {
		recommendedConfidenceThreshold = 0.5
	}

	// Determine preprocessing strength
	var preprocessingStrength string
	switch {
	case avgLuminance < 0.08:
		preprocessingStrength = "high"
	case avgLuminance >= 0.08 && avgLuminance < 0.25:
		preprocessingStrength = "medium"
	case avgLuminance >= 0.25 && avgLuminance < 0.5:
		preprocessingStrength = "low"
	default:
		preprocessingStrength = "off"
	}

	return recommendedWindowSize, recommendedConfidenceThreshold, preprocessingStrength
}

// RealTimeOcclusionDetectionAndUpdate performs real-time static occlusion detection
// using background subtraction over frame sequences, and updates the occlusion mask.
func RealTimeOcclusionDetectionAndUpdate(
	frameSequence [][][]float64,
	initialFrames int,
	updateInterval int,
	currentOcclusionMask [][]bool,
	frameIndex int,
) [][]bool {
	if frameSequence == nil || len(frameSequence) == 0 {
		return currentOcclusionMask
	}

	height := len(frameSequence[0])
	width := len(frameSequence[0][0])

	if currentOcclusionMask == nil {
		currentOcclusionMask = make([][]bool, height)
		for i := range currentOcclusionMask {
			currentOcclusionMask[i] = make([]bool, width)
		}
	}

	// Only update at specified interval (after initial frames)
	if frameIndex%updateInterval != 0 && frameIndex > initialFrames {
		return currentOcclusionMask
	}

	// Build background model from initial frames
	numFramesForBackground := initialFrames
	if len(frameSequence) < numFramesForBackground {
		numFramesForBackground = len(frameSequence)
	}

	backgroundModel := make([][]float64, height)
	backgroundVariance := make([][]float64, height)

	for i := range backgroundModel {
		backgroundModel[i] = make([]float64, width)
		backgroundVariance[i] = make([]float64, width)
		for j := range backgroundModel[i] {
			// Mean
			sum := 0.0
			for f := 0; f < numFramesForBackground; f++ {
				sum += frameSequence[f][i][j]
			}
			backgroundModel[i][j] = sum / float64(numFramesForBackground)

			// Variance
			varSum := 0.0
			for f := 0; f < numFramesForBackground; f++ {
				diff := frameSequence[f][i][j] - backgroundModel[i][j]
				varSum += diff * diff
			}
			backgroundVariance[i][j] = varSum / float64(numFramesForBackground)
			if backgroundVariance[i][j] < 0.001 {
				backgroundVariance[i][j] = 0.001
			}
		}
	}

	// Foreground accumulation over analysis window
	foregroundAccumulator := make([][]int, height)
	for i := range foregroundAccumulator {
		foregroundAccumulator[i] = make([]int, width)
	}

	analysisStartFrame := initialFrames
	if analysisStartFrame < 0 {
		analysisStartFrame = 0
	}
	analysisEndFrame := len(frameSequence)
	if analysisEndFrame > analysisStartFrame+300 {
		analysisEndFrame = analysisStartFrame + 300
	}

	for f := analysisStartFrame; f < analysisEndFrame; f++ {
		frame := frameSequence[f]
		for i := 0; i < height; i++ {
			for j := 0; j < width; j++ {
				diff := math.Abs(frame[i][j] - backgroundModel[i][j])
				if diff > 2.5*math.Sqrt(backgroundVariance[i][j]) {
					foregroundAccumulator[i][j]++
				}
			}
		}
	}

	framesAnalyzed := analysisEndFrame - analysisStartFrame
	if framesAnalyzed < 1 {
		return currentOcclusionMask
	}

	// Occupancy-based occlusion detection
	occupancyThreshold := 0.95
	for i := 0; i < height; i++ {
		for j := 0; j < width; j++ {
			occupancyRatio := float64(foregroundAccumulator[i][j]) / float64(framesAnalyzed)
			if occupancyRatio > occupancyThreshold {
				currentOcclusionMask[i][j] = true
			} else if occupancyRatio < 0.1 {
				currentOcclusionMask[i][j] = false
			}
		}
	}

	// Morphological smoothing with 3x3 median-style filter
	kernelSize := 3
	halfKernel := kernelSize / 2
	smoothedMask := make([][]bool, height)

	for i := range smoothedMask {
		smoothedMask[i] = make([]bool, width)
		for j := range smoothedMask[i] {
			countTrue := 0
			for ki := -halfKernel; ki <= halfKernel; ki++ {
				for kj := -halfKernel; kj <= halfKernel; kj++ {
					ni, nj := i+ki, j+kj
					if ni >= 0 && ni < height && nj >= 0 && nj < width {
						if currentOcclusionMask[ni][nj] {
							countTrue++
						}
					}
				}
			}
			if countTrue >= 5 {
				smoothedMask[i][j] = true
			} else if countTrue <= 3 {
				smoothedMask[i][j] = false
			} else {
				smoothedMask[i][j] = currentOcclusionMask[i][j]
			}
		}
	}

	return smoothedMask
}
