// Package feature provides sliding window temporal feature extraction
// and intelligent training data preparation utilities.
package feature

import (
	"math"

	"github.com/fall-detection/lightweight-temporal-system/internal/models"
)

// SlidingWindowTemporalFeatureExtractor extracts 15-dimensional temporal features
// from a sliding window of keypoint sequences. Features include body axis angle changes,
// center-of-mass height dynamics, head/hip velocities, support polygon area, and
// body expansion metrics.
func SlidingWindowTemporalFeatureExtractor(
	keypointSequence [][]float64,
	confidenceSequence [][]float64,
	windowSize int,
) []float64 {
	numFrames := len(keypointSequence)
	if numFrames < windowSize {
		return nil
	}

	features := make([]float64, 15)

	startFrame := numFrames - windowSize

	// Extract window data
	windowKeypoints := make([][]float64, windowSize)
	windowConfidences := make([][]float64, windowSize)
	for i := 0; i < windowSize; i++ {
		windowKeypoints[i] = keypointSequence[startFrame+i]
		windowConfidences[i] = confidenceSequence[startFrame+i]
	}

	numKeypoints := len(windowKeypoints[0]) / 2

	// Normalize keypoints relative to pelvis position
	normalizedSequence := make([][]float64, windowSize)
	for t := 0; t < windowSize; t++ {
		normalizedSequence[t] = make([]float64, numKeypoints*2)

		// Find pelvis position
		pelvisX, pelvisY := 0.0, 0.0
		pelvisCount := 0
		pelvisIdx := 8

		if pelvisIdx < numKeypoints && windowConfidences[t][pelvisIdx] > 0.5 {
			pelvisX = windowKeypoints[t][pelvisIdx*2]
			pelvisY = windowKeypoints[t][pelvisIdx*2+1]
			pelvisCount = 1
		}

		if pelvisCount == 0 {
			// Fallback to hip center
			hipLeftIdx := 9
			hipRightIdx := 12
			if hipLeftIdx < numKeypoints && windowConfidences[t][hipLeftIdx] > 0.5 {
				pelvisX += windowKeypoints[t][hipLeftIdx*2]
				pelvisY += windowKeypoints[t][hipLeftIdx*2+1]
				pelvisCount++
			}
			if hipRightIdx < numKeypoints && windowConfidences[t][hipRightIdx] > 0.5 {
				pelvisX += windowKeypoints[t][hipRightIdx*2]
				pelvisY += windowKeypoints[t][hipRightIdx*2+1]
				pelvisCount++
			}
			if pelvisCount > 0 {
				pelvisX /= float64(pelvisCount)
				pelvisY /= float64(pelvisCount)
			}
		}

		for kp := 0; kp < numKeypoints; kp++ {
			if windowConfidences[t][kp] > 0.3 {
				normalizedSequence[t][kp*2] = windowKeypoints[t][kp*2] - pelvisX
				normalizedSequence[t][kp*2+1] = windowKeypoints[t][kp*2+1] - pelvisY
			}
		}
	}

	// Interpolate missing keypoints
	for t := 0; t < windowSize; t++ {
		for kp := 0; kp < numKeypoints; kp++ {
			if windowConfidences[t][kp] < 0.3 && t > 0 && t < windowSize-1 {
				prevConf := windowConfidences[t-1][kp]
				nextConf := windowConfidences[t+1][kp]
				if prevConf > 0.5 && nextConf > 0.5 {
					normalizedSequence[t][kp*2] = (normalizedSequence[t-1][kp*2] + normalizedSequence[t+1][kp*2]) / 2.0
					normalizedSequence[t][kp*2+1] = (normalizedSequence[t-1][kp*2+1] + normalizedSequence[t+1][kp*2+1]) / 2.0
				} else if prevConf > 0.5 {
					normalizedSequence[t][kp*2] = normalizedSequence[t-1][kp*2]
					normalizedSequence[t][kp*2+1] = normalizedSequence[t-1][kp*2+1]
				} else if nextConf > 0.5 {
					normalizedSequence[t][kp*2] = normalizedSequence[t+1][kp*2]
					normalizedSequence[t][kp*2+1] = normalizedSequence[t+1][kp*2+1]
				}
			}
		}
	}

	// Temporal smoothing with kernel [0.2, 0.6, 0.2]
	kernel := []float64{0.2, 0.6, 0.2}
	halfKernel := 1

	smoothedSequence := make([][]float64, windowSize)
	for t := 0; t < windowSize; t++ {
		smoothedSequence[t] = make([]float64, numKeypoints*2)
		for kp := 0; kp < numKeypoints; kp++ {
			sumX, sumY, weightSum := 0.0, 0.0, 0.0
			for k := -halfKernel; k <= halfKernel; k++ {
				idx := t + k
				if idx >= 0 && idx < windowSize && windowConfidences[idx][kp] > 0.3 {
					w := kernel[k+halfKernel]
					sumX += normalizedSequence[idx][kp*2] * w
					sumY += normalizedSequence[idx][kp*2+1] * w
					weightSum += w
				}
			}
			if weightSum > 0 {
				smoothedSequence[t][kp*2] = sumX / weightSum
				smoothedSequence[t][kp*2+1] = sumY / weightSum
			} else {
				smoothedSequence[t][kp*2] = normalizedSequence[t][kp*2]
				smoothedSequence[t][kp*2+1] = normalizedSequence[t][kp*2+1]
			}
		}
	}

	// --- Feature computation ---

	// Principal axis angles and center of mass heights
	principalAxisAngles := make([]float64, windowSize)
	centerOfMassHeights := make([]float64, windowSize)

	for t := 0; t < windowSize; t++ {
		shoulderIdx := 1
		hipIdx := 8

		if shoulderIdx < numKeypoints && hipIdx < numKeypoints &&
			windowConfidences[t][shoulderIdx] > 0.5 && windowConfidences[t][hipIdx] > 0.5 {
			dx := smoothedSequence[t][shoulderIdx*2] - smoothedSequence[t][hipIdx*2]
			dy := smoothedSequence[t][shoulderIdx*2+1] - smoothedSequence[t][hipIdx*2+1]
			angle := math.Atan2(dy, dx) * 180.0 / math.Pi
			principalAxisAngles[t] = angle
		} else {
			principalAxisAngles[t] = 90.0
		}

		// Center of mass height
		sumY, count := 0.0, 0
		for kp := 0; kp < numKeypoints; kp++ {
			if windowConfidences[t][kp] > 0.4 {
				sumY += smoothedSequence[t][kp*2+1]
				count++
			}
		}
		if count > 0 {
			centerOfMassHeights[t] = sumY / float64(count)
		}
	}

	// Feature 0: Mean axis angle change
	angleChangeSum := 0.0
	for t := 1; t < windowSize; t++ {
		diff := math.Abs(principalAxisAngles[t] - principalAxisAngles[t-1])
		if diff > 180 {
			diff = 360 - diff
		}
		angleChangeSum += diff
	}
	features[0] = angleChangeSum / float64(windowSize-1)

	// Feature 1: Mean CoM height change
	heightChangeSum := 0.0
	for t := 1; t < windowSize; t++ {
		heightChangeSum += math.Abs(centerOfMassHeights[t] - centerOfMassHeights[t-1])
	}
	features[1] = heightChangeSum / float64(windowSize-1)

	// Features 2-5: Head and hip velocity statistics
	headVelocities := make([]float64, windowSize-1)
	hipVelocities := make([]float64, windowSize-1)
	headIdx := 0
	hipIdx := 8

	for t := 0; t < windowSize-1; t++ {
		if windowConfidences[t][headIdx] > 0.5 && windowConfidences[t+1][headIdx] > 0.5 {
			dx := smoothedSequence[t+1][headIdx*2] - smoothedSequence[t][headIdx*2]
			dy := smoothedSequence[t+1][headIdx*2+1] - smoothedSequence[t][headIdx*2+1]
			headVelocities[t] = math.Sqrt(dx*dx + dy*dy)
		}
		if windowConfidences[t][hipIdx] > 0.5 && windowConfidences[t+1][hipIdx] > 0.5 {
			dx := smoothedSequence[t+1][hipIdx*2] - smoothedSequence[t][hipIdx*2]
			dy := smoothedSequence[t+1][hipIdx*2+1] - smoothedSequence[t][hipIdx*2+1]
			hipVelocities[t] = math.Sqrt(dx*dx + dy*dy)
		}
	}

	headVelMean, headVelVar := 0.0, 0.0
	hipVelMean, hipVelVar := 0.0, 0.0
	headCount, hipCount := 0, 0

	for t := 0; t < windowSize-1; t++ {
		if headVelocities[t] > 0 {
			headVelMean += headVelocities[t]
			headCount++
		}
		if hipVelocities[t] > 0 {
			hipVelMean += hipVelocities[t]
			hipCount++
		}
	}
	if headCount > 0 {
		headVelMean /= float64(headCount)
	}
	if hipCount > 0 {
		hipVelMean /= float64(hipCount)
	}
	for t := 0; t < windowSize-1; t++ {
		if headVelocities[t] > 0 {
			diff := headVelocities[t] - headVelMean
			headVelVar += diff * diff
		}
		if hipVelocities[t] > 0 {
			diff := hipVelocities[t] - hipVelMean
			hipVelVar += diff * diff
		}
	}
	if headCount > 1 {
		headVelVar /= float64(headCount - 1)
	}
	if hipCount > 1 {
		hipVelVar /= float64(hipCount - 1)
	}

	features[2] = headVelMean
	features[3] = headVelVar
	features[4] = hipVelMean
	features[5] = hipVelVar

	// Features 6-7: Support polygon area and its change
	footIndices := []int{10, 13, 11, 14}
	supportAreaChangeSum := 0.0

	for t := 0; t < windowSize; t++ {
		var points [][2]float64
		for _, footIdx := range footIndices {
			if footIdx < numKeypoints && windowConfidences[t][footIdx] > 0.4 {
				points = append(points, [2]float64{
					smoothedSequence[t][footIdx*2],
					smoothedSequence[t][footIdx*2+1],
				})
			}
		}

		if len(points) >= 3 {
			area := 0.0
			for i := 0; i < len(points); i++ {
				j := (i + 1) % len(points)
				area += points[i][0]*points[j][1] - points[j][0]*points[i][1]
			}
			area = math.Abs(area) / 2.0
			if t > 0 {
				supportAreaChangeSum += math.Abs(area - features[6])
			}
			features[6] = area
		}
	}
	features[7] = supportAreaChangeSum / float64(windowSize-1)

	// Feature 8: Body expansion (mean distance from center)
	expansionSum := 0.0
	for t := 0; t < windowSize; t++ {
		sumDist, count := 0.0, 0
		centerX, centerY := 0.0, 0.0

		for kp := 0; kp < numKeypoints; kp++ {
			if windowConfidences[t][kp] > 0.4 {
				centerX += smoothedSequence[t][kp*2]
				centerY += smoothedSequence[t][kp*2+1]
				count++
			}
		}
		if count > 0 {
			centerX /= float64(count)
			centerY /= float64(count)
			for kp := 0; kp < numKeypoints; kp++ {
				if windowConfidences[t][kp] > 0.4 {
					dx := smoothedSequence[t][kp*2] - centerX
					dy := smoothedSequence[t][kp*2+1] - centerY
					sumDist += math.Sqrt(dx*dx + dy*dy)
				}
			}
			expansionSum += sumDist / float64(count)
		}
	}
	features[8] = expansionSum / float64(windowSize)

	// Features 9-14: Duplicate for redundancy (matching original spec)
	for i := 0; i < 6; i++ {
		features[9+i] = features[i]
	}

	return features
}

// IntelligentClipCroppingAndAutoAnnotation performs intelligent temporal clip
// cropping around detected events and auto-generates training labels.
func IntelligentClipCroppingAndAutoAnnotation(
	videoFrames [][][]float64,
	detectionResults []models.DetectionResult,
) []models.TrainingSample {
	trainingSamples := make([]models.TrainingSample, 0)
	usedTimeRanges := make([]models.TimeRange, 0)

	contextBefore := getContextDurationBeforeEvent()
	contextAfter := getContextDurationAfterEvent()

	for _, detection := range detectionResults {
		if detection.Confidence < getDetectionThresholdFromDB() {
			continue
		}

		// Calculate clip time range
		clipStart := max(0, detection.FallFrameIndex-contextBefore)
		clipEnd := min(len(videoFrames)-1, detection.FallFrameIndex+contextAfter)

		// Dedup check
		if checkOverlapWithUsedRanges(clipStart, clipEnd, usedTimeRanges) {
			continue
		}

		// Crop video sequence
		videoClip := cropVideoSequence(videoFrames, clipStart, clipEnd)

		// Generate label
		label := generateAnnotationLabel(detection)

		sample := models.TrainingSample{
			ClipData:   videoClip,
			Label:      label,
			SourceInfo: detection.SourceInfo,
			Timestamp:  detection.Timestamp,
		}

		trainingSamples = append(trainingSamples, sample)
		usedTimeRanges = append(usedTimeRanges, models.TimeRange{Start: clipStart, End: clipEnd})

		// Negative sample mining
		if shouldAddNegativeSample() {
			negativeSample := sampleNegativeExample(videoFrames, usedTimeRanges)
			if negativeSample != nil {
				trainingSamples = append(trainingSamples, *negativeSample)
			}
		}
	}

	// Filter low-quality samples
	finalSamples := filterLowQualitySamples(trainingSamples)

	return finalSamples
}

// --- Helper functions ---

func getContextDurationBeforeEvent() int {
	return 30 // frames before event
}

func getContextDurationAfterEvent() int {
	return 60 // frames after event
}

func getDetectionThresholdFromDB() float64 {
	return 0.5
}

func checkOverlapWithUsedRanges(start, end int, usedRanges []models.TimeRange) bool {
	for _, r := range usedRanges {
		if start <= r.End && end >= r.Start {
			return true
		}
	}
	return false
}

func cropVideoSequence(frames [][][]float64, start, end int) [][][]float64 {
	if start < 0 {
		start = 0
	}
	if end >= len(frames) {
		end = len(frames) - 1
	}
	if start > end {
		return nil
	}

	clip := make([][][]float64, end-start+1)
	for i := start; i <= end; i++ {
		clip[i-start] = frames[i]
	}
	return clip
}

func generateAnnotationLabel(detection models.DetectionResult) string {
	if detection.IsFall {
		return "fall"
	}
	return "normal"
}

func shouldAddNegativeSample() bool {
	return true
}

func sampleNegativeExample(frames [][][]float64, usedRanges []models.TimeRange) *models.TrainingSample {
	// Find an unused segment for negative sampling
	negStart := 0
	for _, r := range usedRanges {
		if negStart < r.Start && r.Start-negStart > 30 {
			end := min(negStart+90, r.Start-1)
			clip := cropVideoSequence(frames, negStart, end)
			return &models.TrainingSample{
				ClipData:  clip,
				Label:     "normal",
				SourceInfo: "auto_negative",
			}
		}
		negStart = r.End + 1
	}
	return nil
}

func filterLowQualitySamples(samples []models.TrainingSample) []models.TrainingSample {
	filtered := make([]models.TrainingSample, 0)
	for _, s := range samples {
		if s.ClipData == nil || len(s.ClipData) < 10 {
			continue
		}
		filtered = append(filtered, s)
	}
	return filtered
}
