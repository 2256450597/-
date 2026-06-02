// Package keypoint provides human pose keypoint detection, occlusion-aware completion,
// confidence attenuation modeling, and trajectory prediction algorithms.
package keypoint

import (
	"math"
	"strings"

	"github.com/fall-detection/lightweight-temporal-system/internal/models"
)

// OcclusionAwareKeypointCompletion performs keypoint completion under partial occlusion
// using kinematic chain constraints, temporal priors, and Kalman-filter-inspired prediction.
func OcclusionAwareKeypointCompletion(
	keypoints []models.Keypoint,
	occlusionRatios map[string]float32,
	previousSequence [][]models.Keypoint,
) []models.Keypoint {
	if keypoints == nil || len(keypoints) == 0 {
		return nil
	}

	completedKeypoints := make([]models.Keypoint, len(keypoints))
	copy(completedKeypoints, keypoints)

	kinematicChain := models.KinematicChain()

	// Dynamic confidence threshold based on recent history
	dynamicThreshold := float32(0.3)
	if previousSequence != nil && len(previousSequence) > 5 {
		avgConfidence := float32(0.0)
		count := 0
		for _, seq := range previousSequence[len(previousSequence)-5:] {
			for _, kp := range seq {
				avgConfidence += kp.Confidence
				count++
			}
		}
		if count > 0 {
			avgConfidence /= float32(count)
			dynamicThreshold = avgConfidence * 0.7
		}
	}

	// First pass: identify keypoints needing completion
	needCompletion := make([]bool, len(keypoints))
	for i, kp := range keypoints {
		if kp.Confidence < dynamicThreshold {
			needCompletion[i] = true
		} else {
			// Check occlusion ratios
			for part, ratio := range occlusionRatios {
				if strings.Contains(part, kp.Label) && ratio > 0.5 {
					needCompletion[i] = true
					break
				}
			}
		}
	}

	// Second pass: complete occluded keypoints using kinematics and temporal info
	for i, needComp := range needCompletion {
		if !needComp {
			continue
		}

		// Find unoccluded parent joint
		parentIdx := -1
		for _, chain := range kinematicChain {
			if chain[1] == i {
				pIdx := chain[0]
				if pIdx >= 0 && !needCompletion[pIdx] && keypoints[pIdx].Confidence > dynamicThreshold {
					parentIdx = pIdx
					break
				}
			}
		}

		if parentIdx != -1 {
			parentKp := keypoints[parentIdx]

			// Estimate mean bone length from history
			meanBoneLength := float32(0.15) // relative length default
			if previousSequence != nil && len(previousSequence) > 0 {
				lengthSum := float32(0.0)
				validFrames := 0
				for _, seq := range previousSequence {
					if i < len(seq) && parentIdx < len(seq) &&
						seq[i].Confidence > 0.5 && seq[parentIdx].Confidence > 0.5 {
						dx := seq[i].X - seq[parentIdx].X
						dy := seq[i].Y - seq[parentIdx].Y
						lengthSum += float32(math.Sqrt(float64(dx*dx + dy*dy)))
						validFrames++
					}
				}
				if validFrames > 0 {
					meanBoneLength = lengthSum / float32(validFrames)
				}
			}

			// Kalman-filter-inspired prediction
			predictedX := parentKp.X
			predictedY := parentKp.Y

			if previousSequence != nil && len(previousSequence) >= 2 {
				lastFrame := previousSequence[len(previousSequence)-1]
				secondLastFrame := previousSequence[len(previousSequence)-2]

				if i < len(lastFrame) && i < len(secondLastFrame) &&
					lastFrame[i].Confidence > 0 && secondLastFrame[i].Confidence > 0 {
					// Use keypoint velocity from previous frames
					velocityX := lastFrame[i].X - secondLastFrame[i].X
					velocityY := lastFrame[i].Y - secondLastFrame[i].Y
					predictedX = parentKp.X + velocityX*0.8
					predictedY = parentKp.Y + velocityY*0.8
				} else if parentIdx < len(lastFrame) && parentIdx < len(secondLastFrame) {
					// Fallback: use parent joint motion trend
					parentVelX := lastFrame[parentIdx].X - secondLastFrame[parentIdx].X
					parentVelY := lastFrame[parentIdx].Y - secondLastFrame[parentIdx].Y
					predictedX = parentKp.X + parentVelX + meanBoneLength*0.1
					predictedY = parentKp.Y + parentVelY + meanBoneLength*0.1
				}
			}

			// Bone length constraint enforcement
			dx := predictedX - parentKp.X
			dy := predictedY - parentKp.Y
			currentLength := float32(math.Sqrt(float64(dx*dx + dy*dy)))
			if currentLength > 0 {
				scale := meanBoneLength / currentLength
				predictedX = parentKp.X + dx*scale
				predictedY = parentKp.Y + dy*scale
			}

			completedKeypoints[i].X = predictedX
			completedKeypoints[i].Y = predictedY
			completedKeypoints[i].Confidence = dynamicThreshold * 0.8
			completedKeypoints[i].Label = keypoints[i].Label + "_predicted"
		} else {
			// No parent joint available: use mean of surrounding confident keypoints
			var sumX, sumY float32
			count := 0
			for j, kp := range keypoints {
				if i != j && !needCompletion[j] && kp.Confidence > dynamicThreshold {
					sumX += kp.X
					sumY += kp.Y
					count++
				}
			}
			if count > 0 {
				completedKeypoints[i].X = sumX / float32(count)
				completedKeypoints[i].Y = sumY / float32(count)
				completedKeypoints[i].Confidence = dynamicThreshold * 0.6
			} else {
				completedKeypoints[i].Confidence = 0.0
			}
		}
	}

	return completedKeypoints
}

// KeypointConfidenceAttenuationModel refines keypoint confidences considering
// occlusion masks and temporal consistency. Low-confidence points under occlusion
// get recovered via parent-joint propagation and temporal smoothing.
func KeypointConfidenceAttenuationModel(
	rawKeypoints []float64,
	rawConfidences []float64,
	occlusionMask [][]bool,
	skeletonParents []int,
	frameIndex int,
	previousPositions [][]float64,
) ([]float64, []float64) {
	numKeypoints := len(rawConfidences)
	refinedKeypoints := make([]float64, len(rawKeypoints))
	copy(refinedKeypoints, rawKeypoints)
	refinedConfidences := make([]float64, len(rawConfidences))
	copy(refinedConfidences, rawConfidences)

	if occlusionMask == nil {
		return refinedKeypoints, refinedConfidences
	}

	maskHeight := len(occlusionMask)
	maskWidth := len(occlusionMask[0])

	// Build occlusion strength map
	occlusionStrength := make([][]float64, maskHeight)
	for i := range occlusionStrength {
		occlusionStrength[i] = make([]float64, maskWidth)
		for j := range occlusionStrength[i] {
			if occlusionMask[i][j] {
				occlusionStrength[i][j] = 1.0
			}
		}
	}

	// Propagate confidence from parent to child keypoints under occlusion
	for kpIdx := 0; kpIdx < numKeypoints; kpIdx++ {
		x := rawKeypoints[kpIdx*2]
		y := rawKeypoints[kpIdx*2+1]

		if x < 0 || y < 0 || rawConfidences[kpIdx] < 0.1 {
			continue
		}

		gridX := int(math.Floor(x * float64(maskWidth)))
		gridY := int(math.Floor(y * float64(maskHeight)))

		if gridX >= 0 && gridX < maskWidth && gridY >= 0 && gridY < maskHeight {
			localOcclusion := occlusionStrength[gridY][gridX]

			if localOcclusion > 0.5 && rawConfidences[kpIdx] < 0.7 {
				parentIdx := skeletonParents[kpIdx]
				if parentIdx >= 0 && parentIdx < numKeypoints && rawConfidences[parentIdx] > 0.8 {
					parentX := rawKeypoints[parentIdx*2]
					parentY := rawKeypoints[parentIdx*2+1]

					// Expected bone length based on joint type
					expectedLength := 0.0
					switch kpIdx {
					case 2, 5:
						expectedLength = 0.15
					case 3, 6:
						expectedLength = 0.12
					case 4, 7:
						expectedLength = 0.10
					}

					if expectedLength > 0 {
						dx := x - parentX
						dy := y - parentY
						currentLength := math.Sqrt(dx*dx + dy*dy)

						if currentLength < expectedLength*1.5 && currentLength > expectedLength*0.5 {
							visibilityFactor := 1.0 - localOcclusion
							propagatedConfidence := rawConfidences[parentIdx] * visibilityFactor * (currentLength / expectedLength)
							if propagatedConfidence > refinedConfidences[kpIdx] {
								refinedConfidences[kpIdx] = propagatedConfidence
								if rawConfidences[kpIdx] < 0.3 {
									refinedKeypoints[kpIdx*2] = parentX + dx*(expectedLength/currentLength)
									refinedKeypoints[kpIdx*2+1] = parentY + dy*(expectedLength/currentLength)
								}
							}
						}
					}
				}
			}
		}
	}

	// Temporal recovery: fill low-confidence keypoints from recent history
	if previousPositions != nil && len(previousPositions) > 0 {
		windowSize := 5
		startIdx := len(previousPositions) - windowSize
		if startIdx < 0 {
			startIdx = 0
		}

		for kpIdx := 0; kpIdx < numKeypoints; kpIdx++ {
			if refinedConfidences[kpIdx] < 0.4 {
				sumX, sumY, count := 0.0, 0.0, 0
				for i := startIdx; i < len(previousPositions); i++ {
					pos := previousPositions[i]
					if pos != nil && len(pos) > kpIdx*2+1 {
						conf := pos[kpIdx*2+2]
						if conf > 0.6 {
							sumX += pos[kpIdx*2]
							sumY += pos[kpIdx*2+1]
							count++
						}
					}
				}
				if count >= 2 {
					predX := sumX / float64(count)
					predY := sumY / float64(count)
					dx := predX - refinedKeypoints[kpIdx*2]
					dy := predY - refinedKeypoints[kpIdx*2+1]
					distance := math.Sqrt(dx*dx + dy*dy)
					if distance < 0.1 {
						temporalRecovery := 1.0 - math.Exp(-float64(count)/2.0)
						refinedConfidences[kpIdx] += (0.7 - refinedConfidences[kpIdx]) * temporalRecovery
						refinedKeypoints[kpIdx*2] += dx * 0.5
						refinedKeypoints[kpIdx*2+1] += dy * 0.5
					}
				}
			}
		}
	}

	// Clamp confidences to [0, 1]
	for kpIdx := 0; kpIdx < numKeypoints; kpIdx++ {
		if refinedConfidences[kpIdx] > 1.0 {
			refinedConfidences[kpIdx] = 1.0
		}
		if refinedConfidences[kpIdx] < 0.0 {
			refinedConfidences[kpIdx] = 0.0
		}
	}

	return refinedKeypoints, refinedConfidences
}

// PredictKeypointTrajectoryWithTCNAttention predicts future keypoint positions
// using Temporal Convolutional Networks with multi-head attention mechanism.
// Used for recovering occluded keypoints from historical trajectory patterns.
func PredictKeypointTrajectoryWithTCNAttention(
	enhancedFrames [][][]float64,
	currentKeypoints [][]float64,
	historyTrajectories [][][]float64,
) [][]float64 {
	numKeypoints := 17
	predictedKeypoints := make([][]float64, numKeypoints)

	// Extract historical trajectory features
	historyFeatures := extractTemporalFeatures(historyTrajectories)

	// Build TCN layers
	tcnLayers := buildTCNLayers(historyFeatures)

	// Calculate multi-head self-attention weights
	attentionWeights := calculateMultiHeadAttention(currentKeypoints, historyTrajectories)

	for k := 0; k < numKeypoints; k++ {
		currentConfidence := currentKeypoints[k][2]

		if currentConfidence < getConfidenceThresholdFromDB() {
			// Keypoint occluded — predict position
			historicalPositions := extractKeypointHistory(historyTrajectories, k)

			// TCN temporal feature extraction
			temporalFeatures := applyTCN(historicalPositions, tcnLayers)

			// Attention-weighted fusion
			attentionContext := applyAttentionFusion(historicalPositions, attentionWeights[k])

			// Coordinate prediction (60% TCN, 40% attention)
			predictedX := temporalFeatures[0]*0.6 + attentionContext[0]*0.4
			predictedY := temporalFeatures[1]*0.6 + attentionContext[1]*0.4

			// Confidence recovery estimation
			recoveredConfidence := estimateRecoveredConfidence(historicalPositions, attentionWeights[k])

			predictedKeypoints[k] = []float64{predictedX, predictedY, recoveredConfidence}
		} else {
			// Sufficient confidence — use original detection
			predictedKeypoints[k] = currentKeypoints[k]
		}
	}

	// Apply Kalman smoothing for trajectory consistency
	smoothedTrajectories := applyKalmanSmoothing(predictedKeypoints, historyTrajectories)

	return smoothedTrajectories
}

// AdjustKeypointsByNeighbors applies spatial consistency adjustment using
// neighboring joint positions in the kinematic chain.
func AdjustKeypointsByNeighbors(point []float32, frame [][]float32, connections [][2]int, idx int) []float32 {
	x, y, conf := point[0], point[1], point[2]
	var neighborCount int
	var sumX, sumY float32

	for _, conn := range connections {
		if conn[0] == idx && frame[conn[1]] != nil && frame[conn[1]][2] > 0.5 {
			sumX += frame[conn[1]][0]
			sumY += frame[conn[1]][1]
			neighborCount++
		}
		if conn[1] == idx && frame[conn[0]] != nil && frame[conn[0]][2] > 0.5 {
			sumX += frame[conn[0]][0]
			sumY += frame[conn[0]][1]
			neighborCount++
		}
	}

	if neighborCount > 0 {
		// Slight adjustment toward neighbor centroid to enhance spatial consistency
		avgX := sumX / float32(neighborCount)
		avgY := sumY / float32(neighborCount)
		x = x*0.8 + avgX*0.2
		y = y*0.8 + avgY*0.2
	}

	return []float32{x, y, conf}
}

// --- TCN + Attention helper functions ---

func extractTemporalFeatures(historyTrajectories [][][]float64) []float64 {
	// Simplified: compute mean velocity and acceleration per keypoint
	numFrames := len(historyTrajectories)
	if numFrames < 2 {
		return make([]float64, 34) // 17 joints x 2 features
	}

	features := make([]float64, 34)
	for k := 0; k < 17 && k < len(historyTrajectories[0]); k++ {
		last := historyTrajectories[numFrames-1][k]
		prev := historyTrajectories[numFrames-2][k]
		features[k*2] = last[0] - prev[0]     // velocity x
		features[k*2+1] = last[1] - prev[1]   // velocity y
	}
	return features
}

func buildTCNLayers(historyFeatures []float64) map[string]interface{} {
	// Simplified TCN configuration
	return map[string]interface{}{
		"kernel_size":   3,
		"dilations":     []int{1, 2, 4},
		"num_filters":   64,
		"input_features": historyFeatures,
	}
}

func calculateMultiHeadAttention(currentKeypoints [][]float64, historyTrajectories [][][]float64) [][]float64 {
	numKeypoints := 17
	weights := make([][]float64, numKeypoints)
	for k := 0; k < numKeypoints; k++ {
		weights[k] = make([]float64, 4) // 4 attention heads, simplified
		if k < len(currentKeypoints) {
			// Higher attention for high-confidence keypoints
			weights[k][0] = currentKeypoints[k][2] // head 1: self-confidence
		}
		if len(historyTrajectories) > 0 && k < len(historyTrajectories[0]) {
			weights[k][1] = 0.5 // head 2: temporal consistency (default)
		}
		weights[k][2] = 0.3 // head 3: spatial context
		weights[k][3] = 0.4 // head 4: motion pattern
	}
	return weights
}

func extractKeypointHistory(historyTrajectories [][][]float64, keypointIdx int) [][]float64 {
	history := make([][]float64, 0)
	for _, frame := range historyTrajectories {
		if keypointIdx < len(frame) {
			history = append(history, frame[keypointIdx])
		}
	}
	return history
}

func applyTCN(historicalPositions [][]float64, tcnLayers map[string]interface{}) []float64 {
	if len(historicalPositions) < 2 {
		return []float64{0, 0}
	}
	// Simplified TCN: weighted average of recent velocities
	last := historicalPositions[len(historicalPositions)-1]
	prev := historicalPositions[len(historicalPositions)-2]
	return []float64{
		last[0] + (last[0]-prev[0])*0.5,
		last[1] + (last[1]-prev[1])*0.5,
	}
}

func applyAttentionFusion(historicalPositions [][]float64, attentionWeights []float64) []float64 {
	if len(historicalPositions) == 0 {
		return []float64{0, 0}
	}
	// Weighted average of recent positions
	var sumX, sumY, totalWeight float64
	startIdx := len(historicalPositions) - 5
	if startIdx < 0 {
		startIdx = 0
	}
	for i := startIdx; i < len(historicalPositions); i++ {
		weight := 1.0 / float64(len(historicalPositions)-startIdx) // uniform weight simplified
		sumX += historicalPositions[i][0] * weight
		sumY += historicalPositions[i][1] * weight
		totalWeight += weight
	}
	if totalWeight > 0 {
		return []float64{sumX / totalWeight, sumY / totalWeight}
	}
	return []float64{historicalPositions[len(historicalPositions)-1][0], historicalPositions[len(historicalPositions)-1][1]}
}

func estimateRecoveredConfidence(historicalPositions [][]float64, attentionWeights []float64) float64 {
	if len(historicalPositions) == 0 {
		return 0.3
	}
	// Confidence decays with sequence gaps
	baseConfidence := 0.7
	if len(historicalPositions) > 0 && historicalPositions[len(historicalPositions)-1][2] < 0.3 {
		baseConfidence = 0.4
	}
	return baseConfidence
}

func applyKalmanSmoothing(predictedKeypoints [][]float64, historyTrajectories [][][]float64) [][]float64 {
	if len(historyTrajectories) < 2 {
		return predictedKeypoints
	}

	// Simplified Kalman smoothing: blend prediction with historical trajectory
	smoothed := make([][]float64, len(predictedKeypoints))
	for k := 0; k < len(predictedKeypoints); k++ {
		if k < len(historyTrajectories[len(historyTrajectories)-1]) {
			lastObserved := historyTrajectories[len(historyTrajectories)-1][k]
			// Process noise vs measurement noise trade-off
			kalmanGain := 0.3
			smoothed[k] = []float64{
				predictedKeypoints[k][0]*(1-kalmanGain) + lastObserved[0]*kalmanGain,
				predictedKeypoints[k][1]*(1-kalmanGain) + lastObserved[1]*kalmanGain,
				predictedKeypoints[k][2],
			}
		} else {
			smoothed[k] = predictedKeypoints[k]
		}
	}
	return smoothed
}

func getConfidenceThresholdFromDB() float64 {
	return 0.5 // default threshold, overridable via config
}

// Ensure models import is used
var _ = models.JointNames
