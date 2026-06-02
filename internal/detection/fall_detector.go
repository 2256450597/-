// Package detection provides the core fall detection algorithms including
// multi-feature temporal recognition, ST-GCN inference, adaptive classification
// decision, and post-fall status monitoring.
package detection

import (
	"math"

	"github.com/fall-detection/lightweight-temporal-system/internal/models"
)

// TemporalFallRecognition performs multi-feature fusion-based temporal fall
// detection on a sequence of human pose keypoints. It extracts spatial features
// (trunk angle, compactness, support polygon area) and temporal features
// (vertical velocity, head acceleration), then fuses them via neural-style
// nonlinear activation with rule-based enhancement.
func TemporalFallRecognition(
	poseSequence [][]models.Keypoint,
	sensitivitySetting float32,
) (float32, int) {
	if poseSequence == nil || len(poseSequence) < 10 {
		return 0.0, -1
	}

	numFrames := len(poseSequence)
	numJoints := 17

	// Feature extraction
	spatialFeatures := make([][]float32, numFrames)
	temporalFeatures := make([][]float32, numFrames)

	for t := 0; t < numFrames; t++ {
		spatialFeatures[t] = make([]float32, 8)
		temporalFeatures[t] = make([]float32, 6)

		if poseSequence[t] == nil || len(poseSequence[t]) < numJoints {
			continue
		}

		// --- Spatial Features ---

		// 1. Trunk angle (head to hip)
		headIdx, hipIdx := 0, 7
		if headIdx < len(poseSequence[t]) && hipIdx < len(poseSequence[t]) {
			dx := poseSequence[t][hipIdx].X - poseSequence[t][headIdx].X
			dy := poseSequence[t][hipIdx].Y - poseSequence[t][headIdx].Y
			trunkAngle := float32(math.Atan2(float64(dy), float64(dx)))
			spatialFeatures[t][0] = trunkAngle
		}

		// 2. Body compactness (wrist-to-shoulder, ankle-to-hip distances)
		leftWristIdx, leftShoulderIdx := 3, 2
		rightWristIdx, rightShoulderIdx := 6, 5
		compactness := float32(0.0)
		validPairs := 0

		if leftWristIdx < len(poseSequence[t]) && leftShoulderIdx < len(poseSequence[t]) &&
			poseSequence[t][leftWristIdx].Confidence > 0.3 && poseSequence[t][leftShoulderIdx].Confidence > 0.3 {
			dx := poseSequence[t][leftWristIdx].X - poseSequence[t][leftShoulderIdx].X
			dy := poseSequence[t][leftWristIdx].Y - poseSequence[t][leftShoulderIdx].Y
			compactness += float32(math.Sqrt(float64(dx*dx + dy*dy)))
			validPairs++
		}
		if rightWristIdx < len(poseSequence[t]) && rightShoulderIdx < len(poseSequence[t]) &&
			poseSequence[t][rightWristIdx].Confidence > 0.3 && poseSequence[t][rightShoulderIdx].Confidence > 0.3 {
			dx := poseSequence[t][rightWristIdx].X - poseSequence[t][rightShoulderIdx].X
			dy := poseSequence[t][rightWristIdx].Y - poseSequence[t][rightShoulderIdx].Y
			compactness += float32(math.Sqrt(float64(dx*dx + dy*dy)))
			validPairs++
		}
		if validPairs > 0 {
			spatialFeatures[t][1] = compactness / float32(validPairs)
		}

		// 3. Support polygon area (feet and hip)
		leftAnkleIdx, rightAnkleIdx, leftHipIdx := 10, 13, 9
		if leftAnkleIdx < len(poseSequence[t]) && rightAnkleIdx < len(poseSequence[t]) && leftHipIdx < len(poseSequence[t]) &&
			poseSequence[t][leftAnkleIdx].Confidence > 0.3 && poseSequence[t][rightAnkleIdx].Confidence > 0.3 &&
			poseSequence[t][leftHipIdx].Confidence > 0.3 {
			x1, y1 := poseSequence[t][leftAnkleIdx].X, poseSequence[t][leftAnkleIdx].Y
			x2, y2 := poseSequence[t][rightAnkleIdx].X, poseSequence[t][rightAnkleIdx].Y
			x3, y3 := poseSequence[t][leftHipIdx].X, poseSequence[t][leftHipIdx].Y
			area := float32(math.Abs(float64((x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2)) / 2.0)))
			spatialFeatures[t][2] = area
		}

		// --- Temporal Features ---

		if t > 0 && poseSequence[t-1] != nil {
			// 4. Centroid vertical velocity
			currCentroidY := float32(0.0)
			prevCentroidY := float32(0.0)
			currCount, prevCount := 0, 0
			for j := 0; j < numJoints; j++ {
				if j < len(poseSequence[t]) && poseSequence[t][j].Confidence > 0.3 {
					currCentroidY += poseSequence[t][j].Y
					currCount++
				}
				if j < len(poseSequence[t-1]) && poseSequence[t-1][j].Confidence > 0.3 {
					prevCentroidY += poseSequence[t-1][j].Y
					prevCount++
				}
			}
			if currCount > 0 && prevCount > 0 {
				currCentroidY /= float32(currCount)
				prevCentroidY /= float32(prevCount)
				verticalVelocity := currCentroidY - prevCentroidY
				temporalFeatures[t][0] = verticalVelocity
			}

			// 5. Head horizontal acceleration
			if headIdx < len(poseSequence[t]) && headIdx < len(poseSequence[t-1]) &&
				poseSequence[t][headIdx].Confidence > 0.3 && poseSequence[t-1][headIdx].Confidence > 0.3 {
				if t > 1 && poseSequence[t-2] != nil && headIdx < len(poseSequence[t-2]) &&
					poseSequence[t-2][headIdx].Confidence > 0.3 {
					accX := poseSequence[t][headIdx].X - 2*poseSequence[t-1][headIdx].X + poseSequence[t-2][headIdx].X
					temporalFeatures[t][1] = accX
				}
			}
		}
	}

	// --- Rule-based feature enhancement ---
	rapidDescentDetected := false
	largeTrunkAngleChange := false

	for t := 1; t < numFrames; t++ {
		if temporalFeatures[t][0] < -0.15 && spatialFeatures[t][0] < -0.5 {
			rapidDescentDetected = true
		}
		if t > 2 && math.Abs(float64(spatialFeatures[t][0]-spatialFeatures[t-2][0])) > 1.0 {
			largeTrunkAngleChange = true
		}
	}

	// Adaptive threshold based on sensitivity
	baseThreshold := float32(0.5)
	if sensitivitySetting > 0.5 {
		baseThreshold = 0.5 - (sensitivitySetting-0.5)*0.2
	} else {
		baseThreshold = 0.5 + (0.5-sensitivitySetting)*0.2
	}

	// Rule weight computation
	ruleWeight := float32(0.0)
	if rapidDescentDetected {
		ruleWeight += 0.4
	}
	if largeTrunkAngleChange {
		ruleWeight += 0.3
	}

	// Neural network style output: nonlinear activation on feature mean
	featureMean := float32(0.0)
	featureCount := 0
	for t := numFrames / 2; t < numFrames; t++ {
		for f := 0; f < len(spatialFeatures[t]); f++ {
			featureMean += spatialFeatures[t][f]
			featureCount++
		}
		for f := 0; f < len(temporalFeatures[t]); f++ {
			featureMean += temporalFeatures[t][f]
			featureCount++
		}
	}

	fallProbability := float32(0.0)
	if featureCount > 0 {
		featureMean /= float32(featureCount)
		// Sigmoid activation simulating neural network output
		fallProbability = float32(1.0 / (1.0 + math.Exp(float64(-10.0*(featureMean-0.2)))))
	}

	// Fuse neural output with rule weights (70% neural, 30% rules)
	fallProbability = fallProbability*0.7 + ruleWeight*0.3

	// Locate the fall event frame (maximum downward velocity)
	fallFrameIndex := -1
	if fallProbability > baseThreshold {
		maxDescent := float32(0.0)
		for t := 1; t < numFrames; t++ {
			if temporalFeatures[t][0] < maxDescent {
				maxDescent = temporalFeatures[t][0]
				fallFrameIndex = t
			}
		}
	}

	return fallProbability, fallFrameIndex
}

// AdaptiveFallClassificationDecision makes the final fall/non-fall decision
// by integrating environmental conditions (light level, occlusion, motion blur)
// with the feature vector, using a lightweight 3-hidden-neuron network
// combined with dynamic thresholding and temporal state hysteresis.
func AdaptiveFallClassificationDecision(
	featureVector []float64,
	lightLevel float64,
	occlusionRate float64,
	motionBlurLevel float64,
	previousState string,
	stateDuration int,
) (bool, float64) {
	if len(featureVector) < 9 {
		return false, 0.0
	}

	// Augment features with environmental context
	augmentedFeatures := make([]float64, len(featureVector)+3)
	copy(augmentedFeatures, featureVector)
	augmentedFeatures[len(featureVector)] = lightLevel
	augmentedFeatures[len(featureVector)+1] = occlusionRate
	augmentedFeatures[len(featureVector)+2] = motionBlurLevel

	// Lightweight 3-neuron hidden layer weights
	weightMatrix := [][]float64{
		{0.12, -0.05, 0.08, 0.03, 0.07, -0.02, 0.10, 0.15, 0.09, 0.01, 0.04, 0.06},
		{-0.03, 0.11, 0.02, 0.14, -0.01, 0.13, 0.05, 0.08, 0.12, 0.07, 0.10, 0.09},
		{0.09, 0.04, 0.13, -0.02, 0.11, 0.01, 0.15, 0.06, 0.08, 0.12, 0.05, 0.10},
	}
	biasVector := []float64{-1.2, -0.8, -1.5}

	// Hidden layer forward pass with sigmoid activation
	hiddenLayer := make([]float64, 3)
	for i := 0; i < 3; i++ {
		sum := biasVector[i]
		for j := 0; j < len(augmentedFeatures); j++ {
			sum += weightMatrix[i][j] * augmentedFeatures[j]
		}
		hiddenLayer[i] = 1.0 / (1.0 + math.Exp(-sum))
	}

	// Output layer: weighted combination
	outputWeights := []float64{0.25, 0.35, 0.40}
	outputBias := -0.5

	rawScore := outputBias
	for i := 0; i < 3; i++ {
		rawScore += outputWeights[i] * hiddenLayer[i]
	}
	fallProbability := 1.0 / (1.0 + math.Exp(-rawScore))

	// Dynamic threshold considering environmental factors
	baseThreshold := 0.65
	motionBlurCompensation := motionBlurLevel * 0.15
	lowLightCompensation := (1.0 - lightLevel) * 0.1
	occlusionCompensation := occlusionRate * 0.08

	dynamicThreshold := baseThreshold + motionBlurCompensation + lowLightCompensation - occlusionCompensation
	if dynamicThreshold < 0.5 {
		dynamicThreshold = 0.5
	}
	if dynamicThreshold > 0.85 {
		dynamicThreshold = 0.85
	}

	// State machine for hysteresis
	currentState := "normal"
	confidence := fallProbability

	switch {
	case fallProbability > dynamicThreshold:
		currentState = "potential_fall"
	case fallProbability < 0.3:
		currentState = "normal"
	default:
		currentState = "ambiguous"
	}

	// Apply temporal hysteresis for robust decision
	isFallEvent := false
	if previousState == "potential_fall" && currentState == "potential_fall" && stateDuration >= 1 {
		isFallEvent = true
		confidence = (fallProbability + 0.9) / 2.0
	} else if currentState == "potential_fall" && stateDuration == 0 {
		isFallEvent = false
		confidence = fallProbability * 0.7
	} else if currentState == "normal" && previousState == "potential_fall" && stateDuration < 2 {
		isFallEvent = false
		confidence = 0.2
	} else {
		isFallEvent = false
		confidence = fallProbability
	}

	// Clamp confidence
	if confidence > 1.0 {
		confidence = 1.0
	}
	if confidence < 0.0 {
		confidence = 0.0
	}

	return isFallEvent, confidence
}

// PostFallStatusMonitoring analyzes post-fall pose sequences to determine
// the person's status: motionless, slight movement, struggling, or attempting to rise.
func PostFallStatusMonitoring(
	postFallPoseSequence [][]models.Keypoint,
	fallTriggerFrame int,
) map[string]interface{} {
	if postFallPoseSequence == nil || len(postFallPoseSequence) == 0 {
		return map[string]interface{}{"status": "invalid_input", "confidence": 0.0}
	}

	monitoringWindow := len(postFallPoseSequence)
	if monitoringWindow > 90 {
		monitoringWindow = 90
	}

	// Key joint indices
	torsoIndices := []int{0, 1, 7, 8}
	limbIndices := []int{2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16}

	// Analyze motion activity
	positionVariances := make([]float32, monitoringWindow)
	motionIntensity := float32(0.0)

	for t := 0; t < monitoringWindow; t++ {
		if postFallPoseSequence[t] == nil {
			continue
		}

		// Torso position variance
		meanX, meanY := float32(0.0), float32(0.0)
		validPoints := 0
		for _, idx := range torsoIndices {
			if idx < len(postFallPoseSequence[t]) && postFallPoseSequence[t][idx].Confidence > 0.3 {
				meanX += postFallPoseSequence[t][idx].X
				meanY += postFallPoseSequence[t][idx].Y
				validPoints++
			}
		}
		if validPoints > 0 {
			meanX /= float32(validPoints)
			meanY /= float32(validPoints)
			variance := float32(0.0)
			for _, idx := range torsoIndices {
				if idx < len(postFallPoseSequence[t]) && postFallPoseSequence[t][idx].Confidence > 0.3 {
					dx := postFallPoseSequence[t][idx].X - meanX
					dy := postFallPoseSequence[t][idx].Y - meanY
					variance += dx*dx + dy*dy
				}
			}
			positionVariances[t] = variance / float32(validPoints)
		}

		// Limb movement intensity
		if t > 0 && postFallPoseSequence[t-1] != nil {
			limbMovement := float32(0.0)
			validLimbPairs := 0
			for _, idx := range limbIndices {
				if idx < len(postFallPoseSequence[t]) && idx < len(postFallPoseSequence[t-1]) &&
					postFallPoseSequence[t][idx].Confidence > 0.3 && postFallPoseSequence[t-1][idx].Confidence > 0.3 {
					dx := postFallPoseSequence[t][idx].X - postFallPoseSequence[t-1][idx].X
					dy := postFallPoseSequence[t][idx].Y - postFallPoseSequence[t-1][idx].Y
					limbMovement += dx*dx + dy*dy
					validLimbPairs++
				}
			}
			if validLimbPairs > 0 {
				motionIntensity += limbMovement / float32(validLimbPairs)
			}
		}
	}

	// Average statistics
	avgVariance := float32(0.0)
	varianceCount := 0
	for _, v := range positionVariances {
		if v > 0 {
			avgVariance += v
			varianceCount++
		}
	}
	if varianceCount > 0 {
		avgVariance /= float32(varianceCount)
	}

	avgMotionIntensity := motionIntensity / float32(math.Max(1, float64(monitoringWindow-1)))

	// Status classification
	status := "unknown"
	confidence := float32(0.0)

	switch {
	case avgVariance < 0.001 && avgMotionIntensity < 0.0005:
		status = "motionless"
		confidence = 0.9
	case avgVariance < 0.005 && avgMotionIntensity > 0.001 && avgMotionIntensity < 0.01:
		status = "slight_movement"
		confidence = 0.7
	case avgMotionIntensity > 0.01:
		// Check for rising attempt
		risingDetected := false
		if monitoringWindow > 20 {
			lastSegmentVariance := float32(0.0)
			firstSegmentVariance := float32(0.0)
			lastCount, firstCount := 0, 0

			for t := monitoringWindow - 10; t < monitoringWindow; t++ {
				if t >= 0 && positionVariances[t] > 0 {
					lastSegmentVariance += positionVariances[t]
					lastCount++
				}
			}
			for t := 0; t < 10; t++ {
				if t < monitoringWindow && positionVariances[t] > 0 {
					firstSegmentVariance += positionVariances[t]
					firstCount++
				}
			}
			if lastCount > 0 && firstCount > 0 {
				lastAvg := lastSegmentVariance / float32(lastCount)
				firstAvg := firstSegmentVariance / float32(firstCount)
				if lastAvg > firstAvg*1.5 {
					risingDetected = true
				}
			}
		}

		if risingDetected {
			status = "attempting_to_rise"
			confidence = 0.65
		} else {
			status = "struggling"
			confidence = 0.75
		}
	default:
		status = "abnormal_posture"
		confidence = 0.6
	}

	// Posture abnormality check (lying horizontal for extended period)
	postureAbnormal := false
	if monitoringWindow > 10 {
		horizontalCount := 0
		for t := monitoringWindow - 10; t < monitoringWindow; t++ {
			if t >= 0 && postFallPoseSequence[t] != nil {
				if 1 < len(postFallPoseSequence[t]) && 8 < len(postFallPoseSequence[t]) &&
					postFallPoseSequence[t][1].Confidence > 0.3 && postFallPoseSequence[t][8].Confidence > 0.3 {
					dx := postFallPoseSequence[t][8].X - postFallPoseSequence[t][1].X
					dy := postFallPoseSequence[t][8].Y - postFallPoseSequence[t][1].Y
					angle := math.Abs(math.Atan2(float64(dy), float64(dx)))
					if angle < 0.3 || angle > 2.8 {
						horizontalCount++
					}
				}
			}
		}
		if horizontalCount >= 8 {
			postureAbnormal = true
		}
	}

	return map[string]interface{}{
		"status_label":      status,
		"status_confidence": confidence,
		"avg_variance":      avgVariance,
		"avg_motion":        avgMotionIntensity,
		"posture_abnormal":  postureAbnormal,
		"monitoring_frames": monitoringWindow,
	}
}

// RecognizeFallPattern performs multi-feature temporal fall pattern recognition
// using a sliding window approach with BiLSTM-style encoding and classification.
func RecognizeFallPattern(completedSequence [][][]float32) (bool, float32) {
	windowSize := len(completedSequence)
	if windowSize < 10 {
		return false, 0.0
	}

	// Extract multi-dimensional temporal features
	features := extractMultiDimTemporalFeatures(completedSequence)

	// Encode temporal patterns (BiLSTM simulation)
	encodedPattern := encodeWithBiLSTM(features)

	// Classify fall vs normal
	isFall, confidence := classifyFall(encodedPattern)

	return isFall, confidence
}

// extractMultiDimTemporalFeatures extracts 8-dimensional features per frame.
func extractMultiDimTemporalFeatures(sequence [][][]float32) [][]float32 {
	numFrames := len(sequence)
	features := make([][]float32, numFrames)

	for t := 0; t < numFrames; t++ {
		frameFeatures := make([]float32, 8)
		keypoints := sequence[t]

		// Feature 0: Center of mass height (mid-hip)
		midHipX := (keypoints[11][0] + keypoints[12][0]) / 2
		midHipY := (keypoints[11][1] + keypoints[12][1]) / 2
		frameFeatures[0] = midHipY

		// Feature 1: Body major axis angle from vertical
		shoulderMidX := (keypoints[5][0] + keypoints[6][0]) / 2
		shoulderMidY := (keypoints[5][1] + keypoints[6][1]) / 2
		dx := shoulderMidX - midHipX
		dy := shoulderMidY - midHipY
		angle := float32(math.Atan2(float64(dy), float64(dx)))
		frameFeatures[1] = angle

		// Feature 2: Head velocity magnitude
		if t > 0 {
			prevHeadX := sequence[t-1][0][0]
			prevHeadY := sequence[t-1][0][1]
			hdx := keypoints[0][0] - prevHeadX
			hdy := keypoints[0][1] - prevHeadY
			frameFeatures[2] = float32(math.Sqrt(float64(hdx*hdx + hdy*hdy)))
		}

		// Feature 3: Body expansion (bounding box area)
		var minX, minY, maxX, maxY float32 = 1e10, 1e10, -1e10, -1e10
		for _, kp := range keypoints {
			if kp[2] > 0.3 {
				if kp[0] < minX {
					minX = kp[0]
				}
				if kp[1] < minY {
					minY = kp[1]
				}
				if kp[0] > maxX {
					maxX = kp[0]
				}
				if kp[1] > maxY {
					maxY = kp[1]
				}
			}
		}
		frameFeatures[3] = (maxX - minX) * (maxY - minY)

		// Features 4-7: Joint angle features (simplified)
		frameFeatures[4] = keypoints[0][2] // head confidence
		frameFeatures[5] = keypoints[7][2] // hip confidence
		frameFeatures[6] = keypoints[5][2] // shoulder confidence
		frameFeatures[7] = keypoints[11][2] // knee confidence

		features[t] = frameFeatures
	}

	return features
}

// encodeWithBiLSTM simulates bidirectional LSTM encoding via
// forward-backward feature aggregation.
func encodeWithBiLSTM(features [][]float32) []float32 {
	numFrames := len(features)
	if numFrames == 0 {
		return nil
	}

	featureDim := len(features[0])
	encoded := make([]float32, featureDim*2) // forward + backward

	// Forward pass: cumulative weighted sum
	for t := 0; t < numFrames; t++ {
		decay := float32(math.Exp(-float64(numFrames-t-1) / 10.0))
		for f := 0; f < featureDim; f++ {
			encoded[f] += features[t][f] * decay
		}
	}

	// Backward pass
	for t := numFrames - 1; t >= 0; t-- {
		decay := float32(math.Exp(-float64(t) / 10.0))
		for f := 0; f < featureDim; f++ {
			encoded[featureDim+f] += features[t][f] * decay
		}
	}

	// Normalize
	for i := range encoded {
		encoded[i] /= float32(numFrames)
	}

	return encoded
}

// classifyFall makes binary fall/normal classification from encoded features.
func classifyFall(encodedPattern []float32) (bool, float32) {
	if len(encodedPattern) < 4 {
		return false, 0.0
	}

	// Simplified classifier: check for key fall indicators
	// High downward velocity + low center of mass + horizontal torso angle
	downwardIndicator := encodedPattern[0] // low CoM height
	angleIndicator := math.Abs(float64(encodedPattern[1]))

	// Sigmoid confidence
	logit := -2.0 + 4.0*float64(-downwardIndicator+0.5) + 3.0*angleIndicator
	confidence := float32(1.0 / (1.0 + math.Exp(-logit)))

	isFall := confidence > 0.6

	return isFall, confidence
}

// Ensure models import is used
var _ = models.JointNames
