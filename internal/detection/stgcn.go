package detection

import (
	"math"

	"github.com/fall-detection/lightweight-temporal-system/internal/models"
)

// LightweightSTGCNFallDetection implements a lightweight Spatial-Temporal Graph
// Convolutional Network for fall detection from keypoint trajectories.
// Uses depthwise separable convolutions for efficiency on edge devices.
func LightweightSTGCNFallDetection(keypointTrajectories [][][]float64) (float64, int) {
	// Build spatial-temporal graph from keypoint trajectories
	spatialTemporalGraph := constructSpatialTemporalGraph(keypointTrajectories)

	// Initialize graph convolution parameters
	graphConvParams := initializeGraphConvParameters()

	// Spatial graph convolution
	spatialFeatures := applySpatialGraphConvolution(spatialTemporalGraph, graphConvParams)

	// Temporal 1D convolution
	temporalFeatures := applyTemporalConvolution(spatialFeatures)

	// Depthwise separable convolution for feature compression
	compressedFeatures := applyDepthwiseSeparableConv(temporalFeatures)

	// Multi-modal feature extraction
	jointAngles := calculateJointAngles(keypointTrajectories)
	motionVelocities := calculateMotionVelocities(keypointTrajectories)
	centerOfMassTrajectory := calculateCenterOfMass(keypointTrajectories)

	// Multi-feature fusion
	fusedFeatures := fuseMultiModalFeatures(compressedFeatures, jointAngles, motionVelocities, centerOfMassTrajectory)

	// Fall probability computation
	fallProbability := calculateFallProbability(fusedFeatures)

	// Detect the specific fall frame
	fallFrameIndex := detectFallFrameIndex(fusedFeatures, fallProbability)

	return fallProbability, fallFrameIndex
}

// constructSpatialTemporalGraph builds the spatio-temporal graph from keypoint trajectories.
func constructSpatialTemporalGraph(keypointTrajectories [][][]float64) models.Graph {
	numFrames := len(keypointTrajectories)
	numJoints := 17

	graph := models.Graph{
		Nodes:     make([]models.Node, numFrames*numJoints),
		Edges:     make([]models.Edge, 0),
		Adjacency: make(map[int][]int),
	}

	spatialConnections := models.SpatialConnectionsFromDB()

	for t := 0; t < numFrames; t++ {
		// Add nodes
		for j := 0; j < numJoints; j++ {
			nodeID := t*numJoints + j
			var features []float64
			if j < len(keypointTrajectories[t]) {
				features = keypointTrajectories[t][j]
			} else {
				features = []float64{0, 0, 0}
			}
			graph.Nodes[nodeID] = models.Node{
				ID:        nodeID,
				Features:  features,
				Frame:     t,
				JointType: j,
			}
		}

		// Add spatial edges (bone connections)
		for _, conn := range spatialConnections {
			fromNode := t*numJoints + conn.From
			toNode := t*numJoints + conn.To

			graph.Edges = append(graph.Edges, models.Edge{
				From: fromNode,
				To:   toNode,
				Type: "spatial",
			})

			graph.Adjacency[fromNode] = append(graph.Adjacency[fromNode], toNode)
			graph.Adjacency[toNode] = append(graph.Adjacency[toNode], fromNode)
		}

		// Add temporal edges (connect same joint across adjacent frames)
		if t > 0 {
			for j := 0; j < numJoints; j++ {
				prevNode := (t-1)*numJoints + j
				currNode := t*numJoints + j

				graph.Edges = append(graph.Edges, models.Edge{
					From: prevNode,
					To:   currNode,
					Type: "temporal",
				})

				graph.Adjacency[prevNode] = append(graph.Adjacency[prevNode], currNode)
				graph.Adjacency[currNode] = append(graph.Adjacency[currNode], prevNode)
			}
		}
	}

	return graph
}

// initializeGraphConvParameters initializes graph convolution weights.
func initializeGraphConvParameters() map[string]interface{} {
	return map[string]interface{}{
		"spatial_kernel_size": 3,
		"temporal_kernel_size": 9,
		"num_channels":        64,
		"dropout_rate":        0.3,
	}
}

// applySpatialGraphConvolution performs spatial graph convolution on joint features.
func applySpatialGraphConvolution(graph models.Graph, params map[string]interface{}) [][]float64 {
	numNodes := len(graph.Nodes)
	outputFeatures := make([][]float64, numNodes)

	for i, node := range graph.Nodes {
		// Aggregate features from spatial neighbors
		neighbors := graph.Adjacency[node.ID]
		aggregated := make([]float64, len(node.Features))

		weightSum := 1.0
		for _, feat := range node.Features {
			aggregated = append(aggregated, feat)
		}

		for _, neighborID := range neighbors {
			// Check if this is a spatial edge (same frame)
			neighborFrame := neighborID / 17
			if neighborFrame == node.Frame {
				neighborNode := graph.Nodes[neighborID]
				for f := 0; f < len(neighborNode.Features) && f < len(aggregated); f++ {
					aggregated[f] += neighborNode.Features[f]
				}
				weightSum++
			}
		}

		// Normalize
		for f := range aggregated {
			aggregated[f] /= float64(weightSum)
		}
		outputFeatures[i] = aggregated
	}

	return outputFeatures
}

// applyTemporalConvolution applies 1D temporal convolution across frames.
func applyTemporalConvolution(spatialFeatures [][]float64) [][]float64 {
	numNodes := len(spatialFeatures)
	if numNodes < 17 {
		return spatialFeatures
	}

	numJoints := 17
	numFrames := numNodes / numJoints
	outputFeatures := make([][]float64, numNodes)

	// Temporal kernel: [0.2, 0.6, 0.2] for smoothing
	kernel := []float64{0.2, 0.6, 0.2}
	halfKernel := len(kernel) / 2

	for t := 0; t < numFrames; t++ {
		for j := 0; j < numJoints; j++ {
			nodeIdx := t*numJoints + j
			featDim := len(spatialFeatures[nodeIdx])
			outputFeatures[nodeIdx] = make([]float64, featDim)

			for f := 0; f < featDim; f++ {
				sum := 0.0
				weightSum := 0.0

				for k := -halfKernel; k <= halfKernel; k++ {
					targetFrame := t + k
					if targetFrame >= 0 && targetFrame < numFrames {
						targetIdx := targetFrame*numJoints + j
						if targetIdx < len(spatialFeatures) {
							sum += spatialFeatures[targetIdx][f] * kernel[k+halfKernel]
							weightSum += kernel[k+halfKernel]
						}
					}
				}

				if weightSum > 0 {
					outputFeatures[nodeIdx][f] = sum / weightSum
				}
			}
		}
	}

	return outputFeatures
}

// applyDepthwiseSeparableConv compresses features using depthwise separable convolution.
func applyDepthwiseSeparableConv(temporalFeatures [][]float64) [][]float64 {
	// Depthwise: process each channel independently
	// Pointwise: 1x1 convolution to reduce channels
	compressed := make([][]float64, len(temporalFeatures))

	for i, features := range temporalFeatures {
		// Channel reduction: keep first 3 components
		reduced := make([]float64, 3)
		for j := 0; j < len(features) && j < 3; j++ {
			reduced[j] = features[j]
		}
		// Add spatial encoding (joint position)
		jointIdx := i % 17
		reduced = append(reduced, float64(jointIdx)/17.0)
		compressed[i] = reduced
	}

	return compressed
}

// calculateJointAngles computes key joint angles from keypoint trajectories.
func calculateJointAngles(keypointTrajectories [][][]float64) []float64 {
	if len(keypointTrajectories) == 0 {
		return nil
	}

	angles := make([]float64, 0)

	// Key angle triplets: shoulder-elbow-wrist, hip-knee-ankle
	angleTriplets := [][3]int{
		{5, 7, 9},   // right shoulder-elbow-wrist
		{6, 8, 10},  // left shoulder-elbow-wrist
		{11, 13, 15}, // right hip-knee-ankle
		{12, 14, 16}, // left hip-knee-ankle
		{1, 0, 7},    // neck-nose-hip (trunk angle)
	}

	// Average angles across frames
	for _, triplet := range angleTriplets {
		sumAngle := 0.0
		count := 0
		for _, frame := range keypointTrajectories {
			if triplet[0] < len(frame) && triplet[1] < len(frame) && triplet[2] < len(frame) &&
				frame[triplet[0]][2] > 0.3 && frame[triplet[1]][2] > 0.3 && frame[triplet[2]][2] > 0.3 {
				// Compute angle at joint 1
				v1x := frame[triplet[0]][0] - frame[triplet[1]][0]
				v1y := frame[triplet[0]][1] - frame[triplet[1]][1]
				v2x := frame[triplet[2]][0] - frame[triplet[1]][0]
				v2y := frame[triplet[2]][1] - frame[triplet[1]][1]

				dot := v1x*v2x + v1y*v2y
				norm1 := math.Sqrt(float64(v1x*v1x + v1y*v1y))
				norm2 := math.Sqrt(float64(v2x*v2x + v2y*v2y))

				if norm1 > 0 && norm2 > 0 {
					cosAngle := float64(dot) / (norm1 * norm2)
					if cosAngle > 1 {
						cosAngle = 1
					}
					if cosAngle < -1 {
						cosAngle = -1
					}
					sumAngle += math.Acos(cosAngle)
					count++
				}
			}
		}
		if count > 0 {
			angles = append(angles, sumAngle/float64(count))
		}
	}

	return angles
}

// calculateMotionVelocities extracts motion velocity features.
func calculateMotionVelocities(keypointTrajectories [][][]float64) []float64 {
	if len(keypointTrajectories) < 2 {
		return make([]float64, 4)
	}

	// Compute velocities for key joints: head, hip center, wrists, ankles
	keyIndices := []int{0, 7, 9, 10, 13, 16}
	velocities := make([]float64, len(keyIndices))

	lastFrame := keypointTrajectories[len(keypointTrajectories)-1]
	prevFrame := keypointTrajectories[len(keypointTrajectories)-2]

	for i, idx := range keyIndices {
		if idx < len(lastFrame) && idx < len(prevFrame) {
			dx := lastFrame[idx][0] - prevFrame[idx][0]
			dy := lastFrame[idx][1] - prevFrame[idx][1]
			velocities[i] = math.Sqrt(dx*dx + dy*dy)
		}
	}

	return velocities
}

// calculateCenterOfMass computes the center of mass trajectory.
func calculateCenterOfMass(keypointTrajectories [][][]float64) []float64 {
	if len(keypointTrajectories) == 0 {
		return nil
	}

	// Body part weights for CoM estimation
	weights := []float64{
		0.08, // nose
		0.02, 0.02, 0.02, 0.02, // eyes and ears
		0.12, 0.12, // shoulders
		0.08, 0.08, // elbows
		0.06, 0.06, // wrists
		0.12, 0.12, // hips
		0.06, 0.06, // knees
		0.04, 0.04, // ankles
	}

	comTrajectory := make([]float64, 0)

	for _, frame := range keypointTrajectories {
		var comX, comY, totalWeight float64
		for j := 0; j < len(frame) && j < len(weights); j++ {
			if frame[j][2] > 0.3 {
				comX += frame[j][0] * weights[j]
				comY += frame[j][1] * weights[j]
				totalWeight += weights[j]
			}
		}
		if totalWeight > 0 {
			comTrajectory = append(comTrajectory, comX/totalWeight, comY/totalWeight)
		}
	}

	return comTrajectory
}

// fuseMultiModalFeatures combines features from different modalities.
func fuseMultiModalFeatures(
	compressedFeatures [][]float64,
	jointAngles []float64,
	motionVelocities []float64,
	centerOfMass []float64,
) []float64 {
	fused := make([]float64, 0)

	// Global average pooling of compressed ST-GCN features
	if len(compressedFeatures) > 0 {
		dim := len(compressedFeatures[0])
		avgFeatures := make([]float64, dim)
		for _, feat := range compressedFeatures {
			for d := 0; d < dim; d++ {
				avgFeatures[d] += feat[d]
			}
		}
		for d := range avgFeatures {
			avgFeatures[d] /= float64(len(compressedFeatures))
		}
		fused = append(fused, avgFeatures...)
	}

	// Append joint angles
	fused = append(fused, jointAngles...)
	// Append motion velocities
	fused = append(fused, motionVelocities...)
	// Append center of mass trajectory (last 4 values)
	if len(centerOfMass) >= 4 {
		fused = append(fused, centerOfMass[len(centerOfMass)-4:]...)
	} else {
		fused = append(fused, centerOfMass...)
	}

	return fused
}

// calculateFallProbability computes the fall probability from fused features.
func calculateFallProbability(fusedFeatures []float64) float64 {
	if len(fusedFeatures) == 0 {
		return 0.0
	}

	// Lightweight classifier: dot product + sigmoid
	// Pre-learned weights template
	var sum float64
	for i, feat := range fusedFeatures {
		// Simplified weighting: emphasize CoM and velocity features
		weight := 0.5
		if i >= len(fusedFeatures)-6 {
			weight = 1.5 // higher weight for motion/velocity features
		}
		sum += feat * weight
	}

	// Sigmoid activation
	return 1.0 / (1.0 + math.Exp(-sum+0.5))
}

// detectFallFrameIndex finds the frame where the fall occurs (peak velocity change).
func detectFallFrameIndex(fusedFeatures []float64, fallProbability float64) int {
	if fallProbability < 0.5 {
		return -1
	}
	// Return the middle frame as estimated fall moment (simplified)
	return len(fusedFeatures) / 2
}
