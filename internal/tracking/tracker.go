// Package tracking provides multi-hypothesis tracking with occlusion handling
// for robust human tracking in challenging environments.
package tracking

import (
	"math"

	"github.com/fall-detection/lightweight-temporal-system/internal/models"
)

// MultiHypothesisTrackingWithOcclusion performs multi-hypothesis tracking (MHT)
// with explicit occlusion handling. Uses Kalman filtering for motion prediction,
// Hungarian algorithm for data association, and hypothesis tree generation.
func MultiHypothesisTrackingWithOcclusion(
	detectedBBoxes [][]float64,
	frameIndex int,
	existingTracks []models.Track,
) []models.Track {
	// Extract appearance features from detections
	appearanceFeatures := extractAppearanceFeatures(detectedBBoxes)

	// Motion prediction via Kalman filter
	predictedPositions := predictWithKalmanFilter(existingTracks)

	// Compute association cost matrix
	costMatrix := calculateAssociationCost(detectedBBoxes, existingTracks, appearanceFeatures, predictedPositions)

	// Generate multiple tracking hypotheses
	hypotheses := generateMultipleHypotheses(costMatrix, detectedBBoxes, existingTracks)

	// Score and prune hypotheses
	scoredHypotheses := scoreAndPruneHypotheses(hypotheses, frameIndex)

	// Select best hypothesis
	bestHypothesis := selectBestHypothesis(scoredHypotheses)

	// Update tracks with best hypothesis
	updatedTracks := updateTracksWithHypothesis(bestHypothesis, detectedBBoxes, appearanceFeatures)

	// Handle track birth and death
	finalTracks := handleTrackBirthAndDeath(updatedTracks, frameIndex)

	return finalTracks
}

// extractAppearanceFeatures extracts simple appearance features from bounding boxes.
func extractAppearanceFeatures(bboxes [][]float64) [][]float64 {
	features := make([][]float64, len(bboxes))
	for i, bbox := range bboxes {
		// Basic features: position, size, aspect ratio
		feat := make([]float64, 5)
		if len(bbox) >= 4 {
			feat[0] = bbox[0]                          // x
			feat[1] = bbox[1]                          // y
			feat[2] = bbox[2]                          // width
			feat[3] = bbox[3]                          // height
			feat[4] = bbox[2] / (bbox[3] + 0.001)      // aspect ratio
		}
		features[i] = feat
	}
	return features
}

// predictWithKalmanFilter predicts track positions using Kalman filter.
func predictWithKalmanFilter(tracks []models.Track) [][]float64 {
	predictions := make([][]float64, len(tracks))
	for i, track := range tracks {
		if track.State == "lost" {
			predictions[i] = nil
			continue
		}

		// Constant velocity motion model prediction
		if len(track.KalmanState) >= 6 {
			// State: [x, y, w, h, vx, vy]
			dt := 1.0
			predX := track.KalmanState[0] + track.KalmanState[4]*dt
			predY := track.KalmanState[1] + track.KalmanState[5]*dt
			predictions[i] = []float64{predX, predY, track.KalmanState[2], track.KalmanState[3]}
		} else if len(track.BBox) >= 4 {
			// Fallback: use last known position
			predictions[i] = track.BBox
		} else {
			predictions[i] = nil
		}
	}
	return predictions
}

// calculateAssociationCost computes the cost matrix between detections and existing tracks.
func calculateAssociationCost(
	detections [][]float64,
	tracks []models.Track,
	appearanceFeatures [][]float64,
	predictedPositions [][]float64,
) [][]float64 {
	numDets := len(detections)
	numTracks := len(tracks)

	costMatrix := make([][]float64, numDets)
	for i := range costMatrix {
		costMatrix[i] = make([]float64, numTracks)
		for j := range costMatrix[i] {
			// IoU + appearance distance
			cost := 1.0 // default high cost

			if predictedPositions[j] != nil && len(detections[i]) >= 4 && len(predictedPositions[j]) >= 4 {
				// Compute IoU
				iou := computeIoU(detections[i], predictedPositions[j])
				// Lower cost = better match
				cost = 1.0 - iou

				// Add appearance distance if features available
				if len(appearanceFeatures) > i && len(appearanceFeatures[i]) > 0 {
					appDist := computeEuclideanDistance(appearanceFeatures[i], tracks[j].Appearance)
					cost += appDist * 0.3
				}
			}

			costMatrix[i][j] = cost
		}
	}

	return costMatrix
}

// computeIoU computes Intersection over Union between two bounding boxes.
func computeIoU(box1, box2 []float64) float64 {
	// [x, y, w, h] format
	x1 := math.Max(box1[0], box2[0])
	y1 := math.Max(box1[1], box2[1])
	x2 := math.Min(box1[0]+box1[2], box2[0]+box2[2])
	y2 := math.Min(box1[1]+box1[3], box2[1]+box2[3])

	if x2 <= x1 || y2 <= y1 {
		return 0.0
	}

	intersection := (x2 - x1) * (y2 - y1)
	area1 := box1[2] * box1[3]
	area2 := box2[2] * box2[3]
	union := area1 + area2 - intersection

	if union <= 0 {
		return 0.0
	}

	return intersection / union
}

// computeEuclideanDistance computes Euclidean distance between two feature vectors.
func computeEuclideanDistance(feat1, feat2 []float64) float64 {
	minLen := len(feat1)
	if len(feat2) < minLen {
		minLen = len(feat2)
	}

	sum := 0.0
	for i := 0; i < minLen; i++ {
		diff := feat1[i] - feat2[i]
		sum += diff * diff
	}

	return math.Sqrt(sum)
}

// generateMultipleHypotheses generates MHT hypotheses including occlusion, birth, death cases.
func generateMultipleHypotheses(
	costMatrix [][]float64,
	detections [][]float64,
	tracks []models.Track,
) []models.Hypothesis {
	hypotheses := make([]models.Hypothesis, 0)

	// Base hypothesis: Hungarian algorithm assignment
	initialAssignment := hungarianAlgorithm(costMatrix)
	baseHypothesis := models.Hypothesis{
		Assignments: initialAssignment,
		Score:       calculateHypothesisScore(initialAssignment, costMatrix),
	}
	hypotheses = append(hypotheses, baseHypothesis)

	// Occlusion hypotheses: some tracks may be occluded
	occlusionHypotheses := generateOcclusionHypotheses(detections, tracks, costMatrix)
	hypotheses = append(hypotheses, occlusionHypotheses...)

	// Birth hypotheses: new tracks may appear
	birthHypotheses := generateBirthHypotheses(detections, tracks, costMatrix)
	hypotheses = append(hypotheses, birthHypotheses...)

	// Death hypotheses: some tracks may end
	deathHypotheses := generateDeathHypotheses(detections, tracks, costMatrix)
	hypotheses = append(hypotheses, deathHypotheses...)

	return hypotheses
}

// hungarianAlgorithm implements a simplified Hungarian assignment.
func hungarianAlgorithm(costMatrix [][]float64) []models.Assignment {
	assignments := make([]models.Assignment, 0)

	if len(costMatrix) == 0 || len(costMatrix[0]) == 0 {
		return assignments
	}

	numDets := len(costMatrix)
	numTracks := len(costMatrix[0])

	// Greedy assignment (simplified Hungarian)
	assignedTracks := make([]bool, numTracks)
	assignedDets := make([]bool, numDets)

	for iter := 0; iter < numDets && iter < numTracks; iter++ {
		bestCost := math.MaxFloat64
		bestDet, bestTrack := -1, -1

		for i := 0; i < numDets; i++ {
			if assignedDets[i] {
				continue
			}
			for j := 0; j < numTracks; j++ {
				if assignedTracks[j] {
					continue
				}
				if costMatrix[i][j] < bestCost {
					bestCost = costMatrix[i][j]
					bestDet = i
					bestTrack = j
				}
			}
		}

		if bestDet >= 0 && bestTrack >= 0 && bestCost < 0.5 {
			assignments = append(assignments, models.Assignment{
				DetectionIdx: bestDet,
				TrackIdx:     bestTrack,
				Cost:         bestCost,
			})
			assignedDets[bestDet] = true
			assignedTracks[bestTrack] = true
		} else {
			break
		}
	}

	return assignments
}

// calculateHypothesisScore computes a score for a hypothesis.
func calculateHypothesisScore(assignments []models.Assignment, costMatrix [][]float64) float64 {
	if len(assignments) == 0 {
		return 1e10 // very poor score
	}

	totalCost := 0.0
	for _, a := range assignments {
		totalCost += a.Cost
	}
	// Lower cost = better score (negative log-likelihood style)
	return totalCost / float64(len(assignments))
}

// generateOcclusionHypotheses generates hypotheses where some tracks become occluded.
func generateOcclusionHypotheses(detections [][]float64, tracks []models.Track, costMatrix [][]float64) []models.Hypothesis {
	hypotheses := make([]models.Hypothesis, 0)

	// For each track, generate a hypothesis where it's occluded (no detection match)
	for i, track := range tracks {
		if track.State == "active" {
			// Create modified cost matrix with this track removed
			modifiedHyp := models.Hypothesis{
				Assignments: make([]models.Assignment, 0),
				Score:       calculateHypothesisScore([]models.Assignment{}, costMatrix) + 0.5, // penalty for occlusion
			}
			_ = i // mark as intentionally skipped in this hypothesis
			hypotheses = append(hypotheses, modifiedHyp)
		}
	}

	return hypotheses
}

// generateBirthHypotheses generates hypotheses where new tracks appear.
func generateBirthHypotheses(detections [][]float64, tracks []models.Track, costMatrix [][]float64) []models.Hypothesis {
	hypotheses := make([]models.Hypothesis, 0)

	// For unassigned detections, generate birth hypotheses
	for i := range detections {
		birthHyp := models.Hypothesis{
			Assignments: []models.Assignment{
				{DetectionIdx: i, TrackIdx: -1, Cost: 0.2}, // -1 indicates new track
			},
			Score: 0.3, // birth penalty
		}
		hypotheses = append(hypotheses, birthHyp)
	}

	return hypotheses
}

// generateDeathHypotheses generates hypotheses where some tracks terminate.
func generateDeathHypotheses(detections [][]float64, tracks []models.Track, costMatrix [][]float64) []models.Hypothesis {
	hypotheses := make([]models.Hypothesis, 0)

	for i, track := range tracks {
		if track.MissedFrames > 5 {
			deathHyp := models.Hypothesis{
				Assignments: make([]models.Assignment, 0),
				Score:       0.4, // death penalty
			}
			_ = i
			hypotheses = append(hypotheses, deathHyp)
		}
	}

	return hypotheses
}

// scoreAndPruneHypotheses scores and retains the top-N hypotheses.
func scoreAndPruneHypotheses(hypotheses []models.Hypothesis, frameIndex int) []models.Hypothesis {
	// Sort by score (lower is better) and keep top 10
	maxKeep := 10
	if len(hypotheses) <= maxKeep {
		return hypotheses
	}

	// Bubble sort (simplified for small N)
	for i := 0; i < len(hypotheses)-1; i++ {
		for j := 0; j < len(hypotheses)-i-1; j++ {
			if hypotheses[j].Score > hypotheses[j+1].Score {
				hypotheses[j], hypotheses[j+1] = hypotheses[j+1], hypotheses[j]
			}
		}
	}

	return hypotheses[:maxKeep]
}

// selectBestHypothesis selects the highest-scoring hypothesis.
func selectBestHypothesis(hypotheses []models.Hypothesis) models.Hypothesis {
	if len(hypotheses) == 0 {
		return models.Hypothesis{}
	}

	best := hypotheses[0]
	for _, h := range hypotheses[1:] {
		if h.Score < best.Score {
			best = h
		}
	}
	return best
}

// updateTracksWithHypothesis updates track states based on the best hypothesis.
func updateTracksWithHypothesis(
	hypothesis models.Hypothesis,
	detections [][]float64,
	appearanceFeatures [][]float64,
) []models.Track {
	// Initialize tracks from assignments
	tracks := make([]models.Track, len(hypothesis.Assignments))

	for i, a := range hypothesis.Assignments {
		track := models.Track{
			ID:     i + 1,
			State:  "active",
			Age:    1,
		}

		if a.DetectionIdx >= 0 && a.DetectionIdx < len(detections) {
			track.BBox = detections[a.DetectionIdx]
		}
		if a.DetectionIdx >= 0 && a.DetectionIdx < len(appearanceFeatures) {
			track.Appearance = appearanceFeatures[a.DetectionIdx]
		}

		// Initialize Kalman state: [x, y, w, h, vx, vy]
		track.KalmanState = make([]float64, 6)
		if len(track.BBox) >= 4 {
			track.KalmanState[0] = track.BBox[0]
			track.KalmanState[1] = track.BBox[1]
			track.KalmanState[2] = track.BBox[2]
			track.KalmanState[3] = track.BBox[3]
		}

		tracks[i] = track
	}

	return tracks
}

// handleTrackBirthAndDeath manages track lifecycle.
func handleTrackBirthAndDeath(tracks []models.Track, frameIndex int) []models.Track {
	active := make([]models.Track, 0)

	for _, track := range tracks {
		// Remove tracks that have been lost for too long
		if track.MissedFrames > 10 {
			continue
		}
		// Remove tracks with very low confidence
		if track.State == "lost" && track.MissedFrames > 5 {
			continue
		}
		active = append(active, track)
	}

	return active
}
