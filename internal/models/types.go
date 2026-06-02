// Package models defines shared data types and structures used across the system.
package models

import "time"

// Keypoint represents a single human body keypoint with position and confidence.
type Keypoint struct {
	X          float32 `json:"x"`
	Y          float32 `json:"y"`
	Confidence float32 `json:"confidence"`
	Label      string  `json:"label"`
}

// DetectionResult holds the output of a single frame's fall detection inference.
type DetectionResult struct {
	IsFall         bool                   `json:"is_fall"`
	Confidence     float64                `json:"confidence"`
	FallFrameIndex int                    `json:"fall_frame_index"`
	Keypoints      []Keypoint             `json:"keypoints"`
	Metrics        map[string]float32     `json:"metrics"`
	SourceInfo     string                 `json:"source_info"`
	Timestamp      time.Time              `json:"timestamp"`
}

// Track represents a tracked object across frames with state information.
type Track struct {
	ID             int        `json:"id"`
	BBox           []float64  `json:"bbox"`           // [x, y, w, h]
	Keypoints      []Keypoint `json:"keypoints"`
	Appearance     []float64  `json:"appearance"`
	Age            int        `json:"age"`
	MissedFrames   int        `json:"missed_frames"`
	State          string     `json:"state"`          // "active", "occluded", "lost"
	KalmanState    []float64  `json:"kalman_state"`   // Kalman filter state vector
	KalmanCov      []float64  `json:"kalman_cov"`     // Kalman covariance matrix
	Trajectory     [][]float64 `json:"trajectory"`    // Historical positions
}

// FeedbackSample represents a user-provided or auto-generated training sample.
type FeedbackSample struct {
	ClipData    [][][]float64 `json:"clip_data"`
	Label       string         `json:"label"`        // "fall", "normal", "ambiguous"
	SourceInfo  string         `json:"source_info"`
	Timestamp   time.Time      `json:"timestamp"`
	Confidence  float64        `json:"confidence"`
}

// TrainingSample is a labeled sample for model training.
type TrainingSample struct {
	ClipData    [][][]float64 `json:"clip_data"`
	Label       string         `json:"label"`
	SourceInfo  string         `json:"source_info"`
	Timestamp   time.Time      `json:"timestamp"`
}

// TimeRange defines a time interval.
type TimeRange struct {
	Start int `json:"start"`
	End   int `json:"end"`
}

// Graph represents a spatial-temporal graph for ST-GCN processing.
type Graph struct {
	Nodes     []Node         `json:"nodes"`
	Edges     []Edge         `json:"edges"`
	Adjacency map[int][]int  `json:"adjacency"`
}

// Node is a single node in the spatial-temporal graph.
type Node struct {
	ID        int       `json:"id"`
	Features  []float64 `json:"features"`
	Frame     int       `json:"frame"`
	JointType int       `json:"joint_type"`
}

// Edge connects two nodes in the spatial-temporal graph.
type Edge struct {
	From int    `json:"from"`
	To   int    `json:"to"`
	Type string `json:"type"` // "spatial" or "temporal"
}

// SpatialConnection defines a bone connection between two joint indices.
type SpatialConnection struct {
	From int `json:"from"`
	To   int `json:"to"`
}

// Hypothesis represents one possible tracking association hypothesis.
type Hypothesis struct {
	Assignments []Assignment `json:"assignments"`
	Score       float64       `json:"score"`
}

// Assignment links a detection to a track.
type Assignment struct {
	DetectionIdx int     `json:"detection_idx"`
	TrackIdx     int     `json:"track_idx"`
	Cost         float64 `json:"cost"`
}

// JointNames returns the standard 17 COCO-format joint names.
func JointNames() []string {
	return []string{
		"nose", "left_eye", "right_eye", "left_ear", "right_ear",
		"left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
		"left_wrist", "right_wrist", "left_hip", "right_hip",
		"left_knee", "right_knee", "left_ankle", "right_ankle",
	}
}

// KinematicChain returns the skeletal bone connections for 17-joint COCO format.
func KinematicChain() [][2]int {
	return [][2]int{
		{0, 1}, {1, 2}, {2, 3}, {1, 4}, {4, 5}, {5, 6},
		{1, 7}, {7, 8}, {8, 9}, {9, 10}, {8, 11},
		{11, 12}, {12, 13}, {8, 14}, {14, 15}, {15, 16},
	}
}

// SkeletonParents maps each joint index to its parent in the kinematic tree.
func SkeletonParents() []int {
	return []int{-1, 0, 1, 2, 1, 4, 5, 1, 7, 8, 9, 8, 11, 12, 8, 14, 15}
}

// SpatialConnectionsFromDB returns the spatial edge connections for ST-GCN.
func SpatialConnectionsFromDB() []SpatialConnection {
	chain := KinematicChain()
	conns := make([]SpatialConnection, len(chain))
	for i, c := range chain {
		conns[i] = SpatialConnection{From: c[0], To: c[1]}
	}
	return conns
}

// DefaultConfig returns the default system configuration parameters.
func DefaultConfig() map[string]float32 {
	return map[string]float32{
		"window_length":        45.0,
		"enhance_strength":     1.0,
		"confidence_threshold": 0.68,
		"keypoint_tolerance":   0.30,
		"detection_threshold":  0.65,
		"sensitivity":          0.50,
		"target_fps":           15.0,
	}
}
