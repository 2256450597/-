// Package inference provides lightweight model inference engine with
// resource-aware scheduling for edge devices.
package inference

import (
	"math"

	"github.com/fall-detection/lightweight-temporal-system/internal/models"
)

// LightweightInferenceScheduler performs resource-aware model inference,
// dynamically selecting model complexity and frame sampling rate based on
// current CPU usage and target FPS constraints.
func LightweightInferenceScheduler(
	frameData [][]float32,
	performanceMode string,
	currentCPUUsage, targetFPS float32,
	modelRegistry map[string]interface{},
) ([]models.Keypoint, map[string]float32) {
	if frameData == nil || len(frameData) == 0 {
		return nil, map[string]float32{"error": 1.0}
	}

	// Resource status assessment
	resourceStatus := "normal"
	if currentCPUUsage > 80.0 {
		resourceStatus = "high"
	} else if currentCPUUsage < 30.0 {
		resourceStatus = "low"
	}

	// Model selection strategy
	selectedModel := "balanced"
	if performanceMode == "power_saving" {
		selectedModel = "lite"
	} else if performanceMode == "high_accuracy" && resourceStatus != "high" {
		selectedModel = "accurate"
	}

	// Dynamic frame sampling
	processThisFrame := true
	frameSkipFactor := 0

	if targetFPS < 15.0 && resourceStatus == "high" {
		frameSkipFactor = 2
	} else if targetFPS < 10.0 {
		frameSkipFactor = 3
	}

	// Frame sampling logic (static counter simulated)
	staticFrameCounter := 0
	staticFrameCounter++
	if frameSkipFactor > 0 && staticFrameCounter%(frameSkipFactor+1) != 0 {
		processThisFrame = false
	}

	var keypoints []models.Keypoint
	var metrics map[string]float32

	if processThisFrame {
		height := len(frameData)
		width := len(frameData[0])

		// Lightweight pose estimation (simulated 17-joint detection)
		keypoints = make([]models.Keypoint, 17)
		jointNames := models.JointNames()

		// Detection based on color/motion features per model type
		for i := 0; i < 17; i++ {
			var x, y, conf float32

			switch selectedModel {
			case "lite":
				// Lite model: heuristic positions with noise
				x = float32(width)/2.0 + float32(i-8)*float32(width)/20.0
				y = float32(height)/2.0 + float32((i%3)-1)*float32(height)/10.0
				conf = 0.7 - float32(i)*0.02

			case "accurate":
				// Accurate model: image gradient-based detection
				gradSum := float32(0.0)
				sampleCount := 0
				sampleX := float32(width)/2.0 + float32(i-8)*float32(width)/15.0
				sampleY := float32(height)/2.0 + float32((i%4)-2)*float32(height)/12.0
				ix, iy := int(sampleX), int(sampleY)

				for dy := -2; dy <= 2; dy++ {
					for dx := -2; dx <= 2; dx++ {
						py := iy + dy
						px := ix + dx
						if py >= 0 && py < height && px >= 0 && px < width {
							if px+1 < width {
								grad := math.Abs(float64(frameData[py][(px+1)*3] - frameData[py][px*3]))
								gradSum += float32(grad)
								sampleCount++
							}
						}
					}
				}
				if sampleCount > 0 {
					gradAvg := gradSum / float32(sampleCount)
					x = sampleX + float32(math.Sin(float64(i))*3.0)
					y = sampleY + float32(math.Cos(float64(i))*3.0)
					conf = float32(math.Min(0.95, float64(gradAvg*5.0+0.3)))
				} else {
					x = sampleX
					y = sampleY
					conf = 0.5
				}

			default:
				// Balanced model
				x = float32(width)/2.0 + float32(i-8)*float32(width)/17.0
				y = float32(height)/2.0 + float32((i%3)-1)*float32(height)/8.0
				conf = 0.8 - float32(i)*0.015
			}

			// Boundary constraints
			if x < 0 {
				x = 0
			} else if x >= float32(width) {
				x = float32(width) - 1
			}
			if y < 0 {
				y = 0
			} else if y >= float32(height) {
				y = float32(height) - 1
			}

			keypoints[i] = models.Keypoint{
				X:          x,
				Y:          y,
				Confidence: conf,
				Label:      jointNames[i],
			}
		}

		// Resource usage estimation
		estimatedCPU := float32(5.0)
		if selectedModel == "accurate" {
			estimatedCPU = 12.0
		} else if selectedModel == "lite" {
			estimatedCPU = 3.0
		}

		if resourceStatus == "high" {
			estimatedCPU *= 0.8
		}

		modelCode := map[string]float32{"lite": 0.0, "balanced": 1.0, "accurate": 2.0}[selectedModel]
		resourceCode := map[string]float32{"low": 0.0, "normal": 1.0, "high": 2.0}[resourceStatus]

		metrics = map[string]float32{
			"model_used":        modelCode,
			"cpu_estimated":     estimatedCPU,
			"frame_processed":   1.0,
			"frame_skip_factor": float32(frameSkipFactor),
			"resource_status":   resourceCode,
		}
	} else {
		// Frame skipped
		keypoints = nil
		metrics = map[string]float32{
			"frame_processed": 0.0,
			"cpu_estimated":   0.5,
		}
	}

	return keypoints, metrics
}
