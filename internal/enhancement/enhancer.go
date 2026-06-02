// Package enhancement provides adaptive image enhancement algorithms for low-light
// and challenging visual environments. Implements Retinex-based enhancement, CLAHE,
// multi-frame temporal fusion, and noise-aware processing.
package enhancement

import (
	"math"

	"github.com/fall-detection/lightweight-temporal-system/internal/models"
)

// EnhancementMetrics holds the result metrics from image enhancement operations.
type EnhancementMetrics struct {
	Status           float32 `json:"status"`
	Gain             float32 `json:"gain"`
	EstimatedLux     float32 `json:"estimated_lux"`
	StrengthApplied  float32 `json:"strength_applied"`
	QualityScore     float64 `json:"quality_score"`
	NoiseLevel       float64 `json:"noise_level"`
	MeanBrightness   float64 `json:"mean_brightness"`
}

// AdaptiveImageEnhancement performs adaptive image enhancement based on
// estimated ambient lighting conditions. Uses Retinex-based single-scale
// enhancement for low-light frames and temporal denoising across frames.
func AdaptiveImageEnhancement(
	frameData [][]float32,
	ambientLightLux float32,
	previousEnhancedFrames [][][]float32,
) ([][]float32, EnhancementMetrics) {
	if frameData == nil || len(frameData) == 0 {
		return nil, EnhancementMetrics{Status: 0.0, Gain: 0.0}
	}

	height := len(frameData)
	rowLen := len(frameData[0])
	// Support both grayscale (width = rowLen) and RGB-interleaved (width = rowLen/3)
	width := rowLen
	if rowLen%3 == 0 && rowLen > height*2 {
		// Likely RGB interleaved format (3 values per pixel)
		width = rowLen / 3
	}

	enhancedFrame := make([][]float32, height)
	for i := range enhancedFrame {
		enhancedFrame[i] = make([]float32, rowLen)
	}

	// Fast block-level illumination estimation
	blockSize := 16
	estimatedLux := ambientLightLux

	if ambientLightLux < 0 {
		totalLuminance := float32(0.0)
		blockCount := 0

		for y := 0; y < height; y += blockSize {
			for x := 0; x < width; x += blockSize {
				blockLum := float32(0.0)
				pixelCount := 0

				for by := y; by < y+blockSize && by < height; by++ {
					for bx := x; bx < x+blockSize && bx < width; bx++ {
						r := frameData[by][bx*3]
						g := frameData[by][bx*3+1]
						b := frameData[by][bx*3+2]
						lum := 0.299*r + 0.587*g + 0.114*b
						blockLum += lum
						pixelCount++
					}
				}
				if pixelCount > 0 {
					totalLuminance += blockLum / float32(pixelCount)
					blockCount++
				}
			}
		}
		if blockCount > 0 {
			estimatedLux = totalLuminance / float32(blockCount) * 100.0
		}
	}

	// Dynamic enhancement strategy selection
	enhancementStrength := float32(1.0)

	if estimatedLux < 20.0 {
		// Severe low-light: apply Retinex-based single-scale enhancement
		enhancementStrength = 2.5 - (estimatedLux / 20.0 * 1.5)

		for y := 0; y < height; y++ {
			for x := 0; x < width; x++ {
				idx := x * 3
				r := frameData[y][idx]
				g := frameData[y][idx+1]
				b := frameData[y][idx+2]

				logR := float32(math.Log(float64(r + 0.01)))
				logG := float32(math.Log(float64(g + 0.01)))
				logB := float32(math.Log(float64(b + 0.01)))
				avg := (r + g + b) / 3.0
				logAvg := float32(math.Log(float64(avg + 0.01)))

				newR := (logR - logAvg + 1.0) * enhancementStrength
				newG := (logG - logAvg + 1.0) * enhancementStrength
				newB := (logB - logAvg + 1.0) * enhancementStrength

				// Temporal denoising with previous frames
				if previousEnhancedFrames != nil && len(previousEnhancedFrames) >= 2 {
					prev1 := previousEnhancedFrames[len(previousEnhancedFrames)-1][y][idx : idx+3]
					prev2 := previousEnhancedFrames[len(previousEnhancedFrames)-2][y][idx : idx+3]
					newR = (newR + prev1[0]*0.5 + prev2[0]*0.3) / 1.8
					newG = (newG + prev1[1]*0.5 + prev2[1]*0.3) / 1.8
					newB = (newB + prev1[2]*0.5 + prev2[2]*0.3) / 1.8
				}

				enhancedFrame[y][idx] = clampFloat32(newR, 0.0, 1.0)
				enhancedFrame[y][idx+1] = clampFloat32(newG, 0.0, 1.0)
				enhancedFrame[y][idx+2] = clampFloat32(newB, 0.0, 1.0)
			}
		}
	} else {
		// Adequate lighting: pass-through with minimal processing
		for y := 0; y < height; y++ {
			for x := 0; x < width; x++ {
				idx := x * 3
				enhancedFrame[y][idx] = frameData[y][idx]
				enhancedFrame[y][idx+1] = frameData[y][idx+1]
				enhancedFrame[y][idx+2] = frameData[y][idx+2]
			}
		}
	}

	// Compute effectiveness metrics
	originalBrightness := float32(0.0)
	enhancedBrightness := float32(0.0)

	for y := 0; y < height; y += 4 {
		for x := 0; x < width; x += 4 {
			idx := x * 3
			originalBrightness += 0.299*frameData[y][idx] + 0.587*frameData[y][idx+1] + 0.114*frameData[y][idx+2]
			enhancedBrightness += 0.299*enhancedFrame[y][idx] + 0.587*enhancedFrame[y][idx+1] + 0.114*enhancedFrame[y][idx+2]
		}
	}

	totalPixels := (height / 4) * (width / 4)
	brightnessGain := float32(0.0)

	if originalBrightness > 0 && totalPixels > 0 {
		avgOriginal := originalBrightness / float32(totalPixels)
		avgEnhanced := enhancedBrightness / float32(totalPixels)
		brightnessGain = (avgEnhanced - avgOriginal) / avgOriginal
	}

	metrics := EnhancementMetrics{
		Status:          1.0,
		Gain:            brightnessGain,
		EstimatedLux:    estimatedLux,
		StrengthApplied: enhancementStrength,
	}

	return enhancedFrame, metrics
}

// AdaptivePreprocessingForLowLight evaluates frame quality and applies
// scene-adaptive preprocessing including CLAHE for mild low-light,
// Retinex for moderate, and multi-frame denoising for severe conditions.
func AdaptivePreprocessingForLowLight(
	frameData []float64,
	frameWidth, frameHeight int,
	sceneLuxRange map[string][]int,
) ([]float64, float64) {
	enhancedFrame := make([]float64, len(frameData))
	copy(enhancedFrame, frameData)

	// Convert to grayscale
	grayFrame := make([]float64, frameWidth*frameHeight)
	for i := 0; i < len(grayFrame); i++ {
		r := frameData[i*3]
		g := frameData[i*3+1]
		b := frameData[i*3+2]
		grayFrame[i] = 0.299*r + 0.587*g + 0.114*b
	}

	// Global brightness statistics
	totalPixels := float64(frameWidth * frameHeight)
	sumGray := 0.0
	for _, val := range grayFrame {
		sumGray += val
	}
	meanBrightness := sumGray / totalPixels

	varianceSum := 0.0
	for _, val := range grayFrame {
		diff := val - meanBrightness
		varianceSum += diff * diff
	}
	brightnessStdDev := math.Sqrt(varianceSum / totalPixels)

	// Local contrast analysis
	gridSize := 8
	gridRows := frameHeight / gridSize
	gridCols := frameWidth / gridSize
	localContrastSum := 0.0

	for r := 0; r < gridRows; r++ {
		for c := 0; c < gridCols; c++ {
			localMin := math.MaxFloat64
			localMax := -math.MaxFloat64

			for i := r * gridSize; i < (r+1)*gridSize && i < frameHeight; i++ {
				for j := c * gridSize; j < (c+1)*gridSize && j < frameWidth; j++ {
					val := grayFrame[i*frameWidth+j]
					if val < localMin {
						localMin = val
					}
					if val > localMax {
						localMax = val
					}
				}
			}
			if localMax > localMin {
				localContrastSum += (localMax - localMin) / (localMax + localMin + 0.001)
			}
		}
	}
	localContrastAvg := localContrastSum / float64(gridRows*gridCols)

	// Histogram entropy
	histogram := make([]int, 256)
	for _, val := range grayFrame {
		bin := int(math.Floor(val * 255.0))
		if bin < 0 {
			bin = 0
		}
		if bin > 255 {
			bin = 255
		}
		histogram[bin]++
	}

	entropy := 0.0
	for _, count := range histogram {
		if count > 0 {
			prob := float64(count) / totalPixels
			entropy -= prob * math.Log2(prob)
		}
	}

	// Quality score: weighted combination of brightness, contrast, local contrast, entropy
	qualityScore := 0.4*(meanBrightness/255.0) + 0.3*(brightnessStdDev/128.0) +
		0.2*localContrastAvg + 0.1*(entropy/8.0)

	// Determine low-light severity level
	estimatedLux := meanBrightness * 100.0
	var lowLightLevel string

	_ = float64(sceneLuxRange["bedroom_night"][0]) // low threshold reserved
	bedroomNightHigh := float64(sceneLuxRange["bedroom_night"][1])
	livingRoomLow := float64(sceneLuxRange["living_room"][0])
	livingRoomHigh := float64(sceneLuxRange["living_room"][1])

	switch {
	case estimatedLux < bedroomNightHigh:
		lowLightLevel = "severe"
	case estimatedLux >= bedroomNightHigh && estimatedLux < livingRoomLow:
		lowLightLevel = "moderate"
	case estimatedLux >= livingRoomLow && estimatedLux < livingRoomHigh:
		lowLightLevel = "mild"
	default:
		lowLightLevel = "normal"
	}

	switch lowLightLevel {
	case "mild":
		// CLAHE (Contrast Limited Adaptive Histogram Equalization)
		clipLimit := 2.0
		tileGridSize := 8
		tilesX := frameWidth / tileGridSize
		tilesY := frameHeight / tileGridSize

		tileHistograms := make([][]int, tilesX*tilesY)
		for i := range tileHistograms {
			tileHistograms[i] = make([]int, 256)
		}

		// Build tile histograms
		for y := 0; y < frameHeight; y++ {
			for x := 0; x < frameWidth; x++ {
				tileX := x / tileGridSize
				tileY := y / tileGridSize
				tileIdx := tileY*tilesX + tileX
				bin := int(math.Floor(grayFrame[y*frameWidth+x] * 255.0))
				if bin >= 0 && bin < 256 {
					tileHistograms[tileIdx][bin]++
				}
			}
		}

		// Apply CLAHE per tile
		for idx, hist := range tileHistograms {
			totalPixelsTile := float64(tileGridSize * tileGridSize)

			// Clip and redistribute
			clippedCount := 0
			for bin, count := range hist {
				if float64(count) > totalPixelsTile*clipLimit {
					clippedCount += count - int(totalPixelsTile*clipLimit)
					hist[bin] = int(totalPixelsTile * clipLimit)
				}
			}
			redistributedPerBin := clippedCount / 256
			for bin := range hist {
				hist[bin] += redistributedPerBin
			}

			// CDF computation
			sum := 0
			cdf := make([]int, 256)
			for bin, count := range hist {
				sum += count
				cdf[bin] = sum
			}

			cdfMin := 0
			for _, val := range cdf {
				if val > 0 {
					cdfMin = val
					break
				}
			}

			scale := 255.0 / float64(sum-cdfMin)
			for yTile := 0; yTile < tileGridSize; yTile++ {
				for xTile := 0; xTile < tileGridSize; xTile++ {
					globalY := (idx/tilesX)*tileGridSize + yTile
					globalX := (idx%tilesX)*tileGridSize + xTile
					if globalY < frameHeight && globalX < frameWidth {
						oldVal := grayFrame[globalY*frameWidth+globalX]
						bin := int(math.Floor(oldVal * 255.0))
						if bin >= 0 && bin < 256 {
							newVal := float64(cdf[bin]-cdfMin) * scale / 255.0
							for c := 0; c < 3; c++ {
								channelIdx := (globalY*frameWidth+globalX)*3 + c
								if oldVal > 0.001 {
									enhancedFrame[channelIdx] = enhancedFrame[channelIdx] / (oldVal + 0.001) * newVal
								}
							}
						}
					}
				}
			}
		}

	case "moderate":
		// Retinex decomposition with Gaussian illumination estimation
		sigma := 15.0
		kernelSize := 5
		halfSize := kernelSize / 2

		// Gaussian kernel
		kernel := make([]float64, kernelSize*kernelSize)
		sumKernel := 0.0
		for i := -halfSize; i <= halfSize; i++ {
			for j := -halfSize; j <= halfSize; j++ {
				idx := (i+halfSize)*kernelSize + (j + halfSize)
				kernel[idx] = math.Exp(-(float64(i*i+j*j)) / (2.0 * sigma * sigma))
				sumKernel += kernel[idx]
			}
		}
		for i := range kernel {
			kernel[i] /= sumKernel
		}

		// Estimate illumination via Gaussian blur
		tempBuffer := make([]float64, len(grayFrame))
		copy(tempBuffer, grayFrame)

		for y := halfSize; y < frameHeight-halfSize; y++ {
			for x := halfSize; x < frameWidth-halfSize; x++ {
				sum := 0.0
				for ky := -halfSize; ky <= halfSize; ky++ {
					for kx := -halfSize; kx <= halfSize; kx++ {
						kernelVal := kernel[(ky+halfSize)*kernelSize+(kx+halfSize)]
						pixelVal := grayFrame[(y+ky)*frameWidth+(x+kx)]
						sum += kernelVal * pixelVal
					}
				}
				tempBuffer[y*frameWidth+x] = sum
			}
		}

		// Retinex enhancement
		for idx := range grayFrame {
			illumination := tempBuffer[idx]
			if illumination < 0.01 {
				illumination = 0.01
			}
			reflectance := grayFrame[idx] / illumination
			enhancedReflectance := math.Pow(reflectance, 0.7)
			newGray := illumination * enhancedReflectance
			scale := newGray / (grayFrame[idx] + 0.001)
			for c := 0; c < 3; c++ {
				channelIdx := idx*3 + c
				enhancedFrame[channelIdx] = enhancedFrame[channelIdx] * scale
			}
		}

	case "severe":
		// Multi-frame temporal accumulation + Wiener-like denoising
		numFramesForDenoising := 3
		accumulatedFrame := make([]float64, len(frameData))
		copy(accumulatedFrame, frameData)

		for f := 1; f < numFramesForDenoising; f++ {
			weight := 1.0 / float64(f+1)
			for i := range accumulatedFrame {
				accumulatedFrame[i] = accumulatedFrame[i]*(1.0-weight) + frameData[i]*weight
			}
		}
		copy(enhancedFrame, accumulatedFrame)

		// Wiener-like pixel shrinkage
		noiseVariance := 0.01
		for i := 0; i < len(enhancedFrame); i += 3 {
			r := enhancedFrame[i]
			g := enhancedFrame[i+1]
			b := enhancedFrame[i+2]

			mean := (r + g + b) / 3.0
			varX := ((r-mean)*(r-mean) + (g-mean)*(g-mean) + (b-mean)*(b-mean)) / 3.0
			shrinkage := varX / (varX + noiseVariance)

			enhancedFrame[i] = mean + (r-mean)*shrinkage
			enhancedFrame[i+1] = mean + (g-mean)*shrinkage
			enhancedFrame[i+2] = mean + (b-mean)*shrinkage
		}
	}

	return enhancedFrame, qualityScore
}

// AdaptiveLowLightEnhancement performs multi-frame temporal fusion and
// adaptive enhancement on video frame sequences for low-light conditions.
func AdaptiveLowLightEnhancement(rawFrames [][][]float32) [][][]float32 {
	numFrames := len(rawFrames)
	if numFrames < 2 {
		return rawFrames
	}

	height := len(rawFrames[0])
	width := len(rawFrames[0][0])

	enhancedFrames := make([][][]float32, numFrames)

	// Multi-frame temporal fusion to suppress random noise
	alignedFrames := make([][][]float32, numFrames)
	for f := 0; f < numFrames; f++ {
		alignedFrames[f] = make([][]float32, height)
		for i := 0; i < height; i++ {
			alignedFrames[f][i] = make([]float32, width)
			copy(alignedFrames[f][i], rawFrames[f][i])
		}
	}

	// Fuse frames via temporal averaging
	fusedFrame := make([][]float32, height)
	for i := 0; i < height; i++ {
		fusedFrame[i] = make([]float32, width)
		for j := 0; j < width; j++ {
			var sum float32
			for f := 0; f < numFrames; f++ {
				sum += alignedFrames[f][i][j]
			}
			fusedFrame[i][j] = sum / float32(numFrames)
		}
	}

	// Global mean brightness
	globalMean := float32(0)
	for i := 0; i < height; i++ {
		for j := 0; j < width; j++ {
			globalMean += fusedFrame[i][j]
		}
	}
	globalMean /= float32(height * width)

	// Local contrast map for adaptive enhancement
	blockSize := 8
	for i := 0; i < height; i += blockSize {
		for j := 0; j < width; j += blockSize {
			blockEndI := min(i+blockSize, height)
			blockEndJ := min(j+blockSize, width)

			blockMean := float32(0)
			blockPixels := (blockEndI - i) * (blockEndJ - j)

			for bi := i; bi < blockEndI; bi++ {
				for bj := j; bj < blockEndJ; bj++ {
					blockMean += fusedFrame[bi][bj]
				}
			}
			blockMean /= float32(blockPixels)

			// Adaptive gamma based on local brightness
			localGamma := 1.0
			if blockMean < 0.3 {
				localGamma = 0.6 + float64(blockMean)*0.8
			}

			for bi := i; bi < blockEndI; bi++ {
				for bj := j; bj < blockEndJ; bj++ {
					enhancedFrames[0][bi][bj] = float32(math.Pow(float64(fusedFrame[bi][bj]), localGamma))
				}
			}
		}
	}

	return enhancedFrames
}

// AdaptiveLowLightEnhancementFull performs full-frame Retinex+CLAHE+NL-means pipeline
// on grayscale frame sequences (2D per frame: height x width).
func AdaptiveLowLightEnhancementFull(frameSequence [][][]float64) [][][]float64 {
	enhancedSequence := make([][][]float64, len(frameSequence))
	previousGamma := 1.0
	previousClipLimit := 2.0

	for frameIdx, frame := range frameSequence {
		height := len(frame)
		if height == 0 {
			enhancedSequence[frameIdx] = frame
			continue
		}
		width := len(frame[0])
		if width == 0 {
			enhancedSequence[frameIdx] = frame
			continue
		}

		// Compute global luminance statistics (frame is [][]float64: grayscale)
		totalLuminance := 0.0
		luminanceMap := make([][]float64, height)
		for i := range luminanceMap {
			luminanceMap[i] = make([]float64, width)
			copy(luminanceMap[i], frame[i])
		}

		for y := 0; y < height; y++ {
			for x := 0; x < width; x++ {
				totalLuminance += frame[y][x]
			}
		}
		meanLuminance := totalLuminance / float64(height*width)

		// Estimate noise level and compute enhancement parameters
		noiseLevel := EstimateNoiseLevel(luminanceMap)
		adaptiveGamma := calculateAdaptiveGamma(meanLuminance, noiseLevel)
		clipLimit := calculateClipLimit(meanLuminance, noiseLevel)

		// Temporal smoothing to avoid inter-frame flicker
		smoothedGamma := 0.7*adaptiveGamma + 0.3*previousGamma
		smoothedClipLimit := 0.7*clipLimit + 0.3*previousClipLimit

		// Convert to 3-channel for Retinex processing
		frame3D := convertGrayToRGB(frame)
		enhancedFrame3D := applyRetinexSeparation(frame3D, luminanceMap, smoothedGamma)
		enhancedFrame3D = applyCLAHE(enhancedFrame3D, smoothedClipLimit)
		enhancedFrame3D = applyNonLocalMeansDenoising(enhancedFrame3D, noiseLevel)

		// Convert back to grayscale for output
		enhancedFrame := convertRGBToGray(enhancedFrame3D)
		enhancedSequence[frameIdx] = enhancedFrame
		previousGamma = smoothedGamma
		previousClipLimit = smoothedClipLimit
	}

	return enhancedSequence
}

// convertGrayToRGB converts a grayscale frame [][]float64 to RGB format [][][]float64.
func convertGrayToRGB(gray [][]float64) [][][]float64 {
	height := len(gray)
	if height == 0 {
		return nil
	}
	width := len(gray[0])
	rgb := make([][][]float64, height)
	for y := 0; y < height; y++ {
		rgb[y] = make([][]float64, width)
		for x := 0; x < width; x++ {
			rgb[y][x] = []float64{gray[y][x], gray[y][x], gray[y][x]}
		}
	}
	return rgb
}

// convertRGBToGray converts an RGB frame [][][]float64 back to grayscale [][]float64.
func convertRGBToGray(rgb [][][]float64) [][]float64 {
	height := len(rgb)
	if height == 0 {
		return nil
	}
	width := len(rgb[0])
	gray := make([][]float64, height)
	for y := 0; y < height; y++ {
		gray[y] = make([]float64, width)
		for x := 0; x < width; x++ {
			if len(rgb[y][x]) >= 3 {
				gray[y][x] = 0.299*rgb[y][x][0] + 0.587*rgb[y][x][1] + 0.114*rgb[y][x][2]
			} else {
				gray[y][x] = rgb[y][x][0]
			}
		}
	}
	return gray
}

// EstimateNoiseLevel estimates image noise level using block-based local variance analysis.
func EstimateNoiseLevel(luminanceMap [][]float64) float64 {
	height := len(luminanceMap)
	width := len(luminanceMap[0])

	blockSize := 8
	totalVariance := 0.0
	blockCount := 0

	for y := 0; y < height-blockSize; y += blockSize {
		for x := 0; x < width-blockSize; x += blockSize {
			var blockValues []float64

			for i := 0; i < blockSize; i++ {
				for j := 0; j < blockSize; j++ {
					if y+i < height && x+j < width {
						blockValues = append(blockValues, luminanceMap[y+i][x+j])
					}
				}
			}

			if len(blockValues) > 4 {
				blockMean := calculateMean(blockValues)
				blockVariance := calculateVariance(blockValues, blockMean)
				totalVariance += blockVariance
				blockCount++
			}
		}
	}

	if blockCount > 0 {
		return totalVariance / float64(blockCount)
	}
	return 0.01 // default noise level
}

// applyRetinexSeparation separates illumination and reflectance using Gaussian blur.
func applyRetinexSeparation(frame [][][]float64, luminanceMap [][]float64, gamma float64) [][][]float64 {
	height := len(frame)
	width := len(frame[0])
	enhanced := make([][][]float64, height)

	// Estimate illumination via Gaussian blur
	illumination := estimateIlluminationComponent(luminanceMap)

	for y := 0; y < height; y++ {
		enhanced[y] = make([][]float64, width)
		for x := 0; x < width; x++ {
			reflection := make([]float64, 3)
			for c := 0; c < 3; c++ {
				if illumination[y][x] > 0 {
					reflection[c] = frame[y][x][c] / illumination[y][x]
				} else {
					reflection[c] = frame[y][x][c]
				}
			}

			// Gamma correction
			corrected := make([]float64, 3)
			for c := 0; c < 3; c++ {
				corrected[c] = math.Pow(reflection[c], 1.0/gamma)
			}
			enhanced[y][x] = corrected
		}
	}

	return enhanced
}

// estimateIlluminationComponent estimates the illumination layer via Gaussian blur.
func estimateIlluminationComponent(luminanceMap [][]float64) [][]float64 {
	height := len(luminanceMap)
	width := len(luminanceMap[0])
	illumination := make([][]float64, height)

	sigma := 15.0
	kernelSize := 5
	halfSize := kernelSize / 2

	// Build Gaussian kernel
	kernel := make([]float64, kernelSize*kernelSize)
	sumKernel := 0.0
	for i := -halfSize; i <= halfSize; i++ {
		for j := -halfSize; j <= halfSize; j++ {
			idx := (i+halfSize)*kernelSize + (j + halfSize)
			kernel[idx] = math.Exp(-(float64(i*i+j*j)) / (2.0 * sigma * sigma))
			sumKernel += kernel[idx]
		}
	}
	for i := range kernel {
		kernel[i] /= sumKernel
	}

	// Convolve
	for y := 0; y < height; y++ {
		illumination[y] = make([]float64, width)
		for x := 0; x < width; x++ {
			sum := 0.0
			for ky := -halfSize; ky <= halfSize; ky++ {
				for kx := -halfSize; kx <= halfSize; kx++ {
					ny := y + ky
					nx := x + kx
					if ny >= 0 && ny < height && nx >= 0 && nx < width {
						kernelVal := kernel[(ky+halfSize)*kernelSize+(kx+halfSize)]
						sum += kernelVal * luminanceMap[ny][nx]
					}
				}
			}
			illumination[y][x] = sum
		}
	}

	return illumination
}

// applyCLAHE applies Contrast Limited Adaptive Histogram Equalization.
func applyCLAHE(frame [][][]float64, clipLimit float64) [][][]float64 {
	height := len(frame)
	width := len(frame[0])

	// Simplified CLAHE: global histogram equalization with clipping
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			for c := 0; c < 3; c++ {
				// Clip extreme values
				if frame[y][x][c] > 1.0 {
					frame[y][x][c] = 1.0
				}
				if frame[y][x][c] < 0.0 {
					frame[y][x][c] = 0.0
				}
				// Apply contrast stretching
				frame[y][x][c] = math.Pow(frame[y][x][c], clipLimit/2.0)
			}
		}
	}

	return frame
}

// applyNonLocalMeansDenoising applies simplified NL-means denoising.
func applyNonLocalMeansDenoising(frame [][][]float64, noiseLevel float64) [][][]float64 {
	if noiseLevel < 0.001 {
		return frame
	}

	height := len(frame)
	width := len(frame[0])
	denoised := make([][][]float64, height)

	h := noiseLevel * 10.0 // filtering parameter

	for y := 0; y < height; y++ {
		denoised[y] = make([][]float64, width)
		for x := 0; x < width; x++ {
			denoised[y][x] = make([]float64, 3)

			for c := 0; c < 3; c++ {
				weightSum := 0.0
				valueSum := 0.0

				// Search window
				searchRadius := 3
				for dy := -searchRadius; dy <= searchRadius; dy++ {
					for dx := -searchRadius; dx <= searchRadius; dx++ {
						ny := y + dy
						nx := x + dx
						if ny >= 0 && ny < height && nx >= 0 && nx < width {
							diff := frame[y][x][c] - frame[ny][nx][c]
							weight := math.Exp(-diff*diff / (h * h))
							weightSum += weight
							valueSum += weight * frame[ny][nx][c]
						}
					}
				}

				if weightSum > 0 {
					denoised[y][x][c] = valueSum / weightSum
				} else {
					denoised[y][x][c] = frame[y][x][c]
				}
			}
		}
	}

	return denoised
}

// Helper functions

func clampFloat32(val, lo, hi float32) float32 {
	if val < lo {
		return lo
	}
	if val > hi {
		return hi
	}
	return val
}

func calculateMean(values []float64) float64 {
	sum := 0.0
	for _, v := range values {
		sum += v
	}
	return sum / float64(len(values))
}

func calculateVariance(values []float64, mean float64) float64 {
	sum := 0.0
	for _, v := range values {
		diff := v - mean
		sum += diff * diff
	}
	return sum / float64(len(values))
}

func calculateAdaptiveGamma(meanLuminance, noiseLevel float64) float64 {
	gamma := 1.0
	if meanLuminance < 0.15 {
		gamma = 0.5 + meanLuminance*2.0
	} else if meanLuminance < 0.4 {
		gamma = 0.8 + meanLuminance*0.5
	}
	// Adjust for noise
	gamma += noiseLevel * 0.3
	if gamma > 2.5 {
		gamma = 2.5
	}
	if gamma < 0.3 {
		gamma = 0.3
	}
	return gamma
}

func calculateClipLimit(meanLuminance, noiseLevel float64) float64 {
	limit := 2.0
	if meanLuminance < 0.1 {
		limit = 4.0 - noiseLevel*5.0
	} else if meanLuminance < 0.3 {
		limit = 3.0 - noiseLevel*3.0
	}
	if limit < 1.0 {
		limit = 1.0
	}
	if limit > 5.0 {
		limit = 5.0
	}
	return limit
}

// Ensure models import is used (referenced in future integrations)
var _ = models.JointNames
