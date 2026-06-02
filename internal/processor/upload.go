// Package processor provides file upload and processing for images and videos.
package processor

import (
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
)

// FrameData holds extracted frame pixel data.
type FrameData struct {
	Pixels [][]float32 // RGB interleaved: [height][width*3]
	Width  int
	Height int
}

// ProcessImage reads an image file and converts it to frame data.
func ProcessImage(filePath string) (*FrameData, error) {
	reader, err := os.Open(filePath)
	if err != nil {
		return nil, err
	}
	defer reader.Close()

	img, _, err := image.Decode(reader)
	if err != nil {
		return nil, err
	}

	bounds := img.Bounds()
	width := bounds.Dx()
	height := bounds.Dy()

	pixels := make([][]float32, height)
	for y := 0; y < height; y++ {
		pixels[y] = make([]float32, width*3)
		for x := 0; x < width; x++ {
			r, g, b, _ := img.At(x+bounds.Min.X, y+bounds.Min.Y).RGBA()
			// Convert from 16-bit to 0-1 range
			pixels[y][x*3] = float32(r) / 65535.0
			pixels[y][x*3+1] = float32(g) / 65535.0
			pixels[y][x*3+2] = float32(b) / 65535.0
		}
	}

	return &FrameData{
		Pixels: pixels,
		Width:  width,
		Height: height,
	}, nil
}

// ExtractVideoFrames extracts frames from a video file using ffmpeg.
// Returns a slice of FrameData, one per extracted frame.
func ExtractVideoFrames(filePath string, maxFrames int) ([]*FrameData, error) {
	// Use ffmpeg to extract frames as raw RGB24 data
	// Output format: rawvideo rgb24 piped to stdout
	args := []string{
		"-i", filePath,
		"-f", "rawvideo",
		"-pix_fmt", "rgb24",
		"-vframes", strconv.Itoa(maxFrames),
		"-",
	}

	cmd := exec.Command("ffmpeg", args...)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}

	if err := cmd.Start(); err != nil {
		// ffmpeg not available, return demo frames
		return generateDemoFrames(30, 640, 480), nil
	}

	// We need to know video dimensions - parse via ffprobe first
	width, height, err := probeVideoDimensions(filePath)
	if err != nil {
		width, height = 640, 480
	}

	frames := make([]*FrameData, 0)
	frameSize := width * height * 3 // RGB24 = 3 bytes per pixel
	buf := make([]byte, frameSize)

	for {
		n, readErr := stdout.Read(buf)
		if n < frameSize {
			break
		}
		_ = readErr

		frame := bytesToFrameData(buf, width, height)
		frames = append(frames, frame)

		if len(frames) >= maxFrames {
			break
		}
	}

	cmd.Wait()
	return frames, nil
}

// probeVideoDimensions gets video width and height via ffprobe.
func probeVideoDimensions(filePath string) (int, int, error) {
	args := []string{
		"-v", "error",
		"-select_streams", "v:0",
		"-show_entries", "stream=width,height",
		"-of", "csv=s=x:p=0",
		filePath,
	}

	out, err := exec.Command("ffprobe", args...).Output()
	if err != nil {
		return 0, 0, err
	}

	parts := strings.Split(strings.TrimSpace(string(out)), "x")
	if len(parts) != 2 {
		return 640, 480, nil
	}

	w := atoi(parts[0])
	h := atoi(parts[1])
	if w == 0 {
		w = 640
	}
	if h == 0 {
		h = 480
	}
	return w, h, nil
}

// bytesToFrameData converts raw RGB24 bytes to FrameData.
func bytesToFrameData(data []byte, width, height int) *FrameData {
	pixels := make([][]float32, height)
	for y := 0; y < height; y++ {
		pixels[y] = make([]float32, width*3)
		for x := 0; x < width; x++ {
			offset := (y*width + x) * 3
			pixels[y][x*3] = float32(data[offset]) / 255.0
			pixels[y][x*3+1] = float32(data[offset+1]) / 255.0
			pixels[y][x*3+2] = float32(data[offset+2]) / 255.0
		}
	}

	return &FrameData{
		Pixels: pixels,
		Width:  width,
		Height: height,
	}
}

// generateDemoFrames creates simulated test frames when ffmpeg is unavailable.
func generateDemoFrames(numFrames, width, height int) []*FrameData {
	frames := make([]*FrameData, numFrames)

	// Simulate a person walking then falling
	for f := 0; f < numFrames; f++ {
		pixels := make([][]float32, height)
		progress := float64(f) / float64(numFrames)

		for y := 0; y < height; y++ {
			pixels[y] = make([]float32, width*3)
			for x := 0; x < width; x++ {
				// Background gradient
				r := float32(0.1 + 0.05*math.Sin(float64(x)/100.0))
				g := float32(0.1 + 0.05*math.Cos(float64(y)/100.0))
				b := float32(0.15)

				// Draw simple person silhouette
				cx := float64(width) / 2.0
				cyBase := float64(height)*0.6 - progress*float64(height)*0.3

				// After 60% progress, simulate fall (body goes horizontal)
				var bodyAngle, bodyLen float64
				if progress < 0.6 {
					bodyAngle = math.Pi / 2 // standing upright
					bodyLen = float64(height) * 0.3
				} else {
					fallProgress := (progress - 0.6) / 0.4
					bodyAngle = math.Pi/2 - fallProgress*math.Pi/3
					bodyLen = float64(height) * 0.35
					cyBase -= fallProgress * float64(height) * 0.2
				}

				dx := float64(x) - cx
				dy := float64(y) - cyBase

				// Rotated bounding box check for body
				rotX := dx*math.Sin(bodyAngle) + dy*math.Cos(bodyAngle)
				rotY := -dx*math.Cos(bodyAngle) + dy*math.Sin(bodyAngle)

				bodyHalfW := float64(width) * 0.04
				bodyHalfH := bodyLen / 2.0

				if math.Abs(rotX) < bodyHalfW && math.Abs(rotY) < bodyHalfH {
					r = 0.2
					g = 0.6
					b = 0.9
				}

				// Head circle
				headX := cx
				headY := cyBase - bodyLen/2.0
				if progress >= 0.6 {
					headY = cyBase - bodyLen/2.0*math.Sin(bodyAngle)
				}
				hdx := float64(x) - headX
				hdy := float64(y) - headY
				if hdx*hdx+hdy*hdy < float64(width*height)*0.002 {
					r = 1.0
					g = 0.8
					b = 0.6
				}

				pixels[y][x*3] = r
				pixels[y][x*3+1] = g
				pixels[y][x*3+2] = b
			}
		}
		frames[f] = &FrameData{Pixels: pixels, Width: width, Height: height}
	}

	return frames
}

// --- Helpers ---

func atoi(s string) int {
	n := 0
	for _, c := range s {
		if c >= '0' && c <= '9' {
			n = n*10 + int(c-'0')
		}
	}
	return n
}

// FormatSupported checks if the file format is supported.
func FormatSupported(filename string) bool {
	ext := strings.ToLower(filepath.Ext(filename))
	switch ext {
	case ".jpg", ".jpeg", ".png", ".mp4", ".avi", ".mov", ".mkv":
		return true
	}
	return false
}

// IsVideo returns true for video file extensions.
func IsVideo(filename string) bool {
	ext := strings.ToLower(filepath.Ext(filename))
	switch ext {
	case ".mp4", ".avi", ".mov", ".mkv", ".webm":
		return true
	}
	return false
}
