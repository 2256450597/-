// Package camera provides camera frame capture using ffmpeg single-frame snapshot mode.
package camera

import (
	"bytes"
	"fmt"
	"image"
	"image/jpeg"
	"log"
	"os/exec"
	"sync"
	"time"
)

// FrameHandler is called for each captured frame.
type FrameHandler func(rgbPixels []byte, width, height int)

// Capture manages periodic camera frame snapshots via ffmpeg.
type Capture struct {
	mu        sync.Mutex
	running   bool
	deviceIdx int
	width     int
	height    int
	handler   FrameHandler
	stopCh    chan struct{}
	interval  time.Duration
}

// NewCapture creates a new camera capture instance.
func NewCapture(deviceIdx, fps, width, height int, handler FrameHandler) *Capture {
	interval := time.Second / time.Duration(fps)
	if interval < 33*time.Millisecond {
		interval = 100 * time.Millisecond // max ~10 FPS for snapshot mode
	}
	return &Capture{
		deviceIdx: deviceIdx,
		width:     width,
		height:    height,
		handler:   handler,
		interval:  interval,
	}
}

// Start begins periodic frame capture from the camera.
func (c *Capture) Start() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.running {
		return fmt.Errorf("camera already running")
	}

	c.running = true
	c.stopCh = make(chan struct{})

	frameSize := c.width * c.height * 3

	go func() {
		defer func() {
			c.mu.Lock()
			c.running = false
			c.mu.Unlock()
		}()

		ticker := time.NewTicker(c.interval)
		defer ticker.Stop()

		for {
			select {
			case <-c.stopCh:
				return
			case <-ticker.C:
				data, err := captureOneFrame(c.deviceIdx, c.width, c.height)
				if err != nil {
					continue
				}

				if len(data) >= frameSize && c.handler != nil {
					c.handler(data[:frameSize], c.width, c.height)
				}
			}
		}
	}()

	log.Printf("📷 摄像头已启动: %dx%d, 间隔 %v", c.width, c.height, c.interval)
	return nil
}

// Stop halts the camera capture.
func (c *Capture) Stop() {
	c.mu.Lock()
	defer c.mu.Unlock()

	if !c.running {
		return
	}

	close(c.stopCh)
	c.running = false
	log.Println("📷 摄像头已停止")
}

// IsRunning returns whether the camera is active.
func (c *Capture) IsRunning() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.running
}

// captureOneFrame runs ffmpeg to grab a single RGB frame from the camera.
func captureOneFrame(deviceIdx, width, height int) ([]byte, error) {
	args := []string{
		"-f", "avfoundation",
		"-framerate", "30",
		"-video_size", fmt.Sprintf("%dx%d", width, height),
		"-i", fmt.Sprintf("%d", deviceIdx),
		"-vframes", "1",
		"-f", "rawvideo",
		"-pix_fmt", "rgb24",
		"-",
	}

	cmd := exec.Command("ffmpeg", args...)
	cmd.Stderr = nil

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}

	if err := cmd.Start(); err != nil {
		return nil, err
	}

	frameSize := width * height * 3
	buf := make([]byte, frameSize)

	total := 0
	for total < frameSize {
		n, err := stdout.Read(buf[total:])
		if err != nil {
			break
		}
		total += n
	}

	cmd.Wait()

	if total < frameSize {
		return nil, fmt.Errorf("incomplete frame: %d/%d bytes", total, frameSize)
	}

	return buf, nil
}

// EncodeJPEG converts raw RGB bytes to a JPEG frame for browser display.
func EncodeJPEG(rgbPixels []byte, width, height int) ([]byte, error) {
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			offset := (y*width + x) * 3
			imgOffset := y*img.Stride + x*4
			img.Pix[imgOffset] = rgbPixels[offset]
			img.Pix[imgOffset+1] = rgbPixels[offset+1]
			img.Pix[imgOffset+2] = rgbPixels[offset+2]
			img.Pix[imgOffset+3] = 255
		}
	}

	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: 60}); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// RGBToFloat32 converts raw RGB bytes to [][]float32 for the detection pipeline.
func RGBToFloat32(rgbPixels []byte, width, height int) [][]float32 {
	pixels := make([][]float32, height)
	for y := 0; y < height; y++ {
		pixels[y] = make([]float32, width*3)
		for x := 0; x < width; x++ {
			offset := (y*width + x) * 3
			pixels[y][x*3] = float32(rgbPixels[offset]) / 255.0
			pixels[y][x*3+1] = float32(rgbPixels[offset+1]) / 255.0
			pixels[y][x*3+2] = float32(rgbPixels[offset+2]) / 255.0
		}
	}
	return pixels
}
