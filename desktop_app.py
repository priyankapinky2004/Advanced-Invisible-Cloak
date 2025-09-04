 
"""
Invisible Cloak Desktop Application
==================================

A professional desktop GUI application for the invisible cloak project using PyQt5.
This provides an easy-to-use interface for recruiters and demonstrations.

Author: [Your Name]
Date: September 2025
Dependencies: PyQt5, opencv-python, mediapipe, numpy
"""

import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                           QHBoxLayout, QLabel, QPushButton, QComboBox, 
                           QSlider, QGroupBox, QProgressBar, QTextEdit,
                           QSplitter, QFrame, QCheckBox, QSpinBox)
from PyQt5.QtCore import QTimer, QThread, pyqtSignal, Qt, QSize
from PyQt5.QtGui import QImage, QPixmap, QFont, QIcon, QPalette, QColor
import mediapipe as mp
import time
import threading
import queue


class VideoProcessingThread(QThread):
    """Thread for handling video processing without blocking the UI."""
    
    frame_ready = pyqtSignal(np.ndarray)
    fps_updated = pyqtSignal(float)
    status_updated = pyqtSignal(str)
    
    def __init__(self, camera_index=0):
        super().__init__()
        self.camera_index = camera_index
        self.cap = None
        self.running = False
        self.background = None
        self.segmentation_model = None
        self.current_mode = 'normal'
        self.fps_counter = 0
        self.fps_start_time = time.time()
        
        # Initialize MediaPipe
        self.mp_selfie_segmentation = mp.solutions.selfie_segmentation
        self.selfie_segmentation = self.mp_selfie_segmentation.SelfieSegmentation(model_selection=1)
    
    def initialize_camera(self):
        """Initialize camera with error handling."""
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                self.status_updated.emit("Error: Could not open camera")
                return False
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            self.status_updated.emit("Camera initialized successfully")
            return True
        except Exception as e:
            self.status_updated.emit(f"Camera initialization error: {e}")
            return False
    
    def capture_background(self):
        """Capture background for invisibility effect."""
        if not self.cap:
            return False
        
        self.status_updated.emit("Capturing background in 3 seconds...")
        time.sleep(3)
        
        frames = []
        for i in range(10):
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                frames.append(frame.astype(np.float32))
            time.sleep(0.1)
        
        if frames:
            self.background = np.median(frames, axis=0).astype(np.uint8)
            self.status_updated.emit("Background captured successfully!")
            return True
        else:
            self.status_updated.emit("Failed to capture background")
            return False
    
    def segment_frame(self, frame):
        """Segment the frame using MediaPipe."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.selfie_segmentation.process(rgb_frame)
        
        mask = (results.segmentation_mask > 0.5).astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        return mask
    
    def apply_effect(self, frame):
        """Apply the selected effect to the frame."""
        if self.current_mode == 'invisible' and self.background is not None:
            mask = self.segment_frame(frame)
            mask_smooth = cv2.GaussianBlur(mask, (7, 7), 0)
            mask_3d = cv2.cvtColor(mask_smooth, cv2.COLOR_GRAY2BGR).astype(float) / 255
            
            result = frame * (1 - mask_3d) + self.background * mask_3d
            return result.astype(np.uint8)
        
        elif self.current_mode == 'background_blur':
            mask = self.segment_frame(frame)
            blurred_bg = cv2.GaussianBlur(frame, (21, 21), 0)
            mask_3d = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR).astype(float) / 255
            
            result = frame * mask_3d + blurred_bg * (1 - mask_3d)
            return result.astype(np.uint8)
        
        elif self.current_mode == 'segmentation_only':
            mask = self.segment_frame(frame)
            return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        
        else:  # normal mode
            return frame
    
    def run(self):
        """Main thread loop."""
        if not self.initialize_camera():
            return
        
        self.running = True
        self.fps_start_time = time.time()
        
        while self.running:
            if self.cap is None:
                self.status_updated.emit("Error: Camera is not initialized")
                break
            ret, frame = self.cap.read()
            if not ret:
                self.status_updated.emit("Error reading from camera")
                break
            
            frame = cv2.flip(frame, 1)
            processed_frame = self.apply_effect(frame)
            
            # Update FPS
            self.fps_counter += 1
            if self.fps_counter % 30 == 0:
                current_time = time.time()
                fps = 30 / (current_time - self.fps_start_time)
                self.fps_updated.emit(fps)
                self.fps_start_time = current_time
            
            self.frame_ready.emit(processed_frame)
            self.msleep(33)  # ~30 FPS
        
        if self.cap:
            self.cap.release()
    
    def stop(self):
        """Stop the video processing thread."""
        self.running = False
        self.wait()
    
    def set_mode(self, mode):
        """Set the processing mode."""
        self.current_mode = mode
        self.status_updated.emit(f"Mode changed to: {mode}")


class InvisibleCloakGUI(QMainWindow):
    """Main GUI window for the Invisible Cloak application."""
    
    def __init__(self):
        super().__init__()
        self.video_thread = None
        self.setup_ui()
        self.apply_dark_theme()
    
    def setup_ui(self):
        """Set up the user interface."""
        self.setWindowTitle("Advanced Invisible Cloak - Computer Vision Demo")
        self.setMinimumSize(1000, 700)
        self.resize(1200, 800)
        
        # Central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # Create splitter for resizable panes
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        # Left pane - Video display
        self.setup_video_pane(splitter)
        
        # Right pane - Controls
        self.setup_control_pane(splitter)
        
        # Set splitter proportions
        splitter.setSizes([700, 300])
        
        # Status bar
        self.statusBar().showMessage("Ready - Click 'Start Camera' to begin")
    
    def setup_video_pane(self, parent):
        """Set up the video display pane."""
        video_frame = QFrame()
        video_frame.setFrameStyle(QFrame.StyledPanel)
        video_layout = QVBoxLayout(video_frame)
        
        # Title
        title = QLabel("Live Video Feed")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        video_layout.addWidget(title)
        
        # Video display label
        self.video_label = QLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("""
            QLabel {
                border: 2px solid #555;
                background-color: #222;
                color: #fff;
            }
        """)
        self.video_label.setText("Camera feed will appear here")
        video_layout.addWidget(self.video_label)
        
        # FPS and status info
        info_layout = QHBoxLayout()
        self.fps_label = QLabel("FPS: --")
        self.fps_label.setFont(QFont("Arial", 10))
        self.status_label = QLabel("Status: Ready")
        self.status_label.setFont(QFont("Arial", 10))
        
        info_layout.addWidget(self.fps_label)
        info_layout.addStretch()
        info_layout.addWidget(self.status_label)
        
        video_layout.addLayout(info_layout)
        parent.addWidget(video_frame)
    
    def setup_control_pane(self, parent):
        """Set up the control panel."""
        control_widget = QWidget()
        control_layout = QVBoxLayout(control_widget)
        
        # Title
        title = QLabel("Control Panel")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        control_layout.addWidget(title)
        
        # Camera controls
        self.setup_camera_controls(control_layout)
        
        # Effect controls  
        self.setup_effect_controls(control_layout)
        
        # Background controls
        self.setup_background_controls(control_layout)
        
        # Performance monitoring
        self.setup_performance_panel(control_layout)
        
        # Log panel
        self.setup_log_panel(control_layout)
        
        control_layout.addStretch()
        parent.addWidget(control_widget)
    
    def setup_camera_controls(self, layout):
        """Set up camera control group."""
        camera_group = QGroupBox("Camera Controls")
        camera_layout = QVBoxLayout(camera_group)
        
        # Start/Stop buttons
        button_layout = QHBoxLayout()
        self.start_button = QPushButton("Start Camera")
        self.start_button.clicked.connect(self.start_camera)
        self.stop_button = QPushButton("Stop Camera")
        self.stop_button.clicked.connect(self.stop_camera)
        self.stop_button.setEnabled(False)
        
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        camera_layout.addLayout(button_layout)
        
        # Camera selection
        camera_select_layout = QHBoxLayout()
        camera_select_layout.addWidget(QLabel("Camera:"))
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(["Camera 0", "Camera 1", "Camera 2"])
        camera_select_layout.addWidget(self.camera_combo)
        camera_layout.addLayout(camera_select_layout)
        
        layout.addWidget(camera_group)
    
    def setup_effect_controls(self, layout):
        """Set up effect control group."""
        effect_group = QGroupBox("Visual Effects")
        effect_layout = QVBoxLayout(effect_group)
        
        # Mode selection
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            "Normal View",
            "Invisible Cloak", 
            "Background Blur",
            "Segmentation Only"
        ])
        self.mode_combo.currentTextChanged.connect(self.change_mode)
        mode_layout.addWidget(self.mode_combo)
        effect_layout.addLayout(mode_layout)
        
        # Save frame button
        self.save_button = QPushButton("Save Current Frame")
        self.save_button.clicked.connect(self.save_frame)
        self.save_button.setEnabled(False)
        effect_layout.addWidget(self.save_button)
        
        layout.addWidget(effect_group)
    
    def setup_background_controls(self, layout):
        """Set up background control group."""
        bg_group = QGroupBox("Background Controls")
        bg_layout = QVBoxLayout(bg_group)
        
        self.capture_bg_button = QPushButton("Capture Background")
        self.capture_bg_button.clicked.connect(self.capture_background)
        self.capture_bg_button.setEnabled(False)
        bg_layout.addWidget(self.capture_bg_button)
        
        # Progress bar for background capture
        self.bg_progress = QProgressBar()
        self.bg_progress.setVisible(False)
        bg_layout.addWidget(self.bg_progress)
        
        bg_info = QLabel("Note: Move out of camera view before capturing background")
        bg_info.setWordWrap(True)
        bg_info.setStyleSheet("color: #888; font-size: 10px;")
        bg_layout.addWidget(bg_info)
        
        layout.addWidget(bg_group)
    
    def setup_performance_panel(self, layout):
        """Set up performance monitoring panel."""
        perf_group = QGroupBox("Performance")
        perf_layout = QVBoxLayout(perf_group)
        
        self.fps_display = QLabel("FPS: --")
        self.cpu_display = QLabel("CPU: --")
        self.memory_display = QLabel("Memory: --")
        
        perf_layout.addWidget(self.fps_display)
        perf_layout.addWidget(self.cpu_display)
        perf_layout.addWidget(self.memory_display)
        
        layout.addWidget(perf_group)
    
    def setup_log_panel(self, layout):
        """Set up log display panel."""
        log_group = QGroupBox("System Log")
        log_layout = QVBoxLayout(log_group)
        
        self.log_text = QTextEdit()
        self.log_text.setMaximumHeight(150)
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Courier", 8))
        log_layout.addWidget(self.log_text)
        
        layout.addWidget(log_group)
    
    def apply_dark_theme(self):
        """Apply a professional dark theme."""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #2b2b2b;
                color: #ffffff;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #555;
                border-radius: 5px;
                margin: 3px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 10px 0 10px;
            }
            QPushButton {
                background-color: #404040;
                border: 1px solid #555;
                border-radius: 4px;
                padding: 6px;
                min-width: 80px;
            }
            QPushButton:hover {
                background-color: #505050;
            }
            QPushButton:pressed {
                background-color: #353535;
            }
            QPushButton:disabled {
                background-color: #2a2a2a;
                color: #666;
            }
            QComboBox {
                background-color: #404040;
                border: 1px solid #555;
                border-radius: 3px;
                padding: 3px;
            }
            QTextEdit {
                background-color: #1e1e1e;
                border: 1px solid #555;
                border-radius: 3px;
            }
            QProgressBar {
                border: 1px solid #555;
                border-radius: 3px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #0078d4;
                border-radius: 2px;
            }
        """)
    
    def log_message(self, message):
        """Add message to log panel."""
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )
    
    def start_camera(self):
        """Start the camera and video processing."""
        camera_index = self.camera_combo.currentIndex()
        
        self.video_thread = VideoProcessingThread(camera_index)
        self.video_thread.frame_ready.connect(self.update_frame)
        self.video_thread.fps_updated.connect(self.update_fps)
        self.video_thread.status_updated.connect(self.update_status)
        
        self.video_thread.start()
        
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.capture_bg_button.setEnabled(True)
        self.save_button.setEnabled(True)
        
        self.log_message("Camera started successfully")
    
    def stop_camera(self):
        """Stop the camera and video processing."""
        if self.video_thread:
            self.video_thread.stop()
            self.video_thread = None
        
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.capture_bg_button.setEnabled(False)
        self.save_button.setEnabled(False)
        
        self.video_label.setText("Camera feed will appear here")
        self.log_message("Camera stopped")
    
    def update_frame(self, frame):
        """Update the video display with new frame."""
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        q_image = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        
        # Scale image to fit label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(scaled_pixmap)
    
    def update_fps(self, fps):
        """Update FPS displays."""
        self.fps_label.setText(f"FPS: {fps:.1f}")
        self.fps_display.setText(f"FPS: {fps:.1f}")
    
    def update_status(self, status):
        """Update status displays."""
        self.status_label.setText(f"Status: {status}")
        self.statusBar().showMessage(status)
        self.log_message(status)
    
    def change_mode(self, mode_text):
        """Change the video processing mode."""
        mode_map = {
            "Normal View": "normal",
            "Invisible Cloak": "invisible",
            "Background Blur": "background_blur", 
            "Segmentation Only": "segmentation_only"
        }
        
        if self.video_thread:
            mode = mode_map.get(mode_text, "normal")
            self.video_thread.set_mode(mode)
    
    def capture_background(self):
        """Capture background for invisibility effect."""
        if self.video_thread:
            self.log_message("Starting background capture...")
            # Run in separate thread to avoid blocking UI
            threading.Thread(target=self._capture_background_worker, daemon=True).start()
    
    def _capture_background_worker(self):
        """Worker function for background capture."""
        if self.video_thread:
            self.video_thread.capture_background()
    
    def save_frame(self):
        """Save the current frame to file."""
        if self.video_label.pixmap():
            filename = f"cloak_frame_{int(time.time())}.png"
            self.video_label.pixmap().save(filename)
            self.log_message(f"Frame saved as {filename}")
    
    def closeEvent(self, event):
        """Handle application close event."""
        if self.video_thread:
            self.video_thread.stop()
        event.accept()


def main():
    """Main function to run the GUI application."""
    app = QApplication(sys.argv)
    app.setApplicationName("Advanced Invisible Cloak")
    app.setOrganizationName("Computer Vision Demo")
    
    # Set application icon (if available)
    try:
        app.setWindowIcon(QIcon("icon.png"))
    except:
        pass
    
    window = InvisibleCloakGUI()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()