import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Tuple, Any
import json
import math
from dataclasses import dataclass
from PIL import Image
from flask import Flask, request, jsonify, render_template_string
import base64
import io
import os

# --- Core Measurement Logic ---

@dataclass
class BodyMeasurements:
    height: float
    chest: float
    waist: float
    hips: float
    shoulder_width: float
    arm_length: float
    leg_length: float

class BodyMeasurementSystem:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        # Configure Pose model for static image mode for best accuracy and single-shot performance
        self.pose = self.mp_pose.Pose(
            static_image_mode=True, 
            model_complexity=2, 
            enable_segmentation=True, 
            min_detection_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Reference object for scale (e.g., credit card size in mm)
        self.reference_width_mm = 85.6  # Standard credit card width
    
    def detect_pose_landmarks(self, image: np.ndarray) -> Dict:
        """Detect body landmarks using MediaPipe Pose"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_image)
        return results
    
    def calculate_pixel_to_metric_ratio(self, image: np.ndarray, reference_width_pixels: float) -> float:
        """Calculate conversion ratio from pixels to real-world metrics"""
        return self.reference_width_mm / reference_width_pixels
    
    def extract_landmark_coordinates(self, landmarks, image_shape: Tuple[int, int]) -> Dict[int, Tuple[float, float]]:
        """Extract normalized landmark coordinates and convert to pixel coordinates"""
        h, w = image_shape[:2]
        coordinates = {}
        
        for idx, landmark in enumerate(landmarks.landmark):
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            coordinates[idx] = (x, y)
            
        return coordinates
    
    def calculate_distance(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)
    
    def _draw_landmarks_on_image(self, image: np.ndarray, results: Any) -> np.ndarray:
        """Helper to draw MediaPipe Pose landmarks (skeleton) on the image."""
        if results.pose_landmarks:
            # Draw the pose annotation on the image.
            self.mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2), # Landmark color
                self.mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2) # Connection color
            )
        return image
    
    def estimate_body_measurements(self, image: np.ndarray, reference_width_pixels: float = None) -> Tuple[BodyMeasurements, Any]:
        """
        Estimate body measurements from an image.
        Returns measurements and the MediaPipe results object.
        """
        
        # Detect pose landmarks
        results = self.detect_pose_landmarks(image)
        
        if not results.pose_landmarks:
            raise ValueError("No human body detected in the image")

        landmarks = results.pose_landmarks
        image_shape = image.shape
        
        # Extract landmark coordinates
        coords = self.extract_landmark_coordinates(landmarks, image_shape)
        
        # Calculate pixel to metric ratio (using shoulder width approximation for scaling)
        if reference_width_pixels is None:
            shoulder_width_pixels = self.calculate_distance(
                coords[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value],
                coords[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            )
            # This is a rough scaling factor based on average shoulder width in mm/px
            # Assuming an average shoulder width of 460mm for rough auto-scaling
            pixel_ratio = 460 / shoulder_width_pixels
        else:
            pixel_ratio = self.calculate_pixel_to_metric_ratio(image, reference_width_pixels)
        
        # Calculate various body measurements
        measurements = self._calculate_all_measurements(coords, pixel_ratio)
        
        return measurements, results
    
    def _calculate_all_measurements(self, coords: Dict, pixel_ratio: float) -> BodyMeasurements:
        """Calculate all body measurements from landmark coordinates (same as original logic)"""
        
        # Height (from head to heels)
        head_top = coords[self.mp_pose.PoseLandmark.NOSE.value]
        left_heel = coords[self.mp_pose.PoseLandmark.LEFT_HEEL.value]
        right_heel = coords[self.mp_pose.PoseLandmark.RIGHT_HEEL.value]
        heels_avg = ((left_heel[0] + right_heel[0])/2, (left_heel[1] + right_heel[1])/2)
        height_pixels = abs(head_top[1] - heels_avg[1])
        
        # Chest circumference (estimated from shoulder and hip points)
        left_shoulder = coords[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = coords[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        left_hip = coords[self.mp_pose.PoseLandmark.LEFT_HIP.value]
        right_hip = coords[self.mp_pose.PoseLandmark.RIGHT_HIP.value]
        
        shoulder_width = self.calculate_distance(left_shoulder, right_shoulder)
        hip_width = self.calculate_distance(left_hip, right_hip)
        
        # Estimate circumferences using elliptical approximation (parameters are simplified for demonstration)
        chest_circumference = self._estimate_circumference(shoulder_width, hip_width, 0.9)
        waist_circumference = self._estimate_circumference(shoulder_width * 0.85, hip_width * 0.9, 0.8)
        hips_circumference = self._estimate_circumference(hip_width, hip_width, 1.0)
        
        # Arm length (shoulder to wrist)
        left_wrist = coords[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
        right_wrist = coords[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]
        left_arm_length = self.calculate_distance(left_shoulder, left_wrist)
        right_arm_length = self.calculate_distance(right_shoulder, right_wrist)
        arm_length = (left_arm_length + right_arm_length) / 2
        
        # Leg length (hip to ankle)
        left_ankle = coords[self.mp_pose.PoseLandmark.LEFT_ANKLE.value]
        right_ankle = coords[self.mp_pose.PoseLandmark.RIGHT_ANKLE.value]
        left_leg_length = self.calculate_distance(left_hip, left_ankle)
        right_leg_length = self.calculate_distance(right_hip, right_ankle)
        leg_length = (left_leg_length + right_leg_length) / 2
        
        # Convert to real-world measurements (mm -> cm)
        return BodyMeasurements(
            height=height_pixels * pixel_ratio / 10,
            chest=chest_circumference * pixel_ratio / 10,
            waist=waist_circumference * pixel_ratio / 10,
            hips=hips_circumference * pixel_ratio / 10,
            shoulder_width=shoulder_width * pixel_ratio / 10,
            arm_length=arm_length * pixel_ratio / 10,
            leg_length=leg_length * pixel_ratio / 10
        )
    
    def _estimate_circumference(self, width: float, depth: float, factor: float = 1.0) -> float:
        """Estimate circumference from width and depth using elliptical formula"""
        # Using Ramanujan's approximation for ellipse circumference
        a = width / 2 * factor
        b = depth / 2 * factor
        h = ((a - b) ** 2) / ((a + b) ** 2) if (a + b) > 0 else 0
        circumference = math.pi * (a + b) * (1 + (3 * h) / (10 + math.sqrt(4 - 3 * h)))
        return circumference
    
    def visualize_measurements(self, image: np.ndarray, measurements: BodyMeasurements, results: Any) -> np.ndarray:
        """Draw measurement visualization on the image, now including the pose skeleton and text."""
        result_image = image.copy()
        
        # 1. Draw the detected skeleton/landmarks first
        result_image = self._draw_landmarks_on_image(result_image, results)

        # 2. Add text overlay with measurements
        y_offset = 30
        text_lines = [
            f"Height: {measurements.height:.1f} cm",
            f"Chest: {measurements.chest:.1f} cm",
            f"Waist: {measurements.waist:.1f} cm",
            f"Hips: {measurements.hips:.1f} cm",
            f"Shoulder Width: {measurements.shoulder_width:.1f} cm",
            f"Arm Length: {measurements.arm_length:.1f} cm",
            f"Leg Length: {measurements.leg_length:.1f} cm"
        ]
        
        for i, text in enumerate(text_lines):
            # Text position in the top-left corner
            cv2.putText(result_image, text, (10, y_offset + i * 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2) # Green text
        
        return result_image

# --- Flask and Web Interface ---

app = Flask(__name__)
measurement_system = BodyMeasurementSystem()

# Helper function for image decoding from base64
def decode_base64_image(image_data_url):
    if not image_data_url.startswith('data:image'):
        raise ValueError('Invalid image format')
    # Extract base64 part
    _, b64data = image_data_url.split(',', 1)
    image_bytes = base64.b64decode(b64data)
    
    # Convert bytes to OpenCV format
    image = Image.open(io.BytesIO(image_bytes))
    if image.mode in ('RGBA', 'LA', 'P'):
        image = image.convert('RGB')
    image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    return image_cv

# Helper function for encoding image to base64
def encode_opencv_image(image_cv):
    # Use JPEG compression for smaller file size and faster transfer
    _, buffer = cv2.imencode('.jpg', image_cv, [cv2.IMWRITE_JPEG_QUALITY, 70]) 
    return base64.b64encode(buffer).decode('utf-8')


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Body Measurement System - Tailor</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container { 
            max-width: 900px; 
            margin: 0 auto; 
            background: white;
            border-radius: 10px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        .header h1 { font-size: clamp(1.5em, 5vw, 2.5em); margin-bottom: 10px; }
        .header p { font-size: clamp(0.9em, 2vw, 1.1em); opacity: 0.9; }
        .content { padding: 30px; }
        .camera-container { 
            margin: 20px 0;
            text-align: center;
            position: relative;
        }
        
        /* Video element for live preview */
        #videoFeed {
            width: 100%; 
            max-width: 500px;
            height: auto; 
            aspect-ratio: 4/3; /* Standard aspect ratio */
            border: 3px solid #667eea; 
            border-radius: 10px;
            background: #000;
            margin-bottom: 20px;
            /* Flip video feed horizontally for a natural mirror effect (user-facing camera) */
            transform: scaleX(-1); 
            display: block;
            margin-left: auto;
            margin-right: auto;
        }

        /* Canvas is now hidden and only used for internal frame capture */
        #videoCanvas { display: none; }

        .button-group {
            display: flex;
            gap: 10px;
            justify-content: center;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }
        button { 
            padding: 12px 24px; 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white; 
            border: none; 
            cursor: pointer;
            border-radius: 5px;
            font-size: 1em;
            font-weight: bold;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        button:hover { 
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        button:active { transform: translateY(0); }
        .results { 
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            padding: 30px; 
            margin: 20px 0; 
            border-radius: 10px;
            display: none;
        }
        .results.show { display: block; }
        .results h3 { 
            color: #333;
            margin-bottom: 20px;
            font-size: 1.8em;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
        }
        .measurements-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 15px;
            margin-bottom: 20px;
        }
        .measurement-item {
            background: white;
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid #667eea;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        .measurement-item .label {
            font-weight: bold;
            color: #667eea;
            font-size: 0.9em;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .measurement-item .value {
            font-size: 1.8em;
            color: #333;
            margin-top: 8px;
            font-weight: bold;
        }
        .measurement-item .unit {
            font-size: 0.9em;
            color: #999;
        }
        #resultImage { 
            width: 100%; 
            max-width: 600px;
            margin-top: 20px;
            border-radius: 10px;
            display: block;
            margin-left: auto;
            margin-right: auto;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        .loading {
            display: none;
            text-align: center;
            color: #667eea;
            font-weight: bold;
            margin: 20px 0;
        }
        .loading.show { display: block; }
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 10px auto;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        .error-message {
            background: #ff6b6b;
            color: white;
            padding: 15px;
            border-radius: 5px;
            margin: 15px 0;
            display: none;
        }
        .error-message.show { display: block; }
        input[type="file"] { display: none; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>&#x1f4d0; Body Measurement System</h1>
            <p>Capture a still image for accurate, data-driven body measurements.</p>
        </div>
        
        <div class="content">
            <div class="camera-container">
                <!-- Video element for live preview (mirrored via CSS) -->
                <video id="videoFeed" autoplay playsinline></video> 
                <!-- Canvas is now hidden and only used internally for capturing the frame -->
                <canvas id="videoCanvas"></canvas>

                <div class="button-group">
                    <button onclick="capturePhoto()">&#x1f347; Take Picture & Measure</button>
                    <button onclick="uploadPhoto()">&#x1f52a; Upload Photo</button>
                    <input type="file" id="fileInput" accept="image/*" onchange="handleFileUpload(this.files)">
                </div>
            </div>
            
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p>Processing image... Please wait</p>
            </div>
            
            <div class="error-message" id="errorMessage"></div>
            
            <div id="results" class="results">
                <h3>&#x1f4af; Your Detailed Measurements</h3>
                <div id="measurementResults" class="measurements-grid"></div>
                <!-- The result image from the *measurement* call -->
                <img id="resultImage" alt="Measurement visualization">
            </div>
        </div>
    </div>

    <script>
        const videoFeed = document.getElementById('videoFeed');
        const loading = document.getElementById('loading');
        const errorMessage = document.getElementById('errorMessage');
        let currentStream = null;

        function startCamera() {
            // Access camera
            navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } })
                .then(stream => {
                    currentStream = stream;
                    videoFeed.srcObject = stream;
                    videoFeed.onloadedmetadata = () => {
                        // Ensure video is playing and ready to capture
                        console.log('Camera stream loaded and ready.');
                    };
                })
                .catch(err => {
                    showError('Camera access denied or unavailable: ' + err.message);
                });
        }
        
        function stopCameraTracks() {
            if (currentStream) {
                currentStream.getTracks().forEach(track => track.stop());
            }
        }

        function capturePhoto() {
            if (videoFeed.readyState < 2) {
                showError('Camera is not ready. Please wait for the video feed to load.');
                return;
            }
            
            // 1. Create a temporary canvas for capture
            const captureCanvas = document.createElement('canvas');
            captureCanvas.width = videoFeed.videoWidth;
            captureCanvas.height = videoFeed.videoHeight;
            const context = captureCanvas.getContext('2d');
            
            // 2. Draw the frame onto the canvas (Flip it back to normal for backend processing)
            context.save();
            context.scale(-1, 1);
            context.drawImage(videoFeed, -captureCanvas.width, 0, captureCanvas.width, captureCanvas.height);
            context.restore();
            
            // 3. Send high-quality image for full measurement
            const dataUrl = captureCanvas.toDataURL('image/jpeg', 0.95);
            
            // Optionally pause the video feed to show a "frozen" frame before results
            // stopCameraTracks(); // Or just pause
            
            sendImage(dataUrl, '/capture');
        }
        
        function uploadPhoto() {
            document.getElementById('fileInput').click();
        }
        
        function handleFileUpload(files) {
            if (files.length > 0) {
                const file = files[0];
                const reader = new FileReader();
                reader.onload = (e) => {
                    // Send file data (ArrayBuffer) to the /measure route
                    sendImage(e.target.result, '/measure');
                };
                reader.onerror = () => {
                    showError('Failed to read file.');
                };
                reader.readAsArrayBuffer(file);
                document.getElementById('fileInput').value = '';
            }
        }
        
        function sendImage(imageData, endpoint) {
            hideError();
            showLoading(true);
            
            let fetchOptions;
            let finalEndpoint = endpoint;
            
            if (endpoint === '/capture') {
                // Base64 capture from camera
                fetchOptions = {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ image: imageData })
                };
            } else if (endpoint === '/measure') {
                // File upload
                const blob = new Blob([imageData], { type: 'image/jpeg' });
                const formData = new FormData();
                formData.append('image', blob, 'upload.jpg');
                
                // For file uploads, the backend route expects FormData
                fetchOptions = {
                    method: 'POST',
                    body: formData
                };
            }

            fetch(finalEndpoint, fetchOptions)
            .then(response => response.json())
            .then(handleMeasurementResponse)
            .catch(error => {
                console.error('Error:', error);
                showError('Network error during measurement: ' + error.message);
                showLoading(false);
                // Restart camera if needed, though usually it stays on
                startCamera(); 
            });
        }

        function handleMeasurementResponse(data) {
            showLoading(false);
            
            if (data.success) {
                displayMeasurements(data.measurements);
                document.getElementById('resultImage').src = 'data:image/jpeg;base64,' + data.image;
                document.getElementById('results').classList.add('show');
                hideError();
            } else {
                showError('Error: ' + data.error);
            }
            // Ensure the video feed is running after measurement
            if (!videoFeed.srcObject) {
                startCamera();
            }
        }
        
        function displayMeasurements(measurements) {
            const measurementItems = [
                { label: 'Height', value: measurements.height, unit: 'cm' },
                { label: 'Chest', value: measurements.chest, unit: 'cm' },
                { label: 'Waist', value: measurements.waist, unit: 'cm' },
                { label: 'Hips', value: measurements.hips, unit: 'cm' },
                { label: 'Shoulder Width', value: measurements.shoulder_width, unit: 'cm' },
                { label: 'Arm Length', value: measurements.arm_length, unit: 'cm' },
                { label: 'Leg Length', value: measurements.leg_length, unit: 'cm' }
            ];
            
            const html = measurementItems.map(item => `
                <div class="measurement-item">
                    <div class="label">${item.label}</div>
                    <div class="value">${item.value.toFixed(1)}</div>
                    <div class="unit">${item.unit}</div>
                </div>
            `).join('');
            
            document.getElementById('measurementResults').innerHTML = html;
        }
        
        function showLoading(show) {
            document.getElementById('loading').classList.toggle('show', show);
        }
        
        function showError(message) {
            const errorDiv = document.getElementById('errorMessage');
            errorDiv.textContent = message;
            errorDiv.classList.add('show');
        }
        
        function hideError() {
            document.getElementById('errorMessage').classList.remove('show');
        }

        // Start everything on load
        window.onload = startCamera;
        // Clean up on window close (important for camera resource management)
        window.onbeforeunload = stopCameraTracks;
    </script>
</body>
</html>
"""

# --- Flask Routes ---

@app.route('/')
def index():
    """Serves the main HTML application interface."""
    return render_template_string(HTML_TEMPLATE)

# Endpoint for file upload measurement (from /measure)
@app.route('/measure', methods=['POST'])
def measure_body():
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image provided'})
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'})
        
        image_data = file.read()
        if not image_data:
            return jsonify({'success': False, 'error': 'File is empty'})
        
        # Decode and convert image
        image = Image.open(io.BytesIO(image_data))
        if image.mode in ('RGBA', 'LA', 'P'):
            image = image.convert('RGB')
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        # Get measurements and results object
        measurements, results = measurement_system.estimate_body_measurements(image_cv)
        
        # Visualize results, including the skeleton and text overlay
        result_image = measurement_system.visualize_measurements(image_cv, measurements, results)
        
        # Convert result image to base64
        result_image_b64 = encode_opencv_image(result_image)
        
        return jsonify({
            'success': True,
            'measurements': {
                'height': float(measurements.height),
                'chest': float(measurements.chest),
                'waist': float(measurements.waist),
                'hips': float(measurements.hips),
                'shoulder_width': float(measurements.shoulder_width),
                'arm_length': float(measurements.arm_length),
                'leg_length': float(measurements.leg_length)
            },
            'image': result_image_b64
        })
        
    except ValueError as e:
        return jsonify({'success': False, 'error': f'Processing error: {str(e)}'})
    except Exception as e:
        # Log the unexpected error for debugging
        print(f"Unexpected error in /measure: {e}")
        return jsonify({'success': False, 'error': 'An unexpected error occurred during processing.'})


# Endpoint for base64 image capture measurement (from /capture)
@app.route('/capture', methods=['POST'])
def capture_body():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'success': False, 'error': 'No image data provided'})
        
        # Decode image from base64
        image_cv = decode_base64_image(data['image'])
        
        # Get measurements and results object
        measurements, results = measurement_system.estimate_body_measurements(image_cv)
        
        # Visualize results, including the skeleton and text overlay
        result_image = measurement_system.visualize_measurements(image_cv, measurements, results)
        
        # Convert result image to base64
        result_image_b64 = encode_opencv_image(result_image)
        
        return jsonify({
            'success': True,
            'measurements': {
                'height': float(measurements.height),
                'chest': float(measurements.chest),
                'waist': float(measurements.waist),
                'hips': float(measurements.hips),
                'shoulder_width': float(measurements.shoulder_width),
                'arm_length': float(measurements.arm_length),
                'leg_length': float(measurements.leg_length)
            },
            'image': result_image_b64
        })
    except ValueError as e:
        return jsonify({'success': False, 'error': f'Processing error: {str(e)}'})
    except Exception as e:
        # Log the unexpected error for debugging
        print(f"Unexpected error in /capture: {e}")
        return jsonify({'success': False, 'error': 'An unexpected error occurred during processing.'})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)