import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, List, Tuple
import json
import math
from dataclasses import dataclass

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
        
        if not results.pose_landmarks:
            raise ValueError("No human body detected in the image")
            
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
    
    def estimate_body_measurements(self, image: np.ndarray, reference_width_pixels: float = None) -> BodyMeasurements:
        """
        Estimate body measurements from an image
        
        Args:
            image: Input image containing a person
            reference_width_pixels: Pixel width of reference object (optional)
        """
        # Detect pose landmarks
        results = self.detect_pose_landmarks(image)
        landmarks = results.pose_landmarks
        image_shape = image.shape
        
        # Extract landmark coordinates
        coords = self.extract_landmark_coordinates(landmarks, image_shape)
        
        # Calculate pixel to metric ratio
        if reference_width_pixels is None:
            # Estimate ratio based on average human proportions
            shoulder_width_pixels = self.calculate_distance(
                coords[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value],
                coords[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            )
            # Average shoulder width is about 46cm for males, 41cm for females
            pixel_ratio = 460 / shoulder_width_pixels  # Using male average as default
        else:
            pixel_ratio = self.calculate_pixel_to_metric_ratio(image, reference_width_pixels)
        
        # Calculate various body measurements
        measurements = self._calculate_all_measurements(coords, pixel_ratio)
        
        return measurements
    
    def _calculate_all_measurements(self, coords: Dict, pixel_ratio: float) -> BodyMeasurements:
        """Calculate all body measurements from landmark coordinates"""
        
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
        
        # Estimate circumferences using elliptical approximation
        chest_circumference = self._estimate_circumference(shoulder_width, hip_width, 0.9)
        
        # Waist (narrowest point between chest and hips)
        waist_circumference = self._estimate_circumference(shoulder_width * 0.85, hip_width * 0.9, 0.8)
        
        # Hips (widest point)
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
        
        # Convert to real-world measurements (mm)
        return BodyMeasurements(
            height=height_pixels * pixel_ratio / 10,  # Convert to cm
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
    
    def visualize_measurements(self, image: np.ndarray, measurements: BodyMeasurements) -> np.ndarray:
        """Draw measurement visualization on the image"""
        result_image = image.copy()
        
        # Add text overlay with measurements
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
            cv2.putText(result_image, text, (10, y_offset + i * 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return result_image

# Web Application Interface
from flask import Flask, request, jsonify, render_template_string
import base64
import io
from PIL import Image

app = Flask(__name__)
measurement_system = BodyMeasurementSystem()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Body Measurement System</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        .container { max-width: 800px; margin: 0 auto; }
        .camera-container { margin: 20px 0; }
        #video { width: 100%; border: 2px solid #ccc; }
        .results { background: #f5f5f5; padding: 20px; margin: 20px 0; }
        button { padding: 10px 20px; margin: 5px; background: #007bff; color: white; border: none; cursor: pointer; }
        button:hover { background: #0056b3; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Body Measurement System</h1>
        
        <div class="camera-container">
            <video id="video" autoplay></video>
            <div>
                <button onclick="capturePhoto()">Take Picture</button>
                <button onclick="uploadPhoto()">Upload Photo</button>
                <input type="file" id="fileInput" accept="image/*" style="display: none;" onchange="handleFileUpload(this.files)">
            </div>
        </div>
        
        <div id="results" class="results" style="display: none;">
            <h3>Your Measurements:</h3>
            <div id="measurementResults"></div>
            <img id="resultImage" style="max-width: 100%; margin-top: 20px;">
        </div>
    </div>

    <script>
        const video = document.getElementById('video');
        
        // Access camera
        navigator.mediaDevices.getUserMedia({ video: true })
            .then(stream => {
                video.srcObject = stream;
            })
            .catch(err => {
                console.error("Error accessing camera:", err);
            });
        
        function capturePhoto() {
            const canvas = document.createElement('canvas');
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            const context = canvas.getContext('2d');
            context.drawImage(video, 0, 0);
            
            canvas.toBlob(blob => {
                uploadImage(blob);
            }, 'image/jpeg');
        }
        
        function uploadPhoto() {
            document.getElementById('fileInput').click();
        }
        
        function handleFileUpload(files) {
            if (files.length > 0) {
                uploadImage(files[0]);
            }
        }
        
        function uploadImage(blob) {
            const formData = new FormData();
            formData.append('image', blob);
            
            fetch('/measure', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    document.getElementById('measurementResults').innerHTML = `
                        <p><strong>Height:</strong> ${data.measurements.height.toFixed(1)} cm</p>
                        <p><strong>Chest:</strong> ${data.measurements.chest.toFixed(1)} cm</p>
                        <p><strong>Waist:</strong> ${data.measurements.waist.toFixed(1)} cm</p>
                        <p><strong>Hips:</strong> ${data.measurements.hips.toFixed(1)} cm</p>
                        <p><strong>Shoulder Width:</strong> ${data.measurements.shoulder_width.toFixed(1)} cm</p>
                        <p><strong>Arm Length:</strong> ${data.measurements.arm_length.toFixed(1)} cm</p>
                        <p><strong>Leg Length:</strong> ${data.measurements.leg_length.toFixed(1)} cm</p>
                    `;
                    document.getElementById('resultImage').src = 'data:image/jpeg;base64,' + data.image;
                    document.getElementById('results').style.display = 'block';
                } else {
                    alert('Error: ' + data.error);
                }
            })
            .catch(error => {
                console.error('Error:', error);
                alert('Error processing image');
            });
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/measure', methods=['POST'])
def measure_body():
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image provided'})
        
        file = request.files['image']
        image_data = file.read()
        
        # Convert to OpenCV format
        image = Image.open(io.BytesIO(image_data))
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Get measurements
        measurements = measurement_system.estimate_body_measurements(image_cv)
        
        # Visualize results
        result_image = measurement_system.visualize_measurements(image_cv, measurements)
        
        # Convert result image to base64
        _, buffer = cv2.imencode('.jpg', result_image)
        result_image_b64 = base64.b64encode(buffer).decode('utf-8')
        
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
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)