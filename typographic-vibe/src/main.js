import { FaceLandmarker, GestureRecognizer, FilesetResolver } from "@mediapipe/tasks-vision";

const video = document.getElementById("webcam");
const vibeReadout = document.getElementById("vibe-readout");

let faceLandmarker;
let gestureRecognizer;
let lastVideoTime = -1;

// 1. Initialize Both MediaPipe AI Models
async function setupAI() {
  vibeReadout.innerText = "Loading Multimodal AI Models...";
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
  );
  
  // Load Facial Expression Tracker
  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      delegate: "GPU"
    },
    outputFaceBlendshapes: true,
    runningMode: "VIDEO",
    numFaces: 1
  });

  // Load Hand Gesture Tracker
  gestureRecognizer = await GestureRecognizer.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
      delegate: "GPU"
    },
    runningMode: "VIDEO"
  });
  
  startCamera();
}

// 2. Turn on the Webcam
function startCamera() {
  navigator.mediaDevices.getUserMedia({ video: true })
    .then((stream) => {
      video.srcObject = stream;
      video.addEventListener("loadeddata", predictWebcam);
    })
    .catch((err) => console.error("Camera error:", err));
}

// 3. Continuous Tracking Loop (Faces + Hands)
async function predictWebcam() {
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const nowInMs = performance.now();
    
    // Extract data from both models
    const faceResults = faceLandmarker.detectForVideo(video, nowInMs);
    const gestureResults = gestureRecognizer.recognizeForVideo(video, nowInMs);
    
    let currentVibe = "Neutral";
    let intensity = 0;
    let handGesture = "None";

    // Process Hand Gestures
    if (gestureResults.gestures.length > 0) {
      handGesture = gestureResults.gestures[0][0].categoryName; 
    }

    // Process Facial Expressions (AUs)
    if (faceResults.faceBlendshapes.length > 0) {
      const blendshapes = faceResults.faceBlendshapes[0].categories;
      
      // AU12: Smile
      const smile = blendshapes.find(shape => shape.categoryName === "mouthSmileLeft").score;
      
      // AU4: Brow Lowerer (Combining left and right for higher sensitivity)
      const browFurrow = (blendshapes.find(shape => shape.categoryName === "browDownLeft").score + 
                          blendshapes.find(shape => shape.categoryName === "browDownRight").score) / 2;
      
      // Lowered the threshold to 0.25 to make the brow easier to trigger
      if (smile > 0.3) {
        currentVibe = "Positive (AU12)";
        intensity = smile;
      } else if (browFurrow > 0.25) {
        currentVibe = "Challenged (AU4)";
        intensity = browFurrow;
      }
    }
    
    // Display the aggregated JSON-style payload
    vibeReadout.innerText = `Face: ${currentVibe} (${intensity.toFixed(2)}) | Hand: ${handGesture}`;
  }
  
  requestAnimationFrame(predictWebcam);
}

setupAI();