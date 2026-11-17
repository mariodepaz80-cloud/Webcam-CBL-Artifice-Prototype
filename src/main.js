import { FaceLandmarker, GestureRecognizer, FilesetResolver } from "@mediapipe/tasks-vision";

const video = document.getElementById("webcam");
const vibeReadout = document.getElementById("vibe-readout");
const faceText = document.getElementById("face-text");

let faceLandmarker;
let gestureRecognizer;
let lastVideoTime = -1;

const fontTiers = [
  { threshold: 0, family: "'Space Grotesk'", weight: 600, style: "normal" },
  { threshold: 0.2, family: "'DM Serif Display'", weight: 400, style: "italic" },
  { threshold: 0.4, family: "'Bungee'", weight: 400, style: "normal" },
  { threshold: 0.62, family: "'Climate Crisis'", weight: 400, style: "normal" },
  { threshold: 0.82, family: "'Rubik Glitch'", weight: 400, style: "normal" }
];

const gestureLabels = {
  Closed_Fist: "POWER",
  Open_Palm: "OPEN",
  Pointing_Up: "POINT",
  Thumb_Down: "NOPE",
  Thumb_Up: "YES",
  Victory: "V 2",
  ILoveYou: "LOVE"
};

function categoryScore(categories, name) {
  return categories.find((category) => category.categoryName === name)?.score ?? 0;
}

function updateFaceText(landmarks, label, intensity) {
  faceText.textContent = label;
  faceText.dataset.intensity = intensity.toFixed(2);

  const font = [...fontTiers].reverse().find((tier) => intensity >= tier.threshold);
  faceText.style.fontFamily = font.family;
  faceText.style.fontWeight = font.weight;
  faceText.style.fontStyle = font.style;
  faceText.style.transform = `translate(-50%, -50%) scale(${0.8 + intensity * 0.55})`;

  if (landmarks?.length) {
    const xs = landmarks.map((point) => point.x);
    const ys = landmarks.map((point) => point.y);
    const left = Math.min(...xs);
    const right = Math.max(...xs);
    const top = Math.min(...ys);
    const bottom = Math.max(...ys);
    faceText.style.left = `${(1 - (left + right) / 2) * 100}%`;
    faceText.style.top = `${((top + bottom) / 2) * 100}%`;
    faceText.style.setProperty("--face-width", `${(right - left) * 100}%`);
  }
}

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
    
    let currentVibe = "CALM";
    let intensity = 0;
    let handGesture = "None";
    let gestureScore = 0;

    // Process Hand Gestures
    if (gestureResults.gestures.length > 0) {
      const gesture = gestureResults.gestures[0][0];
      handGesture = gesture.categoryName;
      gestureScore = gesture.score;
    }

    // Process Facial Expressions (AUs)
    if (faceResults.faceBlendshapes.length > 0) {
      const blendshapes = faceResults.faceBlendshapes[0].categories;
      
      // AU12: Smile
      const smile = (categoryScore(blendshapes, "mouthSmileLeft") + categoryScore(blendshapes, "mouthSmileRight")) / 2;
      
      // AU4: Brow Lowerer (Combining left and right for higher sensitivity)
      const browFurrow = (categoryScore(blendshapes, "browDownLeft") +
              categoryScore(blendshapes, "browDownRight")) / 2;
      const surprise = (categoryScore(blendshapes, "eyeWideLeft") +
            categoryScore(blendshapes, "eyeWideRight") +
            categoryScore(blendshapes, "jawOpen")) / 3;
      
      // Lowered the threshold to 0.25 to make the brow easier to trigger
      if (smile > 0.3 && smile >= browFurrow && smile >= surprise) {
        currentVibe = "JOY";
        intensity = smile;
      } else if (browFurrow > 0.25 && browFurrow >= surprise) {
        currentVibe = "FOCUS";
        intensity = browFurrow;
      } else if (surprise > 0.25) {
        currentVibe = "WOW";
        intensity = surprise;
      }
    }

    if (handGesture !== "None") {
      currentVibe = gestureLabels[handGesture] ?? handGesture.replaceAll("_", " ").toUpperCase();
      intensity = Math.max(intensity, gestureScore);
    }

    updateFaceText(faceResults.faceLandmarks[0], currentVibe, intensity);
    
    // Display the aggregated JSON-style payload
    vibeReadout.innerText = `Expression: ${currentVibe} (${intensity.toFixed(2)}) | Gesture: ${handGesture}`;
  }
  
  requestAnimationFrame(predictWebcam);
}

setupAI();