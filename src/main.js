import { FaceLandmarker, GestureRecognizer, FilesetResolver } from "@mediapipe/tasks-vision";

const video = document.getElementById("webcam");
const vibeReadout = document.getElementById("vibe-readout");
const faceText = document.getElementById("face-text");

let faceLandmarker;
let gestureRecognizer;
let lastVideoTime = -1;

const emotionColors = {
  CALM: "#8bdcff",
  JOY: "#ffe36e",
  WOW: "#ff78a8"
};

const emotionStyles = {
  CALM: { family: "'DM Serif Display'", style: "italic", color: emotionColors.CALM },
  JOY: { family: "'Bungee'", style: "normal", color: emotionColors.JOY },
  FOCUS: { family: "'Climate Crisis'", style: "normal" },
  WOW: { family: "'Rubik Glitch'", style: "normal", color: emotionColors.WOW },
  SAD: { family: "'IM Fell English'", style: "italic" }
};

function categoryScore(categories, name) {
  return categories.find((category) => category.categoryName === name)?.score ?? 0;
}

function isClosedFist(landmarks) {
  if (!landmarks || landmarks.length < 21) return false;

  const wrist = landmarks[0];
  const fingerJoints = [6, 10, 14, 18];
  const fingertips = [8, 12, 16, 20];
  const curledFingers = fingertips.filter((tipIndex, index) => {
    const joint = landmarks[fingerJoints[index]];
    const tip = landmarks[tipIndex];
    return Math.hypot(tip.x - wrist.x, tip.y - wrist.y) <
      Math.hypot(joint.x - wrist.x, joint.y - wrist.y);
  }).length;

  return curledFingers >= 3;
}

function handOpenness(landmarks) {
  if (!landmarks || landmarks.length < 21) return null;

  const palm = landmarks[9];
  const wrist = landmarks[0];
  const palmLength = Math.hypot(palm.x - wrist.x, palm.y - wrist.y);
  if (palmLength === 0) return null;

  const fingertipDistances = [8, 12, 16, 20].map((index) =>
    Math.hypot(landmarks[index].x - palm.x, landmarks[index].y - palm.y) / palmLength
  );
  const averageSpread = fingertipDistances.reduce((sum, distance) => sum + distance, 0) / fingertipDistances.length;

  return Math.max(0, Math.min(1, (averageSpread - 0.45) / 0.4));
}

function updateFontStyle(element, style, openness) {
  element.style.fontFamily = style.family;
  element.style.fontStyle = style.style ?? "normal";
  element.style.fontWeight = Math.round(100 + openness * 800);
  element.style.webkitTextStrokeWidth = `${openness * 6}px`;
  element.style.letterSpacing = `${-0.08 + openness * 0.2}em`;
}

function positionText(element, landmarks) {
  if (landmarks?.length) {
    const xs = landmarks.map((point) => point.x);
    const ys = landmarks.map((point) => point.y);
    const left = Math.min(...xs);
    const right = Math.max(...xs);
    const top = Math.min(...ys);
    const bottom = Math.max(...ys);
    element.style.left = `${(1 - (left + right) / 2) * 100}%`;
    element.style.top = `${((top + bottom) / 2) * 100}%`;
  }
}

function focusColor(intensity) {
  const vividness = Math.max(0, Math.min(1, (intensity - 0.25) / 0.55));
  const start = [255, 179, 173];
  const end = [213, 0, 0];
  const channels = start.map((channel, index) =>
    Math.round(channel + (end[index] - channel) * vividness)
  );
  return `rgb(${channels.join(", ")})`;
}

function sadColor(intensity) {
  const darkness = Math.max(0, Math.min(1, (intensity - 0.18) / 0.62));
  const lightness = Math.round(220 - darkness * 145);
  return `rgb(${lightness}, ${lightness}, ${lightness + 4})`;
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
    
    let currentEmotion = "CALM";
    let intensity = 0;
    const handLandmarks = gestureResults.landmarks?.[0] ?? null;
    const recognizedGesture = gestureResults.gestures?.[0]?.[0]?.categoryName;
    let openness = handOpenness(handLandmarks);
    const closedFist = handLandmarks && isClosedFist(handLandmarks);
    if (closedFist || recognizedGesture === "Closed_Fist") openness = 0;

    // Process Facial Expressions (AUs)
    if (faceResults.faceBlendshapes.length > 0) {
      const blendshapes = faceResults.faceBlendshapes[0].categories;
      
      // AU12: Smile
      const smile = (categoryScore(blendshapes, "mouthSmileLeft") + categoryScore(blendshapes, "mouthSmileRight")) / 2;
      
      // AU4: Brow Lowerer (Combining left and right for higher sensitivity)
      const browFurrow = (categoryScore(blendshapes, "browDownLeft") +
              categoryScore(blendshapes, "browDownRight")) / 2;
      const mouthFrown = (categoryScore(blendshapes, "mouthFrownLeft") +
        categoryScore(blendshapes, "mouthFrownRight")) / 2;
      const sadFrown = Math.max(mouthFrown, categoryScore(blendshapes, "browInnerUp") * 0.8);
      const surprise = (categoryScore(blendshapes, "eyeWideLeft") +
            categoryScore(blendshapes, "eyeWideRight") +
            categoryScore(blendshapes, "jawOpen")) / 3;
      
      // Lowered the threshold to 0.25 to make the brow easier to trigger
      if (smile > 0.3 && smile >= browFurrow && smile >= surprise) {
        currentEmotion = "JOY";
        intensity = smile;
      } else if (sadFrown > 0.2 && sadFrown >= browFurrow && sadFrown >= surprise) {
        currentEmotion = "SAD";
        intensity = sadFrown;
      } else if (browFurrow > 0.25 && browFurrow >= surprise) {
        currentEmotion = "FOCUS";
        intensity = browFurrow;
      } else if (surprise > 0.25) {
        currentEmotion = "WOW";
        intensity = surprise;
      }
    }

    const faceLandmarks = faceResults.faceLandmarks[0];
    faceText.hidden = !faceLandmarks;
    if (faceLandmarks) {
      faceText.textContent = currentEmotion;
      faceText.dataset.intensity = intensity.toFixed(2);
      faceText.dataset.emotion = currentEmotion;
      faceText.dataset.openness = (openness ?? 0.45).toFixed(2);
      const faceOpenness = openness ?? 0.45;
      const faceStyle = currentEmotion === "SAD"
        ? {
          ...emotionStyles.SAD,
          family: intensity >= 0.5 ? "'Special Elite'" : "'IM Fell English'"
        }
        : emotionStyles[currentEmotion];
      faceText.style.color = currentEmotion === "FOCUS"
        ? focusColor(intensity)
        : currentEmotion === "SAD"
          ? sadColor(intensity)
        : faceStyle.color;
      updateFontStyle(faceText, faceStyle, faceOpenness);
      faceText.style.transform = `translate(-50%, -50%) scale(${(0.8 + intensity * 0.55) * (0.68 + faceOpenness * 0.82)})`;
      positionText(faceText, faceLandmarks);
    }

    vibeReadout.innerText = `Expression: ${currentEmotion} (${intensity.toFixed(2)})`;
  }
  
  requestAnimationFrame(predictWebcam);
}

setupAI();