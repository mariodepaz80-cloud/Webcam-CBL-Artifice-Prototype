import { FaceLandmarker, GestureRecognizer, FilesetResolver } from "@mediapipe/tasks-vision";
import { generateTokens } from "./llm.js";

const video = document.getElementById("webcam");
const vibeReadout = document.getElementById("vibe-readout");
const llmStatus = document.getElementById("llm-status");
const modelInput = document.getElementById("model-name");
const writeButton = document.getElementById("write-button");
const pauseButton = document.getElementById("pause-button");
const clearButton = document.getElementById("clear-button");

const MAX_WORDS = 20;
const WORD_INTERVAL_MS = 1500;
const emotionStyles = {
  CALM: {
    style: "italic",
    color: "#8bdcff"
  },
  JOY: {
    style: "normal",
    color: "#ffe36e"
  },
  FOCUS: {
    style: "normal"
  },
  WOW: {
    style: "normal",
    color: "#ff78a8"
  },
  SAD: {
    style: "italic"
  }
};

const participants = Array.from(document.querySelectorAll(".face-text")).map((element, index) => ({
  index,
  element,
  wordsElement: element.querySelector(".sentence-words"),
  hasFace: false,
  hasHand: false,
  browDown: 0,
  wasTriggerActive: false,
  emotion: "CALM",
  intensity: 0,
  openness: 0.45,
  landmarks: null,
  trackCenter: null,
  writing: false,
  completed: false,
  wordQueue: [],
  wordCount: 0,
  timer: undefined,
  controller: undefined,
  generationId: 0,
  generationDone: false,
  error: undefined
}));

let faceLandmarker;
let gestureRecognizer;
let lastVideoTime = -1;
let modelsReady = false;
let llmReady = false;
let isPaused = false;
let isStarting = false;
let selectedModel;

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
  const averageSpread = fingertipDistances.reduce((sum, distance) => sum + distance, 0) /
    fingertipDistances.length;

  return Math.max(0, Math.min(1, (averageSpread - 0.45) / 0.4));
}

function detectEmotion(categories = []) {
  const smile = (
    categoryScore(categories, "mouthSmileLeft") +
    categoryScore(categories, "mouthSmileRight")
  ) / 2;
  const browFurrow = (
    categoryScore(categories, "browDownLeft") +
    categoryScore(categories, "browDownRight")
  ) / 2;
  const mouthFrown = (
    categoryScore(categories, "mouthFrownLeft") +
    categoryScore(categories, "mouthFrownRight")
  ) / 2;
  const sadFrown = Math.max(mouthFrown, categoryScore(categories, "browInnerUp") * 0.8);
  const surprise = (
    categoryScore(categories, "eyeWideLeft") +
    categoryScore(categories, "eyeWideRight") +
    categoryScore(categories, "jawOpen")
  ) / 3;

  if (smile > 0.3 && smile >= browFurrow && smile >= surprise) {
    return { emotion: "JOY", intensity: smile };
  }
  if (sadFrown > 0.2 && sadFrown >= browFurrow && sadFrown >= surprise) {
    return { emotion: "SAD", intensity: sadFrown };
  }
  if (browFurrow > 0.25 && browFurrow >= surprise) {
    return { emotion: "FOCUS", intensity: browFurrow };
  }
  if (surprise > 0.25) return { emotion: "WOW", intensity: surprise };
  return { emotion: "CALM", intensity: 0 };
}

function emotionColor(emotion, intensity) {
  if (emotion === "FOCUS") {
    const vividness = Math.max(0, Math.min(1, (intensity - 0.25) / 0.55));
    const start = [255, 179, 173];
    const end = [213, 0, 0];
    const channels = start.map((channel, index) =>
      Math.round(channel + (end[index] - channel) * vividness)
    );
    return `rgb(${channels.join(", ")})`;
  }

  if (emotion === "SAD") {
    const darkness = Math.max(0, Math.min(1, (intensity - 0.18) / 0.62));
    const lightness = Math.round(220 - darkness * 145);
    return `rgb(${lightness}, ${lightness}, ${lightness + 4})`;
  }

  return emotionStyles[emotion].color;
}

function applyEmotionStyle(word, emotion, intensity) {
  const style = emotionStyles[emotion];
  word.dataset.emotion = emotion;
  word.style.fontStyle = style.style;
  word.style.color = emotionColor(emotion, intensity);
}

function faceCenter(landmarks) {
  const xs = landmarks.map((point) => point.x);
  const ys = landmarks.map((point) => point.y);
  return {
    x: 1 - (Math.min(...xs) + Math.max(...xs)) / 2,
    y: (Math.min(...ys) + Math.max(...ys)) / 2
  };
}

function updateParticipantTypography(participant) {
  const { element, openness, emotion, intensity, landmarks } = participant;
  const center = faceCenter(landmarks);
  element.style.left = `${center.x * 100}%`;
  element.style.top = `${center.y * 100}%`;
  element.style.fontWeight = Math.round(100 + openness * 800);
  element.style.webkitTextStrokeWidth = `${openness * 2.5}px`;
  element.style.letterSpacing = `${-0.04 + openness * 0.12}em`;
  element.style.transform =
    `translate(-50%, -50%) scale(${(0.8 + intensity * 0.55) * (0.68 + openness * 0.82)})`;

  const label = element.querySelector(".participant-label");
  label.textContent = `PERSON ${participant.index + 1} · ${emotion}`;
}

function countActiveWriters() {
  return participants.filter((participant) => participant.writing).length;
}

function countDetectedFaces() {
  return participants.filter((participant) => participant.hasFace).length;
}

function updateControls() {
  const canStart = participants.some((participant) =>
    participant.hasFace && !participant.writing && !participant.completed
  );
  writeButton.disabled = !modelsReady || !llmReady || !canStart || isPaused || isStarting;
  pauseButton.disabled = countActiveWriters() === 0;
  pauseButton.textContent = isPaused ? "Resume" : "Pause";
}

function updateStatus(message, ready = false) {
  llmStatus.textContent = message;
  llmStatus.classList.toggle("is-ready", ready);
  llmStatus.classList.toggle("is-error", !ready);
}

function updateLiveReadout() {
  const present = participants.filter((participant) => participant.hasFace);
  if (!present.length) {
    vibeReadout.textContent = "No faces detected · invite up to two people into the frame";
    return;
  }

  vibeReadout.textContent = present.map((participant) => {
    const hand = participant.hasHand
      ? `hand ${Math.round(participant.openness * 100)}%`
      : "show a hand to shape the type";
    return `Person ${participant.index + 1}: ${participant.emotion} · ${hand}`;
  }).join("  |  ");
}

function updateSessionStatus() {
  const active = countActiveWriters();
  if (isPaused && active) {
    updateStatus("Paused · both sentences are saved");
    return;
  }
  if (active) {
    updateStatus(`Writing slowly · ${active} sentence${active === 1 ? "" : "s"} · ~30 seconds each`, true);
    return;
  }

  const completed = participants.filter((participant) => participant.completed).length;
  const failed = participants.find((participant) => participant.error);
  if (failed) {
    updateStatus(`Person ${failed.index + 1}: ${failed.error}`);
    return;
  }
  if (completed) {
    const finished = participants.filter((participant) => participant.completed);
    const completion = completed === participants.length
      ? `2 sentences complete · ${finished.map((participant) => participant.wordCount).join(" and ")} words`
      : `Person ${finished[0].index + 1} complete · ${finished[0].wordCount} words`;
    updateStatus(completion, true);
  }
}

async function checkLlmConnection() {
  try {
    const response = await fetch("/api/ollama/api/tags");
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `Ollama returned ${response.status}`);

    const model = modelInput.value.trim();
    if (!model) {
      selectedModel = undefined;
      llmReady = false;
      updateStatus("Enter a local model name");
      return false;
    }

    const installedModel = (result.models ?? []).find((entry) =>
      entry.name === model || entry.name.startsWith(`${model}:`)
    );
    if (!installedModel) {
      selectedModel = undefined;
      llmReady = false;
      updateStatus(`Model missing — run: ollama pull ${model}`);
      return false;
    }

    selectedModel = installedModel.name;
    llmReady = true;
    updateStatus(`Local model ready · ${selectedModel}`, true);
    return true;
  } catch (error) {
    llmReady = false;
    updateStatus("Ollama not reachable · start the Ollama app or service");
    console.error("Could not connect to the local Ollama service:", error);
    return false;
  }
}

function buildPrompt(participant) {
  return [
    "You are helping create a live, poetic typography artwork.",
    "The camera estimates visible facial expression only; do not claim to know a person's true feelings.",
    `Person ${participant.index + 1} currently has a ${participant.emotion.toLowerCase()} visible-expression impression with signal strength ${participant.intensity.toFixed(2)}.`,
    "Write exactly 20 unique English words as one natural, vivid, first-person sentence inspired by this impression.",
    "Avoid repeating words or phrases. Use varied, concrete language.",
    "Output only the sentence, with no label, quotation marks, numbers, explanation, or markdown."
  ].join(" ");
}

function buildVibePayload(participant) {
  return {
    person: participant.index + 1,
    visibleExpression: participant.emotion,
    expressionSignal: participant.intensity,
    browDown: participant.browDown,
    handGesture: participant.hand?.gesture ?? "None",
    handOpenness: participant.openness
  };
}

function groupTokensIntoWords(tokens) {
  const words = [];
  let word;

  for (const token of tokens) {
    for (const part of token.text.match(/\s+|[^\s]+/gu) ?? []) {
      if (/^\s+$/u.test(part)) {
        if (word) {
          words.push(word);
          word = undefined;
        }
      } else if (word) {
        word.text += part;
        word.confidence *= token.confidence;
      } else {
        word = { text: part, confidence: token.confidence };
      }
    }
  }

  if (word) words.push(word);
  return words;
}

function appendWord(participant, token) {
  const span = document.createElement("span");
  span.className = "typed-word token";
  span.textContent = token.text;
  span.style.setProperty("--confidence", String(token.confidence));
  applyEmotionStyle(span, participant.emotion, participant.intensity);
  participant.wordsElement.append(span, document.createTextNode(" "));
  participant.wordCount += 1;
}

function scheduleNextWord(participant, sessionId) {
  if (participant.timer || isPaused || !participant.writing ||
      participant.generationId !== sessionId || !participant.wordQueue.length) return;

  participant.timer = setTimeout(() => {
    participant.timer = undefined;
    if (isPaused || !participant.writing || participant.generationId !== sessionId) return;

    appendWord(participant, participant.wordQueue.shift());
    if (participant.wordCount >= MAX_WORDS) {
      const lastWord = participant.wordsElement.querySelector(".typed-word:last-of-type");
      if (lastWord && !/[.!?]$/u.test(lastWord.textContent)) {
        lastWord.textContent += ".";
      }
      participant.writing = false;
      participant.completed = true;
      participant.controller?.abort();
      participant.controller = undefined;
      updateControls();
      updateSessionStatus();
      return;
    }

    if (participant.generationDone && !participant.wordQueue.length) {
      const lastWord = participant.wordsElement.querySelector(".typed-word:last-of-type");
      if (lastWord && !/[.!?]$/u.test(lastWord.textContent)) {
        lastWord.textContent += ".";
      }
      participant.writing = false;
      participant.completed = true;
      updateControls();
      updateSessionStatus();
      return;
    }

    scheduleNextWord(participant, sessionId);
  }, WORD_INTERVAL_MS);
}

async function generateSentence(participant, sessionId) {
  const controller = new AbortController();
  participant.controller = controller;
  try {
    const tokens = await generateTokens(
      buildPrompt(participant),
      buildVibePayload(participant),
      { signal: controller.signal, model: selectedModel }
    );
    if (participant.generationId !== sessionId) return;

    const words = groupTokensIntoWords(tokens);
    if (!words.length) {
      throw new Error("The local model returned no words. Clear and try again.");
    }
    participant.wordQueue.push(...words.slice(0, MAX_WORDS));
    participant.generationDone = true;
    scheduleNextWord(participant, sessionId);
  } catch (error) {
    if (error.name !== "AbortError" && participant.generationId === sessionId) {
      participant.error = error.message || "Text generation failed";
      updateStatus(`Person ${participant.index + 1}: ${participant.error}`);
      console.error(`Sentence generation failed for person ${participant.index + 1}:`, error);
      participant.generationDone = true;
      if (!participant.wordQueue.length) {
        participant.writing = false;
        if (participant.timer) clearTimeout(participant.timer);
        participant.timer = undefined;
      } else {
        scheduleNextWord(participant, sessionId);
      }
      updateControls();
    }
  } finally {
    if (participant.generationId === sessionId) participant.generationDone = true;
    if (participant.controller === controller) participant.controller = undefined;
    if (participant.generationId === sessionId && !participant.wordQueue.length &&
        participant.wordCount < MAX_WORDS) {
      participant.writing = false;
      updateControls();
      updateSessionStatus();
    }
  }
}

async function startWriting(candidates = participants) {
  const targets = candidates.filter((participant) =>
    participant.hasFace && !participant.writing && !participant.completed
  );
  if (!modelsReady || !llmReady || !targets.length || isPaused || isStarting) return;
  isStarting = true;
  updateControls();
  try {
    for (const participant of targets) {
      participant.generationId += 1;
      participant.wordQueue = [];
      participant.wordCount = 0;
      participant.generationDone = false;
      participant.error = undefined;
      participant.completed = false;
      participant.writing = true;
      void generateSentence(participant, participant.generationId);
    }
    updateSessionStatus();
  } finally {
    isStarting = false;
    updateControls();
  }
}

function togglePause() {
  isPaused = !isPaused;
  if (isPaused) {
    for (const participant of participants) {
      if (participant.timer) clearTimeout(participant.timer);
      participant.timer = undefined;
    }
  } else {
    for (const participant of participants) {
      scheduleNextWord(participant, participant.generationId);
    }
  }
  updateControls();
  updateSessionStatus();
}

function clearSentences() {
  isPaused = false;
  for (const participant of participants) {
    participant.generationId += 1;
    participant.controller?.abort();
    if (participant.timer) clearTimeout(participant.timer);
    participant.wordsElement.replaceChildren();
    participant.wordQueue = [];
    participant.wordCount = 0;
    participant.generationDone = false;
    participant.writing = false;
    participant.completed = false;
    participant.error = undefined;
    participant.element.hidden = !participant.hasFace;
  }
  updateStatus("Sentences cleared");
  updateControls();
}

function matchHandsToFaces(gestureResults, faces) {
  const hands = (gestureResults.landmarks ?? []).map((landmarks, index) => ({
    landmarks,
    gesture: gestureResults.gestures?.[index]?.[0]?.categoryName,
    center: { x: 1 - landmarks[9].x, y: landmarks[9].y }
  }));
  const availableFaces = new Set(faces.map((face) => face.participant));

  for (const hand of hands) {
    let closestFace;
    let closestDistance = Infinity;
    for (const face of faces) {
      if (!availableFaces.has(face.participant)) continue;
      const distance = Math.hypot(
        hand.center.x - face.center.x,
        hand.center.y - face.center.y
      );
      if (distance < closestDistance) {
        closestFace = face;
        closestDistance = distance;
      }
    }
    if (closestFace) {
      closestFace.participant.hand = hand;
      availableFaces.delete(closestFace.participant);
    }
  }
}

function assignFaceParticipants(faces) {
  const availableParticipants = new Set(participants);
  const availableFaces = new Set(faces);

  if (faces.length === 2 && participants.every((participant) => participant.trackCenter)) {
    const [first, second] = faces;
    const [leftParticipant, rightParticipant] = participants;
    const directDistance =
      Math.hypot(first.center.x - leftParticipant.trackCenter.x, first.center.y - leftParticipant.trackCenter.y) +
      Math.hypot(second.center.x - rightParticipant.trackCenter.x, second.center.y - rightParticipant.trackCenter.y);
    const crossedDistance =
      Math.hypot(first.center.x - rightParticipant.trackCenter.x, first.center.y - rightParticipant.trackCenter.y) +
      Math.hypot(second.center.x - leftParticipant.trackCenter.x, second.center.y - leftParticipant.trackCenter.y);
    if (crossedDistance < directDistance) {
      first.participant = rightParticipant;
      second.participant = leftParticipant;
    } else {
      first.participant = leftParticipant;
      second.participant = rightParticipant;
    }
    return;
  }

  for (const participant of participants.filter((entry) => entry.trackCenter)) {
    let closestFace;
    let closestDistance = Infinity;
    for (const face of availableFaces) {
      const distance = Math.hypot(
        face.center.x - participant.trackCenter.x,
        face.center.y - participant.trackCenter.y
      );
      if (distance < closestDistance) {
        closestFace = face;
        closestDistance = distance;
      }
    }
    if (closestFace) {
      closestFace.participant = participant;
      availableFaces.delete(closestFace);
      availableParticipants.delete(participant);
    }
  }

  const remainingFaces = [...availableFaces].sort((left, right) => left.center.x - right.center.x);
  const remainingParticipants = [...availableParticipants].sort((left, right) => left.index - right.index);
  remainingFaces.forEach((face, index) => {
    face.participant = remainingParticipants[index];
  });
}

async function setupAI() {
  vibeReadout.textContent = "Loading face and hand tracking…";
  updateStatus("Checking local Ollama model…");
  try {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
    );

    faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate: "GPU"
      },
      outputFaceBlendshapes: true,
      runningMode: "VIDEO",
      numFaces: 2
    });

    gestureRecognizer = await GestureRecognizer.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
        delegate: "GPU"
      },
      runningMode: "VIDEO",
      numHands: 2
    });

    modelsReady = true;
    updateControls();
    llmReady = await checkLlmConnection();
    updateControls();
    await startCamera();
  } catch (error) {
    vibeReadout.textContent = `Tracking setup failed: ${error.message}`;
    console.error("Could not initialize face and hand tracking:", error);
  }
}

async function startCamera() {
  vibeReadout.textContent = "Requesting camera access…";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    video.addEventListener("loadeddata", predictWebcam, { once: true });
  } catch (error) {
    vibeReadout.textContent = `Camera unavailable: ${error.message}`;
    console.error("Could not start the webcam:", error);
  }
}

function predictWebcam() {
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const nowInMs = performance.now();
    const faceResults = faceLandmarker.detectForVideo(video, nowInMs);
    const gestureResults = gestureRecognizer.recognizeForVideo(video, nowInMs);
    const faces = faceResults.faceLandmarks.map((landmarks, index) => ({
      landmarks,
      blendshapes: faceResults.faceBlendshapes[index]?.categories ?? [],
      center: faceCenter(landmarks)
    }));
    assignFaceParticipants(faces);

    faces.forEach((face) => {
      face.participant.hasFace = true;
      face.participant.landmarks = face.landmarks;
      face.participant.trackCenter = face.center;
      Object.assign(face.participant, detectEmotion(face.blendshapes));
      face.participant.element.hidden = false;
    });

    const visibleParticipants = new Set(faces.map((face) => face.participant));
    for (const participant of participants) {
      if (!visibleParticipants.has(participant)) {
        participant.hasFace = false;
        participant.browDown = 0;
        participant.wasTriggerActive = false;
        participant.landmarks = null;
        participant.element.hidden = participant.wordCount === 0;
      }
    }

    matchHandsToFaces(gestureResults, faces);
    const triggeredParticipants = [];
    for (const face of faces) {
      const participant = face.participant;
      const hand = participant.hand;
      participant.hasHand = Boolean(hand);
      participant.browDown = (
        categoryScore(face.blendshapes, "browDownLeft") +
        categoryScore(face.blendshapes, "browDownRight")
      ) / 2;
      participant.openness = hand
        ? handOpenness(hand.landmarks) ?? 0.45
        : 0.45;
      const closedFist = Boolean(hand &&
        (isClosedFist(hand.landmarks) || hand.gesture === "Closed_Fist"));
      if (closedFist) {
        participant.openness = 0;
      }
      updateParticipantTypography(participant);

      const triggerActive = participant.browDown > 0.4 || closedFist;
      if (triggerActive && !participant.wasTriggerActive &&
          !participant.writing && !participant.completed) {
        triggeredParticipants.push(participant);
      }
      participant.wasTriggerActive = triggerActive;

      if (participant.writing) {
        scheduleNextWord(participant, participant.generationId);
      }
    }

    if (triggeredParticipants.length) void startWriting(triggeredParticipants);

    for (const participant of participants) participant.hand = undefined;
    updateLiveReadout();
    updateControls();
  }

  requestAnimationFrame(predictWebcam);
}

writeButton.addEventListener("click", startWriting);
pauseButton.addEventListener("click", togglePause);
clearButton.addEventListener("click", clearSentences);
modelInput.addEventListener("change", checkLlmConnection);
setupAI();
