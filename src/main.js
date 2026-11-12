import { FaceLandmarker, GestureRecognizer, FilesetResolver } from "@mediapipe/tasks-vision";

const video = document.getElementById("webcam");
const vibeReadout = document.getElementById("vibe-readout");
const llmStatus = document.getElementById("llm-status");
const modelInput = document.getElementById("model-name");
const writeButton = document.getElementById("write-button");
const pauseButton = document.getElementById("pause-button");
const clearButton = document.getElementById("clear-button");
const completionPopup = document.getElementById("completion-popup");
const dismissCompletionButton = document.getElementById("dismiss-completion");

const TARGET_WORDS = 20;
const MIN_WORDS = TARGET_WORDS - 3;
const MAX_WORDS = TARGET_WORDS + 3;
const WORD_INTERVAL_MS = 1500;
const securityStageThresholds = [4, 9, 14, MIN_WORDS];
const EMOTION_SIGNAL_THRESHOLD = 0.28;
const EMOTION_SIGNAL_CUE_THRESHOLD = 0.22;
const EMOTION_STABILITY_FRAMES = 8;
const emotionStyles = {
  CALM: {
    families: ["'DM Serif Display', serif", "'Fraunces', serif", "'Bodoni Moda', serif"],
    style: "italic",
    color: "#8bdcff"
  },
  JOY: {
    families: ["'Mountains of Christmas', cursive", "'Henny Penny', cursive", "'Kablammo', cursive"],
    style: "normal",
    color: "#ffe36e"
  },
  FOCUS: {
    families: ["'Fira Sans', sans-serif", "'IBM Plex Mono', monospace", "'JetBrains Mono', monospace"],
    style: "normal"
  },
  WOW: {
    families: ["'Bungee', sans-serif", "'Climate Crisis', sans-serif", "'Rubik Glitch', sans-serif"],
    style: "normal",
    color: "#ff78a8"
  },
  ANGER: {
    families: ["'Bungee', sans-serif", "'Rubik Glitch', sans-serif", "'Climate Crisis', sans-serif"],
    style: "normal",
    color: "#ff705e"
  },
  STRESS: {
    families: ["'JetBrains Mono', monospace", "'Fira Sans', sans-serif", "'Bungee', sans-serif"],
    style: "normal",
    color: "#ffae6b"
  },
  CONFUSION: {
    families: ["'Kablammo', cursive", "'Fraunces', serif", "'Henny Penny', cursive"],
    style: "normal",
    color: "#c5a5ff"
  },
  DISGUST: {
    families: ["'UnifrakturCook', serif", "'IM Fell English', serif", "'Rubik Glitch', sans-serif"],
    style: "italic",
    color: "#a7db7b"
  },
  CURIOSITY: {
    families: ["'Bodoni Moda', serif", "'DM Serif Display', serif", "'Fraunces', serif"],
    style: "italic",
    color: "#8bdcff"
  },
  SAD: {
    families: ["'IM Fell English', serif", "'Fraunces', serif", "'UnifrakturCook', serif"],
    style: "italic"
  }
};

const participants = Array.from(document.querySelectorAll(".face-text")).map((element, index) => ({
  index,
  element,
  wordsElement: element.querySelector(".sentence-words"),
  hasFace: false,
  hasHand: false,
  emotion: "CALM",
  intensity: 0,
  pendingEmotion: "CALM",
  pendingEmotionFrames: 0,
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
let isPaused = false;
let isStarting = false;
let selectedModel;
const sessionParticipants = new Set();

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
  const scores = new Map(categories.map(({ categoryName, score }) => [categoryName, score]));
  const score = (name) => scores.get(name) ?? 0;
  const average = (...names) => names.reduce((total, name) => total + score(name), 0) / names.length;
  const browDownLeft = score("browDownLeft");
  const browDownRight = score("browDownRight");
  const browFurrow = (browDownLeft + browDownRight) / 2;
  const browAsymmetry = Math.abs(browDownLeft - browDownRight);
  const innerBrow = score("browInnerUp");
  const eyeSquint = average("eyeSquintLeft", "eyeSquintRight");
  const eyeWide = average("eyeWideLeft", "eyeWideRight");
  const mouthPress = average("mouthPressLeft", "mouthPressRight");
  const mouthFrown = average("mouthFrownLeft", "mouthFrownRight");
  const smile = average("mouthSmileLeft", "mouthSmileRight");
  const sneer = average("noseSneerLeft", "noseSneerRight");
  const jawOpen = score("jawOpen");
  const stressCueCount = [
    eyeSquint,
    mouthPress,
    browFurrow
  ].filter((value) => value >= EMOTION_SIGNAL_CUE_THRESHOLD).length;
  const angerHasMultipleCues = browFurrow >= 0.25 &&
    (mouthPress >= EMOTION_SIGNAL_CUE_THRESHOLD || sneer >= EMOTION_SIGNAL_CUE_THRESHOLD);
  const confusionHasMultipleCues =
    (browAsymmetry >= EMOTION_SIGNAL_CUE_THRESHOLD && (innerBrow >= 0.2 || eyeSquint >= 0.2)) ||
    innerBrow >= 0.35;

  const candidates = [
    {
      emotion: "ANGER",
      intensity: angerHasMultipleCues ? browFurrow * 0.55 + mouthPress * 0.55 + sneer * 0.3 : 0
    },
    {
      emotion: "STRESS",
      intensity: stressCueCount >= 2 ? eyeSquint * 0.55 + mouthPress * 0.5 + browFurrow * 0.25 : 0
    },
    {
      emotion: "CONFUSION",
      intensity: confusionHasMultipleCues ? innerBrow * 0.5 + browAsymmetry * 0.65 + eyeSquint * 0.25 : 0
    },
    {
      emotion: "DISGUST",
      intensity: sneer * 0.7 + score("mouthUpperUpLeft") * 0.25 + score("mouthUpperUpRight") * 0.25
    },
    { emotion: "JOY", intensity: smile },
    { emotion: "SAD", intensity: mouthFrown * 0.65 + innerBrow * 0.4 },
    { emotion: "WOW", intensity: eyeWide * 0.45 + jawOpen * 0.6 },
    {
      emotion: "CURIOSITY",
      intensity: average("browOuterUpLeft", "browOuterUpRight") * 0.55 + eyeWide * 0.35
    },
    { emotion: "FOCUS", intensity: browFurrow * 0.65 + eyeSquint * 0.3 }
  ];
  const strongest = candidates.reduce((best, candidate) =>
    candidate.intensity > best.intensity ? candidate : best
  );

  return strongest.intensity >= EMOTION_SIGNAL_THRESHOLD
    ? { emotion: strongest.emotion, intensity: Math.min(1, strongest.intensity) }
    : { emotion: "CALM", intensity: 0 };
}

function updateParticipantEmotion(participant, categories) {
  const detected = detectEmotion(categories);
  if (detected.emotion === participant.emotion) {
    participant.pendingEmotion = detected.emotion;
    participant.pendingEmotionFrames = 0;
    participant.intensity += (detected.intensity - participant.intensity) * 0.35;
    return;
  }

  if (detected.emotion !== participant.pendingEmotion) {
    participant.pendingEmotion = detected.emotion;
    participant.pendingEmotionFrames = 1;
    return;
  }

  participant.pendingEmotionFrames += 1;
  if (participant.pendingEmotionFrames >= EMOTION_STABILITY_FRAMES) {
    participant.emotion = detected.emotion;
    participant.intensity = detected.intensity;
    participant.pendingEmotionFrames = 0;
  }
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

function fontFamilyForIntensity(style, intensity) {
  const normalizedIntensity = Math.max(0, Math.min(1, intensity));
  const fontIndex = Math.min(
    style.families.length - 1,
    Math.floor(normalizedIntensity * style.families.length)
  );
  return style.families[fontIndex];
}

function applyEmotionStyle(word, emotion, intensity) {
  const style = emotionStyles[emotion];
  word.dataset.emotion = emotion;
  word.style.fontFamily = fontFamilyForIntensity(style, intensity);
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
  const stage = participant.completed ? 5 : securityStageForWords(participant.wordCount);
  element.style.left = `${center.x * 100}%`;
  element.style.top = `${center.y * 100}%`;
  element.style.fontWeight = Math.round(100 + openness * 800);
  element.style.webkitTextStrokeWidth = `${openness * 2.5}px`;
  element.style.letterSpacing = `${-0.04 + openness * 0.12}em`;
  element.dataset.securityStage = String(stage);
  element.style.transform =
    `translate(-50%, -50%) scale(${(0.8 + intensity * 0.55) * (0.68 + openness * 0.82)}) skew(${stage * 1.2}deg, ${stage * -0.5}deg)`;

  const label = element.querySelector(".participant-label");
  label.textContent = stage >= 3
    ? `PERSON ${participant.index + 1} · ${emotion} · PROFILE EXPOSED`
    : stage
      ? `PERSON ${participant.index + 1} · ${emotion} · PROFILE BUILDING`
      : `PERSON ${participant.index + 1} · ${emotion}`;
}

function securityStageForWords(wordCount) {
  return securityStageThresholds.filter((threshold) => wordCount >= threshold).length;
}

function updateSecurityDistortion() {
  const wordCount = Math.max(...participants.map((participant) => participant.wordCount));
  const sessionComplete = sessionParticipants.size > 0 &&
    [...sessionParticipants].every((participant) => participant.completed);
  const stage = sessionComplete ? 5 : securityStageForWords(wordCount);
  document.getElementById("container").dataset.securityStage = String(stage);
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
  writeButton.disabled = !modelsReady || !canStart || isPaused || isStarting;
  pauseButton.disabled = countActiveWriters() === 0;
  pauseButton.textContent = isPaused ? "Resume scan" : "Pause scan";
}

function updateStatus(message, ready = false) {
  llmStatus.textContent = message;
  llmStatus.classList.toggle("is-ready", ready);
  llmStatus.classList.toggle("is-error", !ready);
}

function updateLiveReadout() {
  const present = participants.filter((participant) => participant.hasFace);
  if (!present.length) {
    vibeReadout.textContent = "NO SIGNAL · STEP INTO FRAME TO BEGIN OBSERVATION";
    return;
  }

  vibeReadout.textContent = present.map((participant) => {
    const hand = participant.hasHand
      ? `HAND ${Math.round(participant.openness * 100)}%`
      : "SHOW A HAND TO SHAPE THE TYPE";
    return `SIGNAL 0${participant.index + 1} · ${participant.emotion} · ${hand}`;
  }).join("  |  ");
}

function updateSessionStatus() {
  const active = countActiveWriters();
  if (isPaused && active) {
    updateStatus("Scan paused · profile held in this session");
    return;
  }
  if (active) {
    updateStatus(`Composing ${active} profile${active === 1 ? "" : "s"} · take a moment`, true);
    return;
  }

  const completed = participants.filter((participant) => participant.completed).length;
  const failed = participants.find((participant) => participant.error);
  if (failed) {
    updateStatus(`Person ${failed.index + 1}: ${failed.error}`);
    return;
  }
  if (completed) {
    const completion = completed === participants.length
      ? `Profiles composed · ${MIN_WORDS}–${MAX_WORDS} words each · no verdict`
      : `Signal 0${participants.find((participant) => participant.completed).index + 1} composed · no verdict`;
    updateStatus(completion, true);
  }
}

async function checkOllama() {
  const model = modelInput.value.trim();
  if (!model) {
    updateStatus("Enter a local model name");
    return false;
  }

  try {
    const response = await fetch("/api/ollama/api/tags");
    if (!response.ok) throw new Error(`Ollama returned ${response.status}`);

    const { models = [] } = await response.json();
    const installedModel = models.find((entry) =>
      entry.name === model || entry.name.startsWith(`${model}:`)
    );
    if (!installedModel) {
      selectedModel = undefined;
      updateStatus(`Model missing — run: ollama pull ${model}`);
      return false;
    }

    selectedModel = installedModel.name;
    updateStatus(`Local model ready · ${selectedModel}`, true);
    return true;
  } catch (error) {
    updateStatus("Ollama not reachable · start Ollama to write");
    console.error("Could not connect to the local Ollama service:", error);
    return false;
  }
}

function buildPrompt(participant) {
  return [
    "Write one poetic, slightly eerie sentence about data privacy. Begin with a brief abstract image, then turn it into a clear data-safety caution.",
    "The final clause must be a complete independent clause with an explicit subject and finite verb, not a fragment.",
    "End by advising the reader to check where their data goes or who can access it before sharing.",
    "Do not guess or describe the reader's identity, lifestyle, habits, choices, or personal circumstances.",
    `The uncertain expression estimate (${participant.emotion.toLowerCase()}, signal ${participant.intensity.toFixed(2)}) may color the tone only; it reveals no personal facts.`,
    `Write one grammatical sentence of ${MIN_WORDS}–${MAX_WORDS} words, aiming for ${TARGET_WORDS}. Use a semicolon or conjunction to join the poetic opening to the complete final clause; adjust the length as needed to finish the thought.`,
    "Output only the sentence, with no heading, quotation marks, count, explanation, or markdown."
  ].join(" ");
}

function queueStreamedWords(participant, sessionId, text) {
  for (const token of text.split(/\s+/u)) {
    const word = token.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}'’-]+$/gu, "");
    if (!word || participant.wordCount + participant.wordQueue.length >= MAX_WORDS) continue;
    participant.wordQueue.push(word);
  }
  scheduleNextWord(participant, sessionId);
}

function appendWord(participant, word) {
  const span = document.createElement("span");
  span.className = "typed-word";
  span.textContent = word;
  applyEmotionStyle(span, participant.emotion, participant.intensity);
  participant.wordsElement.append(span, document.createTextNode(" "));
  participant.wordCount += 1;
  updateSecurityDistortion();
}

function completeSentence(participant) {
  if (participant.completed) return;

  const lastWord = participant.wordsElement.querySelector(".typed-word:last-of-type");
  if (lastWord && !/[.!?]$/u.test(lastWord.textContent)) {
    lastWord.textContent += ".";
  }
  participant.writing = false;
  participant.completed = true;
  participant.controller?.abort();
  participant.controller = undefined;
  updateSecurityDistortion();
  completionPopup.hidden = !(
    sessionParticipants.size > 0 &&
    [...sessionParticipants].every((entry) => entry.completed)
  );
  updateControls();
  updateSessionStatus();
}

function scheduleNextWord(participant, sessionId) {
  if (participant.timer || isPaused || !participant.writing ||
      participant.generationId !== sessionId || !participant.wordQueue.length) return;

  participant.timer = setTimeout(() => {
    participant.timer = undefined;
    if (isPaused || !participant.writing || participant.generationId !== sessionId) return;

    appendWord(participant, participant.wordQueue.shift());
    if (participant.wordCount >= MAX_WORDS) {
      completeSentence(participant);
      return;
    }

    if (participant.generationDone && !participant.wordQueue.length) {
      if (participant.wordCount >= MIN_WORDS) {
        completeSentence(participant);
        return;
      }
      participant.writing = false;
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
    const response = await fetch("/api/ollama/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        model: selectedModel ?? modelInput.value.trim(),
        prompt: buildPrompt(participant),
        stream: true,
        options: {
          num_predict: 72,
          repeat_penalty: 1.2,
          repeat_last_n: 64,
          temperature: 0.55
        }
      })
    });

    if (!response.ok) {
      throw new Error(`Ollama returned ${response.status}: ${await response.text()}`);
    }
    if (!response.body) throw new Error("Ollama did not return a readable text stream.");

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let pendingText = "";

    function readLine(line) {
      if (!line.trim()) return;
      const payload = JSON.parse(line);
      if (payload.error) throw new Error(payload.error);
      if (typeof payload.response !== "string") return;
      pendingText += payload.response;
      const parts = pendingText.split(/\s+/u);
      pendingText = parts.pop() ?? "";
      queueStreamedWords(participant, sessionId, parts.join(" "));
    }

    try {
      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const line of lines) readLine(line);
        if (done) break;
        if (participant.generationId !== sessionId) {
          await reader.cancel();
          return;
        }
      }

      if (buffer.trim()) readLine(buffer);
      if (pendingText.trim()) queueStreamedWords(participant, sessionId, pendingText.trim());
      if (participant.wordQueue.length + participant.wordCount < MIN_WORDS &&
          participant.generationId === sessionId && !participant.error) {
        participant.error = `The model returned fewer than ${MIN_WORDS} words. Clear and try again.`;
        console.error(participant.error);
      }
    } finally {
      reader.releaseLock();
    }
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
    if (participant.generationId === sessionId && !participant.wordQueue.length) {
      if (participant.wordCount >= MIN_WORDS) {
        completeSentence(participant);
      } else {
        participant.writing = false;
        updateControls();
        updateSessionStatus();
      }
    }
  }
}

async function startWriting() {
  const targets = participants.filter((participant) =>
    participant.hasFace && !participant.writing && !participant.completed
  );
  if (!modelsReady || !targets.length || isPaused || isStarting) return;
  isStarting = true;
  updateControls();
  try {
    if (!await checkOllama()) return;

    for (const participant of targets) {
      sessionParticipants.add(participant);
      participant.generationId += 1;
      participant.wordQueue = [];
      participant.wordCount = 0;
      participant.generationDone = false;
      participant.error = undefined;
      participant.completed = false;
      participant.writing = true;
      void generateSentence(participant, participant.generationId);
    }
    completionPopup.hidden = true;
    updateSecurityDistortion();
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
  sessionParticipants.clear();
  completionPopup.hidden = true;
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
  updateSecurityDistortion();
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
    await checkOllama();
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
      updateParticipantEmotion(face.participant, face.blendshapes);
      face.participant.element.hidden = false;
    });

    const visibleParticipants = new Set(faces.map((face) => face.participant));
    for (const participant of participants) {
      if (!visibleParticipants.has(participant)) {
        participant.hasFace = false;
        participant.landmarks = null;
        participant.element.hidden = participant.wordCount === 0;
      }
    }

    matchHandsToFaces(gestureResults, faces);
    for (const face of faces) {
      const participant = face.participant;
      const hand = participant.hand;
      participant.hasHand = Boolean(hand);
      participant.openness = hand
        ? handOpenness(hand.landmarks) ?? 0.45
        : 0.45;
      if (hand && (isClosedFist(hand.landmarks) || hand.gesture === "Closed_Fist")) {
        participant.openness = 0;
      }
      updateParticipantTypography(participant);

      if (participant.writing) {
        scheduleNextWord(participant, participant.generationId);
      }
    }

    for (const participant of participants) participant.hand = undefined;
    updateLiveReadout();
    updateControls();
  }

  requestAnimationFrame(predictWebcam);
}

writeButton.addEventListener("click", startWriting);
pauseButton.addEventListener("click", togglePause);
clearButton.addEventListener("click", clearSentences);
dismissCompletionButton.addEventListener("click", () => {
  completionPopup.hidden = true;
});
modelInput.addEventListener("change", checkOllama);

setupAI();
