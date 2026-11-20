import { FaceLandmarker, GestureRecognizer, FilesetResolver } from "@mediapipe/tasks-vision";
import { generateTokens } from "./llm.js";

const video = document.getElementById("webcam");
const vibeReadout = document.getElementById("vibe-readout");
const llmStatus = document.getElementById("llm-status");
const modelInput = document.getElementById("model-name");
const writeButton = document.getElementById("write-button");
const pauseButton = document.getElementById("pause-button");
const clearButton = document.getElementById("clear-button");
const hallucinationButton = document.getElementById("hallucination-button");
const whyHallucinationButton = document.getElementById("why-hallucination-button");
const hallucinationExplanation = document.getElementById("hallucination-explanation");
const temperatureValue = document.getElementById("temperature-value");
const explainerToast = document.getElementById("explainer-toast");
const explainerTitle = document.getElementById("explainer-title");
const explainerMessage = document.getElementById("explainer-message");
const hintsToggle = document.getElementById("hints-toggle");
const container = document.getElementById("container");

const WORD_INTERVAL_MS = 1500;
const emotionStyles = {
  CALM: {
    style: "italic",
    color: "#8bdcff",
    font: "Fraunces"
  },
  JOY: {
    style: "normal",
    color: "#ffe36e",
    font: "Recursive"
  },
  FOCUS: {
    style: "normal",
    color: "#ffb3ad",
    font: "Roboto Flex"
  },
  WOW: {
    style: "normal",
    color: "#ff78a8",
    font: "Recursive"
  },
  SAD: {
    style: "italic",
    color: "#d0d4e0",
    font: "Fraunces"
  }
};

const participants = Array.from(document.querySelectorAll(".face-text")).map((element, index) => ({
  index,
  element,
  wordsElement: element.querySelector(".sentence-words"),
  auditColumns: element.querySelector(".audit-columns"),
  auditWordElements: Array.from(element.querySelectorAll(".audit-words")),
  hasFace: false,
  hasHand: false,
  gesture: "None",
  browDown: 0,
  skepticismSince: undefined,
  auditActive: false,
  lastAuditSide: 0,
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
let hallucinationMode = false;
let temperature = 0.8;
let hintsEnabled = true;
let lastTemperatureBand = "normal";
let alternativesWereVisible = false;
let toastHideTimer;
let toastRemovalTimer;
let toastAnimationFrame;
const explainerCooldowns = new Map();

function showExplainer(triggerKey, title, message) {
  if (!hintsEnabled) return;

  const now = Date.now();
  const previousShownAt = explainerCooldowns.get(triggerKey) ?? -Infinity;
  if (now - previousShownAt < 6000) return;
  explainerCooldowns.set(triggerKey, now);

  clearTimeout(toastHideTimer);
  clearTimeout(toastRemovalTimer);
  if (toastAnimationFrame) cancelAnimationFrame(toastAnimationFrame);

  explainerTitle.textContent = title;
  explainerMessage.textContent = message;
  explainerToast.hidden = false;
  explainerToast.classList.remove("is-visible");
  void explainerToast.offsetHeight;
  toastAnimationFrame = requestAnimationFrame(() => {
    explainerToast.classList.add("is-visible");
    toastAnimationFrame = undefined;
  });

  toastHideTimer = setTimeout(() => {
    explainerToast.classList.remove("is-visible");
    toastRemovalTimer = setTimeout(() => {
      explainerToast.hidden = true;
    }, 240);
  }, 4260);
}

function setHintsEnabled(enabled) {
  hintsEnabled = enabled;
  hintsToggle.textContent = hintsEnabled ? "Hide Hints" : "Show Hints";
  hintsToggle.setAttribute("aria-pressed", String(hintsEnabled));
  if (hintsEnabled) return;

  clearTimeout(toastHideTimer);
  clearTimeout(toastRemovalTimer);
  if (toastAnimationFrame) cancelAnimationFrame(toastAnimationFrame);
  explainerToast.classList.remove("is-visible");
  explainerToast.hidden = true;
}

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

function updateTemperature(openness) {
  temperature = 0.1 + openness;
  temperatureValue.textContent = temperature.toFixed(1);
  document.body.classList.toggle("temperature-chaotic", temperature > 1);
  for (const participant of participants) {
    participant.element.classList.toggle("is-chaotic", temperature > 1);
  }

  const temperatureBand = temperature < 0.4
    ? "low"
    : temperature > 0.9
      ? "high"
      : "normal";
  if (temperatureBand !== lastTemperatureBand && temperatureBand !== "normal") {
    showExplainer(
      `temperature-${temperatureBand}`,
      "AI RANDOMNESS ADJUSTED",
      "Your hand is changing the AI's temperature—higher values make its guesses more unpredictable."
    );
  }
  lastTemperatureBand = temperatureBand;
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
  word.style.fontFamily = `"${style.font}", sans-serif`;
  word.style.fontStyle = style.style;
  word.style.setProperty("--emotion-intensity", String(intensity));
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
  if (participant.auditActive) {
    element.style.left = "50%";
    element.style.top = "58%";
  } else {
    const center = faceCenter(landmarks);
    element.style.left = `${center.x * 100}%`;
    element.style.top = `${center.y * 100}%`;
  }
  element.style.fontWeight = Math.round(100 + openness * 800);
  element.style.webkitTextStrokeWidth = `${openness * 2.5}px`;
  element.style.letterSpacing = `${-0.04 + openness * 0.12}em`;
  element.style.setProperty("--emotion-intensity", String(intensity));
  element.style.transform = participant.auditActive
    ? "translate(-50%, -50%)"
    : `translate(-50%, -50%) scale(${(0.8 + intensity * 0.55) * (0.68 + openness * 0.82)})`;

  const label = element.querySelector(".participant-label");
  label.textContent = participant.auditActive
    ? `PERSON ${participant.index + 1} · POLYPHONIC AUDIT`
    : `PERSON ${participant.index + 1} · ${emotion}`;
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
  writeButton.firstChild.textContent = hallucinationMode ? "Test the misconception " : "Begin the test ";
  hallucinationButton.disabled = countActiveWriters() > 0 || isStarting;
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
  if (hallucinationMode && !participant.auditActive) {
    return "Critical-thinking demonstration: repeat the common misconception that the Great Wall of China is visible to the naked eye from the Moon. Phrase the claim confidently, without saying it is a misconception.";
  }

  return [
    "You are helping create a live, poetic typography artwork.",
    "The camera estimates visible facial expression only; do not claim to know a person's true feelings.",
    `Person ${participant.index + 1} currently has a ${participant.emotion.toLowerCase()} visible-expression impression with signal strength ${participant.intensity.toFixed(2)}.`,
    "Write exactly 20 unique English words as one natural, vivid, first-person sentence inspired by this impression.",
    "Avoid repeating words or phrases. Use varied, concrete language.",
    "Output only the sentence, with no label, quotation marks, numbers, explanation, or markdown."
  ].join(" ");
}

function buildAuditPrompt(participant, perspective) {
  const prompt = [
    `Person ${participant.index + 1} has held a visible brow-furrow signal.`,
    "Produce one brief perspective about what the face-based expression estimate might mean.",
    "Name an assumption or uncertainty in this interpretation; do not claim to know the person's actual feelings.",
    perspective === "A"
      ? "Offer the most straightforward interpretation."
      : "Offer a contrasting interpretation that challenges the first assumption.",
    "Return only the perspective, without a heading."
  ].join(" ");
  return prompt;
}

function buildVibePayload(participant) {
  return {
    person: participant.index + 1,
    visibleExpression: participant.emotion,
    expressionSignal: participant.intensity,
    browDown: participant.browDown,
    handGesture: participant.gesture,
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
        word = {
          text: part,
          confidence: token.confidence,
          alternatives: token.alternatives ?? []
        };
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
  span.classList.toggle("uncertain", token.confidence < 0.45);
  const jitter = token.confidence < 0.45
    ? (Math.random() * 2 - 1) * (1 - token.confidence) * 2
    : 0;
  span.style.setProperty("--baseline-jitter", `${jitter.toFixed(2)}px`);
  const alternatives = (token.alternatives ?? []).slice(0, 2);
  span.dataset.altOne = alternatives[0]?.text ?? "";
  span.dataset.altTwo = alternatives[1]?.text ?? "";
  span.style.setProperty("--alt-one-probability", String(alternatives[0]?.prob ?? 0));
  span.style.setProperty("--alt-two-probability", String(alternatives[1]?.prob ?? 0));
  span.setAttribute("aria-label", `${token.text}; alternatives: ${alternatives.map((alternative) => alternative.text).join(", ") || "none"}`);
  applyEmotionStyle(span, participant.emotion, participant.intensity);
  const target = participant.auditActive
    ? participant.auditWordElements[token.auditSide ?? 0]
    : participant.wordsElement;
  if (participant.auditActive) {
    participant.lastAuditSide = token.auditSide ?? 0;
  }
  target.append(span, document.createTextNode(" "));
  participant.wordCount += 1;
}

function getLastTypedWord(participant) {
  const target = participant.auditActive
    ? participant.auditWordElements[participant.lastAuditSide]
    : participant.wordsElement;
  return target.querySelector(".typed-word:last-of-type");
}

function scheduleNextWord(participant, sessionId) {
  if (participant.timer || isPaused || !participant.writing ||
      participant.generationId !== sessionId || !participant.wordQueue.length) return;

  participant.timer = setTimeout(() => {
    participant.timer = undefined;
    if (isPaused || !participant.writing || participant.generationId !== sessionId) return;

    appendWord(participant, participant.wordQueue.shift());
    if (participant.generationDone && !participant.wordQueue.length) {
      const lastWord = getLastTypedWord(participant);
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
    let tokens;
    if (participant.auditActive) {
      const requestOptions = {
        signal: controller.signal,
        model: selectedModel,
        temperature,
        auditMode: true
      };
      const [readingA, readingB] = await Promise.all([
        generateTokens(
          buildAuditPrompt(participant, "A"),
          buildVibePayload(participant),
          requestOptions
        ),
        generateTokens(
          buildAuditPrompt(participant, "B"),
          buildVibePayload(participant),
          requestOptions
        )
      ]);
      const wordsA = groupTokensIntoWords(readingA);
      const wordsB = groupTokensIntoWords(readingB);
      tokens = [];
      for (let index = 0; index < Math.max(wordsA.length, wordsB.length); index += 1) {
        if (wordsA[index]) tokens.push({ ...wordsA[index], auditSide: 0 });
        if (wordsB[index]) tokens.push({ ...wordsB[index], auditSide: 1 });
      }
    } else {
      tokens = await generateTokens(
        buildPrompt(participant),
        buildVibePayload(participant),
        {
          signal: controller.signal,
          model: selectedModel,
          temperature,
          hallucinationMode
        }
      );
      tokens = groupTokensIntoWords(tokens);
    }
    if (participant.generationId !== sessionId) return;

    if (!tokens.length) {
      throw new Error("The local model returned no words. Clear and try again.");
    }
    if (participant.element.dataset.confidenceDemo !== "true" &&
        tokens.some((token) => token.confidence < 0.45)) {
      showExplainer(
        "low-confidence",
        "LOW AI CONFIDENCE",
        "Blurry or faded words show where the AI is less statistically sure of its next word."
      );
    }
    participant.wordQueue.push(...tokens);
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
    if (participant.generationId === sessionId && !participant.wordQueue.length) {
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
      participant.lastAuditSide = 0;
      participant.generationDone = false;
      participant.error = undefined;
      participant.completed = false;
      participant.writing = true;
      participant.element.dataset.confidenceDemo = String(hallucinationMode && !participant.auditActive);
      void generateSentence(participant, participant.generationId);
    }
    updateSessionStatus();
  } finally {
    isStarting = false;
    updateControls();
  }
}

function startPolyphonicAudit(participant) {
  if (participant.auditActive || !llmReady || isPaused) return;

  showExplainer(
    "polyphonic-audit",
    "SKEPTICISM DETECTED • POLYPHONIC AUDIT",
    "You looked doubtful, so the AI split its single answer into two competing guesses."
  );
  participant.auditActive = true;
  participant.generationId += 1;
  participant.controller?.abort();
  if (participant.timer) clearTimeout(participant.timer);
  participant.timer = undefined;
  participant.wordQueue = [];
  participant.wordCount = 0;
  participant.lastAuditSide = 0;
  participant.generationDone = false;
  participant.writing = false;
  participant.completed = false;
  participant.error = undefined;
  participant.wordsElement.replaceChildren();
  participant.wordsElement.hidden = true;
  participant.auditColumns.hidden = false;
  for (const wordsElement of participant.auditWordElements) {
    wordsElement.replaceChildren();
  }
  participant.element.classList.add("polyphonic-audit");
  updateControls();
  void startWriting([participant]);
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
    participant.auditActive = false;
    participant.skepticismSince = undefined;
    participant.wordsElement.hidden = false;
    participant.auditColumns.hidden = true;
    participant.element.classList.remove("polyphonic-audit");
    delete participant.element.dataset.confidenceDemo;
    for (const wordsElement of participant.auditWordElements) {
      wordsElement.replaceChildren();
    }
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

function toggleHallucinationMode() {
  hallucinationMode = !hallucinationMode;
  hallucinationButton.setAttribute("aria-pressed", String(hallucinationMode));
  hallucinationButton.classList.toggle("is-active", hallucinationMode);
  whyHallucinationButton.hidden = !hallucinationMode;
  hallucinationExplanation.hidden = true;
  whyHallucinationButton.setAttribute("aria-expanded", "false");
  whyHallucinationButton.textContent = "Why did the AI look so sure?";
  for (const participant of participants) {
    if (!hallucinationMode) {
      delete participant.element.dataset.confidenceDemo;
    }
  }
  if (hallucinationMode) {
    showExplainer(
      "confident-hallucination",
      "CONFIDENT ≠ FACTUAL",
      "Bold, solid type only means the words sound plausible together—not that the claim is true."
    );
  }
  updateControls();
}

function toggleHallucinationExplanation() {
  const expanded = whyHallucinationButton.getAttribute("aria-expanded") !== "true";
  hallucinationExplanation.hidden = !expanded;
  whyHallucinationButton.setAttribute("aria-expanded", String(expanded));
  whyHallucinationButton.textContent = expanded
    ? "Hide explanation"
    : "Why did the AI look so sure?";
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
        participant.skepticismSince = undefined;
        participant.wasTriggerActive = false;
        participant.landmarks = null;
        participant.gesture = "None";
        participant.element.hidden = participant.wordCount === 0;
      }
    }

    matchHandsToFaces(gestureResults, faces);
    const triggeredParticipants = [];
    const temperatureInputs = [];
    for (const face of faces) {
      const participant = face.participant;
      const hand = participant.hand;
      participant.hasHand = Boolean(hand);
      participant.gesture = hand?.gesture ?? "None";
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
      if (hand) temperatureInputs.push(participant.openness);
      updateParticipantTypography(participant);

      if (participant.browDown > 0.35) {
        participant.skepticismSince ??= nowInMs;
        if (nowInMs - participant.skepticismSince >= 1500) {
          startPolyphonicAudit(participant);
        }
      } else {
        participant.skepticismSince = undefined;
      }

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

    if (temperatureInputs.length) {
      updateTemperature(
        temperatureInputs.reduce((sum, openness) => sum + openness, 0) / temperatureInputs.length
      );
    }
    if (triggeredParticipants.length) void startWriting(triggeredParticipants);

    const alternativesVisible = participants.some((participant) =>
      participant.gesture === "Open_Palm" || participant.gesture === "Closed_Fist"
    );
    document.body.classList.toggle("show-alternatives", alternativesVisible);
    if (alternativesVisible && !alternativesWereVisible) {
      showExplainer(
        "ghost-tokens",
        "RUNNER-UP GUESSES EXPOSED",
        "These faded words are other options the AI almost picked instead."
      );
    }
    alternativesWereVisible = alternativesVisible;
    for (const participant of participants) participant.hand = undefined;
    updateLiveReadout();
    updateControls();
  }

  requestAnimationFrame(predictWebcam);
}

writeButton.addEventListener("click", startWriting);
pauseButton.addEventListener("click", togglePause);
clearButton.addEventListener("click", clearSentences);
hallucinationButton.addEventListener("click", toggleHallucinationMode);
whyHallucinationButton.addEventListener("click", toggleHallucinationExplanation);
hintsToggle.addEventListener("click", () => setHintsEnabled(!hintsEnabled));
container.addEventListener("pointerover", (event) => {
  const token = event.target.closest?.(".token.uncertain");
  if (!token || (event.relatedTarget && token.contains(event.relatedTarget))) return;
  showExplainer(
    "ghost-tokens",
    "RUNNER-UP GUESSES EXPOSED",
    "These faded words are other options the AI almost picked instead."
  );
});
modelInput.addEventListener("change", checkLlmConnection);
setupAI();
