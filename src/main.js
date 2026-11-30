import { FaceLandmarker, GestureRecognizer, FilesetResolver } from "@mediapipe/tasks-vision";
import QRCode from "qrcode";
import "@fontsource-variable/roboto-flex/full.css";
import "@fontsource-variable/fraunces/full.css";
import "@fontsource-variable/fraunces/full-italic.css";
import "@fontsource-variable/recursive/full.css";
import "@fontsource-variable/space-grotesk/index.css";
import "@fontsource-variable/bodoni-moda/index.css";
import "@fontsource/im-fell-english/latin.css";
import "@fontsource/im-fell-english/latin-italic.css";

const stage = document.getElementById("stage");
const video = document.getElementById("webcam");
const skeletonCanvas = document.getElementById("hand-skeleton-canvas");
const skeletonCtx = skeletonCanvas ? skeletonCanvas.getContext("2d") : null;
const vibeReadout = document.getElementById("vibe-readout");
const ludicToast = document.getElementById("ludic-toast");
const llmStatus = document.getElementById("llm-status");
const modelInput = document.getElementById("model-name");
const writeButton = document.getElementById("write-button");
const pauseButton = document.getElementById("pause-button");
const clearButton = document.getElementById("clear-button");
const restartButton = document.getElementById("restart-button");
const finaleOverlay = document.getElementById("finale-overlay");
const poemQrCanvas = document.getElementById("poem-qr");
const qrStatus = document.getElementById("qr-status");
const typeReasoning = document.getElementById("type-reasoning");
const drawerToggle = document.getElementById("drawer-toggle");
const studioDrawer = document.getElementById("studio-drawer");
const keepsakeLayer = document.getElementById("keepsake-layer");
const handCursors = [
  document.getElementById("hand-cursor-0"),
  document.getElementById("hand-cursor-1")
];

const POEM_WORD_COUNT_MIN = 10;
const POEM_WORD_COUNT_MAX = 15;
const WORD_INTERVAL_MIN_MS = 7500;
const WORD_INTERVAL_MAX_MS = 13500;
const POEM_REVISION_INTERVAL_MS = 20000;
const CUE_HISTORY_LIMIT = 12;
const TYPE_FAMILY_POOL = [
  "Fraunces",
  "Recursive",
  "Roboto Flex",
  "Bodoni Moda",
  "IM Fell English",
  "Space Grotesk"
];

// Hold durations (in ms)
const SUMMON_HOLD_MS = 4000;
const JUDGE_HOLD_MS = 1200;
const FLICKER_GRACE_MS = 350;

// Pinch hysteresis: tighter threshold to grab, wider threshold to release cleanly
const PINCH_GRAB_THRESHOLD = 0.048;
const PINCH_RELEASE_THRESHOLD = 0.074;
const PINCH_COOLDOWN_MS = 300;
const RING_CIRCUMFERENCE = 2 * Math.PI * 26;

// 21-point MediaPipe hand bone connections
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]
];

const typefaceStacks = {
  "Fraunces": "'Fraunces Variable', serif",
  "Recursive": "'Recursive Variable', sans-serif",
  "Roboto Flex": "'Roboto Flex Variable', sans-serif",
  "Bodoni Moda": "'Bodoni Moda Variable', serif",
  "IM Fell English": "'IM Fell English', serif",
  "Space Grotesk": "'Space Grotesk Variable', sans-serif"
};

const typeRefinementSchema = {
  type: "object",
  properties: {
    deltas: {
      type: "object",
      properties: {
        weight: { type: "number" },
        width: { type: "number" },
        slant: { type: "number" },
        soft: { type: "number" },
        wonk: { type: "number" },
        casual: { type: "number" },
        mono: { type: "number" },
        grade: { type: "number" },
        opsz: { type: "number" },
        tracking: { type: "number" },
        scale: { type: "number" }
      },
      required: ["weight", "width", "slant", "soft", "wonk", "casual", "mono", "grade", "opsz", "tracking", "scale"],
      additionalProperties: false
    },
    family: { type: "string", enum: ["", ...TYPE_FAMILY_POOL] },
    reasoning: { type: "string" }
  },
  required: ["deltas", "family", "reasoning"],
  additionalProperties: false
};

const participants = Array.from(document.querySelectorAll(".face-text")).map((element, index) => {
  const artworkContainer = element.querySelector(".font-artwork");
  const wordsContainer = element.querySelector(".sentence-words");
  return {
    index,
    element,
    contentElement: artworkContainer || wordsContainer,
    hasFace: false,
    hasHand: false,
    emotion: "NEUTRAL",
    intensity: 0,
    emotionScores: {},
    landmarks: null,
    trackCenter: null,
    pos: { x: index === 0 ? 0.34 : 0.66, y: 0.44 },
    manuallyPlaced: false,
    isGrabbed: false,
    grabHandSlot: undefined,
    wordGrab: undefined,
    remixCount: 0,
    writing: false,
    completed: false,
    wordCount: 0,
    wordItems: [],
    layoutPositions: [],
    poemWords: [],
    poemWordCount: 0,
    currentTypeState: undefined,
    refinementStep: 0,
    cueHistory: [],
    previousCueCenter: undefined,
    lastCueSampleAt: 0,
    lastHandStyleAt: 0,
    refinementController: undefined,
    smoothedHandOpenness: 0,
    handWidthNudge: 0,
    refinementInFlight: false,
    poemStarted: false,
    nextRevisionAt: 0,
    revisionInFlight: false,
    timer: undefined,
    controller: undefined,
    generationId: 0,
    error: undefined
  };
});

const keepsakes = [];

const handHoldState = [
  { gesture: null, startTime: 0, lastSeenTime: 0, triggered: false, isPinching: false, lastReleaseTime: 0 },
  { gesture: null, startTime: 0, lastSeenTime: 0, triggered: false, isPinching: false, lastReleaseTime: 0 }
];

let doubleThumbStartTime = 0;
let doubleThumbTriggered = false;
let faceLandmarker;
let gestureRecognizer;
let lastVideoTime = -1;
let modelsReady = false;
let isPaused = false;
let isStarting = false;
let isSessionFinished = false;
let selectedModel;
let ollamaReady = false;
let lastCollisionTime = 0;

function showToast(message) {
  if (ludicToast) ludicToast.textContent = message;
}

function emotionName(emotion) {
  return emotion.replaceAll("_", " ");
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

function updatePinchState(hand, slotIndex, now) {
  const hold = handHoldState[slotIndex];
  if (!hand || !hand.landmarks || hand.landmarks.length < 21) {
    hold.isPinching = false;
    return false;
  }
  if (now - hold.lastReleaseTime < PINCH_COOLDOWN_MS) {
    hold.isPinching = false;
    return false;
  }

  const thumbTip = hand.landmarks[4];
  const indexTip = hand.landmarks[8];
  const pinchDist = Math.hypot(thumbTip.x - indexTip.x, thumbTip.y - indexTip.y);

  if (hold.isPinching) {
    if (pinchDist > PINCH_RELEASE_THRESHOLD) {
      hold.isPinching = false;
      hold.lastReleaseTime = now;
    }
  } else if (pinchDist < PINCH_GRAB_THRESHOLD) {
    hold.isPinching = true;
  }

  return hold.isPinching;
}

function pinchMidpoint(landmarks) {
  return {
    x: 1 - (landmarks[4].x + landmarks[8].x) / 2,
    y: (landmarks[4].y + landmarks[8].y) / 2
  };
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

function drawHandSkeletons(hands) {
  if (!skeletonCanvas || !skeletonCtx) return;

  const width = skeletonCanvas.clientWidth || window.innerWidth;
  const height = skeletonCanvas.clientHeight || window.innerHeight;
  if (skeletonCanvas.width !== width || skeletonCanvas.height !== height) {
    skeletonCanvas.width = width;
    skeletonCanvas.height = height;
  }

  skeletonCtx.clearRect(0, 0, width, height);
  if (!hands || !hands.length) return;

  hands.forEach((hand, idx) => {
    const lms = hand.landmarks;
    if (!lms || lms.length < 21) return;

    const isPinch = handHoldState[idx]?.isPinching;
    const strokeColor = isPinch
      ? "rgba(216, 216, 212, 0.84)"
      : "rgba(158, 158, 152, 0.72)";

    skeletonCtx.save();
    skeletonCtx.lineWidth = 2.5;
    skeletonCtx.strokeStyle = strokeColor;
    skeletonCtx.shadowColor = strokeColor;
    skeletonCtx.shadowBlur = 10;

    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const a = lms[startIdx];
      const b = lms[endIdx];
      skeletonCtx.beginPath();
      skeletonCtx.moveTo((1 - a.x) * width, a.y * height);
      skeletonCtx.lineTo((1 - b.x) * width, b.y * height);
      skeletonCtx.stroke();
    }

    for (let i = 0; i < lms.length; i++) {
      const pt = lms[i];
      const x = (1 - pt.x) * width;
      const y = pt.y * height;
      const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;

      skeletonCtx.beginPath();
      skeletonCtx.arc(x, y, isTip ? 5 : 3.2, 0, Math.PI * 2);
      skeletonCtx.fillStyle = isTip ? "#d8d8d4" : strokeColor;
      skeletonCtx.fill();
    }

    skeletonCtx.restore();
  });
}

function detectEmotion(categories = [], previousScores = {}) {
  const smile = (categoryScore(categories, "mouthSmileLeft") + categoryScore(categories, "mouthSmileRight")) / 2;
  const cheekSquint = (categoryScore(categories, "cheekSquintLeft") + categoryScore(categories, "cheekSquintRight")) / 2;
  const browDown = (categoryScore(categories, "browDownLeft") + categoryScore(categories, "browDownRight")) / 2;
  const browInnerUp = categoryScore(categories, "browInnerUp");
  const browOuterUp = (categoryScore(categories, "browOuterUpLeft") + categoryScore(categories, "browOuterUpRight")) / 2;
  const mouthFrown = (categoryScore(categories, "mouthFrownLeft") + categoryScore(categories, "mouthFrownRight")) / 2;
  const mouthLowerDown = (categoryScore(categories, "mouthLowerDownLeft") + categoryScore(categories, "mouthLowerDownRight")) / 2;
  const mouthUpperUp = (categoryScore(categories, "mouthUpperUpLeft") + categoryScore(categories, "mouthUpperUpRight")) / 2;
  const mouthPress = (categoryScore(categories, "mouthPressLeft") + categoryScore(categories, "mouthPressRight")) / 2;
  const mouthStretch = (categoryScore(categories, "mouthStretchLeft") + categoryScore(categories, "mouthStretchRight")) / 2;
  const noseSneer = (categoryScore(categories, "noseSneerLeft") + categoryScore(categories, "noseSneerRight")) / 2;
  const eyeWide = (categoryScore(categories, "eyeWideLeft") + categoryScore(categories, "eyeWideRight")) / 2;
  const eyeSquint = (categoryScore(categories, "eyeSquintLeft") + categoryScore(categories, "eyeSquintRight")) / 2;
  const jawOpen = categoryScore(categories, "jawOpen");
  const jawForward = categoryScore(categories, "jawForward");

  const rawScores = {
    HAPPY: smile * 0.72 + cheekSquint * 0.38,
    VERY_HAPPY: smile * 0.95 + cheekSquint * 0.55,
    CURIOSITY: eyeWide * 0.38 + browOuterUp * 0.4 + browInnerUp * 0.18,
    CONFUSED: browDown * 0.34 + browInnerUp * 0.38 + mouthPress * 0.18 + eyeSquint * 0.12,
    SURPRISED: eyeWide * 0.45 + jawOpen * 0.4 + browOuterUp * 0.25,
    ANGER: (browDown * 0.45 + eyeSquint * 0.2) * (0.4 + Math.min(1, (mouthPress + jawForward + noseSneer) * 1.4)),
    DISGUST: noseSneer * 0.65 + mouthUpperUp * 0.45 + eyeSquint * 0.15,
    FEAR: eyeWide * 0.45 + mouthStretch * 0.5 + browInnerUp * 0.3,
    SAD: mouthFrown * 0.6 + mouthLowerDown * 0.25 + browInnerUp * 0.35,
    FOCUS: (eyeSquint * 0.55 + browDown * 0.4) * Math.max(0, 1 - (smile + mouthFrown + jawOpen) * 1.8)
  };

  const smoothed = {};
  const alpha = 0.35;
  for (const key of Object.keys(rawScores)) {
    const prev = previousScores[key] ?? 0;
    smoothed[key] = prev * (1 - alpha) + rawScores[key] * alpha;
  }

  const thresholds = {
    HAPPY: 0.28,
    VERY_HAPPY: 0.58,
    CURIOSITY: 0.28,
    CONFUSED: 0.25,
    SURPRISED: 0.26,
    ANGER: 0.24,
    DISGUST: 0.24,
    FEAR: 0.25,
    SAD: 0.24,
    FOCUS: 0.26
  };

  let bestEmotion = "NEUTRAL";
  let bestScore = 0;

  for (const [emotion, score] of Object.entries(smoothed)) {
    if (score >= thresholds[emotion] && score > bestScore) {
      bestEmotion = emotion;
      bestScore = score;
    }
  }

  return {
    emotion: bestEmotion,
    intensity: bestEmotion === "NEUTRAL" ? 0 : Math.min(1, bestScore * 1.35),
    emotionScores: smoothed
  };
}

function morphCollidedElement(containerElement, otherTypeState, morphSeed = 0) {
  const words = containerElement.querySelectorAll(".typed-word");
  if (!words.length) return;
  const family = otherTypeState?.family || TYPE_FAMILY_POOL[morphSeed % TYPE_FAMILY_POOL.length];
  words.forEach((word, index) => {
    word.style.fontFamily = typefaceStacks[family];
    word.style.color = "#d8d8d4";
    word.style.letterSpacing = `${Number.parseFloat(word.style.letterSpacing || "0") + 0.006}em`;
    word.style.setProperty("--word-rotation", `${(index % 2 ? 1 : -1) * 1.2}deg`);
  });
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
  const label = participant.element.querySelector(".participant-label");
  if (label) {
    const family = participant.currentTypeState?.family;
    label.textContent = `P${participant.index + 1}${family ? ` · ${family}` : " · STILLFORM"}`;
  }
}

function updateKeepsakeTransform(k) {
  k.element.style.left = `${k.pos.x * 100}%`;
  k.element.style.top = `${k.pos.y * 100}%`;
  k.element.style.transform = `translate(-50%, -50%) scale(${k.scale})`;
  k.element.classList.toggle("is-grabbed", k.isGrabbed);
}

function resolveAllCollisions() {
  const collidables = [];

  for (const p of participants) {
    if (!p.element.hidden && p.wordCount > 0) {
      collidables.push({
        type: "participant",
        ref: p,
        element: p.element,
        contentElement: p.contentElement,
        pos: p.pos,
        emotion: p.emotion,
        intensity: p.intensity,
        seed: p.remixCount
      });
    }
  }

  for (const k of keepsakes) {
    collidables.push({
      type: "keepsake",
      ref: k,
      element: k.element,
      contentElement: k.contentElement,
      pos: k.pos,
      emotion: k.emotion,
      intensity: k.intensity,
      seed: 1
    });
  }

  if (collidables.length < 2) return;

  for (let i = 0; i < collidables.length; i++) {
    for (let j = i + 1; j < collidables.length; j++) {
      const a = collidables[i];
      const b = collidables[j];

      const rA = a.element.getBoundingClientRect();
      const rB = b.element.getBoundingClientRect();
      if (!rA.width || !rB.width) continue;

      const overlapX = Math.min(rA.right, rB.right) - Math.max(rA.left, rB.left);
      const overlapY = Math.min(rA.bottom, rB.bottom) - Math.max(rA.top, rB.top);

      if (overlapX > 14 && overlapY > 14) {
        const dx = a.pos.x - b.pos.x;
        const dy = a.pos.y - b.pos.y;
        const dist = Math.hypot(dx, dy) || 0.01;
        const nx = dx / dist;
        const ny = dy / dist;

        if (a.type === "participant") a.ref.manuallyPlaced = true;
        if (b.type === "participant") b.ref.manuallyPlaced = true;

        a.pos.x = Math.max(0.12, Math.min(0.88, a.pos.x + nx * 0.045));
        a.pos.y = Math.max(0.12, Math.min(0.88, a.pos.y + ny * 0.035));
        b.pos.x = Math.max(0.12, Math.min(0.88, b.pos.x - nx * 0.045));
        b.pos.y = Math.max(0.12, Math.min(0.88, b.pos.y - ny * 0.035));

        if (a.type === "keepsake") updateKeepsakeTransform(a.ref);
        if (b.type === "keepsake") updateKeepsakeTransform(b.ref);

        const now = performance.now();
        if (now - lastCollisionTime > 850) {
          lastCollisionTime = now;
          a.element.classList.remove("is-colliding");
          b.element.classList.remove("is-colliding");
          void a.element.offsetWidth;
          a.element.classList.add("is-colliding");
          b.element.classList.add("is-colliding");

          morphCollidedElement(a.contentElement, b.ref.currentTypeState, a.seed);
          morphCollidedElement(b.contentElement, a.ref.currentTypeState, b.seed);

          showToast("Two compositions briefly meet.");
        }
      }
    }
  }
}

function stampKeepsake(participant) {
  if (participant.wordCount === 0) {
    showToast("Let a few words arrive before saving the poem.");
    return;
  }

  const clone = participant.element.cloneNode(true);
  clone.removeAttribute("id");
  clone.classList.remove("face-text", "is-grabbed", "is-colliding");
  clone.classList.add("keepsake-item");

  const keptPos = {
    x: Math.max(0.16, Math.min(0.84, participant.pos.x)),
    y: Math.max(0.16, Math.min(0.84, participant.pos.y))
  };

  const label = clone.querySelector(".participant-label");
  if (label) label.textContent = `STUDY · P${participant.index + 1}`;
  keepsakeLayer.appendChild(clone);

  const keepsakeObj = {
    element: clone,
    contentElement: clone.querySelector(".font-artwork") || clone.querySelector(".sentence-words"),
    pos: keptPos,
    scale: 0.86,
    emotion: participant.emotion,
    intensity: participant.intensity,
    poemText: participant.poemWords.slice(0, participant.poemWordCount).join(" "),
    labelPrefix: `P${participant.index + 1}`,
    isGrabbed: false,
    grabHandSlot: undefined
  };
  updateKeepsakeTransform(keepsakeObj);
  keepsakes.push(keepsakeObj);

  resetParticipantSession(participant, false);
  participant.pos.x = keptPos.x < 0.5 ? 0.68 : 0.32;
  participant.pos.y = 0.36;
  participant.manuallyPlaced = false;
  showToast(`Poem ${participant.index + 1} saved to the composition.`);
}

function poemTextForQr() {
  const savedPoems = keepsakes.map((keepsake) =>
    keepsake.poemText || [...keepsake.element.querySelectorAll(".typed-word")]
      .map((word) => word.textContent)
      .join(" ")
  );
  const currentPoems = participants
    .filter((participant) => participant.poemWords.length)
    .map((participant) => participant.poemWords.slice(0, participant.poemWordCount).join(" "));
  return [...savedPoems, ...currentPoems].filter(Boolean).join("\n\n").trim();
}

async function renderPoemQr() {
  if (!poemQrCanvas || !qrStatus) return;
  const poemText = poemTextForQr();
  poemQrCanvas.hidden = true;
  qrStatus.textContent = "";
  if (!poemText) {
    qrStatus.textContent = "No poem was generated in this session.";
    return;
  }

  try {
    await QRCode.toCanvas(poemQrCanvas, poemText, {
      width: 220,
      margin: 1,
      color: { dark: "#10100f", light: "#ffffff" }
    });
    poemQrCanvas.hidden = false;
    qrStatus.textContent = "Scan to keep the poem.";
  } catch (error) {
    console.error("Could not create the local poem QR code:", error);
    qrStatus.textContent = "The poem is ready, but its QR code could not be created.";
  }
}

function finishInteraction() {
  if (isSessionFinished) return;
  isSessionFinished = true;
  isPaused = true;

  for (const p of participants) {
    if (p.timer) clearTimeout(p.timer);
    p.controller?.abort();
    p.revisionController?.abort();
    p.refinementController?.abort();
    p.generationId += 1;
    p.writing = false;
    p.isGrabbed = false;
  }
  for (const cursor of handCursors) {
    if (cursor) cursor.hidden = true;
  }

  stage.classList.add("is-finished");
  if (finaleOverlay) finaleOverlay.hidden = false;
  void renderPoemQr();
  showToast("The poem is complete.");
  updateControls();
}

function restartInteraction() {
  isSessionFinished = false;
  stage.classList.remove("is-finished");
  if (finaleOverlay) finaleOverlay.hidden = true;
  if (poemQrCanvas) poemQrCanvas.hidden = true;
  doubleThumbStartTime = 0;
  doubleThumbTriggered = false;
  clearAll();
}

function resetParticipantSession(participant, hideElement = true) {
  participant.generationId += 1;
  participant.controller?.abort();
  participant.revisionController?.abort();
  participant.refinementController?.abort();
  if (participant.timer) clearTimeout(participant.timer);
  participant.timer = undefined;
  participant.contentElement.replaceChildren();
  participant.wordCount = 0;
  participant.wordItems = [];
  participant.wordGrab = undefined;
  participant.poemWords = [];
  participant.currentTypeState = undefined;
  participant.refinementStep = 0;
  participant.refinementInFlight = false;
  participant.cueHistory = [];
  participant.previousCueCenter = undefined;
  participant.smoothedHandOpenness = 0;
  participant.handWidthNudge = 0;
  participant.poemWordCount = 0;
  participant.layoutPositions = [];
  participant.poemStarted = false;
  participant.revisionInFlight = false;
  participant.nextRevisionAt = 0;
  participant.writing = false;
  participant.completed = false;
  participant.error = undefined;
  if (hideElement) {
    participant.element.hidden = !participant.hasFace;
  }
}

function countActiveWriters() {
  return participants.filter((participant) => participant.writing).length;
}

function updateControls() {
  const canStart = participants.some((participant) =>
    participant.hasFace && !participant.poemStarted
  );
  if (writeButton) writeButton.disabled = !modelsReady || !canStart || isPaused || isStarting || isSessionFinished;
  if (pauseButton) {
    pauseButton.disabled = countActiveWriters() === 0 || isSessionFinished;
    pauseButton.textContent = isPaused ? "Resume" : "Pause";
  }
}

function updateStatus(message, ready = false) {
  if (!llmStatus) return;
  llmStatus.textContent = message;
  llmStatus.classList.toggle("is-ready", ready);
  llmStatus.classList.toggle("is-error", !ready);
  if (!ready && !isSessionFinished) {
    showToast(message);
  }
}

function updateLiveReadout() {
  if (!vibeReadout) return;
  const present = participants.filter((participant) => participant.hasFace);
  if (!present.length) {
    vibeReadout.textContent = "Step into frame";
    return;
  }

  vibeReadout.textContent = present.map((participant) =>
    `${participant.hasHand ? "Face + gesture present" : "Face present"}`
  ).join("  ·  ");
}

function updateSessionStatus() {
  if (isSessionFinished) return;
  const active = countActiveWriters();
  if (isPaused && active) {
    updateStatus("Paused", true);
    showToast("Paused");
    return;
  }
  if (active) {
    updateStatus(`Writing a poem (${active} active)`, true);
    showToast("The poem is arriving slowly.");
    return;
  }

  const completed = participants.filter((participant) => participant.completed).length;
  const failed = participants.find((participant) => participant.error);
  if (failed) {
    updateStatus(`P${failed.index + 1}: ${failed.error}`);
    return;
  }
  if (completed) {
    updateStatus("Poem complete · the composition remains open", true);
    showToast("The poem remains open to touch.");
  }
}

async function checkOllama() {
  const model = modelInput ? modelInput.value.trim() : "";
  if (!model) {
    selectedModel = undefined;
    updateStatus("Enter a local model name in Studio.");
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
      const available = models.map((m) => m.name).join(", ") || "none";
      updateStatus(`Model "${model}" missing (installed: ${available})`);
      return false;
    }

    selectedModel = installedModel.name;
    updateStatus(`Local model ready · ${selectedModel}`, true);
    return true;
  } catch (error) {
    updateStatus("Ollama offline · using an offline poem until it reconnects");
    console.warn("Ollama service unreachable:", error);
    return false;
  }
}

function captureWebcamBase64() {
  if (!video || !video.videoWidth || !video.videoHeight) return null;
  const canvas = document.createElement("canvas");
  canvas.width = 384;
  canvas.height = Math.round((video.videoHeight / video.videoWidth) * 384);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.72).split(",")[1];
}

const fallbackPoems = {
  NEUTRAL: "Quiet signals drift through the room while pale patterns gather beneath an unhurried sky, softly.",
  CURIOSITY: "What waits behind the shimmer when small questions open doors inside the ordinary dark tonight?",
  CONFUSED: "The map folds inward and every doorway keeps becoming another almost familiar question before morning.",
  HAPPY: "Bright windows loosen their gold and little constellations tumble across the waking floor above us.",
  VERY_HAPPY: "The whole bright weather bursts open and laughter sends small suns spinning everywhere until morning.",
  SURPRISED: "A sudden silver doorway appears where the familiar wall was breathing moments ago without warning.",
  ANGER: "Red weather presses forward until the locked horizon learns to move aside in the distance.",
  DISGUST: "Strange green currents turn away from the sweetness gathering beneath the surface below the skin.",
  FEAR: "A thin moon trembles while distant footsteps bloom and vanish inside the blue before dawn.",
  SAD: "Soft rain gathers in the spaces where yesterday left its unlit windows, slowly at dusk.",
  FOCUS: "One clear thread crosses the noise and finds its way through the center, then settles."
};

function poemWordsFrom(rawText, emotion, wordCount = POEM_WORD_COUNT_MAX) {
  const words = (rawText || "")
    .replace(/^\s*(?:poem|verse)\s*:\s*/i, "")
    .match(/[A-Za-z]+(?:['’-][A-Za-z]+)*[.,!?;:]?/g) ?? [];
  const fallback = fallbackPoems[emotion] || fallbackPoems.NEUTRAL;
  const fallbackWords = fallback.match(/[A-Za-z]+(?:['’-][A-Za-z]+)*/g);
  const poem = words.slice(0, wordCount);
  while (poem.length < wordCount) {
    poem.push(fallbackWords[poem.length % fallbackWords.length]);
  }
  return poem;
}

function makeNeutralTypeState() {
  return {
    family: "Roboto Flex",
    weight: 450,
    width: 100,
    slant: 0,
    soft: 0,
    wonk: 0,
    casual: 0,
    mono: 0,
    grade: 0,
    opsz: 14,
    tracking: 0,
    scale: 1
  };
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function cueSummary(participant) {
  const fields = ["valence", "tension", "curiosity", "stillness", "handPresence", "handOpenness", "twoHandDistance", "pinching"];
  const summary = Object.fromEntries(fields.map((field) => [field, 0]));
  if (!participant.cueHistory.length) return summary;
  for (const sample of participant.cueHistory) {
    for (const field of fields) summary[field] += sample[field] ?? 0;
  }
  for (const field of fields) summary[field] /= participant.cueHistory.length;
  return summary;
}

function recordCueSample(participant, categories, center, hands) {
  const openness = handOpenness(participant.hand?.landmarks) ?? 0;
  participant.smoothedHandOpenness += (openness - participant.smoothedHandOpenness) * 0.08;
  const distance = hands.length === 2
    ? Math.hypot(hands[0].center.x - hands[1].center.x, hands[0].center.y - hands[1].center.y)
    : 0;
  const targetWidthNudge = hands.length === 2 ? clamp((distance - 0.38) * 0.035, -0.018, 0.018) : 0;
  participant.handWidthNudge += (targetWidthNudge - participant.handWidthNudge) * 0.06;
  const now = performance.now();
  if (participant.currentTypeState &&
      now - participant.lastHandStyleAt > 250 &&
      (participant.poemStarted || participant.wordCount > 0)) {
    participant.lastHandStyleAt = now;
    styleAllPoemWords(participant);
  }
  if (now - participant.lastCueSampleAt < 700) return;
  participant.lastCueSampleAt = now;

  const smile = (categoryScore(categories, "mouthSmileLeft") + categoryScore(categories, "mouthSmileRight")) / 2;
  const frown = (categoryScore(categories, "mouthFrownLeft") + categoryScore(categories, "mouthFrownRight")) / 2;
  const browDown = (categoryScore(categories, "browDownLeft") + categoryScore(categories, "browDownRight")) / 2;
  const browInnerUp = categoryScore(categories, "browInnerUp");
  const browOuterUp = (categoryScore(categories, "browOuterUpLeft") + categoryScore(categories, "browOuterUpRight")) / 2;
  const eyeWide = (categoryScore(categories, "eyeWideLeft") + categoryScore(categories, "eyeWideRight")) / 2;
  const mouthPress = (categoryScore(categories, "mouthPressLeft") + categoryScore(categories, "mouthPressRight")) / 2;
  const movement = participant.previousCueCenter
    ? Math.hypot(center.x - participant.previousCueCenter.x, center.y - participant.previousCueCenter.y)
    : 0;
  participant.previousCueCenter = center;

  participant.cueHistory.push({
    valence: clamp((smile - frown + 1) / 2, 0, 1),
    tension: clamp(browDown * 0.6 + mouthPress * 0.4, 0, 1),
    curiosity: clamp(eyeWide * 0.45 + browInnerUp * 0.3 + browOuterUp * 0.25, 0, 1),
    stillness: clamp(1 - movement * 35, 0, 1),
    handPresence: participant.hand ? 1 : 0,
    handOpenness: participant.smoothedHandOpenness,
    twoHandDistance: distance,
    pinching: participant.hand && handHoldState[participant.hand.slotIndex]?.isPinching ? 1 : 0
  });
  if (participant.cueHistory.length > CUE_HISTORY_LIMIT) participant.cueHistory.shift();
}

function makePoemPrompt(emotion, wordCount, revision = false, fixedWords = []) {
  return [
    revision
      ? `Revise only the unrevealed ending as the person's expression shifts toward ${emotionName(emotion).toLowerCase()}. Keep this displayed opening fixed, verbatim, and in order: "${fixedWords.join(" ")}".`
      : `Write an original, emotionally resonant poem in response to a tentative ${emotionName(emotion).toLowerCase()} mood cue.`,
    "Use lyrical precision, uncanny speculative imagery, emotional immediacy, and tenderness without borrowing any particular writer's voice.",
    "Anchor it in one concrete object or sensory detail from the scene; transform that detail into a symbol without describing the person's appearance.",
    "Give the poem a tiny arc: one tangible sensory detail, a human tension or tenderness, then an ending that changes the image's meaning.",
    "Let the feeling emerge through concrete nouns, active verbs, and rhythm rather than naming the emotion.",
    "A lighthearted mood can stay playful and bright while still carrying vulnerability, longing, or genuine meaning.",
    "Treat facial expression as an uncertain mood cue; do not invent private facts about the person.",
    "Avoid generic abstractions, filler, clichés, and stock motifs such as souls, dreams, stars, whispers, echoes, darkness, or light.",
    `Return exactly ${wordCount} English words as one poem, with no title, explanation, or line breaks. In a revision, include the fixed opening words verbatim and in order.`
  ].join(" ");
}

function makeTypeRefinementPrompt(participant) {
  const state = participant.currentTypeState;
  return [
    "Evolve this poem's typography through incremental deltas; preserve and refine the accumulated state rather than replacing it.",
    `Current type state: ${JSON.stringify(state)}.`,
    `Rolling average facial and hand cues (local, uncertain measures): ${JSON.stringify(cueSummary(participant))}.`,
    `Refinement ${participant.refinementStep + 1} of ${participant.poemWordCount}; early changes may explore boldly, later changes must be delicate micro-adjustments.`,
    "Use the history as an indirect visual signal. Avoid literal emotion-to-style rules and do not infer identity or personality.",
    "Return signed numeric deltas, an optional family choice, and one short poetic sentence explaining the typographic choice.",
    `Allowed families: ${TYPE_FAMILY_POOL.join(", ")}. Use an empty family string to keep the current family.`
  ].join(" ");
}

async function requestPoem(emotion, wordCount, signal, revision = false, previousWords = []) {
  if (!ollamaReady) return poemWordsFrom("", emotion, wordCount);
  const imageBase64 = captureWebcamBase64();
  const payload = {
    model: selectedModel ?? modelInput.value.trim(),
    prompt: makePoemPrompt(emotion, wordCount, revision, previousWords),
    stream: false,
    options: { num_predict: 90, temperature: 0.9 }
  };
  if (imageBase64) payload.images = [imageBase64];

  const response = await fetch("/api/ollama/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify(payload)
  });
  if (!response.ok) throw new Error(`Ollama returned ${response.status}`);
  const data = await response.json();
  return poemWordsFrom(data.response, emotion, wordCount);
}

function parseTypeRefinement(rawResponse) {
  try {
    const jsonStart = rawResponse.indexOf("{");
    const jsonEnd = rawResponse.lastIndexOf("}");
    if (jsonStart < 0 || jsonEnd <= jsonStart) throw new Error("Missing JSON object");
    const parsed = JSON.parse(rawResponse.slice(jsonStart, jsonEnd + 1));
    const keys = ["weight", "width", "slant", "soft", "wonk", "casual", "mono", "grade", "opsz", "tracking", "scale"];
    if (!parsed.deltas || !keys.every((key) => Number.isFinite(parsed.deltas[key]))) {
      throw new Error("Incomplete type delta");
    }
    if (parsed.family !== "" && !TYPE_FAMILY_POOL.includes(parsed.family)) {
      throw new Error("Unknown type family");
    }
    if (typeof parsed.reasoning !== "string" || !parsed.reasoning.trim()) {
      throw new Error("Missing typographic reasoning");
    }
    const limits = {
      weight: 120, width: 20, slant: 4, soft: 20, wonk: 0.25,
      casual: 0.3, mono: 0.3, grade: 30, opsz: 12, tracking: 0.025, scale: 0.12
    };
    const deltas = Object.fromEntries(keys.map((key) => [
      key,
      clamp(parsed.deltas[key], -limits[key], limits[key])
    ]));
    return {
      deltas,
      family: parsed.family,
      reasoning: parsed.reasoning.trim().replace(/\s+/g, " ").slice(0, 180)
    };
  } catch (error) {
    throw new Error(`Invalid typography JSON: ${error.message}`);
  }
}

function fallbackTypeRefinement(participant) {
  const cues = cueSummary(participant);
  const early = participant.refinementStep < 5;
  const fallbackFamilies = { 2: "Fraunces", 5: "Recursive", 8: "Bodoni Moda" };
  return {
    deltas: {
      weight: (cues.tension - 0.35) * 32,
      width: (cues.curiosity - 0.45) * 9,
      slant: (0.5 - cues.stillness) * 2.2,
      soft: (0.55 - cues.tension) * 8,
      wonk: cues.curiosity * 0.06,
      casual: (cues.valence - 0.5) * 0.12,
      mono: cues.tension * 0.08,
      grade: (cues.valence - 0.5) * 10,
      opsz: (cues.handPresence - 0.3) * 4,
      tracking: (cues.handOpenness - 0.5) * 0.026,
      scale: (cues.stillness - 0.5) * 0.04
    },
    family: fallbackFamilies[participant.refinementStep] || "",
    reasoning: early
      ? "The form opens wider, testing how much space a feeling can hold."
      : "A quieter adjustment lets the accumulated rhythm settle into the letters."
  };
}

async function requestTypeRefinement(participant, signal) {
  if (!ollamaReady) return fallbackTypeRefinement(participant);
  const response = await fetch("/api/ollama/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      model: selectedModel ?? modelInput.value.trim(),
      prompt: makeTypeRefinementPrompt(participant),
      format: typeRefinementSchema,
      stream: false,
      options: { num_predict: 180, temperature: 0.55 }
    })
  });
  if (!response.ok) throw new Error(`Ollama returned ${response.status}`);
  const data = await response.json();
  if (typeof data.response !== "string") throw new Error("Typography response did not contain text");
  return parseTypeRefinement(data.response);
}

function applyTypeStateToWord(element, participant) {
  const state = participant.currentTypeState;
  const family = typefaceStacks[state.family] || typefaceStacks["Roboto Flex"];
  const baseSize = Math.min(38, Math.max(16, window.innerWidth * 0.024));
  const lengthScale = Math.min(1, 9 / element.textContent.length);

  element.style.color = "#d8d8d4";
  element.style.fontFamily = family;
  element.style.fontStyle = state.slant < -2 ? "italic" : "normal";
  element.style.fontWeight = String(Math.round(state.weight));
  element.style.fontSize = `${Math.max(10, baseSize * lengthScale)}px`;
  element.style.fontStretch = `${clamp(100 + (state.width - 100) * 0.3 + participant.handWidthNudge * 100, 80, 120)}%`;
  element.style.letterSpacing = `${state.tracking + participant.smoothedHandOpenness * 0.008}em`;
  element.style.fontVariationSettings = state.family === "Fraunces"
    ? `"wght" ${state.weight}, "opsz" ${state.opsz}, "SOFT" ${state.soft}, "WONK" ${state.wonk}`
    : state.family === "Recursive"
      ? `"MONO" ${state.mono}, "CASL" ${state.casual}, "wght" ${state.weight}, "slnt" ${state.slant}`
      : state.family === "Roboto Flex"
        ? `"wght" ${state.weight}, "wdth" ${clamp(state.width + participant.handWidthNudge * 100, 25, 151)}, "slnt" ${state.slant}, "GRAD" ${state.grade}`
        : "normal";
  element.style.setProperty("--type-scale-x", String(state.scale * state.width / 100));
  element.style.setProperty("--type-scale-y", String(state.scale));
}

function stylePoemWord(element, participant) {
  applyTypeStateToWord(element, participant);
}

function styleAllPoemWords(participant) {
  for (const item of participant.wordItems) {
    if (item?.element) stylePoemWord(item.element, participant);
  }
}

function organicPosition(participant) {
  let candidate = { x: 0.5, y: 0.5 };
  let bestDistance = -1;
  for (let attempt = 0; attempt < 36; attempt++) {
    const next = {
      x: 0.1 + Math.random() * 0.8,
      y: 0.16 + Math.random() * 0.68
    };
    const nearest = participant.layoutPositions.reduce((distance, point) =>
      Math.min(distance, Math.hypot((next.x - point.x) * 1.1, next.y - point.y)), Infinity);
    if (nearest > bestDistance) {
      candidate = next;
      bestDistance = nearest;
    }
    if (nearest > 0.16) break;
  }
  participant.layoutPositions.push(candidate);
  return candidate;
}

async function refineTypography(participant, sessionId) {
  if (participant.refinementInFlight || participant.generationId !== sessionId) return;
  participant.refinementInFlight = true;
  const controller = new AbortController();
  participant.refinementController = controller;
  let refinement;
  try {
    refinement = await requestTypeRefinement(participant, controller.signal);
  } catch (error) {
    if (error.name === "AbortError" || participant.generationId !== sessionId) return;
    console.warn("Local typography refinement unavailable; applying a smooth fallback:", error);
    refinement = fallbackTypeRefinement(participant);
  } finally {
    if (participant.refinementController === controller) {
      participant.refinementInFlight = false;
      participant.refinementController = undefined;
    }
  }
  if (participant.generationId !== sessionId) return;

  const state = participant.currentTypeState;
  const progress = participant.refinementStep / Math.max(1, participant.poemWordCount - 1);
  const damping = 0.94 - progress * 0.8;
  const limits = {
    weight: [100, 1000], width: [75, 135], slant: [-10, 0], soft: [0, 100],
    wonk: [0, 1], casual: [0, 1], mono: [0, 1], grade: [-200, 150],
    opsz: [8, 144], tracking: [-0.08, 0.14], scale: [0.72, 1.35]
  };
  for (const [key, delta] of Object.entries(refinement.deltas)) {
    const [min, max] = limits[key];
    if (min !== undefined) state[key] = clamp(state[key] + delta * damping, min, max);
  }
  const familyMayChange = participant.refinementStep <= 8 && participant.refinementStep % 3 === 2;
  const familyChanged = familyMayChange && refinement.family && refinement.family !== state.family;
  if (familyChanged) state.family = refinement.family;
  participant.refinementStep += 1;
  styleAllPoemWords(participant);
  if (familyChanged) {
    for (const item of participant.wordItems) {
      if (!item?.element) continue;
      item.element.classList.add("is-family-shifting");
      requestAnimationFrame(() => item.element.classList.remove("is-family-shifting"));
    }
  }
  updateParticipantTypography(participant);
  if (typeReasoning) typeReasoning.textContent = refinement.reasoning;
}

function revealPoemWord(participant, index) {
  const element = document.createElement("span");
  const position = organicPosition(participant);
  element.className = "typed-word";
  element.textContent = participant.poemWords[index];
  element.setAttribute("aria-label", participant.poemWords[index]);
  element.dataset.dragX = "0";
  element.dataset.dragY = "0";
  element.style.left = `${position.x * 100}%`;
  element.style.top = `${position.y * 100}%`;
  element.style.setProperty("--word-rotation", `${(Math.random() * 8 - 4).toFixed(2)}deg`);
  element.style.setProperty("--local-scale-x", String(0.84 + Math.random() * 0.32));
  element.style.setProperty("--local-scale-y", String(0.9 + Math.random() * 0.2));
  stylePoemWord(element, participant);
  participant.contentElement.appendChild(element);
  participant.wordItems[index] = { element };
  participant.wordCount = index + 1;
  updateParticipantTypography(participant);
}

function scheduleNextWord(participant, sessionId) {
  if (participant.wordCount >= participant.poemWordCount) {
    participant.writing = false;
    participant.completed = true;
    participant.timer = undefined;
    updateControls();
    updateSessionStatus();
    return;
  }

  const delay = WORD_INTERVAL_MIN_MS +
    Math.random() * (WORD_INTERVAL_MAX_MS - WORD_INTERVAL_MIN_MS);
  participant.timer = setTimeout(() => {
    if (participant.generationId !== sessionId || !participant.writing) return;
    if (isPaused) {
      scheduleNextWord(participant, sessionId);
      return;
    }
    const index = participant.wordCount;
    revealPoemWord(participant, index);
    void refineTypography(participant, sessionId);
    scheduleNextWord(participant, sessionId);
  }, delay);
}

async function beginPoem(participant, sessionId) {
  try {
    participant.poemWords = await requestPoem(
      participant.emotion,
      participant.poemWordCount,
      participant.controller.signal
    );
  } catch (error) {
    if (error.name === "AbortError" || participant.generationId !== sessionId) return;
    console.error("Could not generate the local poem:", error);
    participant.poemWords = poemWordsFrom("", participant.emotion, participant.poemWordCount);
    showToast("Local poem generation failed; showing an offline poem instead.");
  }
  if (participant.generationId !== sessionId) return;
  participant.controller = undefined;
  scheduleNextWord(participant, sessionId);
}

async function revisePoem(participant) {
  if (!participant.poemStarted || participant.poemWords.length < participant.poemWordCount ||
      participant.wordCount >= participant.poemWordCount || participant.revisionInFlight ||
      !participant.hasFace || isPaused) return;
  participant.revisionInFlight = true;
  participant.nextRevisionAt = performance.now() + POEM_REVISION_INTERVAL_MS;
  const controller = new AbortController();
  participant.revisionController = controller;
  const emotion = participant.emotion;
  try {
    const revisedWords = await requestPoem(
      emotion,
      participant.poemWordCount,
      controller.signal,
      true,
      participant.poemWords.slice(0, participant.wordCount)
    );
    if (controller.signal.aborted) return;
    participant.poemWords.splice(
      participant.wordCount,
      participant.poemWordCount - participant.wordCount,
      ...revisedWords.slice(participant.wordCount)
    );
    showToast("The poem is revising around the accumulated cues.");
  } catch (error) {
    if (error.name !== "AbortError") {
      console.error("Could not revise the local poem:", error);
      showToast("The poem could not be refreshed; the current version remains.");
    }
  } finally {
    participant.revisionInFlight = false;
    participant.revisionController = undefined;
  }
}

async function startWritingForParticipant(participant) {
  if (!modelsReady || !participant.hasFace || participant.poemStarted || isPaused || isSessionFinished) return;
  participant.generationId += 1;
  participant.wordCount = 0;
  participant.wordItems = [];
  participant.layoutPositions = [];
  participant.poemWords = [];
  participant.poemWordCount = POEM_WORD_COUNT_MIN +
    Math.floor(Math.random() * (POEM_WORD_COUNT_MAX - POEM_WORD_COUNT_MIN + 1));
  participant.currentTypeState = makeNeutralTypeState();
  participant.refinementStep = 0;
  participant.cueHistory = [];
  participant.previousCueCenter = undefined;
  participant.lastCueSampleAt = 0;
  participant.lastHandStyleAt = 0;
  participant.smoothedHandOpenness = 0;
  participant.handWidthNudge = 0;
  participant.refinementInFlight = false;
  participant.error = undefined;
  participant.completed = false;
  participant.poemStarted = true;
  participant.writing = true;
  participant.nextRevisionAt = performance.now() + POEM_REVISION_INTERVAL_MS;
  participant.element.hidden = false;
  participant.contentElement.replaceChildren();
  participant.controller = new AbortController();

  if (typeReasoning) typeReasoning.textContent = "";
  showToast("A poem is forming, one word at a time.");
  void beginPoem(participant, participant.generationId);
  updateControls();
  updateSessionStatus();
}

async function startWritingAll() {
  const targets = participants.filter((participant) =>
    participant.hasFace && !participant.poemStarted
  );
  if (!modelsReady || !targets.length || isPaused || isStarting || isSessionFinished) return;
  isStarting = true;
  updateControls();
  try {
    for (const participant of targets) await startWritingForParticipant(participant);
  } finally {
    isStarting = false;
    updateControls();
  }
}

function togglePause() {
  if (isSessionFinished) return;
  isPaused = !isPaused;
  updateControls();
  updateSessionStatus();
}

function clearAll() {
  isPaused = false;
  if (keepsakeLayer) keepsakeLayer.replaceChildren();
  keepsakes.length = 0;
  for (const participant of participants) {
    resetParticipantSession(participant, true);
    participant.manuallyPlaced = false;
    participant.remixCount = 0;
  }
  updateStatus("Stage cleared", true);
  if (typeReasoning) typeReasoning.textContent = "";
  showToast("A new poem will begin when someone enters the frame.");
  updateControls();
}

function matchHandsToFaces(gestureResults, faces) {
  const hands = (gestureResults.landmarks ?? []).map((landmarks, index) => ({
    slotIndex: index,
    landmarks,
    gesture: gestureResults.gestures?.[index]?.[0]?.categoryName ?? "None",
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

  return hands;
}

function updateHandCursorAndGestures(hands) {
  if (isSessionFinished) return;
  const now = performance.now();

  const bothThumbsUp = hands.length === 2 &&
    hands[0].gesture === "Thumb_Up" &&
    hands[1].gesture === "Thumb_Up";

  if (bothThumbsUp) {
    if (doubleThumbStartTime === 0) {
      doubleThumbStartTime = now;
      doubleThumbTriggered = false;
    }
    const progress = Math.min(1, (now - doubleThumbStartTime) / JUDGE_HOLD_MS);

    for (let i = 0; i < 2; i++) {
      const cursor = handCursors[i];
      if (!cursor) continue;
      cursor.hidden = false;
      cursor.style.left = `${hands[i].center.x * 100}%`;
      cursor.style.top = `${hands[i].center.y * 100}%`;
      cursor.querySelector(".hand-badge").textContent = "";
      const ringFill = cursor.querySelector(".progress-ring-fill");
      ringFill.style.stroke = "#d8d8d4";
      ringFill.style.strokeDashoffset = RING_CIRCUMFERENCE * (1 - progress);
    }

    if (progress >= 1 && !doubleThumbTriggered) {
      doubleThumbTriggered = true;
      finishInteraction();
    }
    return;
  } else {
    doubleThumbStartTime = 0;
    doubleThumbTriggered = false;
  }

  for (let i = 0; i < 2; i++) updatePinchState(hands[i], i, now);

  for (let i = 0; i < 2; i++) {
    const cursor = handCursors[i];
    const hand = hands[i];
    const hold = handHoldState[i];

    if (!hand) {
      if (cursor) cursor.hidden = true;
      if (now - hold.lastSeenTime > FLICKER_GRACE_MS) {
        hold.gesture = null;
        hold.triggered = false;
      }
      for (const p of participants) {
        if (p.wordGrab?.handSlot === i) {
          p.wordGrab.element.classList.remove("is-grabbed");
          p.wordGrab = undefined;
        }
        if (p.grabHandSlot === i) {
          p.isGrabbed = false;
          p.grabHandSlot = undefined;
        }
      }
      for (const k of keepsakes) {
        if (k.grabHandSlot === i) {
          k.isGrabbed = false;
          k.grabHandSlot = undefined;
        }
      }
      continue;
    }

    if (cursor) cursor.hidden = false;
    const pinching = hold.isPinching;
    const activePoint = pinching ? pinchMidpoint(hand.landmarks) : hand.center;
    if (cursor) {
      cursor.style.left = `${activePoint.x * 100}%`;
      cursor.style.top = `${activePoint.y * 100}%`;
    }

    const badge = cursor?.querySelector(".hand-badge");
    const ringFill = cursor?.querySelector(".progress-ring-fill");

    const openness = handOpenness(hand.landmarks) ?? 0;
    const isPalmOpen =
      !pinching &&
      !isClosedFist(hand.landmarks) &&
      hand.gesture !== "Thumb_Up" &&
      (hand.gesture === "Open_Palm" || openness > 0.72);

    const effectiveGesture = pinching
      ? "Pinch"
      : isPalmOpen
        ? "Open_Palm"
        : hand.gesture;

    if (pinching) {
      if (badge) badge.textContent = "";
      if (ringFill) ringFill.style.strokeDashoffset = RING_CIRCUMFERENCE;
      hold.gesture = null;

      let wordOwner = participants.find((p) => p.wordGrab?.handSlot === i);
      if (!wordOwner) {
        const x = activePoint.x * window.innerWidth;
        const y = activePoint.y * window.innerHeight;
        for (const p of participants) {
          if (p.element.hidden) continue;
          const item = [...p.wordItems].reverse().find((word) => {
            if (!word) return false;
            const rect = word.element.getBoundingClientRect();
            return x >= rect.left - 20 && x <= rect.right + 20 &&
              y >= rect.top - 20 && y <= rect.bottom + 20;
          });
          if (item) {
            wordOwner = p;
            p.wordGrab = {
              element: item.element,
              handSlot: i,
              lastX: x,
              lastY: y
            };
            item.element.classList.add("is-grabbed");
            break;
          }
        }
      }

      if (wordOwner?.wordGrab) {
        const grab = wordOwner.wordGrab;
        const x = activePoint.x * window.innerWidth;
        const y = activePoint.y * window.innerHeight;
        const dragX = Number(grab.element.dataset.dragX || 0) + x - grab.lastX;
        const dragY = Number(grab.element.dataset.dragY || 0) + y - grab.lastY;
        grab.element.dataset.dragX = String(dragX);
        grab.element.dataset.dragY = String(dragY);
        grab.element.style.setProperty("--drag-x", `${dragX}px`);
        grab.element.style.setProperty("--drag-y", `${dragY}px`);
        const slant = clamp(Number.parseFloat(grab.element.style.getPropertyValue("--local-slant") || "0") + (y - grab.lastY) * 0.018, -4, 4);
        const scaleX = clamp(Number.parseFloat(grab.element.style.getPropertyValue("--local-scale-x") || "1") + (x - grab.lastX) * 0.00025, 0.78, 1.24);
        grab.element.style.setProperty("--local-slant", `${slant}deg`);
        grab.element.style.setProperty("--local-scale-x", String(scaleX));
        grab.lastX = x;
        grab.lastY = y;
      } else {
        const keepsake = keepsakes.find((k) => k.isGrabbed && k.grabHandSlot === i) ??
          keepsakes.find((k) => {
            const rect = k.element.getBoundingClientRect();
            const x = activePoint.x * window.innerWidth;
            const y = activePoint.y * window.innerHeight;
            return x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom;
          });
        if (keepsake) {
          keepsake.isGrabbed = true;
          keepsake.grabHandSlot = i;
          keepsake.pos.x = Math.max(0.1, Math.min(0.9, activePoint.x));
          keepsake.pos.y = Math.max(0.12, Math.min(0.88, activePoint.y));
          updateKeepsakeTransform(keepsake);
        }
      }
      continue;
    } else {
      for (const p of participants) {
        if (p.wordGrab?.handSlot === i) {
          p.wordGrab.element.classList.remove("is-grabbed");
          p.wordGrab = undefined;
        }
      }
      for (const p of participants) {
        if (p.grabHandSlot === i) {
          p.isGrabbed = false;
          p.grabHandSlot = undefined;
          p.manuallyPlaced = true;
        }
      }
      for (const k of keepsakes) {
        if (k.grabHandSlot === i) {
          k.isGrabbed = false;
          k.grabHandSlot = undefined;
          updateKeepsakeTransform(k);
        }
      }
    }

    const owner = participants.find((p) => p.hand?.slotIndex === i) ?? participants.find((p) => p.hasFace);
    const isHoldable =
      (effectiveGesture === "Open_Palm" && owner && !owner.writing && !owner.completed) ||
      effectiveGesture === "Thumb_Up";

    if (isHoldable) {
      if (hold.gesture !== effectiveGesture) {
        hold.gesture = effectiveGesture;
        hold.startTime = now;
        hold.triggered = false;
      }
      hold.lastSeenTime = now;

      const requiredMs = effectiveGesture === "Open_Palm" ? SUMMON_HOLD_MS : JUDGE_HOLD_MS;
      const elapsed = now - hold.startTime;
      const progress = Math.min(1, elapsed / requiredMs);
      if (ringFill) ringFill.style.strokeDashoffset = RING_CIRCUMFERENCE * (1 - progress);

      if (effectiveGesture === "Open_Palm") {
        if (badge) badge.textContent = "";
        if (ringFill) ringFill.style.stroke = "#d8d8d4";
      } else if (effectiveGesture === "Thumb_Up") {
        if (badge) badge.textContent = "";
        if (ringFill) ringFill.style.stroke = "#d8d8d4";
      }

      if (progress >= 1 && !hold.triggered) {
        hold.triggered = true;
        if (effectiveGesture === "Open_Palm" && owner) {
          void startWritingForParticipant(owner);
        } else if (effectiveGesture === "Thumb_Up" && owner) {
          stampKeepsake(owner);
        }
      }
    } else {
      if (hold.gesture && now - hold.lastSeenTime <= FLICKER_GRACE_MS) {
        continue;
      }
      hold.gesture = null;
      hold.triggered = false;
      if (ringFill) ringFill.style.strokeDashoffset = RING_CIRCUMFERENCE;
      if (badge) {
        badge.textContent = "";
      }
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
  if (vibeReadout) vibeReadout.textContent = "Loading face & hand tracking…";
  updateStatus("Checking local Ollama vision model…", true);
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
      numFaces: 1,
      minFaceDetectionConfidence: 0.65,
      minFacePresenceConfidence: 0.65,
      minTrackingConfidence: 0.65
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
    ollamaReady = await checkOllama();
    await startCamera();
  } catch (error) {
    if (vibeReadout) vibeReadout.textContent = `Tracking setup failed: ${error.message}`;
    console.error("Could not initialize face and hand tracking:", error);
  }
}

async function startCamera() {
  if (vibeReadout) vibeReadout.textContent = "Requesting camera access…";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    video.addEventListener("loadeddata", predictWebcam, { once: true });
  } catch (error) {
    if (vibeReadout) vibeReadout.textContent = `Camera unavailable: ${error.message}`;
    console.error("Could not start the webcam:", error);
  }
}

function predictWebcam() {
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const nowInMs = performance.now();
    const faceResults = faceLandmarker.detectForVideo(video, nowInMs);
    const gestureResults = gestureRecognizer.recognizeForVideo(video, nowInMs);

    const faces = faceResults.faceLandmarks.slice(0, 1).map((landmarks, index) => ({
      landmarks,
      blendshapes: faceResults.faceBlendshapes[index]?.categories ?? [],
      center: faceCenter(landmarks)
    }));
    assignFaceParticipants(faces);

    faces.forEach((face) => {
      face.participant.hasFace = true;
      face.participant.landmarks = face.landmarks;
      face.participant.trackCenter = face.center;
      Object.assign(
        face.participant,
        detectEmotion(face.blendshapes, face.participant.emotionScores)
      );
      face.participant.element.hidden = false;
      if (!face.participant.poemStarted) {
        void startWritingForParticipant(face.participant);
      } else if (performance.now() >= face.participant.nextRevisionAt) {
        void revisePoem(face.participant);
      }
    });

    const visibleParticipants = new Set(faces.map((face) => face.participant));
    for (const participant of participants) {
      if (!visibleParticipants.has(participant)) {
        participant.hasFace = false;
        participant.landmarks = null;
        participant.element.hidden = participant.wordCount === 0;
      }
    }

    const detectedHands = matchHandsToFaces(gestureResults, faces);
    for (const face of faces) {
      recordCueSample(face.participant, face.blendshapes, face.center, detectedHands);
    }
    drawHandSkeletons(detectedHands);
    updateHandCursorAndGestures(detectedHands);

    for (const participant of participants) {
      const hand = participant.hand;
      participant.hasHand = Boolean(hand);
      if (!participant.element.hidden) {
        updateParticipantTypography(participant);
      }
    }

    for (const participant of participants) participant.hand = undefined;
    updateLiveReadout();
    updateControls();
  }

  requestAnimationFrame(predictWebcam);
}

if (drawerToggle && studioDrawer) {
  drawerToggle.addEventListener("click", () => {
    const isOpen = !studioDrawer.hidden;
    studioDrawer.hidden = isOpen;
    drawerToggle.setAttribute("aria-expanded", String(!isOpen));
  });
}

window.addEventListener("keydown", (event) => {
  if (event.code === "Space" && document.activeElement?.tagName !== "INPUT") {
    event.preventDefault();
    void startWritingAll();
  }
});

if (writeButton) writeButton.addEventListener("click", startWritingAll);
if (pauseButton) pauseButton.addEventListener("click", togglePause);
if (clearButton) clearButton.addEventListener("click", clearAll);
if (restartButton) restartButton.addEventListener("click", restartInteraction);
if (modelInput) {
  modelInput.addEventListener("change", async () => {
    ollamaReady = await checkOllama();
  });
}

setupAI();