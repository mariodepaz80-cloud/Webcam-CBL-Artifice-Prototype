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
const TYPE_STATE_RANGES = {
  weight: [100, 1000],
  width: [25, 151],
  slant: [-15, 0],
  soft: [0, 100],
  wonk: [0, 1],
  casual: [0, 1],
  mono: [0, 1],
  grade: [-200, 150],
  opsz: [8, 144],
  tracking: [-0.08, 0.35],
  fontSize: [18, 76],
  scaleX: [0.55, 1.7],
  scaleY: [0.7, 1.8],
  skew: [-25, 25],
  rotation: [-15, 15],
  stroke: [0, 8]
};
const TYPE_DELTA_LIMITS = {
  weight: 900,
  width: 126,
  slant: 15,
  soft: 100,
  wonk: 1,
  casual: 1,
  mono: 1,
  grade: 350,
  opsz: 136,
  tracking: 0.43,
  fontSize: 58,
  scaleX: 1.15,
  scaleY: 1.1,
  skew: 50,
  rotation: 30,
  stroke: [0, 8]
};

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
        fontSize: { type: "number" },
        scaleX: { type: "number" },
        scaleY: { type: "number" },
        skew: { type: "number" },
        rotation: { type: "number" },
        stroke: { type: "number" }
      },
      required: [
        "weight", "width", "slant", "soft", "wonk", "casual", "mono", "grade", "opsz",
        "tracking", "fontSize", "scaleX", "scaleY", "skew", "rotation", "stroke"
      ],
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
    blockOffset: { x: 0, y: 0 },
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
    twoHandStretch: 0.5,
    twoHandActive: false,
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
const wordOverlapSince = new Map();
const mergedWordPairs = new Set();
let nextWordId = 0;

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
    const hue = participantAccentHue(hand.participant, idx);
    const strokeColor = `hsl(${(hue + (isPinch ? 42 : 0)) % 360} 96% ${isPinch ? 78 : 68}% / ${isPinch ? 0.96 : 0.82})`;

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
      skeletonCtx.fillStyle = isTip ? `hsl(${(hue + 36) % 360} 100% 84%)` : strokeColor;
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

function compositionBounds(collidable) {
  if (collidable.type === "keepsake") return collidable.element.getBoundingClientRect();
  const rects = collidable.ref.wordItems
    .map((item) => item?.element?.getBoundingClientRect())
    .filter((rect) => rect?.width && rect?.height);
  if (!rects.length) return collidable.element.getBoundingClientRect();
  return {
    left: Math.min(...rects.map((rect) => rect.left)),
    top: Math.min(...rects.map((rect) => rect.top)),
    right: Math.max(...rects.map((rect) => rect.right)),
    bottom: Math.max(...rects.map((rect) => rect.bottom)),
    width: Math.max(...rects.map((rect) => rect.right)) - Math.min(...rects.map((rect) => rect.left)),
    height: Math.max(...rects.map((rect) => rect.bottom)) - Math.min(...rects.map((rect) => rect.top))
  };
}

function collidableTypeState(collidable) {
  return collidable.ref.currentTypeState ??
    collidable.ref.wordItems?.find((item) => item?.typeState)?.typeState;
}

function morphCollidedElement(collidable, otherTypeState, morphSeed = 0) {
  const items = collidable.ref.wordItems ?? [];
  if (!items.length || !otherTypeState) return;
  for (const [index, item] of items.entries()) {
    if (!item?.element || !item.typeState) continue;
    item.typeState = blendTypeStates(item.typeState, otherTypeState, 0.22);
    item.typeState.family = otherTypeState.family ||
      TYPE_FAMILY_POOL[(morphSeed + index) % TYPE_FAMILY_POOL.length];
    applyTypeStateToWord(item.element, item.typeState, collidable.type === "participant" ? collidable.ref : undefined);
  }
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

      const rA = compositionBounds(a);
      const rB = compositionBounds(b);
      if (!rA.width || !rB.width) continue;

      const overlapX = Math.min(rA.right, rB.right) - Math.max(rA.left, rB.left);
      const overlapY = Math.min(rA.bottom, rB.bottom) - Math.max(rA.top, rB.top);

      if (overlapX > 14 && overlapY > 14) {
        const dx = (rA.left + rA.right - rB.left - rB.right) / (2 * window.innerWidth);
        const dy = (rA.top + rA.bottom - rB.top - rB.bottom) / (2 * window.innerHeight);
        const dist = Math.hypot(dx, dy) || 0.01;
        const nx = dx / dist;
        const ny = dy / dist;

        if (a.type === "participant") a.ref.manuallyPlaced = true;
        if (b.type === "participant") b.ref.manuallyPlaced = true;

        const now = performance.now();
        if (now - lastCollisionTime > 850) {
          lastCollisionTime = now;
          for (const [collidable, direction] of [[a, 1], [b, -1]]) {
            const shiftX = nx * direction * window.innerWidth * 0.018;
            const shiftY = ny * direction * window.innerHeight * 0.014;
            if (collidable.type === "participant") {
              collidable.ref.blockOffset.x += shiftX;
              collidable.ref.blockOffset.y += shiftY;
              collidable.element.style.setProperty("--block-x", `${collidable.ref.blockOffset.x}px`);
              collidable.element.style.setProperty("--block-y", `${collidable.ref.blockOffset.y}px`);
            } else {
              collidable.ref.pos.x = clamp(collidable.ref.pos.x + shiftX / window.innerWidth, 0.08, 0.92);
              collidable.ref.pos.y = clamp(collidable.ref.pos.y + shiftY / window.innerHeight, 0.12, 0.88);
              updateKeepsakeTransform(collidable.ref);
            }
          }
          a.element.classList.remove("is-colliding");
          b.element.classList.remove("is-colliding");
          void a.element.offsetWidth;
          a.element.classList.add("is-colliding");
          b.element.classList.add("is-colliding");

          morphCollidedElement(a, collidableTypeState(b), a.seed);
          morphCollidedElement(b, collidableTypeState(a), b.seed);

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
    wordItems: [...clone.querySelectorAll(".typed-word")].map((word, index) => {
      const id = `word-${++nextWordId}`;
      word.dataset.wordId = id;
      return {
        id,
        element: word,
        typeState: { ...(participant.wordItems[index]?.typeState ?? participant.currentTypeState) }
      };
    }),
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
  participant.twoHandStretch = 0.5;
  participant.twoHandActive = false;
  participant.blockOffset = { x: 0, y: 0 };
  participant.element.style.setProperty("--block-x", "0px");
  participant.element.style.setProperty("--block-y", "0px");
  participant.element.style.setProperty("--accent-hue", "278");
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
    weight: 400,
    width: 100,
    slant: 0,
    soft: 0,
    wonk: 0,
    casual: 0,
    mono: 0,
    grade: 0,
    opsz: 14,
    tracking: 0,
    fontSize: 32,
    scaleX: 1,
    scaleY: 1,
    skew: 0,
    rotation: 0,
    stroke: 0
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

function participantAccentHue(participant, slot = 0) {
  const baseHue = slot === 0 ? 278 : 192;
  const cues = participant ? cueSummary(participant) : undefined;
  return ((baseHue + (cues?.valence ?? 0.5) * 28 + (cues?.curiosity ?? 0.4) * 46) % 360 + 360) % 360;
}

function recordCueSample(participant, categories, center, hands) {
  const openness = handOpenness(participant.hand?.landmarks) ?? 0;
  participant.smoothedHandOpenness += (openness - participant.smoothedHandOpenness) * 0.08;
  const distance = hands.length === 2
    ? Math.hypot(hands[0].center.x - hands[1].center.x, hands[0].center.y - hands[1].center.y)
    : 0;
  const targetStretch = hands.length === 2 ? clamp((distance - 0.18) / 0.55, 0, 1) : 0.5;
  participant.twoHandActive = hands.length === 2;
  participant.twoHandStretch += (targetStretch - participant.twoHandStretch) * 0.18;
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
    "Sculpt this poem's typography through bold incremental numeric deltas to its accumulated state. Make large, visible, sometimes extreme changes; do not damp or timidly clamp your decisions.",
    `Current type state: ${JSON.stringify(state)}.`,
    `Rolling average facial and hand cues (local, uncertain measures): ${JSON.stringify(cueSummary(participant))}.`,
    `Refinement ${participant.refinementStep + 1} of ${participant.poemWordCount}; keep each word individual, but evolve the visual portrait quickly.`,
    "Use the history as an indirect visual signal. Avoid literal emotion-to-style rules and do not infer identity or personality.",
    "Return signed numeric deltas for every required key, an optional family choice, and one short poetic sentence explaining the typographic choice.",
    "Axis ranges: weight 100–1000, width 25–151, slant -15–0, soft 0–100, wonk/casual/mono 0–1, grade -200–150, optical size 8–144, tracking -0.08–0.35em, size 18–76px, scaleX 0.55–1.7, scaleY 0.7–1.8, skew -25–25deg, rotation -15–15deg, stroke 0–8px.",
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
    const keys = Object.keys(TYPE_DELTA_LIMITS);
    if (!parsed.deltas || !keys.every((key) => Number.isFinite(parsed.deltas[key]))) {
      throw new Error("Incomplete type delta");
    }
    if (parsed.family !== "" && !TYPE_FAMILY_POOL.includes(parsed.family)) {
      throw new Error("Unknown type family");
    }
    if (typeof parsed.reasoning !== "string" || !parsed.reasoning.trim()) {
      throw new Error("Missing typographic reasoning");
    }
    const deltas = Object.fromEntries(keys.map((key) => [
      key,
      clamp(parsed.deltas[key], -TYPE_DELTA_LIMITS[key], TYPE_DELTA_LIMITS[key])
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
  const step = participant.refinementStep;
  const direction = step % 2 === 0 ? 1 : -1;
  const exploratory = 0.72 + cues.curiosity * 0.28;
  const fallbackFamilies = ["Fraunces", "Recursive", "Bodoni Moda", "Space Grotesk", "IM Fell English"];
  return {
    deltas: {
      weight: direction * (260 + cues.tension * 300) * exploratory,
      width: (cues.curiosity >= 0.5 ? 1 : -1) * (38 + cues.curiosity * 34),
      slant: -(0.2 + cues.stillness * 0.45) * (step % 3 === 0 ? 1 : 0),
      soft: (cues.valence >= 0.5 ? 1 : -1) * (32 + cues.curiosity * 38),
      wonk: (direction * 0.58),
      casual: (cues.valence >= 0.5 ? 1 : -1) * 0.72,
      mono: direction * 0.66,
      grade: direction * (82 + cues.tension * 110),
      opsz: (cues.handPresence > 0.4 ? 1 : -1) * 62,
      tracking: (cues.handOpenness >= 0.5 ? 1 : -1) * 0.18,
      fontSize: direction * (18 + cues.curiosity * 22),
      scaleX: direction * (0.38 + cues.handOpenness * 0.42),
      scaleY: -direction * (0.32 + cues.tension * 0.44),
      skew: direction * (9 + cues.curiosity * 12),
      rotation: direction * (3 + cues.handPresence * 6),
      stroke: cues.tension > 0.55 ? 3.8 : -1.6
    },
    family: fallbackFamilies[step % fallbackFamilies.length],
    reasoning: "The type turns sharply with the gathered cues, carrying their changing shape into a new form."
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
      options: { num_predict: 280, temperature: 0.82 }
    })
  });
  if (!response.ok) throw new Error(`Ollama returned ${response.status}`);
  const data = await response.json();
  if (typeof data.response !== "string") throw new Error("Typography response did not contain text");
  return parseTypeRefinement(data.response);
}

function liveTypeState(baseState, participant, element) {
  const state = { ...baseState };
  if (!participant) return state;
  if (!participant.cueHistory.length ||
      (participant.wordCount === 0 && participant.refinementStep === 0)) return state;
  const cues = cueSummary(participant);
  state.weight = clamp(state.weight + (cues.tension - 0.5) * 150 + (cues.valence - 0.5) * 110, ...TYPE_STATE_RANGES.weight);
  state.width = clamp(state.width + (cues.curiosity - 0.5) * 24, ...TYPE_STATE_RANGES.width);
  state.slant = clamp(state.slant + (cues.curiosity - 0.5) * 3, ...TYPE_STATE_RANGES.slant);
  state.fontSize = clamp(state.fontSize + (cues.curiosity - 0.5) * 10, ...TYPE_STATE_RANGES.fontSize);
  state.tracking = clamp(state.tracking + (participant.smoothedHandOpenness - 0.5) * 0.12, ...TYPE_STATE_RANGES.tracking);
  const isGrabbedWord = participant.wordGrab?.item?.element === element;
  if (participant.twoHandActive && (!participant.wordGrab || isGrabbedWord)) {
    const stretch = participant.twoHandStretch;
    state.width = 25 + stretch * 126;
    state.scaleX = 0.55 + stretch * 1.15;
    state.scaleY = 1.8 - stretch * 1.1;
    state.tracking = -0.08 + stretch * 0.43;
  }
  return state;
}

function applyTypeStateToWord(element, baseState, participant) {
  if (!baseState) return;
  const state = liveTypeState(baseState, participant, element);
  const family = typefaceStacks[state.family] || typefaceStacks["Roboto Flex"];

  element.style.color = "#ffffff";
  element.style.fontFamily = family;
  element.style.fontStyle = "normal";
  element.style.fontWeight = String(Math.round(state.weight));
  element.style.fontSize = `${state.fontSize}px`;
  element.style.fontStretch = `${state.width}%`;
  element.style.letterSpacing = `${state.tracking}em`;
  element.style.webkitTextStroke = `${state.stroke}px #ffffff`;
  element.style.textShadow = "0 3px 22px rgb(0 0 0 / 78%)";
  element.style.fontVariationSettings = state.family === "Fraunces"
    ? `"wght" ${state.weight}, "opsz" ${state.opsz}, "SOFT" ${state.soft}, "WONK" ${state.wonk}`
    : state.family === "Recursive"
      ? `"MONO" ${state.mono}, "CASL" ${state.casual}, "wght" ${state.weight}, "slnt" ${state.slant}`
      : state.family === "Roboto Flex"
        ? `"wght" ${state.weight}, "wdth" ${state.width}, "slnt" ${state.slant}, "GRAD" ${state.grade}, "opsz" ${state.opsz}`
        : state.family === "Bodoni Moda"
          ? `"wght" ${state.weight}, "opsz" ${state.opsz}`
          : state.family === "Space Grotesk"
            ? `"wght" ${state.weight}`
            : "normal";
  element.style.setProperty("--type-scale-x", String(state.scaleX));
  element.style.setProperty("--type-scale-y", String(state.scaleY));
  element.style.setProperty("--word-skew", `${state.skew + state.slant * 0.35}deg`);
  const baseRotation = Number(element.dataset.baseRotation || 0);
  element.style.setProperty("--word-rotation", `${baseRotation + state.rotation}deg`);
}

function stylePoemWord(item, participant) {
  applyTypeStateToWord(item.element, item.typeState, participant);
}

function styleAllPoemWords(participant) {
  for (const item of participant.wordItems) {
    if (item?.element) stylePoemWord(item, participant);
  }
  participant.element.style.setProperty("--accent-hue", String(participantAccentHue(participant)));
}

function blendTypeStates(left, right, amount = 0.5) {
  const blended = { ...left };
  for (const key of Object.keys(TYPE_STATE_RANGES)) {
    blended[key] = clamp(left[key] + (right[key] - left[key]) * amount, ...TYPE_STATE_RANGES[key]);
  }
  blended.family = amount >= 0.5 ? right.family : left.family;
  return blended;
}

function collectWordItems() {
  const items = participants.flatMap((participant) =>
    participant.wordItems.filter((item) => item?.element?.isConnected && item.typeState)
  );
  for (const keepsake of keepsakes) {
    items.push(...(keepsake.wordItems ?? []).filter((item) =>
      item?.element?.isConnected && item.typeState
    ));
  }
  return items;
}

function wordPairKey(first, second) {
  return [first.id, second.id].sort().join("::");
}

function wordsOverlap(first, second) {
  const a = first.element.getBoundingClientRect();
  const b = second.element.getBoundingClientRect();
  const overlapX = Math.min(a.right, b.right) - Math.max(a.left, b.left);
  const overlapY = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
  return overlapX > Math.min(20, a.width * 0.24, b.width * 0.24) &&
    overlapY > Math.min(14, a.height * 0.3, b.height * 0.3);
}

function mergeWordPair(first, second) {
  if (!first?.typeState || !second?.typeState || first.element === second.element) return false;
  const key = wordPairKey(first, second);
  if (mergedWordPairs.has(key)) return false;
  mergedWordPairs.add(key);
  wordOverlapSince.delete(key);

  const hybrid = blendTypeStates(first.typeState, second.typeState);
  hybrid.weight = clamp(hybrid.weight + Math.abs(first.typeState.weight - second.typeState.weight) * 0.12, ...TYPE_STATE_RANGES.weight);
  hybrid.slant = clamp(hybrid.slant - Math.abs(first.typeState.slant - second.typeState.slant) * 0.12, ...TYPE_STATE_RANGES.slant);
  hybrid.soft = clamp(hybrid.soft + Math.abs(first.typeState.soft - second.typeState.soft) * 0.12, ...TYPE_STATE_RANGES.soft);
  hybrid.wonk = clamp(hybrid.wonk + Math.abs(first.typeState.wonk - second.typeState.wonk) * 0.12, ...TYPE_STATE_RANGES.wonk);
  hybrid.scaleX = clamp(hybrid.scaleX * 1.12, ...TYPE_STATE_RANGES.scaleX);
  hybrid.scaleY = clamp(hybrid.scaleY * 1.08, ...TYPE_STATE_RANGES.scaleY);
  hybrid.stroke = clamp(hybrid.stroke + 0.8, ...TYPE_STATE_RANGES.stroke);
  const familyIndex = Math.abs((first.id + second.id).split("").reduce((sum, char) => sum + char.charCodeAt(0), 0)) % TYPE_FAMILY_POOL.length;
  hybrid.family = TYPE_FAMILY_POOL[familyIndex];

  for (const [index, item] of [first, second].entries()) {
    item.typeState = {
      ...hybrid,
      rotation: clamp(hybrid.rotation + (index === 0 ? -1.6 : 1.6), ...TYPE_STATE_RANGES.rotation)
    };
    const owner = participants.find((participant) => participant.wordItems.includes(item));
    applyTypeStateToWord(item.element, item.typeState, owner);
    item.element.classList.remove("is-merged");
    void item.element.offsetWidth;
    item.element.classList.add("is-merged");
  }

  if (first.element.parentElement === second.element.parentElement &&
      !first.element.closest(".keepsake-item")) {
    const parentRect = first.element.parentElement.getBoundingClientRect();
    const rectA = first.element.getBoundingClientRect();
    const rectB = second.element.getBoundingClientRect();
    const centerX = ((rectA.left + rectA.right + rectB.left + rectB.right) / 4 - parentRect.left) / parentRect.width;
    const centerY = ((rectA.top + rectA.bottom + rectB.top + rectB.bottom) / 4 - parentRect.top) / parentRect.height;
    [first, second].forEach((item, index) => {
      item.element.style.left = `${centerX * 100}%`;
      item.element.style.top = `${centerY * 100}%`;
      item.element.dataset.dragX = index === 0 ? "-7" : "7";
      item.element.dataset.dragY = "0";
      item.element.style.setProperty("--drag-x", `${index === 0 ? -7 : 7}px`);
      item.element.style.setProperty("--drag-y", "0px");
    });
  }

  if (typeReasoning) typeReasoning.textContent = "Two words fuse into a shared voice, their differences still visible at the edges.";
  return true;
}

function tryMergeReleasedWord(item) {
  if (!item) return;
  const other = collectWordItems().find((candidate) =>
    candidate !== item && !mergedWordPairs.has(wordPairKey(item, candidate)) && wordsOverlap(item, candidate)
  );
  if (other) mergeWordPair(item, other);
}

function resolveWordMerges() {
  const items = collectWordItems();
  const activePairs = new Set();
  for (let firstIndex = 0; firstIndex < items.length; firstIndex++) {
    for (let secondIndex = firstIndex + 1; secondIndex < items.length; secondIndex++) {
      const first = items[firstIndex];
      const second = items[secondIndex];
      if (first.element === second.element) continue;
      const key = wordPairKey(first, second);
      if (!wordsOverlap(first, second)) continue;
      activePairs.add(key);
      if (mergedWordPairs.has(key)) continue;
      const startedAt = wordOverlapSince.get(key) ?? performance.now();
      wordOverlapSince.set(key, startedAt);
      if (performance.now() - startedAt >= 400) mergeWordPair(first, second);
    }
  }
  for (const key of wordOverlapSince.keys()) {
    if (!activePairs.has(key)) wordOverlapSince.delete(key);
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
  for (const [key, delta] of Object.entries(refinement.deltas)) {
    const range = TYPE_STATE_RANGES[key];
    if (range) state[key] = clamp(state[key] + delta, ...range);
  }
  const familyChanged = refinement.family && refinement.family !== state.family;
  if (familyChanged) state.family = refinement.family;
  const latestWordIndex = participant.wordCount - 1;
  for (const [index, item] of participant.wordItems.entries()) {
    if (!item?.typeState) continue;
    const wordInfluence = index === latestWordIndex ? 0.72 : 0.16;
    for (const [key, delta] of Object.entries(refinement.deltas)) {
      const range = TYPE_STATE_RANGES[key];
      if (range) item.typeState[key] = clamp(item.typeState[key] + delta * wordInfluence, ...range);
    }
    if (familyChanged && index === latestWordIndex) item.typeState.family = state.family;
  }
  participant.refinementStep += 1;
  styleAllPoemWords(participant);
  if (familyChanged) {
    const latestWord = participant.wordItems[latestWordIndex]?.element;
    if (latestWord) {
      latestWord.classList.add("is-family-shifting");
      requestAnimationFrame(() => latestWord.classList.remove("is-family-shifting"));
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
  element.dataset.wordId = `word-${++nextWordId}`;
  element.style.left = `${position.x * 100}%`;
  element.style.top = `${position.y * 100}%`;
  element.dataset.baseRotation = index === 0 ? "0" : (Math.random() * 8 - 4).toFixed(2);
  const typeState = { ...participant.currentTypeState };
  if (index > 0) {
    typeState.weight = clamp(typeState.weight + (Math.random() - 0.5) * 150, ...TYPE_STATE_RANGES.weight);
    typeState.width = clamp(typeState.width + (Math.random() - 0.5) * 24, ...TYPE_STATE_RANGES.width);
    typeState.fontSize = clamp(typeState.fontSize + (Math.random() - 0.5) * 12, ...TYPE_STATE_RANGES.fontSize);
    typeState.scaleX = clamp(typeState.scaleX + (Math.random() - 0.5) * 0.36, ...TYPE_STATE_RANGES.scaleX);
    typeState.scaleY = clamp(typeState.scaleY + (Math.random() - 0.5) * 0.32, ...TYPE_STATE_RANGES.scaleY);
    typeState.rotation = clamp(typeState.rotation + (Math.random() - 0.5) * 8, ...TYPE_STATE_RANGES.rotation);
  }
  const item = { id: element.dataset.wordId, element, typeState };
  participant.wordItems[index] = item;
  stylePoemWord(item, participant);
  participant.contentElement.appendChild(element);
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
  participant.twoHandStretch = 0.5;
  participant.twoHandActive = false;
  participant.blockOffset = { x: 0, y: 0 };
  participant.element.style.setProperty("--block-x", "0px");
  participant.element.style.setProperty("--block-y", "0px");
  participant.refinementStep = 0;
  participant.cueHistory = [];
  participant.previousCueCenter = undefined;
  participant.lastCueSampleAt = 0;
  participant.lastHandStyleAt = 0;
  participant.smoothedHandOpenness = 0;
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
  wordOverlapSince.clear();
  mergedWordPairs.clear();
  lastCollisionTime = 0;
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
      hand.participant = closestFace.participant;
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
      const hue = participantAccentHue(hands[i].participant, i);
      cursor.style.setProperty("--cursor-hue", String(hue));
      const ringFill = cursor.querySelector(".progress-ring-fill");
      ringFill.style.stroke = `hsl(${hue} 96% 74%)`;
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
          tryMergeReleasedWord(p.wordGrab.item);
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
      const hue = participantAccentHue(hand.participant, i);
      cursor.style.setProperty("--cursor-hue", String(hue));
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
              item,
              handSlot: i,
              lastX: x,
              lastY: y,
              lastAt: now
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
        const deltaX = x - grab.lastX;
        const deltaY = y - grab.lastY;
        const elapsed = Math.max(1, now - grab.lastAt);
        const velocityX = clamp(deltaX / elapsed * 16, -24, 24);
        const velocityY = clamp(deltaY / elapsed * 16, -24, 24);
        const dragX = Number(grab.element.dataset.dragX || 0) + deltaX;
        const dragY = Number(grab.element.dataset.dragY || 0) + deltaY;
        grab.element.dataset.dragX = String(dragX);
        grab.element.dataset.dragY = String(dragY);
        grab.element.style.setProperty("--drag-x", `${dragX}px`);
        grab.element.style.setProperty("--drag-y", `${dragY}px`);
        const state = grab.item.typeState;
        state.scaleX = clamp(state.scaleX + velocityX * 0.014, ...TYPE_STATE_RANGES.scaleX);
        state.scaleY = clamp(state.scaleY + velocityY * 0.014, ...TYPE_STATE_RANGES.scaleY);
        state.slant = clamp(state.slant - velocityX * 0.24, ...TYPE_STATE_RANGES.slant);
        state.skew = clamp(state.skew + velocityY * 0.35, ...TYPE_STATE_RANGES.skew);
        state.rotation = clamp(state.rotation + velocityX * 0.12, ...TYPE_STATE_RANGES.rotation);
        state.weight = clamp(state.weight + velocityY * 12, ...TYPE_STATE_RANGES.weight);
        state.tracking = clamp(state.tracking + velocityX * 0.0012, ...TYPE_STATE_RANGES.tracking);
        state.stroke = clamp(state.stroke + Math.abs(velocityY) * 0.07, ...TYPE_STATE_RANGES.stroke);
        applyTypeStateToWord(grab.element, state, wordOwner);
        grab.lastX = x;
        grab.lastY = y;
        grab.lastAt = now;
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
          tryMergeReleasedWord(p.wordGrab.item);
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
        if (ringFill) ringFill.style.stroke = `hsl(${participantAccentHue(hand.participant, i)} 96% 74%)`;
      } else if (effectiveGesture === "Thumb_Up") {
        if (badge) badge.textContent = "";
        if (ringFill) ringFill.style.stroke = `hsl(${participantAccentHue(hand.participant, i)} 96% 74%)`;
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

    resolveWordMerges();
    resolveAllCollisions();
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