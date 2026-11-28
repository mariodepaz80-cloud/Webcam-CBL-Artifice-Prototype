import { FaceLandmarker, GestureRecognizer, FilesetResolver } from "@mediapipe/tasks-vision";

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
const drawerToggle = document.getElementById("drawer-toggle");
const studioDrawer = document.getElementById("studio-drawer");
const keepsakeLayer = document.getElementById("keepsake-layer");
const handCursors = [
  document.getElementById("hand-cursor-0"),
  document.getElementById("hand-cursor-1")
];

const POEM_WORD_COUNT = 15;
const WORD_INTERVAL_MIN_MS = 5000;
const WORD_INTERVAL_MAX_MS = 10000;
const POEM_REVISION_INTERVAL_MS = 20000;
const POEM_GRID_X = [10, 30, 50, 70, 90];
const POEM_GRID_Y = [24, 51, 78];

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

// Expression labels influence the poem and its typographic treatment.
const emotionStyles = {
  NEUTRAL: {
    families: ["'DM Serif Display', serif", "'Fraunces', serif", "'Bodoni Moda', serif"],
    style: "italic",
    color: "#d8d8d4"
  },
  CURIOSITY: {
    families: ["'Fraunces', serif", "'Bodoni Moda', serif", "'IBM Plex Mono', monospace"],
    style: "italic",
    color: "#d8d8d4"
  },
  CONFUSED: {
    families: ["'IM Fell English', serif", "'JetBrains Mono', monospace", "'Fraunces', serif"],
    style: "italic",
    color: "#d8d8d4"
  },
  HAPPY: {
    families: ["'Fraunces', serif", "'Mountains of Christmas', cursive", "'Henny Penny', cursive"],
    style: "normal",
    color: "#d8d8d4"
  },
  VERY_HAPPY: {
    families: ["'Mountains of Christmas', cursive", "'Henny Penny', cursive", "'Kablammo', cursive"],
    style: "normal",
    color: "#d8d8d4"
  },
  JOY: {
    families: ["'Mountains of Christmas', cursive", "'Henny Penny', cursive", "'Kablammo', cursive"],
    style: "normal",
    color: "#d8d8d4"
  },
  SURPRISED: {
    families: ["'Bungee', sans-serif", "'Climate Crisis', sans-serif", "'Rubik Glitch', sans-serif"],
    style: "normal",
    color: "#d8d8d4"
  },
  WOW: {
    families: ["'Bungee', sans-serif", "'Climate Crisis', sans-serif", "'Rubik Glitch', sans-serif"],
    style: "normal",
    color: "#d8d8d4"
  },
  ANGER: {
    families: ["'Climate Crisis', sans-serif", "'Bungee', sans-serif", "'Rubik Glitch', sans-serif"],
    style: "normal",
    color: "#d8d8d4"
  },
  DISGUST: {
    families: ["'Rubik Glitch', sans-serif", "'Henny Penny', cursive", "'UnifrakturCook', serif"],
    style: "normal",
    color: "#d8d8d4"
  },
  FEAR: {
    families: ["'IM Fell English', serif", "'Rubik Glitch', sans-serif", "'JetBrains Mono', monospace"],
    style: "italic",
    color: "#d8d8d4"
  },
  SAD: {
    families: ["'IM Fell English', serif", "'Fraunces', serif", "'UnifrakturCook', serif"],
    style: "italic",
    color: "#d8d8d4"
  },
  FOCUS: {
    families: ["'Fira Sans', sans-serif", "'IBM Plex Mono', monospace", "'JetBrains Mono', monospace"],
    style: "normal",
    color: "#d8d8d4"
  }
};

const typographyEmotions = [
  "NEUTRAL",
  "CURIOSITY",
  "CONFUSED",
  "HAPPY",
  "VERY_HAPPY",
  "SURPRISED",
  "ANGER",
  "DISGUST",
  "FEAR",
  "SAD",
  "FOCUS"
];

const typefaces = {
  "Bodoni Moda": "'Bodoni Moda', serif",
  Bungee: "'Bungee', sans-serif",
  "Climate Crisis": "'Climate Crisis', sans-serif",
  "DM Serif Display": "'DM Serif Display', serif",
  "Fira Sans": "'Fira Sans', sans-serif",
  Fraunces: "'Fraunces', serif",
  "Henny Penny": "'Henny Penny', cursive",
  "IBM Plex Mono": "'IBM Plex Mono', monospace",
  "IM Fell English": "'IM Fell English', serif",
  "JetBrains Mono": "'JetBrains Mono', monospace",
  Kablammo: "'Kablammo', cursive",
  "Mountains of Christmas": "'Mountains of Christmas', cursive",
  "Roboto Slab": "'Roboto Slab', serif",
  "Rubik Glitch": "'Rubik Glitch', sans-serif",
  "Space Grotesk": "'Space Grotesk', sans-serif",
  UnifrakturCook: "'UnifrakturCook', serif"
};

const typographyMappingSchema = {
  type: "object",
  properties: {
    weight: { type: "integer", minimum: 300, maximum: 900 },
    italic: { type: "boolean" },
    tracking: { type: "number", minimum: -0.1, maximum: 0.2 },
    width: { type: "number", minimum: 0.7, maximum: 1.35 },
    height: { type: "number", minimum: 0.7, maximum: 1.35 },
    size: { type: "number", minimum: 0.75, maximum: 1.4 },
    lift: { type: "number", minimum: -0.2, maximum: 0.2 },
    stroke: { type: "number", minimum: 0, maximum: 1.2 },
    case: { type: "string", enum: ["mixed", "uppercase", "small-caps"] }
  },
  required: ["weight", "italic", "tracking", "width", "height", "size", "lift", "stroke", "case"],
  additionalProperties: false
};

const typographyProfileSchema = {
  type: "object",
  properties: {
    baseFont: { type: "string", enum: Object.keys(typefaces) },
    emotions: {
      type: "object",
      properties: Object.fromEntries(
        typographyEmotions.map((emotion) => [emotion, typographyMappingSchema])
      ),
      required: typographyEmotions,
      additionalProperties: false
    }
  },
  required: ["baseFont", "emotions"],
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
    poemWords: [],
    typographyProfile: undefined,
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
      ? "#ff78a8"
      : idx === 0
        ? "rgba(139, 220, 255, 0.88)"
        : "rgba(255, 227, 110, 0.88)";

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
      skeletonCtx.fillStyle = isTip ? "#ffffff" : strokeColor;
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

function parseRgb(colorStr) {
  if (!colorStr) return [139, 220, 255];
  if (colorStr.startsWith("#")) {
    const hex = colorStr.slice(1);
    return [
      parseInt(hex.slice(0, 2), 16),
      parseInt(hex.slice(2, 4), 16),
      parseInt(hex.slice(4, 6), 16)
    ];
  }
  const match = colorStr.match(/\d+/g);
  return match ? match.slice(0, 3).map(Number) : [242, 198, 109];
}

function blendRgb(rgbA, rgbB, ratio = 0.5) {
  const mixed = rgbA.map((ch, idx) => Math.round(ch + (rgbB[idx] - ch) * ratio));
  return `rgb(${mixed.join(", ")})`;
}

// Blend typography when poem blocks overlap.
function morphCollidedElement(containerElement, myEmotion, otherEmotion, morphSeed = 0) {
  const effectiveOtherEmotion =
    myEmotion === otherEmotion
      ? (otherEmotion === "SURPRISED" ? "HAPPY" : "SURPRISED")
      : otherEmotion;

  const myStyle = emotionStyles[myEmotion] || emotionStyles.NEUTRAL;
  const otherStyle = emotionStyles[effectiveOtherEmotion] || emotionStyles.SURPRISED;
  const myColor = parseRgb(myStyle.color);
  const otherColor = parseRgb(otherStyle.color);
  const blended = blendRgb(myColor, otherColor, 0.55);
  const morphedFont = otherStyle.families[morphSeed % otherStyle.families.length];

  const svgText = containerElement.querySelector("svg text, .specimen-word, .typed-word");
  if (svgText) {
    svgText.style.transition = "all 0.35s cubic-bezier(0.22, 1, 0.36, 1)";
    svgText.style.fontFamily = morphedFont;
    svgText.style.fontStyle = otherStyle.style;
    svgText.style.fill = blended;
    svgText.style.color = blended;
    svgText.style.fontWeight = "800";
    svgText.style.transform = "scale(1.18) rotate(-2deg)";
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
    const fontName = participant.typographyProfile?.baseFont;
    label.textContent = `P${participant.index + 1} · ${emotionName(participant.emotion)}${fontName ? ` · ${fontName}` : ""}`;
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

          morphCollidedElement(a.contentElement, a.emotion, b.emotion, a.seed);
          morphCollidedElement(b.contentElement, b.emotion, a.emotion, b.seed);

          showToast(`💥 Collision! Morphed ${a.emotion} × ${b.emotion}`);
        }
      }
    }
  }
}

function stampKeepsake(participant) {
  if (participant.wordCount === 0) {
    showToast("Let a few words arrive before keeping the poem with 👍");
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
  if (label) label.textContent = `★ KEPT · P${participant.index + 1} (${participant.emotion})`;
  keepsakeLayer.appendChild(clone);

  const keepsakeObj = {
    element: clone,
    contentElement: clone.querySelector(".font-artwork") || clone.querySelector(".sentence-words"),
    pos: keptPos,
    scale: 0.86,
    emotion: participant.emotion,
    intensity: participant.intensity,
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
  showToast(`👍 Kept P${participant.index + 1}'s poem`);
}

function finishInteraction() {
  if (isSessionFinished) return;
  isSessionFinished = true;
  isPaused = true;

  for (const p of participants) {
    if (p.timer) clearTimeout(p.timer);
    p.controller?.abort();
    p.revisionController?.abort();
    p.writing = false;
    p.isGrabbed = false;
  }
  for (const cursor of handCursors) {
    if (cursor) cursor.hidden = true;
  }

  stage.classList.add("is-finished");
  if (finaleOverlay) finaleOverlay.hidden = false;
  showToast("👍👍 Interaction finished! Your typographic poster is complete.");
  updateControls();
}

function restartInteraction() {
  isSessionFinished = false;
  stage.classList.remove("is-finished");
  if (finaleOverlay) finaleOverlay.hidden = true;
  doubleThumbStartTime = 0;
  doubleThumbTriggered = false;
  clearAll();
}

function resetParticipantSession(participant, hideElement = true) {
  participant.generationId += 1;
  participant.controller?.abort();
  participant.revisionController?.abort();
  if (participant.timer) clearTimeout(participant.timer);
  participant.timer = undefined;
  participant.contentElement.replaceChildren();
  participant.wordCount = 0;
  participant.wordItems = [];
  participant.wordGrab = undefined;
  participant.poemWords = [];
  participant.typographyProfile = undefined;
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
    showToast(`⚠️ ${message}`);
  }
}

function updateLiveReadout() {
  if (!vibeReadout) return;
  const present = participants.filter((participant) => participant.hasFace);
  if (!present.length) {
    vibeReadout.textContent = "Step into frame";
    return;
  }

  vibeReadout.textContent = present.map((participant) => {
    const hand = participant.hasHand ? "hand tracked" : "no hand";
    return `P${participant.index + 1}: ${emotionName(participant.emotion)} (${Math.round(participant.intensity * 100)}%) · ${hand}`;
  }).join("  |  ");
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
    showToast("A poem is arriving slowly · Pinch 🤏 a word to move it");
    return;
  }

  const completed = participants.filter((participant) => participant.completed).length;
  const failed = participants.find((participant) => participant.error);
  if (failed) {
    updateStatus(`P${failed.index + 1}: ${failed.error}`);
    return;
  }
  if (completed) {
    updateStatus("Poem complete · expressions will keep reshaping it", true);
    showToast("Pinch 🤏 any word to move it · your expression will reshape the poem");
  }
}

async function checkOllama() {
  const model = modelInput ? modelInput.value.trim() : "";
  if (!model) {
    selectedModel = undefined;
    updateStatus("Enter a local model name in ⚙ Studio");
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
    updateStatus(`Local vision model ready · ${selectedModel}`, true);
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

function poemWordsFrom(rawText, emotion) {
  const words = (rawText || "")
    .replace(/^\s*(?:poem|verse)\s*:\s*/i, "")
    .match(/[A-Za-z]+(?:['’-][A-Za-z]+)*[.,!?;:]?/g) ?? [];
  const fallback = fallbackPoems[emotion] || fallbackPoems.NEUTRAL;
  const fallbackWords = fallback.match(/[A-Za-z]+(?:['’-][A-Za-z]+)*/g);
  const poem = words.slice(0, POEM_WORD_COUNT);
  while (poem.length < POEM_WORD_COUNT) {
    poem.push(fallbackWords[poem.length % fallbackWords.length]);
  }
  return poem;
}

const fallbackEmotionTypography = {
  NEUTRAL: { weight: 450, italic: false, tracking: 0, width: 1, height: 1, size: 1, lift: 0, stroke: 0, case: "mixed" },
  CURIOSITY: { weight: 460, italic: true, tracking: 0.025, width: 0.98, height: 1.06, size: 1.03, lift: -0.025, stroke: 0, case: "mixed" },
  CONFUSED: { weight: 420, italic: false, tracking: 0.1, width: 0.94, height: 0.96, size: 0.98, lift: 0, stroke: 0.05, case: "mixed" },
  HAPPY: { weight: 620, italic: false, tracking: 0.015, width: 1.03, height: 1.04, size: 1.04, lift: 0, stroke: 0.12, case: "mixed" },
  VERY_HAPPY: { weight: 820, italic: false, tracking: 0.025, width: 1.08, height: 1.1, size: 1.12, lift: -0.02, stroke: 0.2, case: "uppercase" },
  SURPRISED: { weight: 700, italic: false, tracking: 0.035, width: 1.1, height: 1.16, size: 1.12, lift: -0.06, stroke: 0.15, case: "uppercase" },
  ANGER: { weight: 850, italic: false, tracking: -0.025, width: 0.94, height: 0.96, size: 1.06, lift: 0, stroke: 0.55, case: "uppercase" },
  DISGUST: { weight: 520, italic: true, tracking: 0.035, width: 0.9, height: 0.92, size: 0.98, lift: 0.035, stroke: 0.1, case: "mixed" },
  FEAR: { weight: 360, italic: true, tracking: 0.075, width: 0.9, height: 1.06, size: 1.02, lift: -0.04, stroke: 0, case: "mixed" },
  SAD: { weight: 380, italic: true, tracking: 0.025, width: 0.98, height: 0.92, size: 0.98, lift: 0.035, stroke: 0, case: "mixed" },
  FOCUS: { weight: 640, italic: false, tracking: -0.015, width: 0.98, height: 1.04, size: 1, lift: -0.02, stroke: 0.12, case: "mixed" }
};

function fallbackTypographyProfile() {
  return {
    baseFont: "Fraunces",
    emotions: Object.fromEntries(
      typographyEmotions.map((emotion) => [emotion, { ...fallbackEmotionTypography[emotion] }])
    )
  };
}

function parseTypographyProfile(rawResponse) {
  const jsonStart = rawResponse.indexOf("{");
  const jsonEnd = rawResponse.lastIndexOf("}");
  if (jsonStart < 0 || jsonEnd <= jsonStart) {
    throw new Error("Typography response did not contain a JSON object");
  }

  const parsed = JSON.parse(rawResponse.slice(jsonStart, jsonEnd + 1));
  if (!Object.hasOwn(typefaces, parsed.baseFont)) {
    throw new Error(`Unknown base typeface: ${parsed.baseFont}`);
  }

  const emotions = {};
  for (const emotion of typographyEmotions) {
    const mapping = parsed.emotions?.[emotion];
    if (!mapping || typeof mapping.italic !== "boolean" ||
        !["mixed", "uppercase", "small-caps"].includes(mapping.case)) {
      throw new Error(`Invalid typography mapping for ${emotion}`);
    }

    for (const property of ["weight", "tracking", "width", "height", "size", "lift", "stroke"]) {
      if (typeof mapping[property] !== "number" || !Number.isFinite(mapping[property])) {
        throw new Error(`Invalid ${property} value in ${emotion} typography mapping`);
      }
    }

    emotions[emotion] = {
      weight: Math.round(Math.max(300, Math.min(900, mapping.weight))),
      italic: mapping.italic,
      tracking: Math.max(-0.1, Math.min(0.2, mapping.tracking)),
      width: Math.max(0.7, Math.min(1.35, mapping.width)),
      height: Math.max(0.7, Math.min(1.35, mapping.height)),
      size: Math.max(0.75, Math.min(1.4, mapping.size)),
      lift: Math.max(-0.2, Math.min(0.2, mapping.lift)),
      stroke: Math.max(0, Math.min(1.2, mapping.stroke)),
      case: mapping.case
    };
  }

  emotions.CURIOSITY.italic = true;
  emotions.HAPPY.weight = Math.min(760, emotions.HAPPY.weight);
  emotions.VERY_HAPPY.weight = Math.max(
    emotions.VERY_HAPPY.weight,
    emotions.HAPPY.weight + 100
  );
  emotions.NEUTRAL.tracking = Math.min(0.12, emotions.NEUTRAL.tracking);
  emotions.CONFUSED.tracking = Math.min(
    0.2,
    Math.max(emotions.CONFUSED.tracking, emotions.NEUTRAL.tracking + 0.04)
  );

  return { baseFont: parsed.baseFont, emotions };
}

function makePoemPrompt(emotion, revision = false, fixedWords = []) {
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
    `Return exactly ${POEM_WORD_COUNT} English words as one poem, with no title, explanation, or line breaks. In a revision, include the fixed opening words verbatim and in order.`
  ].join(" ");
}

function makeTypographyPrompt(emotion) {
  const fontNames = Object.keys(typefaces).join(", ");
  const emotionList = typographyEmotions.join(", ");
  return [
    `Select one baseFont from this exact installed-font list: ${fontNames}.`,
    `Use visual cues from clothing, styling, color, and overall presentation alongside the ${emotionName(emotion).toLowerCase()} expression to make an original typeface association.`,
    "Do not infer identity, personality, or other private facts. If clothing is not visible, use only the visual mood of the frame.",
    `Invent a distinct typographic mapping for each emotion: ${emotionList}.`,
    "Use your own emotional associations for weight, italic, tracking, width, height, size, lift, stroke, and case.",
    "Make VERY_HAPPY heavier than HAPPY, make CURIOSITY italic, and give CONFUSED wider tracking than NEUTRAL; decide the other mappings yourself.",
    "Treat width and height as scale multipliers; lift as em units for superscript or subscript placement; stroke as px; case must be mixed, uppercase, or small-caps.",
    "Choose numeric values in these ranges: weight 300–900, tracking -0.1–0.2, width and height 0.7–1.35, size 0.75–1.4, lift -0.2–0.2, stroke 0–1.2.",
    "Return only JSON matching the supplied schema, with a complete mapping for every listed emotion."
  ].join(" ");
}

async function requestPoem(emotion, signal, revision = false, previousWords = []) {
  if (!ollamaReady) return poemWordsFrom("", emotion);
  const imageBase64 = captureWebcamBase64();
  const payload = {
    model: selectedModel ?? modelInput.value.trim(),
    prompt: makePoemPrompt(emotion, revision, previousWords),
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
  return poemWordsFrom(data.response, emotion);
}

async function requestTypographyProfile(emotion, signal) {
  if (!ollamaReady) return fallbackTypographyProfile();

  const payload = {
    model: selectedModel ?? modelInput.value.trim(),
    prompt: makeTypographyPrompt(emotion),
    format: typographyProfileSchema,
    stream: false,
    options: { num_predict: 1600, temperature: 0.35 }
  };
  const imageBase64 = captureWebcamBase64();
  if (imageBase64) payload.images = [imageBase64];

  const response = await fetch("/api/ollama/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify(payload)
  });
  if (!response.ok) throw new Error(`Ollama returned ${response.status}`);
  const data = await response.json();
  if (typeof data.response !== "string") {
    throw new Error("Typography response did not contain text");
  }
  return parseTypographyProfile(data.response);
}

function stylePoemWord(element, participant) {
  const profile = participant.typographyProfile || fallbackTypographyProfile();
  const style = profile.emotions[participant.emotion] || profile.emotions.NEUTRAL;
  const baseSize = Math.min(38, Math.max(16, window.innerWidth * 0.024));
  const lengthScale = Math.min(1, 9 / element.textContent.length);

  element.style.color = "#d8d8d4";
  element.style.fontFamily = typefaces[profile.baseFont] || typefaces.Fraunces;
  element.style.fontStyle = style.italic ? "italic" : "normal";
  element.style.fontWeight = String(style.weight);
  element.style.fontSize = `${Math.max(10, baseSize * style.size * lengthScale)}px`;
  element.style.fontVariant = style.case === "small-caps" ? "small-caps" : "normal";
  element.style.textTransform = style.case === "uppercase" ? "uppercase" : "none";
  element.style.letterSpacing = `${style.tracking}em`;
  element.style.webkitTextStrokeWidth = `${style.stroke}px`;
  element.style.webkitTextStrokeColor = "#d8d8d4";
  element.style.setProperty("--type-scale-x", String(style.width));
  element.style.setProperty("--type-scale-y", String(style.height));
  element.style.setProperty("--type-lift", `${style.lift}em`);
}

function revealPoemWord(participant, index) {
  const rowIndex = Math.floor(index / 5);
  let row = participant.contentElement.querySelector(`[data-row="${rowIndex}"]`);
  if (!row) {
    row = document.createElement("div");
    row.className = "poem-row";
    row.dataset.row = String(rowIndex);
    row.style.top = `${POEM_GRID_Y[rowIndex]}%`;
    participant.contentElement.appendChild(row);
  }

  const element = document.createElement("span");
  element.className = "typed-word";
  element.textContent = participant.poemWords[index];
  element.setAttribute("aria-label", participant.poemWords[index]);
  element.dataset.dragX = "0";
  element.dataset.dragY = "0";
  element.style.left = `${POEM_GRID_X[index % POEM_GRID_X.length]}%`;
  stylePoemWord(element, participant);
  row.appendChild(element);
  participant.wordItems[index] = { element };
  participant.wordCount = index + 1;
  updateParticipantTypography(participant);
}

function scheduleNextWord(participant, sessionId) {
  if (participant.wordCount >= POEM_WORD_COUNT) {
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
    revealPoemWord(participant, participant.wordCount);
    scheduleNextWord(participant, sessionId);
  }, delay);
}

async function beginPoem(participant, sessionId) {
  try {
    participant.typographyProfile = await requestTypographyProfile(
      participant.emotion,
      participant.controller.signal
    );
    updateParticipantTypography(participant);
    showToast(`Typeface chosen: ${participant.typographyProfile.baseFont}`);
  } catch (error) {
    if (error.name === "AbortError" || participant.generationId !== sessionId) return;
    console.error("Could not generate the local typography profile:", error);
    participant.typographyProfile = fallbackTypographyProfile();
    updateParticipantTypography(participant);
    showToast("Typography mapping unavailable; using an expressive local fallback.");
  }
  if (participant.generationId !== sessionId) return;

  try {
    participant.poemWords = await requestPoem(participant.emotion, participant.controller.signal);
  } catch (error) {
    if (error.name === "AbortError" || participant.generationId !== sessionId) return;
    console.error("Could not generate the local poem:", error);
    participant.poemWords = poemWordsFrom("", participant.emotion);
    showToast("Local poem generation failed; showing an offline poem instead.");
  }
  if (participant.generationId !== sessionId) return;
  participant.controller = undefined;
  scheduleNextWord(participant, sessionId);
}

async function revisePoem(participant) {
  if (!participant.poemStarted || participant.poemWords.length < POEM_WORD_COUNT ||
      participant.wordCount >= POEM_WORD_COUNT || participant.revisionInFlight ||
      !participant.hasFace || isPaused) return;
  participant.revisionInFlight = true;
  participant.nextRevisionAt = performance.now() + POEM_REVISION_INTERVAL_MS;
  const controller = new AbortController();
  participant.revisionController = controller;
  const emotion = participant.emotion;
  try {
    const revisedWords = await requestPoem(
      emotion,
      controller.signal,
      true,
      participant.poemWords.slice(0, participant.wordCount)
    );
    if (controller.signal.aborted) return;
    participant.poemWords.splice(
      participant.wordCount,
      POEM_WORD_COUNT - participant.wordCount,
      ...revisedWords.slice(participant.wordCount)
    );
    showToast(`The poem is shifting with your ${emotionName(emotion).toLowerCase()} expression`);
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
  participant.poemWords = [];
  participant.typographyProfile = undefined;
  participant.error = undefined;
  participant.completed = false;
  participant.poemStarted = true;
  participant.writing = true;
  participant.nextRevisionAt = performance.now() + POEM_REVISION_INTERVAL_MS;
  participant.element.hidden = false;
  participant.contentElement.replaceChildren();
  participant.controller = new AbortController();

  showToast(`A poem is forming for P${participant.index + 1} · one word every 5–10 seconds`);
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
  showToast("Stage cleared · a new poem will begin when someone enters the frame");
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

function updateHandCursorAndGestures(hands, detectedFaceCount) {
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
      cursor.querySelector(".hand-badge").textContent = "👍";
      const ringFill = cursor.querySelector(".progress-ring-fill");
      ringFill.style.stroke = "#f2c66d";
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

  const twoHandsInFrame = hands.length === 2 && detectedFaceCount <= 1;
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
      if (badge) badge.textContent = "🤏";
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
        if (badge) badge.textContent = "✋";
        if (ringFill) ringFill.style.stroke = "#f2c66d";
        if (!hold.triggered) {
          const secsLeft = Math.max(0.1, (requiredMs - elapsed) / 1000).toFixed(1);
          showToast(`Hold ✋ steady… ${secsLeft}s`);
        }
      } else if (effectiveGesture === "Thumb_Up") {
        if (badge) badge.textContent = "👍";
        if (ringFill) ringFill.style.stroke = "#a8d3aa";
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
        badge.textContent =
          twoHandsInFrame ? "🙌" :
          effectiveGesture === "Closed_Fist" ? "✊" :
          effectiveGesture === "Open_Palm" ? "🖐️" :
          effectiveGesture === "Victory" ? "✌️" : "✦";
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
    drawHandSkeletons(detectedHands);
    updateHandCursorAndGestures(detectedHands, faces.length);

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