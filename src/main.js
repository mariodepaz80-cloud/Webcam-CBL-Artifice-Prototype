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

const SINGLE_WORD_LIMIT = 1;

// Hold durations (in ms)
const SUMMON_HOLD_MS = 4000;
const JUDGE_HOLD_MS = 1200;
const FLICKER_GRACE_MS = 350;

// Two-hand crush thresholds (normalized screen distance between hands)
const CRUSH_ENGAGE_SPAN = 0.24;
const CRUSH_TRIGGER_SPAN = 0.14;
const CRUSH_PROXIMITY = 0.26;
const CRUSH_COOLDOWN_MS = 1100;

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

// 8-emotion typographic & color palette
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
  WOW: {
    families: ["'Bungee', sans-serif", "'Climate Crisis', sans-serif", "'Rubik Glitch', sans-serif"],
    style: "normal",
    color: "#ff78a8"
  },
  ANGER: {
    families: ["'Climate Crisis', sans-serif", "'Bungee', sans-serif", "'Rubik Glitch', sans-serif"],
    style: "normal",
    color: "#ff3b30"
  },
  DISGUST: {
    families: ["'Rubik Glitch', sans-serif", "'Henny Penny', cursive", "'UnifrakturCook', serif"],
    style: "normal",
    color: "#9be564"
  },
  FEAR: {
    families: ["'IM Fell English', serif", "'Rubik Glitch', sans-serif", "'JetBrains Mono', monospace"],
    style: "italic",
    color: "#c792ea"
  },
  SAD: {
    families: ["'IM Fell English', serif", "'Fraunces', serif", "'UnifrakturCook', serif"],
    style: "italic",
    color: "#a8b4c4"
  },
  FOCUS: {
    families: ["'Fira Sans', sans-serif", "'IBM Plex Mono', monospace", "'JetBrains Mono', monospace"],
    style: "normal",
    color: "#ff9f6e"
  }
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
    emotion: "CALM",
    intensity: 0,
    emotionScores: {},
    openness: 0.45,
    stretchX: 1,
    crushSquish: 0,
    landmarks: null,
    trackCenter: null,
    pos: { x: index === 0 ? 0.34 : 0.66, y: 0.44 },
    manuallyPlaced: false,
    isGrabbed: false,
    grabHandSlot: undefined,
    remixCount: 0,
    writing: false,
    completed: false,
    wordCount: 0,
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
let lastCrushTime = 0;

let faceLandmarker;
let gestureRecognizer;
let lastVideoTime = -1;
let modelsReady = false;
let isPaused = false;
let isStarting = false;
let isSessionFinished = false;
let selectedModel;
let lastCollisionTime = 0;

function showToast(message) {
  if (ludicToast) ludicToast.textContent = message;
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
    JOY: smile * 0.72 + cheekSquint * 0.38,
    WOW: eyeWide * 0.45 + jawOpen * 0.4 + browOuterUp * 0.25,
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
    JOY: 0.28,
    WOW: 0.26,
    ANGER: 0.24,
    DISGUST: 0.24,
    FEAR: 0.25,
    SAD: 0.24,
    FOCUS: 0.26
  };

  let bestEmotion = "CALM";
  let bestScore = 0;

  for (const [emotion, score] of Object.entries(smoothed)) {
    if (score >= thresholds[emotion] && score > bestScore) {
      bestEmotion = emotion;
      bestScore = score;
    }
  }

  return {
    emotion: bestEmotion,
    intensity: bestEmotion === "CALM" ? 0 : Math.min(1, bestScore * 1.35),
    emotionScores: smoothed
  };
}

function fontFamilyForIntensity(style, intensity) {
  const normalizedIntensity = Math.max(0, Math.min(1, intensity));
  const fontIndex = Math.min(
    style.families.length - 1,
    Math.floor(normalizedIntensity * style.families.length)
  );
  return style.families[fontIndex];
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

// Morph size, blended RGB color, weight, tilt & font on collision for the 1-word specimen
function morphCollidedElement(containerElement, myEmotion, otherEmotion, morphSeed = 0) {
  const effectiveOtherEmotion =
    myEmotion === otherEmotion
      ? (otherEmotion === "WOW" ? "JOY" : "WOW")
      : otherEmotion;

  const myStyle = emotionStyles[myEmotion] || emotionStyles.CALM;
  const otherStyle = emotionStyles[effectiveOtherEmotion] || emotionStyles.WOW;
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
  const {
    element,
    openness,
    stretchX,
    crushSquish,
    emotion,
    intensity,
    landmarks,
    pos,
    manuallyPlaced,
    isGrabbed
  } = participant;

  if (!manuallyPlaced && !isGrabbed && landmarks) {
    const center = faceCenter(landmarks);
    const targetX = Math.max(0.18, Math.min(0.82, center.x));
    const targetY = Math.max(0.16, Math.min(0.82, center.y - 0.18));
    pos.x += (targetX - pos.x) * 0.22;
    pos.y += (targetY - pos.y) * 0.22;
  }

  const baseScale = (0.84 + intensity * 0.38) * (0.76 + openness * 0.56);
  const scaleX = baseScale * stretchX * (1 - crushSquish * 0.58);
  const scaleY = baseScale * (1 + crushSquish * 0.22);

  element.style.left = `${pos.x * 100}%`;
  element.style.top = `${pos.y * 100}%`;
  element.style.fontWeight = Math.round(100 + openness * 800);
  element.style.webkitTextStrokeWidth = `${openness * 2.1}px`;
  const spacing = (-0.04 + openness * 0.08) + (stretchX - 1) * 0.16 - crushSquish * 0.08;
  element.style.letterSpacing = `${spacing.toFixed(3)}em`;
  element.style.transform = `translate(-50%, -50%) scale(${scaleX.toFixed(3)}, ${scaleY.toFixed(3)})`;
  element.classList.toggle("is-grabbed", isGrabbed);

  const label = element.querySelector(".participant-label");
  if (label) {
    const statusTag = crushSquish > 0.15
      ? " · CRUSHING"
      : isGrabbed
        ? " · MOVING"
        : participant.remixCount > 0
          ? ` · REMIX #${participant.remixCount}`
          : manuallyPlaced
            ? " · PINNED"
            : "";
    label.textContent = `P${participant.index + 1} · ${emotion}${statusTag}`;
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
    showToast("Generate a 1-word font first before keeping with 👍");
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
  showToast(`👍 Kept! Hold ✋ 4s for another word, then collide them with 🤏!`);
}

function crushParticipant(participant) {
  if (participant.wordCount === 0 && !participant.writing) {
    showToast("Nothing to crush yet — hold ✋ for 4s to summon a word!");
    return;
  }

  participant.remixCount += 1;
  participant.crushSquish = 0;
  participant.element.classList.add("is-discarding");
  showToast(`🙌💥 Crushed P${participant.index + 1}! Generating a fresh 1-word font…`);

  setTimeout(() => {
    participant.element.classList.remove("is-discarding");
    resetParticipantSession(participant, false);
    if (participant.hasFace) {
      void startWritingForParticipant(participant);
    }
  }, 460);
}

function finishInteraction() {
  if (isSessionFinished) return;
  isSessionFinished = true;
  isPaused = true;

  for (const p of participants) {
    if (p.timer) clearTimeout(p.timer);
    p.controller?.abort();
    p.writing = false;
    p.isGrabbed = false;
    p.crushSquish = 0;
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
  if (participant.timer) clearTimeout(participant.timer);
  participant.timer = undefined;
  participant.contentElement.replaceChildren();
  participant.wordCount = 0;
  participant.writing = false;
  participant.completed = false;
  participant.error = undefined;
  participant.crushSquish = 0;
  if (hideElement) {
    participant.element.hidden = !participant.hasFace;
  }
}

function countActiveWriters() {
  return participants.filter((participant) => participant.writing).length;
}

function updateControls() {
  const canStart = participants.some((participant) =>
    participant.hasFace && !participant.writing && !participant.completed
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
    vibeReadout.textContent = "Step into frame (up to 2 people)";
    return;
  }

  vibeReadout.textContent = present.map((participant) => {
    const hand = participant.hasHand
      ? `wt ${Math.round(participant.openness * 100)}% · wd ${Math.round(participant.stretchX * 100)}%`
      : "no hand";
    return `P${participant.index + 1}: ${participant.emotion} (${Math.round(participant.intensity * 100)}%) · ${hand}`;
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
    updateStatus(`Designing 1-word specimen (${active} active)`, true);
    showToast("✨ Designing 1 word… Pinch 🤏 to move · 🙌💥 Crush · 👍 Keep");
    return;
  }

  const completed = participants.filter((participant) => participant.completed).length;
  const failed = participants.find((participant) => participant.error);
  if (failed) {
    updateStatus(`P${failed.index + 1}: ${failed.error}`);
    return;
  }
  if (completed) {
    updateStatus("1-word specimen ready · 🙌💥 Crush · 👍 Keep · 👍👍 Finish", true);
    showToast("Done! Squeeze 🙌 between hands to crush · 👍 Keep · 👍👍 Finish");
  }
}

async function checkOllama() {
  const model = modelInput ? modelInput.value.trim() : "";
  if (!model) {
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
    updateStatus("Ollama offline · using local 1-word specimen fallback");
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

// Extract strictly ONE single word from model output
function sanitizeSingleWord(rawText, fallbackWord) {
  const cleaned = (rawText || "")
    .replace(/[^A-Za-z\s-]/g, " ")
    .trim()
    .split(/\s+/)[0] || fallbackWord;
  const singleWord = cleaned.replace(/[^A-Za-z-]/g, "").toUpperCase();
  return singleWord.slice(0, 14) || fallbackWord;
}

function renderSingleWordSpecimen(participant, wordText) {
  const strictWord = sanitizeSingleWord(wordText, "ALIVE").split(/\s+/)[0];
  const style = emotionStyles[participant.emotion] || emotionStyles.CALM;
  const font = fontFamilyForIntensity(style, participant.intensity);
  const ns = "http://www.w3.org/2000/svg";

  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 640 220");
  svg.classList.add("font-specimen-svg");

  const text = document.createElementNS(ns, "text");
  text.setAttribute("x", "50%");
  text.setAttribute("y", "56%");
  text.setAttribute("text-anchor", "middle");
  text.setAttribute("dominant-baseline", "middle");
  text.setAttribute("fill", style.color);
  text.setAttribute("font-size", "94");
  text.classList.add("specimen-word");
  text.style.fontFamily = font;
  text.style.fontStyle = style.style;
  text.textContent = strictWord;

  svg.appendChild(text);
  participant.contentElement.replaceChildren(svg);
  participant.wordCount = SINGLE_WORD_LIMIT;
}

async function generateSingleWordSpecimen(participant, sessionId) {
  const fallbackWords = {
    CALM: "SERENE",
    JOY: "RADIANT",
    WOW: "ELECTRIC",
    ANGER: "FEROCIOUS",
    DISGUST: "VISCERAL",
    FEAR: "TREMOR",
    SAD: "MELANCHOLY",
    FOCUS: "PRECISION"
  };

  const fallbackWord = fallbackWords[participant.emotion] || "ALIVE";
  const ollamaOk = await checkOllama();
  if (!ollamaOk) {
    renderSingleWordSpecimen(participant, fallbackWord);
    participant.writing = false;
    participant.completed = true;
    updateControls();
    updateSessionStatus();
    return;
  }

  const controller = new AbortController();
  participant.controller = controller;
  const imageBase64 = captureWebcamBase64();
  const prompt = [
    `Look at the person in this frame showing a ${participant.emotion.toLowerCase()} expression.`,
    "Choose ONLY ONE single English word (1 word total, no spaces, no sentences, no punctuation) that captures their visual vibe.",
    "Reply with that single word only."
  ].join(" ");

  try {
    const payload = {
      model: selectedModel ?? modelInput.value.trim(),
      prompt,
      stream: false,
      options: { num_predict: 8, temperature: 0.85 }
    };
    if (imageBase64) payload.images = [imageBase64];

    const response = await fetch("/api/ollama/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify(payload)
    });

    if (!response.ok) throw new Error(`Ollama returned ${response.status}`);
    const data = await response.json();
    if (participant.generationId !== sessionId) return;

    const singleWord = sanitizeSingleWord(data.response, fallbackWord);
    renderSingleWordSpecimen(participant, singleWord);
  } catch (error) {
    if (error.name !== "AbortError" && participant.generationId === sessionId) {
      renderSingleWordSpecimen(participant, fallbackWord);
    }
  } finally {
    if (participant.generationId === sessionId) {
      participant.writing = false;
      participant.completed = true;
      participant.controller = undefined;
      updateControls();
      updateSessionStatus();
    }
  }
}

async function startWritingForParticipant(participant) {
  if (!modelsReady || !participant.hasFace || participant.writing || isPaused || isSessionFinished) return;
  showToast(`Summoning 1-word specimen for P${participant.index + 1} (${participant.emotion})…`);

  participant.generationId += 1;
  participant.wordCount = 0;
  participant.error = undefined;
  participant.completed = false;
  participant.writing = true;
  participant.element.hidden = false;

  void generateSingleWordSpecimen(participant, participant.generationId);
  updateControls();
  updateSessionStatus();
}

async function startWritingAll() {
  const targets = participants.filter((participant) =>
    participant.hasFace && !participant.writing && !participant.completed
  );
  if (!modelsReady || !targets.length || isPaused || isStarting || isSessionFinished) return;
  isStarting = true;
  updateControls();
  showToast("Summoning 1-word specimens…");
  try {
    for (const participant of targets) {
      await startWritingForParticipant(participant);
    }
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
    participant.stretchX = 1;
    participant.crushSquish = 0;
  }
  updateStatus("Stage cleared", true);
  showToast("Stage cleared · Hold ✋ for 4s to summon a 1-word font");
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

  for (const p of participants) {
    p.crushSquish *= 0.72;
    if (p.crushSquish < 0.02) p.crushSquish = 0;
  }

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
  const anyHandPinching = hands.some((h, idx) => updatePinchState(h, idx, now));
  let isCrushingNow = false;

  if (twoHandsInFrame && !anyHandPinching &&
      hands[0].gesture !== "Thumb_Up" && hands[1].gesture !== "Thumb_Up") {
    const spanX = Math.abs(hands[0].center.x - hands[1].center.x);
    const spanY = Math.abs(hands[0].center.y - hands[1].center.y);
    const midX = (hands[0].center.x + hands[1].center.x) / 2;
    const midY = (hands[0].center.y + hands[1].center.y) / 2;

    const targetBlock = participants.find((p) =>
      !p.element.hidden &&
      (p.wordCount > 0 || p.writing) &&
      Math.hypot(midX - p.pos.x, midY - p.pos.y) < CRUSH_PROXIMITY
    );

    if (targetBlock && spanX < CRUSH_ENGAGE_SPAN && spanY < 0.24) {
      isCrushingNow = true;
      const squishRatio = Math.max(
        0,
        Math.min(1, (CRUSH_ENGAGE_SPAN - spanX) / (CRUSH_ENGAGE_SPAN - CRUSH_TRIGGER_SPAN))
      );
      targetBlock.crushSquish = squishRatio;

      if (spanX <= CRUSH_TRIGGER_SPAN && now - lastCrushTime > CRUSH_COOLDOWN_MS) {
        lastCrushTime = now;
        crushParticipant(targetBlock);
      }
    } else if (spanX >= CRUSH_ENGAGE_SPAN) {
      const targetStretch = Math.max(0.75, Math.min(1.75, 0.45 + spanX * 1.85));
      const activePerson = participants.find((p) => p.hasFace) ?? participants[0];
      if (activePerson) {
        activePerson.stretchX += (targetStretch - activePerson.stretchX) * 0.25;
      }
    }
  }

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

    if (isCrushingNow) {
      hold.gesture = null;
      hold.triggered = false;
      if (badge) badge.textContent = "💥";
      if (ringFill) {
        ringFill.style.stroke = "#ff78a8";
        ringFill.style.strokeDashoffset = RING_CIRCUMFERENCE;
      }
      continue;
    }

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

      let grabbedItem =
        participants.find((p) => p.isGrabbed && p.grabHandSlot === i) ??
        keepsakes.find((k) => k.isGrabbed && k.grabHandSlot === i);

      if (!grabbedItem) {
        let bestDist = 0.26;
        for (const p of participants) {
          if (p.element.hidden) continue;
          const d = Math.hypot(activePoint.x - p.pos.x, activePoint.y - p.pos.y);
          if (d < bestDist) {
            bestDist = d;
            grabbedItem = p;
          }
        }
        for (const k of keepsakes) {
          const d = Math.hypot(activePoint.x - k.pos.x, activePoint.y - k.pos.y);
          if (d < bestDist) {
            bestDist = d;
            grabbedItem = k;
          }
        }
      }

      if (grabbedItem) {
        grabbedItem.isGrabbed = true;
        grabbedItem.grabHandSlot = i;
        if ("manuallyPlaced" in grabbedItem) grabbedItem.manuallyPlaced = true;
        grabbedItem.pos.x = Math.max(0.1, Math.min(0.9, activePoint.x));
        grabbedItem.pos.y = Math.max(0.12, Math.min(0.88, activePoint.y));
        if (!("manuallyPlaced" in grabbedItem)) {
          updateKeepsakeTransform(grabbedItem);
        }
      }
      continue;
    } else {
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
      Object.assign(
        face.participant,
        detectEmotion(face.blendshapes, face.participant.emotionScores)
      );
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

    const detectedHands = matchHandsToFaces(gestureResults, faces);
    drawHandSkeletons(detectedHands);
    updateHandCursorAndGestures(detectedHands, faces.length);

    for (const participant of participants) {
      const hand = participant.hand;
      participant.hasHand = Boolean(hand);
      const slotIndex = hand?.slotIndex;
      const isPinchActive = slotIndex !== undefined && handHoldState[slotIndex]?.isPinching;
      const isTwoHandMode = detectedHands.length === 2 && faces.length <= 1;

      if (hand && !isPinchActive && !isTwoHandMode) {
        participant.openness = handOpenness(hand.landmarks) ?? 0.45;
        if (isClosedFist(hand.landmarks) || hand.gesture === "Closed_Fist") {
          participant.openness = 0;
        }
      }

      if (!participant.element.hidden) {
        updateParticipantTypography(participant);
      }
    }

    if (!isSessionFinished) {
      resolveAllCollisions();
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
if (modelInput) modelInput.addEventListener("change", checkOllama);

setupAI();