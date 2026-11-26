import { FaceLandmarker, GestureRecognizer, FilesetResolver } from "@mediapipe/tasks-vision";

const stage = document.getElementById("stage");
const video = document.getElementById("webcam");
const skeletonCanvas = document.getElementById("hand-skeleton-canvas");
const skeletonCtx = skeletonCanvas.getContext("2d");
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

const MAX_WORDS = 18;
const WORD_INTERVAL_MS = 1100;

// Hold durations (ms) — fast & responsive
const SUMMON_HOLD_MS = 3000;
const JUDGE_HOLD_MS = 700;
const FLICKER_GRACE_MS = 320;

// Immediate pinch-and-drop hysteresis (tight grab, instant release without drift)
const PINCH_GRAB_THRESHOLD = 0.05;
const PINCH_RELEASE_THRESHOLD = 0.068;
const PINCH_COOLDOWN_MS = 220;
const RING_CIRCUMFERENCE = 2 * Math.PI * 26;

// 21-point MediaPipe hand skeleton bone connections
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // Index
  [5, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [9, 13], [13, 14], [14, 15], [15, 16],// Ring
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20] // Pinky & Palm
];

// 9-emotion typographic & color palette (includes Silly, Skeptical, Euphoric, Angry)
const emotionStyles = {
  CALM: {
    families: ["'DM Serif Display', serif", "'Fraunces', serif", "'Bodoni Moda', serif"],
    style: "italic",
    color: "#8bdcff"
  },
  JOY: {
    families: ["'Fraunces', serif", "'Mountains of Christmas', cursive", "'Henny Penny', cursive"],
    style: "normal",
    color: "#ffe36e"
  },
  EUPHORIC: {
    families: ["'Mountains of Christmas', cursive", "'Kablammo', cursive", "'Climate Crisis', sans-serif"],
    style: "normal",
    color: "#ffcf40"
  },
  SILLY: {
    families: ["'Henny Penny', cursive", "'Kablammo', cursive", "'Rubik Glitch', sans-serif"],
    style: "normal",
    color: "#7ef2b2"
  },
  SKEPTICAL: {
    families: ["'Bodoni Moda', serif", "'IBM Plex Mono', monospace", "'DM Serif Display', serif"],
    style: "italic",
    color: "#d4a5ff"
  },
  ANGRY: {
    families: ["'Climate Crisis', sans-serif", "'Bungee', sans-serif", "'UnifrakturCook', serif"],
    style: "normal",
    color: "#ff3b30"
  },
  WOW: {
    families: ["'Bungee', sans-serif", "'Climate Crisis', sans-serif", "'Rubik Glitch', sans-serif"],
    style: "normal",
    color: "#ff78a8"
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

const participants = Array.from(document.querySelectorAll(".face-text")).map((element, index) => ({
  index,
  element,
  wordsElement: element.querySelector(".sentence-words"),
  hasFace: false,
  hasHand: false,
  emotion: "CALM",
  intensity: 0,
  emotionScores: {},
  openness: 0.45,
  stretchX: 1,
  landmarks: null,
  trackCenter: null,
  pos: { x: index === 0 ? 0.34 : 0.66, y: 0.44 },
  manuallyPlaced: false,
  isGrabbed: false,
  grabHandSlot: undefined,
  remixCount: 0,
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
let lastUiSyncTime = 0;
let modelsReady = false;
let isPaused = false;
let isStarting = false;
let isSessionFinished = false;
let selectedModel;
let lastCollisionTime = 0;

function resizeSkeletonCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = window.innerWidth;
  const height = window.innerHeight;
  if (skeletonCanvas.width !== Math.round(width * dpr) || skeletonCanvas.height !== Math.round(height * dpr)) {
    skeletonCanvas.width = Math.round(width * dpr);
    skeletonCanvas.height = Math.round(height * dpr);
  }
  skeletonCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

window.addEventListener("resize", resizeSkeletonCanvas);
resizeSkeletonCanvas();

// 1) Draw glowing 21-point hand skeleton overlay
function drawHandSkeletons(hands) {
  const width = window.innerWidth;
  const height = window.innerHeight;
  skeletonCtx.clearRect(0, 0, width, height);

  if (!hands.length || isSessionFinished) return;

  hands.forEach((hand, slotIndex) => {
    const lms = hand.landmarks;
    if (!lms || lms.length < 21) return;

    const pinching = handHoldState[slotIndex]?.isPinching;
    const strokeColor = pinching ? "rgba(126, 242, 178, 0.9)" : "rgba(242, 198, 109, 0.78)";
    const jointFill = pinching ? "#7ef2b2" : "#fff2a6";

    // Draw bone lines
    skeletonCtx.lineWidth = pinching ? 3 : 2.2;
    skeletonCtx.strokeStyle = strokeColor;
    skeletonCtx.lineCap = "round";
    skeletonCtx.beginPath();
    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const a = lms[startIdx];
      const b = lms[endIdx];
      skeletonCtx.moveTo((1 - a.x) * width, a.y * height);
      skeletonCtx.lineTo((1 - b.x) * width, b.y * height);
    }
    skeletonCtx.stroke();

    // Draw landmark joints
    for (let i = 0; i < lms.length; i++) {
      const pt = lms[i];
      const x = (1 - pt.x) * width;
      const y = pt.y * height;
      const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;

      skeletonCtx.beginPath();
      skeletonCtx.arc(x, y, isTip ? 5 : 3.2, 0, Math.PI * 2);
      skeletonCtx.fillStyle = isTip ? jointFill : "rgba(16, 16, 15, 0.9)";
      skeletonCtx.fill();
      skeletonCtx.lineWidth = 1.5;
      skeletonCtx.strokeStyle = strokeColor;
      skeletonCtx.stroke();
    }

    // Highlight pinch bridge between thumb tip (4) and index tip (8)
    const thumb = lms[4];
    const index = lms[8];
    const dist = Math.hypot(thumb.x - index.x, thumb.y - index.y);
    if (dist < 0.11) {
      skeletonCtx.beginPath();
      skeletonCtx.moveTo((1 - thumb.x) * width, thumb.y * height);
      skeletonCtx.lineTo((1 - index.x) * width, index.y * height);
      skeletonCtx.lineWidth = pinching ? 4 : 1.5;
      skeletonCtx.strokeStyle = pinching ? "#7ef2b2" : "rgba(255, 255, 255, 0.45)";
      skeletonCtx.stroke();
    }
  });
}

function showToast(message) {
  ludicToast.textContent = message;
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

// 3) Immediate Pinch-and-Drop state machine (no release drift, no thumbs-up needed)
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

// 4) Whole-Face Multi-Zone Emotion Detection (Silly, Skeptical, Euphoric, Angry + Joy, Wow, Focus, Sad, Calm)
function detectEmotion(categories = [], previousScores = {}) {
  // Mouth & Jaw
  const smileL = categoryScore(categories, "mouthSmileLeft");
  const smileR = categoryScore(categories, "mouthSmileRight");
  const smileAvg = (smileL + smileR) / 2;
  const smirkAsymmetry = Math.abs(smileL - smileR);

  const frownAvg = (categoryScore(categories, "mouthFrownLeft") + categoryScore(categories, "mouthFrownRight")) / 2;
  const mouthLowerDown = (categoryScore(categories, "mouthLowerDownLeft") + categoryScore(categories, "mouthLowerDownRight")) / 2;
  const mouthPress = (categoryScore(categories, "mouthPressLeft") + categoryScore(categories, "mouthPressRight")) / 2;
  const mouthPucker = categoryScore(categories, "mouthPucker");
  const mouthFunnel = categoryScore(categories, "mouthFunnel");
  const mouthLeft = categoryScore(categories, "mouthLeft");
  const mouthRight = categoryScore(categories, "mouthRight");
  const mouthSideShift = Math.abs(mouthLeft - mouthRight);
  const jawOpen = categoryScore(categories, "jawOpen");
  const jawForward = categoryScore(categories, "jawForward");

  // Cheeks & Nose
  const cheekSquint = (categoryScore(categories, "cheekSquintLeft") + categoryScore(categories, "cheekSquintRight")) / 2;
  const cheekPuff = categoryScore(categories, "cheekPuff");
  const noseSneer = (categoryScore(categories, "noseSneerLeft") + categoryScore(categories, "noseSneerRight")) / 2;

  // Eyes & Brows
  const eyeWide = (categoryScore(categories, "eyeWideLeft") + categoryScore(categories, "eyeWideRight")) / 2;
  const eyeSquintL = categoryScore(categories, "eyeSquintLeft");
  const eyeSquintR = categoryScore(categories, "eyeSquintRight");
  const eyeSquint = (eyeSquintL + eyeSquintR) / 2;
  const winkAsymmetry = Math.abs(eyeSquintL - eyeSquintR);

  const browDown = (categoryScore(categories, "browDownLeft") + categoryScore(categories, "browDownRight")) / 2;
  const browInnerUp = categoryScore(categories, "browInnerUp");
  const browOuterL = categoryScore(categories, "browOuterUpLeft");
  const browOuterR = categoryScore(categories, "browOuterUpRight");
  const browOuterAvg = (browOuterL + browOuterR) / 2;
  const browAsymmetry = Math.abs(browOuterL - browOuterR);

  const rawScores = {
    // EUPHORIC: Big open-mouth laugh/grin + cheek lift + eye crinkle
    EUPHORIC: (smileAvg * 0.5 + cheekSquint * 0.3) * (0.45 + Math.min(1, (jawOpen + browOuterAvg) * 1.4)),

    // JOY: Genuine Duchenne smile (mouth + cheeks + eye squint) without wide open jaw
    JOY: (smileAvg * 0.68 + cheekSquint * 0.32) * Math.max(0.2, 1 - jawOpen * 0.9),

    // SILLY: Goofy smirk, puffed cheeks, fish-face pucker, or wink + grin
    SILLY: Math.max(
      smirkAsymmetry * 1.25 + winkAsymmetry * 0.4,
      cheekPuff * 1.05,
      (mouthPucker + mouthFunnel) * 0.6 + winkAsymmetry * 0.5
    ),

    // SKEPTICAL: Asymmetric raised eyebrow + squinted eye + side/pressed mouth
    SKEPTICAL: browAsymmetry * 0.95 + eyeSquint * 0.3 + (mouthPress + mouthSideShift) * 0.35,

    // ANGRY: Furrowed brows + nose sneer + tense pressed/frowning lips or jaw thrust
    ANGER: (browDown * 0.48 + noseSneer * 0.35) * (0.45 + Math.min(1, (mouthPress + jawForward + frownAvg) * 1.45)),

    // WOW: Wide eyes + open jaw + raised outer brows (without big smile)
    WOW: (eyeWide * 0.48 + jawOpen * 0.38 + browOuterAvg * 0.25) * Math.max(0.15, 1 - smileAvg * 1.2),

    // SAD: Drooping mouth corners + lower lip pull + inner brow raise
    SAD: mouthFrown * 0.62 + mouthLowerDown * 0.25 + browInnerUp * 0.32,

    // FOCUS: Narrowed eyes + mild brow furrow while mouth stays relaxed
    FOCUS: (eyeSquint * 0.55 + browDown * 0.4) * Math.max(0, 1 - (smileAvg + mouthFrown + jawOpen + noseSneer) * 1.8)
  };

  // Rename internal key ANGER -> ANGRY to match emotionStyles
  rawScores.ANGRY = rawScores.ANGER;
  delete rawScores.ANGER;

  const smoothed = {};
  const alpha = 0.36;
  for (const key of Object.keys(rawScores)) {
    const prev = previousScores[key] ?? 0;
    smoothed[key] = prev * (1 - alpha) + rawScores[key] * alpha;
  }

  const thresholds = {
    EUPHORIC: 0.32,
    JOY: 0.27,
    SILLY: 0.25,
    SKEPTICAL: 0.24,
    ANGRY: 0.24,
    WOW: 0.26,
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

function applyEmotionStyle(word, emotion, intensity) {
  const style = emotionStyles[emotion] || emotionStyles.CALM;
  word.dataset.emotion = emotion;
  word.style.fontFamily = fontFamilyForIntensity(style, intensity);
  word.style.fontStyle = style.style;
  word.style.color = style.color;
}

function triggerWordMorph(wordElement, newEmotion, intensity, newText = null) {
  applyEmotionStyle(wordElement, newEmotion, intensity);
  if (newText !== null) {
    wordElement.textContent = newText;
  }
  wordElement.classList.remove("is-morphing");
  void wordElement.offsetWidth;
  wordElement.classList.add("is-morphing");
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
  const { element, openness, stretchX, emotion, intensity, landmarks, pos, manuallyPlaced, isGrabbed } = participant;

  // Follow head only before the user has pinched & placed the text block
  if (!manuallyPlaced && !isGrabbed && landmarks) {
    const center = faceCenter(landmarks);
    const targetX = Math.max(0.18, Math.min(0.82, center.x));
    const targetY = Math.max(0.16, Math.min(0.82, center.y - 0.18));
    pos.x += (targetX - pos.x) * 0.22;
    pos.y += (targetY - pos.y) * 0.22;
  }

  // Keep scale stable when manually placed so opening fingers never makes the text jump
  const baseScale = manuallyPlaced
    ? 0.94 + intensity * 0.24
    : (0.84 + intensity * 0.36) * (0.76 + openness * 0.54);
  const scaleX = baseScale * stretchX;
  const scaleY = baseScale;

  element.style.left = `${pos.x * 100}%`;
  element.style.top = `${pos.y * 100}%`;
  element.style.fontWeight = Math.round(100 + openness * 800);
  element.style.webkitTextStrokeWidth = `${openness * 2.1}px`;
  const spacing = (-0.04 + openness * 0.08) + (stretchX - 1) * 0.16;
  element.style.letterSpacing = `${spacing.toFixed(3)}em`;
  element.style.transform = `translate(-50%, -50%) scale(${scaleX.toFixed(3)}, ${scaleY.toFixed(3)})`;
  element.classList.toggle("is-grabbed", isGrabbed);

  const label = element.querySelector(".participant-label");
  const statusTag = isGrabbed
    ? " · MOVING"
    : participant.remixCount > 0
      ? ` · REMIX #${participant.remixCount}`
      : manuallyPlaced
        ? " · PLACED"
        : "";
  label.textContent = `P${participant.index + 1} · ${emotion}${statusTag}`;
}

function updateKeepsakeTransform(k) {
  k.element.style.left = `${k.pos.x * 100}%`;
  k.element.style.top = `${k.pos.y * 100}%`;
  k.element.style.transform = `translate(-50%, -50%) scale(${k.scale})`;
  k.element.classList.toggle("is-grabbed", k.isGrabbed);
}

// 5) Collision Visual Morphing Between Words (P1 <-> P2 or Active <-> Keepsake)
function resolveAllCollisions() {
  const collidables = [];

  for (const p of participants) {
    if (!p.element.hidden && p.wordCount > 0) {
      collidables.push({
        type: "participant",
        ref: p,
        element: p.element,
        wordsElement: p.wordsElement,
        pos: p.pos,
        emotion: p.emotion,
        intensity: p.intensity
      });
    }
  }

  for (const k of keepsakes) {
    collidables.push({
      type: "keepsake",
      ref: k,
      element: k.element,
      wordsElement: k.wordsElement,
      pos: k.pos,
      emotion: k.emotion,
      intensity: k.intensity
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

        a.pos.x = Math.max(0.12, Math.min(0.88, a.pos.x + nx * 0.04));
        a.pos.y = Math.max(0.12, Math.min(0.88, a.pos.y + ny * 0.03));
        b.pos.x = Math.max(0.12, Math.min(0.88, b.pos.x - nx * 0.04));
        b.pos.y = Math.max(0.12, Math.min(0.88, b.pos.y - ny * 0.03));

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

          const wordsA = Array.from(a.wordsElement.querySelectorAll(".typed-word"));
          const wordsB = Array.from(b.wordsElement.querySelectorAll(".typed-word"));

          // Morph alternating words into the colliding partner's typography & color
          wordsA.forEach((word, idx) => {
            if (idx % 2 === 1) {
              triggerWordMorph(word, b.emotion, Math.max(0.7, b.intensity));
            }
          });
          wordsB.forEach((word, idx) => {
            if (idx % 2 === 0) {
              triggerWordMorph(word, a.emotion, Math.max(0.7, a.intensity));
            }
          });

          // Morph & swap up to 2 words between the two colliding phrases
          if (wordsA.length >= 3 && wordsB.length >= 3) {
            const swaps = [
              [Math.floor(wordsA.length * 0.35), Math.floor(wordsB.length * 0.65)],
              [Math.floor(wordsA.length * 0.7), Math.floor(wordsB.length * 0.3)]
            ];
            for (const [idxA, idxB] of swaps) {
              if (wordsA[idxA] && wordsB[idxB]) {
                const textA = wordsA[idxA].textContent;
                const textB = wordsB[idxB].textContent;
                triggerWordMorph(wordsA[idxA], b.emotion, Math.max(0.75, b.intensity), textB);
                triggerWordMorph(wordsB[idxB], a.emotion, Math.max(0.75, a.intensity), textA);
              }
            }
          }

          showToast(`💥 Word Morph! ${a.emotion} × ${b.emotion} collided & blended`);
        }
      }
    }
  }
}

function stampKeepsake(participant) {
  if (participant.wordCount === 0) {
    showToast("Generate words first before stamping a layer with 👍");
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
  if (label) label.textContent = `★ LAYER · P${participant.index + 1} (${participant.emotion})`;
  keepsakeLayer.appendChild(clone);

  const keepsakeObj = {
    element: clone,
    wordsElement: clone.querySelector(".sentence-words"),
    pos: keptPos,
    scale: 0.88,
    emotion: participant.emotion,
    intensity: participant.intensity,
    isGrabbed: false,
    grabHandSlot: undefined
  };
  updateKeepsakeTransform(keepsakeObj);
  keepsakes.push(keepsakeObj);

  resetParticipantSession(participant, false);
  participant.pos.x = keptPos.x < 0.5 ? 0.68 : 0.32;
  participant.pos.y = 0.36;
  participant.manuallyPlaced = false;
  showToast(`👍 Layer stamped! Hold ✋ 3s for new words, then pinch 🤏 to collide them!`);
}

function remixParticipant(participant) {
  if (participant.wordCount === 0 && !participant.writing) {
    showToast("Nothing to remix yet — hold ✋ for 3s to summon!");
    return;
  }

  participant.remixCount += 1;
  participant.element.classList.add("is-discarding");
  showToast(`👎 Remixing P${participant.index + 1} with fresh energy…`);

  setTimeout(() => {
    participant.element.classList.remove("is-discarding");
    resetParticipantSession(participant, false);
    if (participant.hasFace) {
      void startWritingForParticipant(participant);
    }
  }, 480);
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
  }
  for (const cursor of handCursors) cursor.hidden = true;
  skeletonCtx.clearRect(0, 0, window.innerWidth, window.innerHeight);

  stage.classList.add("is-finished");
  finaleOverlay.hidden = false;
  showToast("👍👍 Poster locked! Your typographic composition is complete.");
  updateControls();
}

function restartInteraction() {
  isSessionFinished = false;
  stage.classList.remove("is-finished");
  finaleOverlay.hidden = true;
  doubleThumbStartTime = 0;
  doubleThumbTriggered = false;
  clearAll();
}

function resetParticipantSession(participant, hideElement = true) {
  participant.generationId += 1;
  participant.controller?.abort();
  if (participant.timer) clearTimeout(participant.timer);
  participant.timer = undefined;
  participant.wordsElement.replaceChildren();
  participant.wordQueue = [];
  participant.wordCount = 0;
  participant.generationDone = false;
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
    participant.hasFace && !participant.writing && !participant.completed
  );
  writeButton.disabled = !modelsReady || !canStart || isPaused || isStarting || isSessionFinished;
  pauseButton.disabled = countActiveWriters() === 0 || isSessionFinished;
  pauseButton.textContent = isPaused ? "Resume" : "Pause";
}

function updateStatus(message, ready = false) {
  llmStatus.textContent = message;
  llmStatus.classList.toggle("is-ready", ready);
  llmStatus.classList.toggle("is-error", !ready);
  if (!ready && !isSessionFinished) {
    showToast(`⚠️ ${message}`);
  }
}

function updateLiveReadout() {
  const present = participants.filter((participant) => participant.hasFace);
  if (!present.length) {
    vibeReadout.textContent = "Step into frame (up to 2 people)";
    return;
  }

  vibeReadout.textContent = present.map((participant) => {
    const hand = participant.hasHand
      ? `wt ${Math.round(participant.openness * 100)}%`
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
    updateStatus(`Streaming live type (${active} active)`, true);
    showToast("✨ Writing… Pinch 🤏 anywhere to place · Collide to morph");
    return;
  }

  const completed = participants.filter((participant) => participant.completed).length;
  const failed = participants.find((participant) => participant.error);
  if (failed) {
    updateStatus(`P${failed.index + 1}: ${failed.error}`);
    return;
  }
  if (completed) {
    updateStatus("Sentence complete · Pinch 🤏 to place · 👍 Stamp layer", true);
    showToast("Done! Pinch 🤏 to place · 👍 Stamp layer · 👎 Remix");
  }
}

async function checkOllama() {
  const model = modelInput.value.trim();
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
    updateStatus(`Local model ready · ${selectedModel}`, true);
    return true;
  } catch (error) {
    updateStatus("Ollama not reachable · open Ollama app to generate text");
    console.error("Could not connect to the local Ollama service:", error);
    return false;
  }
}

function buildPrompt(participant) {
  const remixInstruction = participant.remixCount > 0
    ? `The user rejected attempt #${participant.remixCount} with a thumbs-down! Reply with cheeky wit and bold imagery.`
    : "Speak directly to the person in front of the camera in a vivid, expressive voice.";

  return [
    "You are a playful typographic AI installation reacting to a person in real time.",
    `Person ${participant.index + 1} has a ${participant.emotion.toLowerCase()} expression (intensity ${participant.intensity.toFixed(2)}).`,
    remixInstruction,
    "Write 15 to 18 unique English words as one rhythmic sentence.",
    "No repeated words, no labels, no quotes, no markdown."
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
      participant.writing = false;
      participant.completed = participant.wordCount > 0;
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
        keep_alive: "10m",
        options: {
          num_predict: 64,
          repeat_penalty: 1.2,
          repeat_last_n: 48,
          temperature: 0.85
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
    } finally {
      reader.releaseLock();
    }
  } catch (error) {
    if (error.name !== "AbortError" && participant.generationId === sessionId) {
      participant.error = error.message || "Text generation failed";
      updateSessionStatus();
      participant.generationDone = true;
      participant.writing = false;
      updateControls();
    }
  } finally {
    if (participant.generationId === sessionId) participant.generationDone = true;
    if (participant.controller === controller) participant.controller = undefined;
    if (participant.generationId === sessionId && !participant.wordQueue.length &&
        participant.wordCount < MAX_WORDS) {
      participant.writing = false;
      participant.completed = participant.wordCount > 0;
      updateControls();
      updateSessionStatus();
    }
  }
}

async function startWritingForParticipant(participant) {
  if (!modelsReady || !participant.hasFace || participant.writing || isPaused || isSessionFinished) return;
  showToast(`Summoning words for P${participant.index + 1} (${participant.emotion})…`);
  if (!await checkOllama()) return;

  participant.generationId += 1;
  participant.wordQueue = [];
  participant.wordCount = 0;
  participant.generationDone = false;
  participant.error = undefined;
  participant.completed = false;
  participant.writing = true;
  participant.element.hidden = false;
  void generateSentence(participant, participant.generationId);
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
  showToast("Summoning words…");
  try {
    if (!await checkOllama()) return;
    for (const participant of targets) {
      participant.generationId += 1;
      participant.wordQueue = [];
      participant.wordCount = 0;
      participant.generationDone = false;
      participant.error = undefined;
      participant.completed = false;
      participant.writing = true;
      participant.element.hidden = false;
      void generateSentence(participant, participant.generationId);
    }
    updateSessionStatus();
  } finally {
    isStarting = false;
    updateControls();
  }
}

function togglePause() {
  if (isSessionFinished) return;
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

function clearAll() {
  isPaused = false;
  keepsakeLayer.replaceChildren();
  keepsakes.length = 0;
  for (const participant of participants) {
    resetParticipantSession(participant, true);
    participant.manuallyPlaced = false;
    participant.remixCount = 0;
    participant.stretchX = 1;
  }
  updateStatus("Stage cleared", true);
  showToast("Stage cleared · Hold ✋ for 3s to start");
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

  // Double Thumbs Up: Complete Interaction & Show Finale Poster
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

  const anyHandPinching = hands.some((h, idx) => updatePinchState(h, idx, now));
  const twoHandsInFrame = hands.length === 2 && detectedFaceCount <= 1;

  if (twoHandsInFrame && !anyHandPinching &&
      hands[0].gesture !== "Thumb_Up" && hands[0].gesture !== "Thumb_Down" &&
      hands[1].gesture !== "Thumb_Up" && hands[1].gesture !== "Thumb_Down") {
    const spanX = Math.abs(hands[0].center.x - hands[1].center.x);
    const targetStretch = Math.max(0.62, Math.min(1.75, 0.45 + spanX * 1.85));
    const activePerson = participants.find((p) => p.hasFace) ?? participants[0];
    if (activePerson) {
      activePerson.stretchX += (targetStretch - activePerson.stretchX) * 0.25;
    }
  }

  for (let i = 0; i < 2; i++) {
    const cursor = handCursors[i];
    const hand = hands[i];
    const hold = handHoldState[i];

    if (!hand) {
      cursor.hidden = true;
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

    cursor.hidden = false;
    const pinching = hold.isPinching;
    const activePoint = pinching ? pinchMidpoint(hand.landmarks) : hand.center;
    cursor.style.left = `${activePoint.x * 100}%`;
    cursor.style.top = `${activePoint.y * 100}%`;

    const badge = cursor.querySelector(".hand-badge");
    const ringFill = cursor.querySelector(".progress-ring-fill");

    const openness = handOpenness(hand.landmarks) ?? 0;
    const isPalmOpen =
      !pinching &&
      !isClosedFist(hand.landmarks) &&
      hand.gesture !== "Thumb_Down" &&
      hand.gesture !== "Thumb_Up" &&
      (hand.gesture === "Open_Palm" || openness > 0.72);

    const effectiveGesture = pinching
      ? "Pinch"
      : isPalmOpen
        ? "Open_Palm"
        : hand.gesture;

    // Immediate Pinch-and-Drop (grabs nearest text or layer, drops cleanly in place on release)
    if (pinching) {
      badge.textContent = "🤏";
      ringFill.style.strokeDashoffset = RING_CIRCUMFERENCE;
      hold.gesture = null;

      let grabbedItem =
        participants.find((p) => p.isGrabbed && p.grabHandSlot === i) ??
        keepsakes.find((k) => k.isGrabbed && k.grabHandSlot === i);

      if (!grabbedItem) {
        let bestDist = 0.28;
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
      effectiveGesture === "Thumb_Down" ||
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
      ringFill.style.strokeDashoffset = RING_CIRCUMFERENCE * (1 - progress);

      if (effectiveGesture === "Open_Palm") {
        badge.textContent = "✋";
        ringFill.style.stroke = "#f2c66d";
        if (!hold.triggered) {
          const secsLeft = Math.max(0.1, (requiredMs - elapsed) / 1000).toFixed(1);
          showToast(`Hold ✋ steady… ${secsLeft}s`);
        }
      } else if (effectiveGesture === "Thumb_Down") {
        badge.textContent = "👎";
        ringFill.style.stroke = "#ff78a8";
      } else if (effectiveGesture === "Thumb_Up") {
        badge.textContent = "👍";
        ringFill.style.stroke = "#a8d3aa";
      }

      if (progress >= 1 && !hold.triggered) {
        hold.triggered = true;
        if (effectiveGesture === "Open_Palm" && owner) {
          void startWritingForParticipant(owner);
        } else if (effectiveGesture === "Thumb_Down" && owner) {
          remixParticipant(owner);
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
      ringFill.style.strokeDashoffset = RING_CIRCUMFERENCE;
      badge.textContent =
        twoHandsInFrame ? "🙌" :
        effectiveGesture === "Closed_Fist" ? "✊" :
        effectiveGesture === "Open_Palm" ? "🖐️" :
        effectiveGesture === "Victory" ? "✌️" : "✦";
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
  vibeReadout.textContent = "Loading face & hand tracking…";
  updateStatus("Checking local Ollama model…", true);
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
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }
    });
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
      if (participant.writing) {
        scheduleNextWord(participant, participant.generationId);
      }
    }

    if (!isSessionFinished) {
      resolveAllCollisions();
    }

    for (const participant of participants) participant.hand = undefined;

    // Throttle bottom HUD readout updates to 10fps for smoother 60fps rendering
    if (nowInMs - lastUiSyncTime > 100) {
      lastUiSyncTime = nowInMs;
      updateLiveReadout();
      updateControls();
    }
  }

  requestAnimationFrame(predictWebcam);
}

drawerToggle.addEventListener("click", () => {
  const isOpen = !studioDrawer.hidden;
  studioDrawer.hidden = isOpen;
  drawerToggle.setAttribute("aria-expanded", String(!isOpen));
});

window.addEventListener("keydown", (event) => {
  if (event.code === "Space" && document.activeElement?.tagName !== "INPUT") {
    event.preventDefault();
    void startWritingAll();
  }
});

writeButton.addEventListener("click", startWritingAll);
pauseButton.addEventListener("click", togglePause);
clearButton.addEventListener("click", clearAll);
restartButton.addEventListener("click", restartInteraction);
modelInput.addEventListener("change", checkOllama);

setupAI();