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

const typefaceStacks = {
  "Fraunces": "'Fraunces Variable', serif",
  "Recursive": "'Recursive Variable', sans-serif",
  "Roboto Flex": "'Roboto Flex Variable', sans-serif",
  "Bodoni Moda": "'Bodoni Moda Variable', serif",
  "IM Fell English": "'IM Fell English', serif",
  "Space Grotesk": "'Space Grotesk Variable', sans-serif"
};

function initInstallation() {
  const stage = document.getElementById("stage");
  const video = document.getElementById("webcam");
  const skeletonCanvas = document.getElementById("hand-skeleton-canvas");
  const skeletonCtx = skeletonCanvas ? skeletonCanvas.getContext("2d") : null;
  const vibeReadout = document.getElementById("vibe-readout");
  const ludicToast = document.getElementById("ludic-toast");
  const llmStatus = document.getElementById("llm-status");
  const modelInput = document.getElementById("model-name");
  const writeButton = document.getElementById("write-button");
  const openingOverlay = document.getElementById("opening-overlay");
  const openingStartButton = document.getElementById("opening-start-button");
  const openingStatus = document.getElementById("opening-status");
  const pauseButton = document.getElementById("pause-button");
  const clearButton = document.getElementById("clear-button");
  const restartButton = document.getElementById("restart-button");
  const finaleOverlay = document.getElementById("finale-overlay");
  const poemQrCanvas = document.getElementById("poem-qr-canvas");
  const keepsakePreviewCanvas = document.getElementById("keepsake-preview-canvas");
  const qrStatus = document.getElementById("qr-status");
  const typeReasoning = document.getElementById("type-reasoning");
  const drawerToggle = document.getElementById("drawer-toggle");
  const studioDrawer = document.getElementById("studio-drawer");
  const infographicToggle = document.getElementById("infographic-toggle");
  const typeInfographic = document.getElementById("type-infographic");
  const infographicSpecimen = document.getElementById("infographic-specimen");
  const infoFamilyEl = document.getElementById("info-family");
  const infoDriverEl = document.getElementById("info-driver");
  const infographicAxesEl = document.getElementById("infographic-axes");
  const keepsakeLayer = document.getElementById("keepsake-layer");
  const handCursors = [
    document.getElementById("hand-cursor-0"),
    document.getElementById("hand-cursor-1")
  ];

  // Deliberate, unhurried one-word-at-a-time pacing (2.5s to 3.2s per word)
  const WORD_INTERVAL_MIN_MS = 2500;
  const WORD_INTERVAL_MAX_MS = 3200;
  const SECOND_HALF_INTERVAL_MIN_MS = 650;
  const SECOND_HALF_INTERVAL_MAX_MS = 900;
  const POEM_LINE_HEIGHT = 128;
  const FACE_TRACKING_INTERVAL_MS = 1000 / 12;
  const CUE_HISTORY_LIMIT = 12;

  const TYPE_FAMILY_POOL = [
    "Fraunces",
    "Recursive",
    "Roboto Flex",
    "Bodoni Moda",
    "IM Fell English",
    "Space Grotesk"
  ];

  const EMOTION_FAMILY_POOLS = {
    HAPPY: ["Fraunces", "Bodoni Moda", "Space Grotesk"],
    VERY_HAPPY: ["Fraunces", "Space Grotesk", "Roboto Flex"],
    CURIOSITY: ["Recursive", "Space Grotesk", "Fraunces"],
    SURPRISED: ["Space Grotesk", "Fraunces", "Roboto Flex"],
    ANGER: ["Space Grotesk", "Recursive", "Roboto Flex"],
    DISGUST: ["Recursive", "Space Grotesk", "IM Fell English"],
    FEAR: ["IM Fell English", "Bodoni Moda", "Fraunces"],
    SAD: ["Bodoni Moda", "IM Fell English", "Fraunces"],
    CONFUSED: ["Recursive", "IM Fell English", "Fraunces"],
    FOCUS: ["Recursive", "Space Grotesk", "Roboto Flex"],
    NEUTRAL: ["Roboto Flex", "Bodoni Moda", "Space Grotesk"]
  };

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
    fontSize: [24, 58],
    scaleX: [0.72, 1.32],
    scaleY: [0.8, 1.35],
    skew: [-16, 16],
    rotation: [-8, 8],
    stroke: [0, 5]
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
    fontSize: 34,
    scaleX: 0.6,
    scaleY: 0.55,
    skew: 32,
    rotation: 16,
    stroke: 5
  };

  const INFOGRAPHIC_AXIS_SPECS = [
    { key: "weight", label: "WGHT", min: 100, max: 1000, format: (v) => `${Math.round(v)}` },
    { key: "width", label: "WDTH", min: 25, max: 151, format: (v) => `${Math.round(v)}%` },
    { key: "slant", label: "SLNT", min: -15, max: 0, format: (v) => `${v.toFixed(1)}°` },
    { key: "opsz", label: "OPSZ", min: 8, max: 144, format: (v) => `${Math.round(v)}` },
    { key: "soft", label: "SOFT", min: 0, max: 100, format: (v) => `${Math.round(v)}` },
    { key: "wonk", label: "WONK", min: 0, max: 1, format: (v) => v.toFixed(2) },
    { key: "casual", label: "CASL", min: 0, max: 1, format: (v) => v.toFixed(2) },
    { key: "mono", label: "MONO", min: 0, max: 1, format: (v) => v.toFixed(2) },
    { key: "grade", label: "GRAD", min: -200, max: 150, format: (v) => `${Math.round(v)}` },
    { key: "tracking", label: "TRACK", min: -0.08, max: 0.35, format: (v) => `${v.toFixed(2)}em` },
    { key: "fontSize", label: "SIZE", min: 24, max: 58, format: (v) => `${Math.round(v)}px` },
    { key: "scaleX", label: "SCL·X", min: 0.72, max: 1.32, format: (v) => `${v.toFixed(2)}×` },
    { key: "scaleY", label: "SCL·Y", min: 0.8, max: 1.35, format: (v) => `${v.toFixed(2)}×` },
    { key: "skew", label: "SKEW", min: -16, max: 16, format: (v) => `${v.toFixed(1)}°` },
    { key: "rotation", label: "TILT", min: -8, max: 8, format: (v) => `${v.toFixed(1)}°` },
    { key: "stroke", label: "STRK", min: 0, max: 5, format: (v) => `${v.toFixed(1)}px` }
  ];

  const JUDGE_HOLD_MS = 1200;
  const FLICKER_GRACE_MS = 350;

  const PINCH_GRAB_THRESHOLD = 0.048;
  const PINCH_RELEASE_THRESHOLD = 0.074;
  const PINCH_COOLDOWN_MS = 300;
  const RING_CIRCUMFERENCE = 2 * Math.PI * 26;

  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]
  ];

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

  function poemTopMargin() {
    return Math.round(window.innerHeight * 0.2);
  }

  function makeInitialLineCursor() {
    const leftMargin = Math.max(52, Math.round(window.innerWidth * 0.07));
    const topMargin = poemTopMargin();
    return {
      x: leftMargin,
      y: topMargin,
      lineHeight: POEM_LINE_HEIGHT
    };
  }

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
      placedBoxes: [],
      lineCursor: makeInitialLineCursor(),
      poemWords: [],
      poemWordCount: 0,
      openingWordCount: 0,
      openingText: "",
      fallbackContinuation: "",
      secondHalfStarted: false,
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
  let lastFaceTrackingAt = 0;
  let modelsReady = false;
  let isPaused = false;
  let isStarting = false;
  let isSessionFinished = false;
  let selectedModel;
  let ollamaReady = false;
  let lastCollisionTime = 0;
  let finaleRenderToken = 0;

  const infographicCells = new Map();
  let lastInfographicState = null;

  function initInfographic() {
    if (!infographicAxesEl) return;
    infographicAxesEl.replaceChildren();
    for (const spec of INFOGRAPHIC_AXIS_SPECS) {
      const cell = document.createElement("div");
      cell.className = "axis-cell";
      cell.dataset.axis = spec.key;

      const header = document.createElement("div");
      header.className = "axis-cell-top";

      const label = document.createElement("span");
      label.className = "axis-label";
      label.textContent = spec.label;

      const val = document.createElement("span");
      val.className = "axis-val";
      val.textContent = "—";

      header.append(label, val);

      const track = document.createElement("div");
      track.className = "axis-track";

      const fill = document.createElement("div");
      fill.className = "axis-fill";
      track.appendChild(fill);

      cell.append(header, track);
      infographicAxesEl.appendChild(cell);
      infographicCells.set(spec.key, { cell, val, fill, spec });
    }
  }

  function updateInfographic(participant) {
    if (!infographicAxesEl || !participant) return;

    const baseState = participant.wordGrab?.item?.typeState
      ?? participant.wordItems[participant.wordItems.length - 1]?.typeState
      ?? participant.currentTypeState
      ?? makeNeutralTypeState();

    const targetEl = participant.wordGrab?.item?.element
      ?? participant.wordItems[participant.wordItems.length - 1]?.element
      ?? null;

    const state = liveTypeState(baseState, participant, targetEl);
    const family = state.family || "Roboto Flex";

    if (infoFamilyEl && infoFamilyEl.textContent !== family) {
      infoFamilyEl.textContent = family;
      infoFamilyEl.classList.remove("is-changed");
      void infoFamilyEl.offsetWidth;
      infoFamilyEl.classList.add("is-changed");
    }

    if (infoDriverEl) {
      const drivers = [];
      if (participant.hasFace) drivers.push(`${emotionName(participant.emotion)} (${Math.round(participant.intensity * 100)}%)`);
      if (participant.wordGrab) drivers.push("Pinch Drag Velocity");
      else if (participant.twoHandActive) drivers.push("Two-Hand Span");
      else if (participant.hasHand) drivers.push(`Hand Open ${Math.round(participant.smoothedHandOpenness * 100)}%`);
      infoDriverEl.textContent = drivers.length ? drivers.join(" · ") : "Step into frame";
    }

    if (infographicSpecimen) {
      infographicSpecimen.style.fontFamily = typefaceStacks[family] || typefaceStacks["Roboto Flex"];
      infographicSpecimen.style.fontWeight = String(Math.round(state.weight));
      infographicSpecimen.style.fontStyle = state.slant < -2 ? "italic" : "normal";
      infographicSpecimen.style.fontStretch = `${state.width}%`;
      infographicSpecimen.style.letterSpacing = `${state.tracking}em`;
      infographicSpecimen.style.webkitTextStroke = `${Math.min(2.5, state.stroke * 0.45)}px #ffffff`;
      infographicSpecimen.style.fontVariationSettings = fontVariationString(state);
      infographicSpecimen.style.transform = `skewX(${clamp(state.skew * 0.4, -12, 12)}deg) rotate(${clamp(state.rotation * 0.5, -8, 8)}deg) scale(${clamp(state.scaleX, 0.75, 1.25)}, ${clamp(state.scaleY, 0.8, 1.2)})`;
    }

    for (const [key, entry] of infographicCells.entries()) {
      const raw = state[key];
      if (!Number.isFinite(raw)) continue;
      const pct = clamp(((raw - entry.spec.min) / (entry.spec.max - entry.spec.min)) * 100, 0, 100);
      entry.fill.style.width = `${pct.toFixed(1)}%`;
      entry.val.textContent = entry.spec.format(raw);

      const prev = lastInfographicState?.[key];
      const changed = prev !== undefined && Math.abs(raw - prev) > (entry.spec.max - entry.spec.min) * 0.015;
      entry.cell.classList.toggle("is-active", changed);
    }

    lastInfographicState = { ...state };
  }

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
      const emo = emotionName(participant.emotion);
      label.textContent = `P${participant.index + 1} · ${emo}${family ? ` · ${family}` : ""}`;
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
      x: Math.max(0.18, Math.min(0.82, participant.pos.x)),
      y: Math.max(0.2, Math.min(0.8, participant.pos.y))
    };

    const label = clone.querySelector(".participant-label");
    if (label) label.textContent = `STUDY · P${participant.index + 1} (${emotionName(participant.emotion)})`;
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
      scale: 0.72,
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

  function collectPoemEntriesForPreview() {
    const entries = [];
    for (const k of keepsakes) {
      for (const item of k.wordItems ?? []) {
        const text = item?.element?.textContent?.trim();
        if (!text) continue;
        entries.push({
          w: text,
          f: item.typeState?.family || "Roboto Flex",
          wt: Math.round(item.typeState?.weight || 450),
          sl: Math.round(item.typeState?.slant || 0),
          sz: Math.round(item.typeState?.fontSize || 38)
        });
      }
    }
    for (const p of participants) {
      for (const item of p.wordItems ?? []) {
        const text = item?.element?.textContent?.trim();
        if (!text) continue;
        entries.push({
          w: text,
          f: item.typeState?.family || "Roboto Flex",
          wt: Math.round(item.typeState?.weight || 450),
          sl: Math.round(item.typeState?.slant || 0),
          sz: Math.round(item.typeState?.fontSize || 38)
        });
      }
    }
    return entries;
  }

  function collectPoemText() {
    const textFromItems = (items) => (items ?? [])
      .map((item) => item?.element?.textContent?.trim())
      .filter(Boolean)
      .join(" ");
    const savedPoems = keepsakes.map((keepsake) => textFromItems(keepsake.wordItems));
    const activePoems = participants.map((participant) => textFromItems(participant.wordItems));
    return [...savedPoems, ...activePoems].filter(Boolean).join("\n\n").trim();
  }

  function clearCanvasBuffer(canvas) {
    if (!canvas) return;
    const context = canvas.getContext("2d");
    context?.clearRect(0, 0, canvas.width, canvas.height);
    canvas.width = 0;
    canvas.height = 0;
    canvas.hidden = true;
  }

  function clearFinaleCanvasBuffers() {
    finaleRenderToken += 1;
    clearCanvasBuffer(poemQrCanvas);
    clearCanvasBuffer(keepsakePreviewCanvas);
    clearCanvasBuffer(skeletonCanvas);
    if (qrStatus) qrStatus.textContent = "";
  }

  function drawKeepsakePreview(entries) {
    if (!keepsakePreviewCanvas) return;
    keepsakePreviewCanvas.hidden = true;
    if (!entries.length) return;

    const width = 1080;
    const height = 1620;
    keepsakePreviewCanvas.width = width;
    keepsakePreviewCanvas.height = height;
    const context = keepsakePreviewCanvas.getContext("2d");
    if (!context) throw new Error("Could not create the local keepsake preview canvas");

    const layoutWords = (scale) => {
      let cursorX = 92;
      let cursorY = 250;
      let rowHeight = 0;
      const placements = [];
      for (const item of entries) {
        const word = String(item.w || "");
        if (!word) continue;
        const family = typefaceStacks[item.f] || typefaceStacks["Roboto Flex"];
        const weight = Math.round(item.wt || 500);
        const italic = (item.sl || 0) < -2 ? "italic" : "normal";
        const size = Math.max(16, Math.round((item.sz || 38) * 1.25 * scale));
        const font = `${italic} ${weight} ${size}px ${family}`;
        context.font = font;
        const wordWidth = context.measureText(word).width;
        if (cursorX > 92 && cursorX + wordWidth > 988) {
          cursorX = 92;
          cursorY += rowHeight + 20;
          rowHeight = 0;
        }
        placements.push({ word, x: cursorX, y: cursorY, font });
        cursorX += wordWidth + Math.round(size * 0.28);
        rowHeight = Math.max(rowHeight, Math.round(size * 1.3));
      }
      return { placements, bottom: cursorY + rowHeight };
    };

    let scale = Math.min(1, Math.sqrt(120 / Math.max(120, entries.length)));
    let layout = layoutWords(scale);
    while (layout.bottom > 1460 && scale > 0.3) {
      scale *= 0.9;
      layout = layoutWords(scale);
    }

    const gradient = context.createLinearGradient(0, 0, width, height);
    gradient.addColorStop(0, "#1b142c");
    gradient.addColorStop(0.55, "#110d1b");
    gradient.addColorStop(1, "#090710");
    context.fillStyle = gradient;
    context.fillRect(0, 0, width, height);
    context.strokeStyle = "rgba(197, 180, 223, 0.42)";
    context.lineWidth = 3;
    context.strokeRect(48, 48, 984, 1524);
    context.fillStyle = "#c5b4df";
    context.font = "600 22px system-ui, sans-serif";
    context.fillText("STILLFORM  ·  SHAPED IN PRESENCE", 92, 122);

    for (const item of layout.placements) {
      context.font = item.font;
      context.fillStyle = "#ffffff";
      context.shadowColor = "rgba(0, 0, 0, 0.45)";
      context.shadowBlur = 12;
      context.fillText(item.word, item.x, item.y);
    }
    context.shadowBlur = 0;
    context.fillStyle = "rgba(245, 240, 232, 0.72)";
    context.font = "400 20px Georgia, serif";
    context.fillText(new Date().toLocaleDateString(undefined, {
      year: "numeric", month: "long", day: "numeric"
    }), 92, 1515);
    keepsakePreviewCanvas.hidden = false;
  }

  async function renderPoemQr(renderToken) {
    if (!poemQrCanvas || !qrStatus) return;
    const poemText = collectPoemText().replace(/\b(?:https?:\/\/|www\.)\S+/gi, "").trim();
    poemQrCanvas.hidden = true;
    qrStatus.textContent = "";
    if (!poemText) {
      qrStatus.textContent = "No poem was generated in this session.";
      return;
    }

    const date = new Date().toLocaleDateString(undefined, {
      year: "numeric", month: "long", day: "numeric"
    });
    const payload = `STILLFORM (${date})\n\n${poemText}`;
    try {
      await QRCode.toCanvas(poemQrCanvas, payload, {
        width: 220,
        margin: 2,
        errorCorrectionLevel: "L",
        color: { dark: "#10100f", light: "#ffffff" }
      });
      if (renderToken !== finaleRenderToken) {
        clearCanvasBuffer(poemQrCanvas);
        return;
      }
      poemQrCanvas.hidden = false;
      qrStatus.textContent = "Use your phone camera to scan offline—even in airplane mode—and read or copy your poem.";
    } catch (error) {
      if (renderToken !== finaleRenderToken) {
        clearCanvasBuffer(poemQrCanvas);
        return;
      }
      console.error("Could not create the poem QR code:", error);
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
    const renderToken = ++finaleRenderToken;
    try {
      drawKeepsakePreview(collectPoemEntriesForPreview());
    } catch (error) {
      console.error("Could not render the local keepsake preview:", error);
    }
    void renderPoemQr(renderToken);
    showToast("The poem is complete.");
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
    participant.refinementController?.abort();
    if (participant.timer) clearTimeout(participant.timer);
    participant.timer = undefined;
    participant.contentElement.replaceChildren();
    participant.wordCount = 0;
    participant.wordItems = [];
    participant.placedBoxes = [];
    participant.wordGrab = undefined;
    participant.poemWords = [];
    participant.currentTypeState = undefined;
    participant.refinementStep = 0;
    participant.openingWordCount = 0;
    participant.openingText = "";
    participant.fallbackContinuation = "";
    participant.secondHalfStarted = false;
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
    participant.lineCursor = makeInitialLineCursor();
    participant.poemStarted = false;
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
    const startDisabled = !modelsReady || !canStart || isPaused || isStarting || isSessionFinished;
    if (writeButton) writeButton.disabled = startDisabled;
    if (openingStartButton) openingStartButton.disabled = startDisabled;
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
      if (openingStatus && !isStarting) {
        openingStatus.textContent = modelsReady
          ? "Step into frame to begin."
          : "Preparing face and hand tracking…";
      }
      return;
    }

    vibeReadout.textContent = present.map((participant) =>
      `P${participant.index + 1}: ${emotionName(participant.emotion)} · ${participant.hasHand ? "Gesture active" : "Face tracked"}`
    ).join("  ·  ");
    if (openingStatus && !isStarting) {
      openingStatus.textContent = "Ready when you are.";
    }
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
      showToast("The poem is arriving one word at a time.");
      return;
    }

    const completed = participants.filter((participant) => participant.completed).length;
    const failed = participants.find((participant) => participant.error);
    if (failed) {
      updateStatus(`P${failed.index + 1}: ${failed.error}`);
      return;
    }
    if (completed) {
      updateStatus("Poem complete · pinch words to sculpt or 👍 to save", true);
      showToast("Poem complete · pinch words to sculpt or 👍 to save.");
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
      updateStatus("Ollama offline · using local poem & live type engine");
      console.warn("Ollama service unreachable:", error);
      return false;
    }
  }

  const FALLBACK_POEM_REPOSITORY = [
    {
      id: "offline-calm",
      title: "Window Weather",
      author: "Typomo",
      moodTags: ["calm", "sad"],
      text: "Rain rests on the window. A small room holds the hush until morning opens its blue hand."
    },
    {
      id: "offline-happy",
      title: "Puddle Crossing",
      author: "Typomo",
      moodTags: ["happy", "excited", "curious"],
      text: "A paper boat crosses the puddle. Each passing ripple carries the street a little further into spring."
    },
    {
      id: "offline-stressed",
      title: "One Stone",
      author: "Typomo",
      moodTags: ["stressed", "fear"],
      text: "The clock keeps speaking. I set one stone down, then another, and find the path beneath my feet."
    }
  ];

  let poemRepository = FALLBACK_POEM_REPOSITORY;

  async function loadPoemRepository() {
    try {
      const response = await fetch("/poems.json");
      if (!response.ok) throw new Error(`Poem library returned ${response.status}`);
      const poems = await response.json();
      if (!Array.isArray(poems) || !poems.length || poems.some((poem) =>
        !poem || typeof poem.id !== "string" || !poem.id.trim() ||
        typeof poem.title !== "string" || typeof poem.author !== "string" ||
        !Array.isArray(poem.moodTags) || !poem.moodTags.every((tag) => typeof tag === "string") ||
        typeof poem.text !== "string" || !poem.text.trim()
      )) {
        throw new Error("Poem library has an invalid format");
      }
      poemRepository = poems;
    } catch (error) {
      poemRepository = FALLBACK_POEM_REPOSITORY;
      console.warn("Could not load /poems.json; using the built-in poem library:", error);
    }
  }

  const poemRepositoryReady = loadPoemRepository();

  function poemWordsFrom(text) {
    return text.trim().split(/\s+/).filter(Boolean);
  }

  function fallbackPoemForParticipant(participant) {
    const poems = {
      HAPPY: {
        opening: ["Your laughter loosens rain from the awning.", "A red kite tugs the afternoon awake."],
        continuation: ["You follow its bright argument down the block,", "until every window catches a little gold."]
      },
      VERY_HAPPY: {
        opening: ["A paper lantern swings above the doorway.", "Your bright hello sends its shadow dancing."],
        continuation: ["By evening, the whole street is keeping time,", "with light moving gently from pane to pane."]
      },
      CURIOSITY: {
        opening: ["A brass key glints beside the garden gate.", "You turn it once; somewhere, water answers."],
        continuation: ["Following that small sound past the roses,", "you find the well reflecting a wider sky."]
      },
      SURPRISED: {
        opening: ["A window bursts open in the passing train.", "Fields rush in, green as an unexpected thought."],
        continuation: ["You keep that color after the doors close,", "a small country traveling under your ribs."]
      },
      ANGER: {
        opening: ["The kettle strikes its note against the morning.", "You set both hands flat upon the table."],
        continuation: ["Steam lifts; the hard bright sound grows distant,", "and leaves one clear breath for what comes next."]
      },
      DISGUST: {
        opening: ["You draw the curtain from the crowded street.", "A clean square of sunlight finds the floor."],
        continuation: ["There, the dust turns slowly into weather,", "and the room becomes your own again."]
      },
      FEAR: {
        opening: ["One porch light keeps watch through the rain.", "You count the steps from gate to doorway."],
        continuation: ["At the last, a warm hand turns the latch,", "and the storm stays only on the glass."]
      },
      SAD: {
        opening: ["At dusk, you set a cup beside the pane.", "Rain draws narrow roads down the glass."],
        continuation: ["Across the street, one window answers,", "and the dark becomes a place to rest."]
      },
      CONFUSED: {
        opening: ["Your map opens to a town without a name.", "The river bends where the ink runs thin."],
        continuation: ["You follow its silver line past the station,", "and find the road by walking it."]
      },
      FOCUS: {
        opening: ["A needle finds the seam beneath your thumb.", "The loose cloth gathers into a single line."],
        continuation: ["One measured stitch follows another,", "until the torn edge holds its shape."]
      },
      NEUTRAL: {
        opening: ["A blue button rests beside the window.", "Outside, the bus sighs against the curb."],
        continuation: ["You pocket the ordinary hour,", "and carry its small warmth down the block."]
      }
    };
    const poem = poems[participant.emotion] ?? poems.NEUTRAL;
    return {
      opening: poem.opening.join("\n"),
      continuation: poem.continuation.join("\n"),
      family: EMOTION_FAMILY_POOLS[participant.emotion]?.[0] ?? "Roboto Flex"
    };
  }

  function fallbackContinuationForParticipant(participant) {
    const continuations = {
      HAPPY: ["You carry its small brightness into evening,", "where every window gives it back in gold."],
      VERY_HAPPY: ["You carry that bright beginning down the street,", "until the whole dusk seems to answer."],
      CURIOSITY: ["You follow the image past the turning path,", "and find its question opening into sky."],
      SURPRISED: ["You keep that sudden color as you travel,", "a small wonder changing with the light."],
      ANGER: ["The hard note fades against the morning glass,", "leaving one clear breath for what comes next."],
      DISGUST: ["You leave the crowded noise beyond the doorway,", "and let the quieter room become your own."],
      FEAR: ["You carry that small light through the doorway,", "until the storm is only rain on glass."],
      SAD: ["The image follows softly into evening,", "and leaves a little room beside the ache."],
      CONFUSED: ["You follow its line beyond the crossing,", "and find the road by walking it."],
      FOCUS: ["You follow that careful line to its ending,", "and see the whole shape come clear."],
      NEUTRAL: ["The small scene travels with you,", "and opens into a road you can keep."]
    };
    return continuations[participant.emotion] ?? continuations.NEUTRAL;
  }

  const REFERENCE_CRAFT_NOTES = {
    "Pale Fire": "recursive or cosmic scale around a private human moment",
    "Wild Geese": "self-compassion and belonging in the living world",
    "Invictus": "quiet endurance under pressure",
    "Where the Mind Is Without Fear": "an expansive movement toward freedom",
    "The Old Stoic": "an inward search for independence",
    "Two-Headed Calf": "tender attention to a brief, vulnerable life",
    "Do Not Go Gentle into That Good Night": "love and resistance in the face of loss"
  };

  const POEM_STOP_WORDS = new Set([
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "do", "for", "from",
    "has", "have", "he", "her", "his", "i", "in", "into", "is", "it", "its", "me", "my",
    "of", "on", "or", "our", "she", "that", "the", "their", "them", "there", "they", "this",
    "to", "was", "we", "were", "what", "when", "where", "which", "who", "will", "with", "you",
    "your"
  ]);

  function poemContentTokens(text) {
    return (text.toLowerCase().match(/[a-z0-9']+/g) ?? [])
      .filter((token) => !POEM_STOP_WORDS.has(token));
  }

  function referencePhraseOverlap(lines) {
    const referencePhrases = new Set();
    for (const poem of poemRepository) {
      const tokens = poemContentTokens(poem.text);
      for (let index = 0; index <= tokens.length - 5; index++) {
        referencePhrases.add(tokens.slice(index, index + 5).join(" "));
      }
    }

    return lines.some((line) => {
      const tokens = poemContentTokens(line);
      for (let index = 0; index <= tokens.length - 5; index++) {
        if (referencePhrases.has(tokens.slice(index, index + 5).join(" "))) return true;
      }
      return false;
    });
  }

  function repeatsOpeningPhrasing(lines, opening) {
    const openingTokens = poemContentTokens(opening);
    const continuationTokens = poemContentTokens(lines.join(" "));
    const openingPhrases = new Set();
    for (let index = 0; index <= openingTokens.length - 4; index++) {
      openingPhrases.add(openingTokens.slice(index, index + 4).join(" "));
    }
    for (let index = 0; index <= continuationTokens.length - 4; index++) {
      if (openingPhrases.has(continuationTokens.slice(index, index + 4).join(" "))) return true;
    }

    const openingWords = new Set(openingTokens);
    const sharedWords = new Set(continuationTokens.filter((token) => openingWords.has(token)));
    return sharedWords.size >= 4 && sharedWords.size / Math.max(1, new Set(continuationTokens).size) >= 0.6;
  }

  function poemReferenceNotes() {
    return poemRepository.map(({ title, author, moodTags }) => ({
      title,
      author,
      moodTags,
      craftNote: REFERENCE_CRAFT_NOTES[title.replace(/\s+\(Baseline\)$/i, "")] ?? "a distinct emotional register"
    }));
  }

  function poemLinesFromResponse(rawResponse) {
    const text = rawResponse
      .replace(/^```(?:\w+)?\s*/i, "")
      .replace(/\s*```$/, "")
      .trim();
    let lines = text.split(/\r?\n/)
      .map((line) => line.replace(/^(?:[-*]\s+|\d+[.)]\s+)/, "").trim())
      .filter((line) => line && !/^(?:opening|continuation|poem|first half|second half)\s*:?\s*$/i.test(line));

    if (lines.length === 1) {
      const sentences = lines[0].split(/(?<=[.!?])\s+/).filter(Boolean);
      if (sentences.length > 1) {
        const midpoint = Math.ceil(sentences.length / 2);
        lines = [sentences.slice(0, midpoint).join(" "), sentences.slice(midpoint).join(" ")];
      } else {
        const words = lines[0].split(/\s+/);
        const midpoint = Math.ceil(words.length / 2);
        lines = [words.slice(0, midpoint).join(" "), words.slice(midpoint).join(" ")];
      }
    } else if (lines.length > 2) {
      const midpoint = Math.ceil(lines.length / 2);
      lines = [lines.slice(0, midpoint).join(" "), lines.slice(midpoint).join(" ")];
    }

    if (lines.length !== 2 || lines.some((line) => !line || line.length > 140)) {
      throw new Error("Poem half did not contain two concise lines");
    }
    return lines;
  }

  async function requestPoemHalf(participant, half, opening, signal) {
    const isOpening = half === "opening";
    const prompt = [
      isOpening
        ? "Write the opening two lines of an original poem for the person in front of the camera."
        : "Continue and complete the same poem by writing exactly two entirely new lines.",
      isOpening
        ? "Establish a vivid, concrete image or action and leave a clear thread for the continuation."
        : `Continue from the exact moment after this opening: ${JSON.stringify(opening)}.`,
      isOpening
        ? "The continuation must be able to develop this image and bring the poem to an earned resolution."
        : "Treat the opening as already printed. Do not repeat, summarize, or paraphrase its lines or actions. Advance the image with a new detail or consequence, then resolve or transform it in the final line.",
      "Use the reference works only for broad themes or structure. Do not imitate an author's voice, quote, paraphrase, or reuse distinctive wording or imagery.",
      "Use entirely fresh, concrete language. Return only two short poetic lines, separated by a newline; no title, labels, explanation, or markdown.",
      `Reference works and broad craft notes: ${JSON.stringify(poemReferenceNotes())}.`,
      `Locally tracked expression: ${emotionName(participant.emotion).toLowerCase()} (intensity ${participant.intensity.toFixed(2)}).`,
      `Rolling facial and hand cues: ${JSON.stringify(cueSummary(participant))}.`
    ].join(" ");

    for (let attempt = 0; attempt < (isOpening ? 1 : 2); attempt++) {
      const attemptPrompt = attempt === 0
        ? prompt
        : `${prompt} The previous attempt repeated the opening; write a genuinely new continuation that moves the scene forward without reusing its wording or events.`;
      const response = await fetch("/api/ollama/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal,
        body: JSON.stringify({
          model: selectedModel ?? modelInput.value.trim(),
          prompt: attemptPrompt,
          stream: false,
          keep_alive: "2m",
          options: { num_predict: isOpening ? 72 : 88, num_ctx: 1024, num_thread: 2, temperature: 0.72 }
        })
      });
      if (!response.ok) throw new Error(`Ollama returned ${response.status}`);
      const data = await response.json();
      if (typeof data.response !== "string") {
        throw new Error("Poem half response did not contain text");
      }

      const lines = poemLinesFromResponse(data.response);
      if (referencePhraseOverlap(lines)) {
        throw new Error("Poem half reused a phrase from a reference poem");
      }
      if (!isOpening && repeatsOpeningPhrasing(lines, opening)) {
        if (attempt === 0) continue;
        throw new Error("Poem continuation repeated phrasing from its opening");
      }
      return lines;
    }
    throw new Error("Poem continuation could not be separated from its opening");
  }

  function makeNeutralTypeState() {
    return {
      family: "Roboto Flex",
      weight: 420,
      width: 100,
      slant: 0,
      soft: 20,
      wonk: 0,
      casual: 0,
      mono: 0,
      grade: 0,
      opsz: 24,
      tracking: 0.01,
      fontSize: 36,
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
    participant.smoothedHandOpenness += (openness - participant.smoothedHandOpenness) * 0.14;
    const distance = hands.length === 2
      ? Math.hypot(hands[0].center.x - hands[1].center.x, hands[0].center.y - hands[1].center.y)
      : 0;
    const targetStretch = hands.length === 2 ? clamp((distance - 0.18) / 0.55, 0, 1) : 0.5;
    participant.twoHandActive = hands.length === 2;
    participant.twoHandStretch += (targetStretch - participant.twoHandStretch) * 0.22;
    const now = performance.now();
    if (participant.currentTypeState &&
        now - participant.lastHandStyleAt > 120 &&
        (participant.poemStarted || participant.wordCount > 0)) {
      participant.lastHandStyleAt = now;
      styleAllPoemWords(participant);
    }
    if (now - participant.lastCueSampleAt < 450) return;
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

  function makeTypeRefinementPrompt(participant) {
    const state = participant.currentTypeState;
    return [
      "Sculpt this poem's typography through bold incremental numeric deltas to its accumulated state.",
      "Make large, visible, contrasting changes across the 20 available typefaces so consecutive words feel alive.",
      `Current type state: ${JSON.stringify(state)}.`,
      `Detected expression: ${emotionName(participant.emotion).toLowerCase()} (intensity ${participant.intensity.toFixed(2)}).`,
      `Rolling average facial and hand cues: ${JSON.stringify(cueSummary(participant))}.`,
      `Step ${participant.refinementStep + 1} of ${Math.max(1, participant.poemWordCount)}.`,
      "Return signed numeric deltas for every required key, a fresh family choice from the pool, and one short poetic sentence explaining the typographic choice.",
      "Axis ranges: weight 100–1000, width 25–151, slant -15–0, soft 0–100, wonk/casual/mono 0–1, grade -200–150, optical size 8–144, tracking -0.08–0.35em, size 24–58px, scaleX 0.72–1.32, scaleY 0.8–1.35, skew -16–16deg, rotation -8–8deg, stroke 0–5px.",
      `Allowed families: ${TYPE_FAMILY_POOL.join(", ")}.`
    ].join(" ");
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

  function pickDiverseFamily(participant) {
    const pool = EMOTION_FAMILY_POOLS[participant.emotion] ?? TYPE_FAMILY_POOL;
    const currentFamily = participant.currentTypeState?.family;
    const step = participant.refinementStep + participant.wordCount;
    const combined = [...pool, ...TYPE_FAMILY_POOL];
    let candidate = combined[step % combined.length];
    if (candidate === currentFamily) {
      candidate = combined[(step + 1) % combined.length];
    }
    return candidate;
  }

  function fallbackTypeRefinement(participant) {
    const cues = cueSummary(participant);
    const step = participant.refinementStep;
    const direction = step % 2 === 0 ? 1 : -1;
    const exploratory = 0.72 + cues.curiosity * 0.28;
    const nextFamily = pickDiverseFamily(participant);
    return {
      deltas: {
        weight: direction * (240 + cues.tension * 280) * exploratory,
        width: (cues.curiosity >= 0.5 ? 1 : -1) * (34 + cues.curiosity * 32),
        slant: -(1.5 + cues.stillness * 6) * (step % 2 === 1 ? 1 : -0.5),
        soft: (cues.valence >= 0.5 ? 1 : -1) * (35 + cues.curiosity * 35),
        wonk: direction * 0.55,
        casual: (cues.valence >= 0.5 ? 1 : -1) * 0.65,
        mono: direction * 0.6,
        grade: direction * (80 + cues.tension * 100),
        opsz: (cues.handPresence > 0.4 ? 1 : -1) * 54,
        tracking: (cues.handOpenness >= 0.5 ? 1 : -1) * 0.14,
        fontSize: direction * (8 + cues.curiosity * 10),
        scaleX: direction * (0.14 + cues.handOpenness * 0.16),
        scaleY: -direction * (0.12 + cues.tension * 0.16),
        skew: direction * (5 + cues.curiosity * 8),
        rotation: direction * (2 + cues.handPresence * 3),
        stroke: cues.tension > 0.52 ? 2.2 : -1.0
      },
      family: nextFamily,
      reasoning: `${nextFamily} answers the ${emotionName(participant.emotion).toLowerCase()} shift, reshaping weight, proportion, and rhythm.`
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
        keep_alive: "2m",
        options: { num_predict: 160, num_ctx: 1024, num_thread: 2, temperature: 0.85 }
      })
    });
    if (!response.ok) throw new Error(`Ollama returned ${response.status}`);
    const data = await response.json();
    if (typeof data.response !== "string") throw new Error("Typography response did not contain text");
    const result = parseTypeRefinement(data.response);
    if (!result.family) result.family = pickDiverseFamily(participant);
    return result;
  }

  function liveTypeState(baseState, participant, element) {
    const state = { ...baseState };
    if (!participant) return state;

    const emo = participant.emotion;
    const inten = participant.intensity ?? 0;

    if (["HAPPY", "VERY_HAPPY"].includes(emo)) {
      state.weight = clamp(state.weight + 160 * inten, ...TYPE_STATE_RANGES.weight);
      state.soft = clamp(state.soft + 45 * inten, ...TYPE_STATE_RANGES.soft);
      state.casual = clamp(state.casual + 0.5 * inten, ...TYPE_STATE_RANGES.casual);
      state.wonk = clamp(state.wonk + 0.45 * inten, ...TYPE_STATE_RANGES.wonk);
      state.tracking = clamp(state.tracking + 0.05 * inten, ...TYPE_STATE_RANGES.tracking);
    } else if (["SURPRISED", "CURIOSITY"].includes(emo)) {
      state.width = clamp(state.width + 26 * inten, ...TYPE_STATE_RANGES.width);
      state.opsz = clamp(state.opsz + 48 * inten, ...TYPE_STATE_RANGES.opsz);
      state.scaleY = clamp(state.scaleY + 0.14 * inten, ...TYPE_STATE_RANGES.scaleY);
    } else if (["ANGER", "DISGUST"].includes(emo)) {
      state.weight = clamp(state.weight + 280 * inten, ...TYPE_STATE_RANGES.weight);
      state.grade = clamp(state.grade + 110 * inten, ...TYPE_STATE_RANGES.grade);
      state.stroke = clamp(state.stroke + 2.0 * inten, ...TYPE_STATE_RANGES.stroke);
      state.skew = clamp(state.skew - 8 * inten, ...TYPE_STATE_RANGES.skew);
    } else if (["SAD", "FEAR", "CONFUSED"].includes(emo)) {
      state.weight = clamp(state.weight - 140 * inten, ...TYPE_STATE_RANGES.weight);
      state.slant = clamp(state.slant - 9 * inten, ...TYPE_STATE_RANGES.slant);
      state.width = clamp(state.width - 18 * inten, ...TYPE_STATE_RANGES.width);
    } else if (emo === "FOCUS") {
      state.mono = clamp(state.mono + 0.65 * inten, ...TYPE_STATE_RANGES.mono);
      state.tracking = clamp(state.tracking + 0.04 * inten, ...TYPE_STATE_RANGES.tracking);
    }

    if (participant.cueHistory.length) {
      const cues = cueSummary(participant);
      state.weight = clamp(state.weight + (cues.tension - 0.5) * 140 + (cues.valence - 0.5) * 100, ...TYPE_STATE_RANGES.weight);
      state.width = clamp(state.width + (cues.curiosity - 0.5) * 22, ...TYPE_STATE_RANGES.width);
      state.tracking = clamp(state.tracking + (participant.smoothedHandOpenness - 0.5) * 0.09, ...TYPE_STATE_RANGES.tracking);
    }

    const isGrabbedWord = participant.wordGrab?.item?.element === element;
    if (participant.twoHandActive && (!participant.wordGrab || isGrabbedWord)) {
      const stretch = participant.twoHandStretch;
      state.width = 25 + stretch * 126;
      state.scaleX = 0.72 + stretch * 0.6;
      state.scaleY = 1.35 - stretch * 0.55;
      state.tracking = -0.06 + stretch * 0.32;
    }
    return state;
  }

  function fontVariationString(state) {
    switch (state.family) {
      case "Fraunces":
        return `"wght" ${state.weight}, "opsz" ${state.opsz}, "SOFT" ${state.soft}, "WONK" ${state.wonk}`;
      case "Recursive":
        return `"MONO" ${state.mono}, "CASL" ${state.casual}, "wght" ${state.weight}, "slnt" ${state.slant}`;
      case "Roboto Flex":
        return `"wght" ${state.weight}, "wdth" ${state.width}, "slnt" ${state.slant}, "GRAD" ${state.grade}, "opsz" ${state.opsz}`;
      case "Bodoni Moda":
        return `"wght" ${state.weight}, "opsz" ${state.opsz}`;
      case "Archivo":
        return `"wght" ${state.weight}, "wdth" ${clamp(state.width, 62, 125)}`;
      case "Climate Crisis":
        return `"YEAR" ${Math.round(1979 + ((state.weight - 100) / 900) * 71)}`;
      case "Kablammo":
        return `"MORF" ${Math.round(state.soft * 0.6)}`;
      case "Space Grotesk":
      case "Syne":
      case "Playfair Display":
      case "Cinzel":
      case "JetBrains Mono":
      case "IBM Plex Mono":
      case "Cormorant Garamond":
        return `"wght" ${state.weight}`;
      default:
        return "normal";
    }
  }

  function applyTypeStateToWord(element, baseState, participant) {
    if (!baseState) return;
    const state = liveTypeState(baseState, participant, element);
    const family = typefaceStacks[element.dataset.fixedFontFamily || state.family] || typefaceStacks["Roboto Flex"];
    const isEnergetic = ["HAPPY", "VERY_HAPPY", "SURPRISED"].includes(participant?.emotion);

    element.style.color = "#ffffff";
    element.style.fontFamily = family;
    element.style.fontStyle = state.slant < -3 ? "italic" : "normal";
    element.style.textTransform = isEnergetic && state.weight > 680 ? "uppercase" : "none";
    element.style.fontWeight = String(Math.round(state.weight));
    element.style.fontSize = `${state.fontSize}px`;
    element.style.fontStretch = `${state.width}%`;
    element.style.letterSpacing = `${state.tracking}em`;
    element.style.webkitTextStroke = `${state.stroke}px #ffffff`;
    element.style.textShadow = "0 3px 22px rgb(0 0 0 / 78%)";
    element.style.fontVariationSettings = fontVariationString(state);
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
    hybrid.scaleX = clamp(hybrid.scaleX * 1.08, ...TYPE_STATE_RANGES.scaleX);
    hybrid.scaleY = clamp(hybrid.scaleY * 1.05, ...TYPE_STATE_RANGES.scaleY);
    hybrid.stroke = clamp(hybrid.stroke + 0.6, ...TYPE_STATE_RANGES.stroke);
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

    if (typeReasoning) typeReasoning.textContent = `Two words fuse into ${hybrid.family}, carrying both voices at once.`;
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

    participant.refinementStep += 1;
    updateParticipantTypography(participant);
    if (typeReasoning) typeReasoning.textContent = refinement.reasoning;
  }

  function boxesIntersect(a, b, margin = 26) {
    return !(
      a.right + margin < b.left ||
      a.left - margin > b.right ||
      a.bottom + margin < b.top ||
      a.top - margin > b.bottom
    );
  }

  function findNonOverlappingSlot(participant, reservedWidth, reservedHeight, isOpeningHalf = false) {
    const leftMargin = Math.max(52, Math.round(window.innerWidth * 0.07));
    const rightLimit = window.innerWidth - leftMargin;
    const topMargin = poemTopMargin();
    const bottomLimit = window.innerHeight - (isOpeningHalf ? 0 : 110);
    const wordGap = 36;

    const cursor = participant.lineCursor;
    let candidateX = cursor.x;
    let candidateY = cursor.y;
    const currentLineHeight = POEM_LINE_HEIGHT;

    for (let attempt = 0; attempt < 160; attempt++) {
      if (candidateX > leftMargin && candidateX + reservedWidth > rightLimit) {
        candidateX = leftMargin;
        candidateY += currentLineHeight;
      }

      const candidateBox = {
        left: candidateX,
        top: candidateY,
        right: candidateX + reservedWidth,
        bottom: candidateY + reservedHeight
      };

      const collides = participant.placedBoxes.some((box) => boxesIntersect(candidateBox, box, 24));
      if (!collides && candidateY + reservedHeight <= bottomLimit) {
        participant.placedBoxes.push(candidateBox);
        cursor.x = candidateX + reservedWidth + wordGap;
        cursor.y = candidateY;
        cursor.lineHeight = currentLineHeight;
        return { x: candidateX, y: candidateY };
      }

      if (collides) {
        candidateX += 48;
      } else {
        // Screen filled vertically: shrink step gently and scan from top for any empty pocket
        candidateY = topMargin;
        candidateX += 32;
      }
    }

    // Fallback: place cleanly below the lowest placed box
    const lowestBottom = participant.placedBoxes.reduce((maxB, b) => Math.max(maxB, b.bottom), topMargin);
    const fallbackBox = {
      left: leftMargin,
      top: lowestBottom + 24,
      right: leftMargin + reservedWidth,
      bottom: lowestBottom + 24 + reservedHeight
    };
    participant.placedBoxes.push(fallbackBox);
    cursor.x = leftMargin + reservedWidth + wordGap;
    cursor.y = fallbackBox.top;
    return { x: fallbackBox.left, y: fallbackBox.top };
  }

  function revealPoemWord(participant, index, isOpeningHalf = false) {
    const element = document.createElement("span");
    element.className = `typed-word${isOpeningHalf ? " is-opening-half" : ""}`;
    element.textContent = participant.poemWords[index];
    element.setAttribute("aria-label", participant.poemWords[index]);
    element.dataset.dragX = "0";
    element.dataset.dragY = "0";
    element.dataset.wordId = `word-${++nextWordId}`;
    element.dataset.baseRotation = index === 0 ? "0" : (Math.random() * 3 - 1.5).toFixed(2);

    const typeState = { ...participant.currentTypeState };
    if (index > 0) {
      typeState.family = pickDiverseFamily(participant);
      typeState.weight = clamp(typeState.weight + (Math.random() - 0.5) * 160, ...TYPE_STATE_RANGES.weight);
      typeState.width = clamp(typeState.width + (Math.random() - 0.5) * 20, ...TYPE_STATE_RANGES.width);
      typeState.fontSize = clamp(typeState.fontSize + (Math.random() - 0.5) * 8, ...TYPE_STATE_RANGES.fontSize);
      typeState.scaleX = clamp(typeState.scaleX + (Math.random() - 0.5) * 0.14, ...TYPE_STATE_RANGES.scaleX);
      typeState.scaleY = clamp(typeState.scaleY + (Math.random() - 0.5) * 0.14, ...TYPE_STATE_RANGES.scaleY);
      typeState.rotation = clamp(typeState.rotation + (Math.random() - 0.5) * 4, ...TYPE_STATE_RANGES.rotation);
    }

    if (isOpeningHalf) {
      element.dataset.fixedFontFamily = typeState.family;
      element.style.lineHeight = `${POEM_LINE_HEIGHT}px`;
    }
    const item = { id: element.dataset.wordId, element, typeState };
    participant.wordItems[index] = item;
    stylePoemWord(item, participant);

    // Measure unscaled word off-screen, then reserve worst-case scaled box so words NEVER collide
    element.style.visibility = "hidden";
    element.style.left = "0px";
    element.style.top = "0px";
    participant.contentElement.appendChild(element);

    const rect = element.getBoundingClientRect();
    const rawWidth = Math.max(28, rect.width || element.textContent.length * 18);
    const rawHeight = Math.max(38, rect.height || typeState.fontSize * 1.25);

    const reservedWidth = isOpeningHalf
      ? Math.ceil(rawWidth)
      : Math.ceil(rawWidth * Math.max(1.22, typeState.scaleX + 0.12));
    const reservedHeight = isOpeningHalf
      ? Math.ceil(rawHeight)
      : Math.ceil(rawHeight * Math.max(1.22, typeState.scaleY + 0.12));

    const slot = findNonOverlappingSlot(participant, reservedWidth, reservedHeight, isOpeningHalf);
    element.style.left = `${Math.round(slot.x)}px`;
    element.style.top = `${Math.round(slot.y)}px`;
    element.style.visibility = "visible";

    participant.wordCount = index + 1;
    updateParticipantTypography(participant);
    updateInfographic(participant);
  }

  function scheduleNextWord(participant, sessionId, immediate = false) {
    if (participant.wordCount === participant.openingWordCount && !participant.secondHalfStarted) {
      participant.secondHalfStarted = true;
      const openingElement = participant.wordItems[0]?.element;
      const openingTop = openingElement?.offsetTop ?? participant.lineCursor.y;
      const scrollAmount = Math.min(POEM_LINE_HEIGHT, Math.max(0, openingTop - 16));
      participant.wordItems.slice(0, participant.openingWordCount).forEach((item, index) => {
        item.element.classList.add("is-scrolling-up");
        item.element.style.setProperty("--scroll-y", `${-scrollAmount}px`);
        const box = participant.placedBoxes[index];
        if (box) {
          box.top -= scrollAmount;
          box.bottom -= scrollAmount;
        }
      });
      participant.placedBoxes.splice(0, participant.openingWordCount);
      const openingLineCount = participant.openingText.split(/\r?\n/).length;
      participant.lineCursor.y = openingTop - scrollAmount + openingLineCount * POEM_LINE_HEIGHT;
      participant.lineCursor.x = Math.max(52, Math.round(window.innerWidth * 0.07));
      showToast("The poem turns; its second half is arriving.");
      void beginSecondHalf(participant, sessionId);
      return;
    }

    if (participant.wordCount >= participant.poemWordCount) {
      participant.writing = false;
      participant.completed = true;
      participant.timer = undefined;
      updateControls();
      updateSessionStatus();
      return;
    }

    const intervalMin = participant.secondHalfStarted
      ? SECOND_HALF_INTERVAL_MIN_MS
      : WORD_INTERVAL_MIN_MS;
    const intervalMax = participant.secondHalfStarted
      ? SECOND_HALF_INTERVAL_MAX_MS
      : WORD_INTERVAL_MAX_MS;
    const delay = immediate ? 0 : intervalMin + Math.random() * (intervalMax - intervalMin);
    participant.timer = setTimeout(async () => {
      if (participant.generationId !== sessionId || !participant.writing) return;
      if (isPaused) {
        scheduleNextWord(participant, sessionId);
        return;
      }
      void refineTypography(participant, sessionId);
      revealPoemWord(participant, participant.wordCount);
      scheduleNextWord(participant, sessionId);
    }, delay);
  }

  async function requestPoemHalfWithTimeout(participant, sessionId, half, opening = "") {
    const controller = new AbortController();
    participant.controller = controller;
    const timeout = setTimeout(() => controller.abort(), 20_000);
    try {
      return await requestPoemHalf(participant, half, opening, controller.signal);
    } finally {
      clearTimeout(timeout);
      if (participant.controller === controller) participant.controller = undefined;
      if (participant.generationId !== sessionId) controller.abort();
    }
  }

  async function beginPoem(participant, sessionId) {
    let openingLines;
    let fallbackPoem;
    let usedFallback = !ollamaReady;
    try {
      await poemRepositoryReady;
      if (participant.generationId !== sessionId) return;
      fallbackPoem = fallbackPoemForParticipant(participant);
      openingLines = ollamaReady
        ? await requestPoemHalfWithTimeout(participant, sessionId, "opening")
        : fallbackPoem.opening.split(/\r?\n/);
    } catch (error) {
      if (participant.generationId !== sessionId) return;
      usedFallback = true;
      if (ollamaReady) {
        console.error("Could not generate the poem opening; using an original offline poem:", error);
      }
      fallbackPoem = fallbackPoemForParticipant(participant);
      openingLines = fallbackPoem.opening.split(/\r?\n/);
      showToast("Local generation unavailable · using an original offline opening.");
    }
    if (participant.generationId !== sessionId) return;
    const openingText = openingLines.join("\n");
    participant.openingWordCount = 1;
    participant.openingText = openingText;
    participant.fallbackContinuation = usedFallback
      ? fallbackPoem.continuation
      : fallbackContinuationForParticipant(participant).join("\n");
    participant.poemWords = [openingText];
    participant.poemWordCount = 1;
    participant.currentTypeState.family = fallbackPoem.family;
    revealPoemWord(participant, 0, true);
    scheduleNextWord(participant, sessionId);
  }

  async function beginSecondHalf(participant, sessionId) {
    let continuationLines;
    try {
      continuationLines = ollamaReady
        ? await requestPoemHalfWithTimeout(
            participant,
            sessionId,
            "continuation",
            participant.openingText
          )
        : participant.fallbackContinuation.split(/\r?\n/);
    } catch (error) {
      if (participant.generationId !== sessionId) return;
      console.error("Could not generate the poem continuation; using an original fallback:", error);
      continuationLines = participant.fallbackContinuation.split(/\r?\n/);
      showToast("Local continuation unavailable · finishing the poem offline.");
    }

    if (participant.generationId !== sessionId) return;
    const continuationWords = poemWordsFrom(continuationLines.join(" "));
    if (!continuationWords.length) {
      continuationLines = fallbackContinuationForParticipant(participant);
    }
    const finalContinuationWords = poemWordsFrom(continuationLines.join(" "));
    if (!finalContinuationWords.length) {
      throw new Error("Poem continuation did not contain any words");
    }
    participant.poemWords.push(...finalContinuationWords);
    participant.poemWordCount = participant.poemWords.length;
    scheduleNextWord(participant, sessionId);
  }

  async function startWritingForParticipant(participant) {
    if (!modelsReady || !participant.hasFace || participant.poemStarted || isPaused || isSessionFinished) return;
    participant.generationId += 1;
    participant.wordCount = 0;
    participant.wordItems = [];
    participant.placedBoxes = [];
    participant.lineCursor = makeInitialLineCursor();
    participant.poemWords = [];
    participant.poemWordCount = 0;
    participant.openingWordCount = 0;
    participant.secondHalfStarted = false;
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
    if (openingOverlay) openingOverlay.hidden = true;
    showToast("Reading your expression and composing a complete poem.");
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
    isStarting = false;
    if (openingOverlay) openingOverlay.hidden = false;
    isPaused = false;
    clearFinaleCanvasBuffers();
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
      hands[1].gesture === "Thumb_Up" &&
      participants.some((participant) => participant.poemStarted);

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
              return x >= rect.left - 24 && x <= rect.right + 24 &&
                y >= rect.top - 24 && y <= rect.bottom + 24;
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
      const isHoldable = effectiveGesture === "Thumb_Up";

      if (isHoldable) {
        if (hold.gesture !== effectiveGesture) {
          hold.gesture = effectiveGesture;
          hold.startTime = now;
          hold.triggered = false;
        }
        hold.lastSeenTime = now;

        const elapsed = now - hold.startTime;
        const progress = Math.min(1, elapsed / JUDGE_HOLD_MS);
        if (ringFill) ringFill.style.strokeDashoffset = RING_CIRCUMFERENCE * (1 - progress);

        if (effectiveGesture === "Thumb_Up") {
          if (badge) badge.textContent = "";
          if (ringFill) ringFill.style.stroke = `hsl(${participantAccentHue(hand.participant, i)} 96% 74%)`;
        }

        if (progress >= 1 && !hold.triggered) {
          hold.triggered = true;
          if (owner) {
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
        if (badge) badge.textContent = "";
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
    updateStatus("Checking local Ollama model…", true);
    try {
      const vision = await FilesetResolver.forVisionTasks(
        "/mediapipe/wasm"
      );

      faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "/models/face_landmarker.task",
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
          modelAssetPath: "/models/gesture_recognizer.task",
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
      if (openingStatus) openingStatus.textContent = `Tracking setup failed: ${error.message}`;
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
      if (openingStatus) openingStatus.textContent = `Camera unavailable: ${error.message}`;
      console.error("Could not start the webcam:", error);
    }
  }

  function predictWebcam() {
    const nowInMs = performance.now();
    if (video.currentTime !== lastVideoTime &&
        nowInMs - lastFaceTrackingAt >= FACE_TRACKING_INTERVAL_MS) {
      lastVideoTime = video.currentTime;
      lastFaceTrackingAt = nowInMs;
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
          if (participant.wordCount > 0) {
            styleAllPoemWords(participant);
          }
        }
      }

      resolveWordMerges();
      resolveAllCollisions();
      updateInfographic(participants[0]);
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

  if (infographicToggle && typeInfographic) {
    infographicToggle.addEventListener("click", () => {
      const isOpen = !typeInfographic.hidden;
      typeInfographic.hidden = isOpen;
      infographicToggle.setAttribute("aria-expanded", String(!isOpen));
    });
  }

  window.addEventListener("keydown", (event) => {
    if (event.code === "Space" && document.activeElement?.tagName !== "INPUT") {
      event.preventDefault();
      void startWritingAll();
    }
  });

  if (openingStartButton) openingStartButton.addEventListener("click", startWritingAll);
  if (writeButton) writeButton.addEventListener("click", startWritingAll);
  if (pauseButton) pauseButton.addEventListener("click", togglePause);
  if (clearButton) clearButton.addEventListener("click", clearAll);
  if (restartButton) restartButton.addEventListener("click", restartInteraction);
  if (modelInput) {
    modelInput.addEventListener("change", async () => {
      ollamaReady = await checkOllama();
    });
  }

  initInfographic();
  setupAI();
}

initInstallation();