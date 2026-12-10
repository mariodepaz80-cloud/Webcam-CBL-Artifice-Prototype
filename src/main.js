import { FaceLandmarker, GestureRecognizer, FilesetResolver } from "@mediapipe/tasks-vision";
import QRCode from "qrcode";
import "@fontsource-variable/roboto-flex/standard.css";
import "@fontsource-variable/fraunces/standard.css";
import "@fontsource-variable/fraunces/standard-italic.css";
import "@fontsource-variable/recursive/standard.css";
import "@fontsource-variable/space-grotesk/index.css";
import "@fontsource-variable/bodoni-moda/standard.css";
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
  const cvFocusBox = document.getElementById("cv-focus-box");
  const cvFocusLabel = document.getElementById("cv-focus-label");
  const USE_LLM_TYPOGRAPHY = false;
  const AUTO_RETURN_MS = 0;
  const defaultModel = import.meta.env.VITE_OLLAMA_MODEL || "qwen3:3b";
  const openingOverlay = document.getElementById("opening-overlay");
  const openingStartButton = document.getElementById("opening-start-button");
  const openingStatus = document.getElementById("opening-status");
  const finaleOverlay = document.getElementById("finale-overlay");
  const finaleRestartButton = document.getElementById("finale-restart-button");
  const poemQrCanvas = document.getElementById("poem-qr");
  const qrStatus = document.getElementById("qr-status");
  const finaleFontNote = document.getElementById("finale-font-note");
  const keepsakeLayer = document.getElementById("keepsake-layer");
  const handCursors = [
    document.getElementById("hand-cursor-0"),
    document.getElementById("hand-cursor-1")
  ];

  // Deliberate, unhurried one-word-at-a-time pacing (2s to 3s per word)
  const WORD_INTERVAL_MIN_MS = 2000;
  const WORD_INTERVAL_MAX_MS = 3000;
  const SECOND_HALF_INTERVAL_MIN_MS = 2000;
  const SECOND_HALF_INTERVAL_MAX_MS = 3000;
  const HALF_PAUSE_MS = 1800;
  let headerHeight = 72;
  const MAX_POEM_LINE_HEIGHT = 128;
  const MAX_POEM_LINES = 8;
  const MAX_POEM_WORDS_PER_LINE = 12;
  const POEM_WORD_PADDING = 8;
  const FACE_TRACKING_INTERVAL_MS = 1000 / 12;
  const CUE_HISTORY_LIMIT = 12;
  const poemMeasureContext = document.createElement("canvas").getContext("2d");

  const DEFAULT_VIEWER_URL =
    "https://fabio-sideris.github.io/typomo-viewer/";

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
    FRUSTRATED: ["Space Grotesk", "Recursive", "Roboto Flex"],
    IRRITATED: ["Recursive", "Space Grotesk", "IM Fell English"],
    DISGUST: ["Recursive", "Space Grotesk", "IM Fell English"],
    FEAR: ["IM Fell English", "Bodoni Moda", "Fraunces"],
    SAD: ["Bodoni Moda", "IM Fell English", "Fraunces"],
    CONFUSED: ["Recursive", "IM Fell English", "Fraunces"],
    FOCUS: ["Recursive", "Space Grotesk", "Roboto Flex"],
    NEUTRAL: ["Roboto Flex", "Bodoni Moda", "Space Grotesk"]
  };

  const EMOTION_POEM_GUIDANCE = {
    HAPPY: "Keep the emotional weather bright, warm, playful, or buoyant. Avoid grief, loneliness, bleakness, and loss-centered imagery.",
    VERY_HAPPY: "Make the emotional weather exuberant, generous, and alive. Avoid mournful, bleak, or loss-centered imagery.",
    CURIOSITY: "Build wonder through questions, strange details, and discovery; do not turn the scene mournful or threatening.",
    SURPRISED: "Use astonishment, sudden change, and vivid revelation; do not make the dominant mood sorrowful or bleak.",
    ANGER: "Keep anger present as heat, friction, resistance, or a clear boundary; favor nonviolent agency over soothing, forgiveness, or forced cheer.",
    FRUSTRATED: "Keep the pressure of obstruction, delay, or a blocked intention audible; let the speaker find agency without turning the poem sad or instantly soothing it away.",
    IRRITATED: "Use restless edges, small repeated annoyances, or dry wit; avoid sinking into grief or resolving everything with forced calm.",
    DISGUST: "Center aversion, recoil, or the act of drawing a boundary; avoid making the poem celebratory or grief-centered.",
    FEAR: "Keep uncertainty and vigilance present, with grounded details and a small measure of agency; avoid a cheerful or triumphant tone.",
    SAD: "Use tenderness, absence, and quiet grief without forcing optimism or a sudden happy resolution.",
    CONFUSED: "Let uncertainty, contradiction, and disorientation shape the images; do not turn confusion into despair or easy certainty.",
    FOCUS: "Use deliberate, precise action and concentrated sensory detail; avoid unrelated grief or exuberance.",
    NEUTRAL: "Keep the emotional tone observant and open, allowing a subtle turn without imposing a strong opposite mood."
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

  const JUDGE_HOLD_MS = 1200;
  const FLICKER_GRACE_MS = 350;

  const PINCH_GRAB_THRESHOLD = 0.048;
  const PINCH_RELEASE_THRESHOLD = 0.074;
  const PINCH_COOLDOWN_MS = 300;
  const PINCH_CONFIRM_FRAMES = 3;
  const PINCH_RELEASE_FRAMES = 2;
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
      family: { type: "string", enum: ["", ...TYPE_FAMILY_POOL] }
    },
    required: ["deltas", "family"],
    additionalProperties: false
  };

  function poemTopMargin() {
    return Math.round(headerHeight + 8);
  }

  function poemLeftMargin() {
    const inset = getComputedStyle(document.documentElement).getPropertyValue("--frame-inset");
    const frameInset = parseFloat(inset) || 24;
    return Math.max(frameInset + 12, Math.round(window.innerWidth * 0.07));
  }

  function poemLayoutMetrics() {
    const height = window.innerHeight;
    const openingTop = poemTopMargin();
    const openingBottom = height * 0.5;
    const continuationBottom = height - (parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--frame-inset")) || 24);
    const lineHeight = Math.max(42, Math.floor((openingBottom - openingTop) / 4));
    const maxWordHeight = TYPE_STATE_RANGES.fontSize[1] * TYPE_STATE_RANGES.scaleY[1] * 1.15;
    return {
      lineHeight,
      fontScale: Math.max(0.001, (lineHeight - POEM_WORD_PADDING - 1) / maxWordHeight),
      openingTop,
      openingBottom,
      continuationTop: height * 0.5 + 4,
      continuationBottom
    };
  }

  function poemWordGap() {
    return Math.max(8, Math.min(36, Math.round(window.innerWidth * 0.035)));
  }

  function makeInitialLineCursor(lineHeight = poemLayoutMetrics().lineHeight) {
    const topMargin = poemTopMargin();
    return {
      x: poemLeftMargin(),
      y: topMargin,
      lineHeight
    };
  }

  function updateParticipantPoemLayout(participant) {
    const metrics = poemLayoutMetrics();
    participant.poemLineHeight = metrics.lineHeight;
    participant.poemFontScale = metrics.fontScale;
    participant.lineCursor = makeInitialLineCursor(metrics.lineHeight);
  }

  function updateHeaderHeight() {
    const logo = document.querySelector(".brand-logo img");
    const bottom = logo?.getBoundingClientRect().bottom ?? 72;
    headerHeight = Math.round(bottom + 16);
    document.documentElement.style.setProperty("--header-h", `${headerHeight}px`);
  }

  function reflowExistingWords() {
    for (const participant of participants) {
      if (!participant.wordCount) continue;
      updateParticipantPoemLayout(participant);
      styleAllPoemWords(participant);
    }
    syncCvFocusBoxPosition();
  }

  function poemLineFontScale(words, participant, isOpening, indent = 0) {
    if (!words.length) return 1;
    const state = participant.currentTypeState;
    const measureSize = Math.max(1, Math.round(
      Math.min(TYPE_STATE_RANGES.fontSize[1], state.fontSize + 12) *
      participant.poemFontScale
    ));
    const family = typefaceStacks[state.family] || typefaceStacks["Roboto Flex"];
    poemMeasureContext.font = `${Math.round(state.weight)} ${measureSize}px ${family}`;
    const textWidth = words.reduce((width, word) => {
      const measured = poemMeasureContext.measureText(word).width;
      const tracking = Math.max(0, state.tracking) * measureSize * word.length;
      return width + measured + tracking;
    }, 0);
    const leftMargin = poemLeftMargin();
    const indentWidth = indent * 28;
    const availableWidth = window.innerWidth - leftMargin * 2 - indentWidth;
    const wordGap = poemWordGap();
    const gapWidth = Math.max(0, words.length - 1) * wordGap;
    const safetyFactor = isOpening ? 1.25 : 1.45;
    const reservedWidth = textWidth * safetyFactor +
      words.length * POEM_WORD_PADDING + gapWidth;
    const widthScale = (availableWidth - gapWidth) /
      Math.max(1, reservedWidth - gapWidth);
    const maxScaleByHeight = participant.poemLineHeight /
      Math.max(1, measureSize * TYPE_STATE_RANGES.scaleY[1] * 1.15);
    return Math.max(0.001, Math.min(maxScaleByHeight * 1.08, widthScale));
  }

  function poemLineTextWidth(words, participant, lineScale) {
    if (!words.length) return 0;
    const state = participant.currentTypeState;
    const fontSize = state.fontSize * participant.poemFontScale * lineScale;
    const family = typefaceStacks[state.family] || typefaceStacks["Roboto Flex"];
    poemMeasureContext.font = `${Math.round(state.weight)} ${fontSize}px ${family}`;
    const textWidth = words.reduce((width, word) => {
      const measured = poemMeasureContext.measureText(word).width;
      const tracking = Math.max(0, state.tracking) * fontSize * word.length;
      return width + measured + tracking;
    }, 0);
    return textWidth;
  }

  function lineStartForWord(participant, index) {
    let lineStart = 0;
    for (const start of participant.poemLineScales.keys()) {
      if (start <= index && start > lineStart) lineStart = start;
    }
    return lineStart;
  }

  const participants = Array.from(document.querySelectorAll(".face-text")).map((element, index) => {
    const artworkContainer = element.querySelector(".font-artwork");
    const wordsContainer = element.querySelector(".sentence-words");
    const metrics = poemLayoutMetrics();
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
      wordCount: 0,
      poemEmotion: undefined,
      poemEmotionIntensity: 0,
      wordItems: [],
      pendingWord: undefined,
      placedBoxes: [],
      lineCursor: makeInitialLineCursor(metrics.lineHeight),
      poemLineHeight: metrics.lineHeight,
      poemFontScale: metrics.fontScale,
      poemWords: [],
      poemWordCount: 0,
      poemLineStarts: new Set(),
      poemLineScales: new Map(),
      poemLineIndents: new Map(),
      openingWordCount: 0,
      openingText: "",
      fallbackContinuation: "",
      continuationPromise: null,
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
      cvFocusTimer: undefined,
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
    { gesture: null, startTime: 0, lastSeenTime: 0, triggered: false, isPinching: false, pinchFrames: 0, releaseFrames: 0, lastReleaseTime: 0 },
    { gesture: null, startTime: 0, lastSeenTime: 0, triggered: false, isPinching: false, pinchFrames: 0, releaseFrames: 0, lastReleaseTime: 0 }
  ];

  let doubleThumbStartTime = 0;
  let doubleThumbLastSeenTime = 0;
  let doubleThumbTriggered = false;
  let doubleThumbLastCenters = [];
  let faceLandmarker;
  let gestureRecognizer;
  let lastVideoTime = -1;
  let lastFaceTrackingAt = 0;
  let lastGestureTrackingAt = 0;
  let modelsReady = false;
  let isStarting = false;
  let isSessionFinished = false;
  let selectedModel;
  let ollamaReady = false;
  let lastCollisionTime = 0;
  let lastCvSyncAt = 0;
  let cvFocusTarget = null;

  function emotionName(emotion) {
    return emotion.replaceAll("_", " ");
  }

  function clearCvFocusBox() {
    cvFocusTarget = null;
    if (cvFocusBox) cvFocusBox.hidden = true;
  }

  function cvFocusLabelText(participant, item) {
    const typeState = liveTypeState(item.typeState, participant, item.element);
    const family = item.element.dataset.fixedFontFamily || typeState.family;
    return `${emotionName(participant.emotion)} · ${family} · WEIGHT ${Math.round(typeState.weight)}`;
  }

  function updateCvFocusBox(participant, item, durationMs = 0) {
    if (!cvFocusBox || !cvFocusLabel || stage.classList.contains("is-finished")) return;
    if (participant?.cvFocusTimer) {
      clearTimeout(participant.cvFocusTimer);
      participant.cvFocusTimer = undefined;
    }

    if (!item?.element?.isConnected) {
      clearCvFocusBox();
      return;
    }

    cvFocusTarget = {
      participant,
      item,
      expiresAt: durationMs > 0 ? performance.now() + durationMs : 0
    };
    cvFocusLabel.textContent = cvFocusLabelText(participant, item);
    cvFocusBox.hidden = false;
    syncCvFocusBoxPosition();
  }

  function syncCvFocusBoxPosition(now = performance.now()) {
    if (!cvFocusBox || !cvFocusTarget || stage.classList.contains("is-finished")) {
      if (cvFocusBox) cvFocusBox.hidden = true;
      return;
    }
    if (cvFocusTarget.expiresAt && now >= cvFocusTarget.expiresAt) {
      clearCvFocusBox();
      return;
    }

    const focusItem = cvFocusTarget.item;
    if (!focusItem.element.isConnected) {
      clearCvFocusBox();
      return;
    }
    const rect = focusItem.element.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      clearCvFocusBox();
      return;
    }
    cvFocusLabel.textContent = cvFocusLabelText(cvFocusTarget.participant, focusItem);

    const viewportWidth = document.documentElement.clientWidth || window.innerWidth;
    const viewportHeight = document.documentElement.clientHeight || window.innerHeight;
    const left = Math.max(0, Math.min(
      viewportWidth,
      rect.left - 8
    ));
    const top = Math.max(0, Math.min(
      viewportHeight,
      rect.top - 6
    ));
    const right = Math.max(0, Math.min(
      viewportWidth,
      rect.right + 8
    ));
    const bottom = Math.max(0, Math.min(
      viewportHeight,
      rect.bottom + 6
    ));
    cvFocusBox.style.left = `${left}px`;
    cvFocusBox.style.top = `${top}px`;
    cvFocusBox.style.width = `${Math.max(0, right - left)}px`;
    cvFocusBox.style.height = `${Math.max(0, bottom - top)}px`;
    cvFocusBox.hidden = false;
    const tag = cvFocusBox.querySelector(".cv-focus-tag");
    if (tag) {
      cvFocusBox.style.setProperty("--cv-tag-x", "0px");
      cvFocusBox.classList.toggle("cv-tag-below", top < tag.offsetHeight + 6);
      const tagRect = tag.getBoundingClientRect();
      const tagOffsetX = Math.max(-tagRect.left, Math.min(0, viewportWidth - tagRect.right));
      cvFocusBox.style.setProperty("--cv-tag-x", `${tagOffsetX}px`);
    }
  }

  function categoryScore(categories, name) {
    return categories instanceof Map
      ? categories.get(name) ?? 0
      : categories.find((category) => category.categoryName === name)?.score ?? 0;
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

  function isThumbUpGesture(hand) {
    if (!hand) return false;
    if (hand.gesture === "Thumb_Up") return true;
    const lms = hand.landmarks;
    if (!lms || lms.length < 21) return false;

    const palmSize = Math.hypot(lms[9].x - lms[0].x, lms[9].y - lms[0].y) || 0.001;
    const thumbExtended =
      lms[4].y < lms[3].y &&
      lms[4].y < lms[2].y &&
      lms[2].y - lms[4].y > palmSize * 0.35 &&
      lms[4].y < Math.min(lms[8].y, lms[12].y, lms[16].y, lms[20].y) -
        palmSize * 0.15;
    const curledFingers = [
      [8, 6],
      [12, 10],
      [16, 14],
      [20, 18]
    ].filter(([tipIndex, pipIndex]) => {
      const tip = lms[tipIndex];
      const pip = lms[pipIndex];
      const tipCloserToWrist =
        Math.hypot(tip.x - lms[0].x, tip.y - lms[0].y) <
        Math.hypot(pip.x - lms[0].x, pip.y - lms[0].y) * 1.15;
      const tipCloserToPalm =
        Math.hypot(tip.x - lms[9].x, tip.y - lms[9].y) <
        Math.hypot(pip.x - lms[9].x, pip.y - lms[9].y) * 1.15;
      return tipCloserToWrist || tipCloserToPalm;
    }).length;

    return thumbExtended && curledFingers >= 3;
  }

  function updatePinchState(hand, slotIndex, now) {
    const hold = handHoldState[slotIndex];
    if (!hand || !hand.landmarks || hand.landmarks.length < 21) {
      hold.isPinching = false;
      hold.pinchFrames = 0;
      hold.releaseFrames = 0;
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
        hold.releaseFrames += 1;
      } else {
        hold.releaseFrames = 0;
      }
      if (hold.releaseFrames >= PINCH_RELEASE_FRAMES) {
        hold.isPinching = false;
        hold.pinchFrames = 0;
        hold.releaseFrames = 0;
        hold.lastReleaseTime = now;
      }
    } else if (pinchDist < PINCH_GRAB_THRESHOLD) {
      hold.pinchFrames += 1;
      hold.releaseFrames = 0;
      if (hold.pinchFrames >= PINCH_CONFIRM_FRAMES) {
        hold.isPinching = true;
        hold.pinchFrames = 0;
      }
    } else {
      hold.pinchFrames = 0;
      hold.releaseFrames = 0;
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
      const strokeColor = isPinch ? "#000000" : "#000000";

      skeletonCtx.save();
      skeletonCtx.lineWidth = 2.5;
      skeletonCtx.strokeStyle = strokeColor;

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
        skeletonCtx.fillStyle = isPinch ? "#000000" : "#8a8a8a";
        skeletonCtx.fill();
      }

      skeletonCtx.restore();
    });
  }

  function detectEmotion(categories = [], previousScores = {}) {
    if (!(categories instanceof Map)) {
      categories = new Map(categories.map((category) => [category.categoryName, category.score]));
    }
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
      FRUSTRATED: browDown * 0.42 + mouthPress * 0.34 + jawForward * 0.24,
      IRRITATED: browDown * 0.28 + eyeSquint * 0.3 + noseSneer * 0.27 + mouthPress * 0.15,
      DISGUST: noseSneer * 0.65 + mouthUpperUp * 0.45 + eyeSquint * 0.15,
      FEAR: eyeWide * 0.45 + mouthStretch * 0.5 + browInnerUp * 0.3,
      SAD: mouthFrown * 0.6 + mouthLowerDown * 0.25 + browInnerUp * 0.35,
      FOCUS: (eyeSquint * 0.55 + browDown * 0.4) * Math.max(0, 1 - (smile + mouthFrown + jawOpen) * 1.8)
    };

    const smoothed = {};
    const alpha = 0.55;
    for (const key of Object.keys(rawScores)) {
      const prev = previousScores[key] ?? 0;
      smoothed[key] = prev * (1 - alpha) + rawScores[key] * alpha;
    }

    const thresholds = {
      HAPPY: 0.24,
      VERY_HAPPY: 0.5,
      CURIOSITY: 0.24,
      CONFUSED: 0.22,
      SURPRISED: 0.23,
      ANGER: 0.21,
      FRUSTRATED: 0.26,
      IRRITATED: 0.25,
      DISGUST: 0.21,
      FEAR: 0.22,
      SAD: 0.21,
      FOCUS: 0.23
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
      delete item.element.dataset.fixedFontFamily;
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
          }
        }
      }
    }
  }

  function stampKeepsake(participant) {
    if (participant.wordCount === 0) return;

    const clone = participant.element.cloneNode(true);
    clone.removeAttribute("id");
    clone.classList.remove("face-text", "is-grabbed", "is-colliding");
    clone.classList.add("keepsake-item");

    const keptPos = {
      x: Math.max(0.18, Math.min(0.82, participant.pos.x)),
      y: Math.max(0.2, Math.min(0.8, participant.pos.y))
    };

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
  }

  function collectPoemEntries() {
    const activeSources = participants.filter((p) => p.wordCount > 0);
    const sources = activeSources.length ? activeSources : keepsakes;
    const raw = [];

    for (const source of sources) {
      const positioned = (source.wordItems ?? [])
        .filter((item) => item?.element && item.element.textContent?.trim())
        .map((item, idx) => {
          const dragX = Number(item.element.dataset.dragX || 0);
          const dragY = Number(item.element.dataset.dragY || 0);
          const rect = item.element.getBoundingClientRect();
          const visualX = Number.isFinite(item.baseX) ? item.baseX + dragX : rect.left;
          const visualY = Number.isFinite(item.baseY) ? item.baseY + dragY : rect.top;
          return { item, idx, visualX, visualY };
        });

      // Group words on the same horizontal row (within 28px vertically) and sort left-to-right
      positioned.sort((a, b) => a.visualY - b.visualY || a.visualX - b.visualX);
      const lines = [];
      for (const entry of positioned) {
        const lastLine = lines[lines.length - 1];
        if (lastLine && Math.abs(entry.visualY - lastLine.avgY) <= 28) {
          lastLine.items.push(entry);
          lastLine.avgY =
            lastLine.items.reduce((sum, w) => sum + w.visualY, 0) / lastLine.items.length;
        } else {
          lines.push({ avgY: entry.visualY, items: [entry] });
        }
      }

      lines.forEach((line) => {
        line.items.sort((a, b) => a.visualX - b.visualX || a.idx - b.idx);
        line.items.forEach(({ item }, wordIndex) => {
          const text = item.element.textContent.trim();
          const newLine = raw.length > 0 && wordIndex === 0;
          const owner = source.wordItems ? source : null;
          const effectiveState = item.typeState
            ? liveTypeState(item.typeState, owner, item.element)
            : makeNeutralTypeState();
          const font =
            item.element.dataset.fixedFontFamily ||
            effectiveState.family ||
            "Roboto Flex";
          raw.push({
            t: text,
            f: font,
            nl: newLine,
            wt: Math.round(effectiveState.weight || 420),
            sl: Number((effectiveState.slant || 0).toFixed(1)),
            wd: Math.round(effectiveState.width || 100),
            tr: Number((effectiveState.tracking || 0).toFixed(2)),
            sz: Math.round(effectiveState.fontSize || 36),
            sx: Number((effectiveState.scaleX || 1).toFixed(2)),
            sy: Number((effectiveState.scaleY || 1).toFixed(2)),
            sk: Number((effectiveState.skew || 0).toFixed(1)),
            rt: Number((effectiveState.rotation || 0).toFixed(1)),
            st: Number((effectiveState.stroke || 0).toFixed(1))
          });
        });
      });
    }

    const uniqueFonts = new Set(raw.map((entry) => entry.f).filter(Boolean));
    const sharedFont = uniqueFonts.size === 1 ? [...uniqueFonts][0] : null;

    // Omit default values so the QR code stays low-density and fast to scan
    const compactWords = raw.map((entry) => {
      const item = { t: entry.t };
      if (entry.nl) item.nl = 1;
      if (!sharedFont && entry.f) item.f = entry.f;
      if (entry.wt !== 420) item.wt = entry.wt;
      if (entry.sl !== 0) item.sl = entry.sl;
      if (entry.wd !== 100) item.wd = entry.wd;
      if (entry.tr !== 0) item.tr = entry.tr;
      if (entry.sz !== 36) item.sz = entry.sz;
      if (entry.sx !== 1) item.sx = entry.sx;
      if (entry.sy !== 1) item.sy = entry.sy;
      if (entry.sk !== 0) item.sk = entry.sk;
      if (entry.rt !== 0) item.rt = entry.rt;
      if (entry.st !== 0) item.st = entry.st;
      return item;
    });

    return { words: compactWords, sharedFont };
  }

  function buildViewerUrl({ words, sharedFont }) {
    const viewerBase = (
      import.meta.env.VITE_VIEWER_URL || DEFAULT_VIEWER_URL
    ).trim();

    const payload = JSON.stringify(
      sharedFont ? { words, font: sharedFont } : { words }
    );
    const bytes = new TextEncoder().encode(payload);
    let binary = "";
    for (const byte of bytes) binary += String.fromCharCode(byte);
    const encoded = btoa(binary);

    return {
      url: `${viewerBase}#d=${encoded}`,
      sharedFont
    };
  }

  async function renderPoemQr() {
    if (!poemQrCanvas) return;
    const collected = collectPoemEntries();
    let { url, sharedFont } = buildViewerUrl(collected);

    // If the full styled payload is too long for a QR code, strip optional axes so it always fits
    if (url.length > 2100) {
      const slimWords = collected.words.map(({ t, f, nl }) => {
        const entry = { t };
        if (nl) entry.nl = 1;
        if (f) entry.f = f;
        return entry;
      });
      ({ url, sharedFont } = buildViewerUrl({ words: slimWords, sharedFont }));
    }

    if (finaleFontNote) {
      finaleFontNote.textContent = "Take your poem and typography with you.";
    }

    try {
      await QRCode.toCanvas(poemQrCanvas, url, {
        width: 260,
        margin: 2,
        errorCorrectionLevel: "L",
        color: {
          dark: "#0f1014",
          light: "#f5f5f2"
        }
      });
      if (qrStatus) {
        qrStatus.textContent = "Scan with your phone camera to save your poem.";
      }
    } catch (error) {
      console.error("Could not render poem QR code:", error, { urlLength: url.length });
      if (qrStatus) {
        qrStatus.textContent = `Could not generate QR code (${error?.message || "unknown error"}).`;
      }
    }
  }

  async function finishInteraction() {
    if (isSessionFinished) return;
    isSessionFinished = true;

    for (const p of participants) {
      if (p.timer) clearTimeout(p.timer);
      if (p.cvFocusTimer) clearTimeout(p.cvFocusTimer);
      p.cvFocusTimer = undefined;
      if (p.pendingWord) {
        p.pendingWord.item.element.remove();
        p.wordItems[p.pendingWord.index] = undefined;
        p.pendingWord = undefined;
      }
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
    clearCvFocusBox();
    if (finaleOverlay) finaleOverlay.hidden = false;
    if (poemQrCanvas) poemQrCanvas.hidden = false;
    updateControls();
    await renderPoemQr();
  }

  function restartInteraction() {
    isSessionFinished = false;
    stage.classList.remove("is-finished");
    if (finaleOverlay) finaleOverlay.hidden = true;
    doubleThumbStartTime = 0;
    doubleThumbLastSeenTime = 0;
    doubleThumbTriggered = false;
    doubleThumbLastCenters = [];
    clearAll();
  }

  function resetParticipantSession(participant, hideElement = true) {
    participant.generationId += 1;
    participant.controller?.abort();
    participant.refinementController?.abort();
    if (participant.timer) clearTimeout(participant.timer);
    if (participant.cvFocusTimer) clearTimeout(participant.cvFocusTimer);
    participant.timer = undefined;
    participant.cvFocusTimer = undefined;
    participant.contentElement.replaceChildren();
    participant.wordCount = 0;
    participant.poemEmotion = undefined;
    participant.poemEmotionIntensity = 0;
    participant.wordItems = [];
    participant.pendingWord = undefined;
    participant.placedBoxes = [];
    participant.wordGrab = undefined;
    participant.poemWords = [];
    participant.poemLineStarts.clear();
    participant.poemLineScales.clear();
    participant.currentTypeState = undefined;
    participant.refinementStep = 0;
    participant.openingWordCount = 0;
    participant.openingText = "";
    participant.fallbackContinuation = "";
    participant.continuationPromise = null;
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
    participant.element.style.setProperty("--accent-hue", "0");
    participant.poemWordCount = 0;
    updateParticipantPoemLayout(participant);
    participant.poemStarted = false;
    participant.writing = false;
    participant.error = undefined;
    if (hideElement) {
      participant.element.hidden = !participant.hasFace;
    }
  }

  function updateControls() {
    const canStart = participants.some((participant) =>
      participant.hasFace && !participant.poemStarted
    );
    const startDisabled = !modelsReady || !canStart || isStarting || isSessionFinished;
    if (openingStartButton) openingStartButton.disabled = startDisabled;
  }

  function updateLiveReadout() {
    const present = participants.filter((participant) => participant.hasFace);
    if (!present.length) {
      if (openingStatus && !isStarting) {
        openingStatus.textContent = modelsReady
          ? "Step into frame to begin."
          : "Preparing face and hand tracking…";
      }
      return;
    }

    if (openingStatus && !isStarting) {
      openingStatus.textContent = "Ready when you are.";
    }
  }

  async function checkOllama() {
    const configuredModel = defaultModel;

    try {
      const response = await fetch("/api/ollama/api/tags");
      if (!response.ok) throw new Error(`Ollama returned ${response.status}`);

      const { models = [] } = await response.json();
      const installedModel =
        models.find((entry) => entry.name === configuredModel) ??
        models.find((entry) =>
          entry.name.startsWith(`${configuredModel}:`) &&
          entry.capabilities?.includes("completion")
        ) ??
        models.find((entry) =>
          entry.capabilities?.includes("completion") &&
          !entry.capabilities?.includes("vision")
        ) ??
        models.find((entry) => entry.capabilities?.includes("completion"));
      if (!installedModel) {
        selectedModel = undefined;
        return false;
      }

      selectedModel = installedModel.name;
      if (selectedModel !== configuredModel) {
        console.info(`Configured Ollama model "${configuredModel}" is unavailable; using "${selectedModel}".`);
      }

      const warmupResponse = await fetch("/api/ollama/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: selectedModel,
          prompt: "Ready.",
          stream: false,
          keep_alive: "30m",
          options: { num_predict: 1, num_ctx: 128, temperature: 0 }
        })
      });
      if (!warmupResponse.ok) {
        throw new Error(`Ollama warm-up returned ${warmupResponse.status}`);
      }
      const warmupData = await warmupResponse.json();
      if (warmupData.error) throw new Error(warmupData.error);
      return true;
    } catch (error) {
      selectedModel = undefined;
      console.warn("Ollama service or model unavailable:", error);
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
  let cachedReferencePhrases = new Set();

  function rebuildReferencePhrases() {
    const phrases = new Set();
    for (const poem of poemRepository) {
      const tokens = poemContentTokens(poem.text);
      for (let index = 0; index <= tokens.length - 5; index++) {
        phrases.add(tokens.slice(index, index + 5).join(" "));
      }
    }
    cachedReferencePhrases = phrases;
  }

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
      rebuildReferencePhrases();
    } catch (error) {
      poemRepository = FALLBACK_POEM_REPOSITORY;
      rebuildReferencePhrases();
      console.warn("Could not load /poems.json; using the built-in poem library:", error);
    }
  }

  const poemRepositoryReady = loadPoemRepository();

  function poemWordsFrom(text) {
    return text.trim().split(/\s+/).filter(Boolean);
  }

  function poemLineIndent(line) {
    return (line.match(/^ */)?.[0].length ?? 0);
  }

  function fallbackPoemForParticipant(participant) {
    const poems = {
      HAPPY: {
        opening: [
          "Peaches shine in the market light.",
          "Your grin sends three sparrows upward.",
          "A paper kite tugs at its blue string."
        ],
        continuation: [
          "It loops above the open stalls,",
          "and every bright awning answers."
        ]
      },
      VERY_HAPPY: {
        opening: [
          "An apartment door opens onto the stair.",
          "Your greeting shakes dust from the railing.",
          "Someone upstairs answers with a tune."
        ],
        continuation: [
          "The notes travel from landing to landing,",
          "until the whole building keeps time."
        ]
      },
      CURIOSITY: {
        opening: [
          "An unmarked key waits beneath the bench.",
          "You turn it; pipes murmur underfoot.",
          "A brick wall parts at a garden gate."
        ],
        continuation: [
          "Beyond it, a well holds the night sky,",
          "and your question has somewhere to stand."
        ]
      },
      SURPRISED: {
        opening: [
          "The train stops where no platform is marked.",
          "A field presses close against the glass.",
          "At its edge, one gate stands open."
        ],
        continuation: [
          "You step through and hear no whistle,",
          "only the path continuing where the tracks end."
        ]
      },
      ANGER: {
        opening: [
          "A red notice blocks the doorway.",
          "Your teeth set against the brass.",
          "The hinge holds its breath in iron."
        ],
        continuation: [
          "You trace the rule that shut it fast,",
          "and write a way through in chalk."
        ]
      },
      FRUSTRATED: {
        opening: [
          "The red light holds the crossing.",
          "Your heel taps sparks from the curb.",
          "A bus exhales against the glass."
        ],
        continuation: [
          "You step back from the stalled signal,",
          "and choose the street that moves."
        ]
      },
      IRRITATED: {
        opening: [
          "One fly circles the ripe pear.",
          "The clock repeats its blunt small click.",
          "Your jaw answers with a harder beat."
        ],
        continuation: [
          "You lift the window against the noise,",
          "and let the whole bright racket out."
        ]
      },
      DISGUST: {
        opening: [
          "Rainwater gathers in the alley drain.",
          "You lift the window above the bins.",
          "An ash-gray moth lands on the sill."
        ],
        continuation: [
          "It folds its wings against the draft,",
          "and the room becomes livable by inches."
        ]
      },
      FEAR: {
        opening: [
          "The porch bulb ticks in the cold.",
          "You count each step from gate to door.",
          "A shadow reaches the landing before you."
        ],
        continuation: [
          "Your hand finds the latch from the inside,",
          "and the night stays outside, unnamed."
        ]
      },
      SAD: {
        opening: [
          "At dusk, a cup waits beside the glass.",
          "Rain stitches the street into narrow lanes.",
          "Across the way, an empty chair faces in."
        ],
        continuation: [
          "A lamp comes on behind it,",
          "and the distance loses one dark window."
        ]
      },
      CONFUSED: {
        opening: [
          "Your folded map opens at the wrong town.",
          "A river crosses the page in pencil.",
          "The station clock points between two hours."
        ],
        continuation: [
          "You follow the water past the last printed road,",
          "and arrive before you know what you were seeking."
        ]
      },
      FOCUS: {
        opening: [
          "Needle, thread, and torn sleeve wait.",
          "You draw the seam together by hand.",
          "Each small pull restores the cloth's edge."
        ],
        continuation: [
          "At the cuff, the loose thread comes to rest,",
          "and the repaired shape holds your wrist."
        ]
      },
      NEUTRAL: {
        opening: [
          "The elevator stops between two floors.",
          "A paper notice curls at one corner.",
          "Somewhere above, a glass is set down."
        ],
        continuation: [
          "The cables hum, then carry you onward,",
          "while the small room keeps its silence."
        ]
      }
    };
    const emotion = participant.poemEmotion ?? participant.emotion;
    const poem = poems[emotion] ?? poems.NEUTRAL;
    return {
      opening: [...poem.opening, "The moment waits for your next gesture."].join("\n"),
      continuation: [
        ...poem.continuation,
        "The next detail arrives quietly,",
        "and you meet it without hurry."
      ].join("\n"),
      family: EMOTION_FAMILY_POOLS[emotion]?.[0] ?? "Roboto Flex"
    };
  }

  function fallbackContinuationForParticipant(participant) {
    const continuations = {
      HAPPY: ["It finds another door left open,", "and the day grows wider as you pass."],
      VERY_HAPPY: ["Someone answers from the far side,", "and the small beginning becomes shared."],
      CURIOSITY: ["You follow the question past its first shape,", "until the answer opens into a place."],
      SURPRISED: ["The scene keeps changing after the first glance,", "and leaves one new way forward."],
      ANGER: ["The held breath leaves the room slowly,", "making space for the next deliberate act."],
      FRUSTRATED: ["You step clear of the jammed-up doorway,", "and find a passage made by your own hands."],
      IRRITATED: ["You turn the clock face to the wall,", "and hear the room return to itself."],
      DISGUST: ["You make room for a clearer patch of air,", "and let the rest fall out of view."],
      FEAR: ["You take one step beyond the line you drew,", "and the dark becomes a place with edges."],
      SAD: ["The moment stays, but no longer closes in,", "leaving room for what still lives nearby."],
      CONFUSED: ["You take the next turn without a legend,", "and the path begins to answer back."],
      FOCUS: ["The last loose end falls into place,", "and the shape can bear its own weight."],
      NEUTRAL: ["The quiet travels with you a little way,", "then opens onto something not yet named."]
    };
    const emotion = participant.poemEmotion ?? participant.emotion;
    return [
      ...(continuations[emotion] ?? continuations.NEUTRAL),
      "The next detail arrives quietly,",
      "and you meet it without hurry."
    ];
  }

  const REFERENCE_CRAFT_NOTES = {
    "Pale Fire": "private grief widening into cosmic scale and recursive uncertainty",
    "Wild Geese": "release from self-punishment and belonging in a generous living world",
    "Invictus": "endurance and self-command amid suffering",
    "Where the Mind Is Without Fear": "freedom from fear, inherited barriers, and dead habit",
    "The Old Stoic": "inner liberty and courage to endure loss or constraint",
    "Two-Headed Calf": "tenderness toward vulnerable brief life and its unexpected beauty",
    "Do Not Go Gentle into That Good Night": "love resisting loss through fierce presence"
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
    return lines.some((line) => {
      const tokens = poemContentTokens(line);
      for (let index = 0; index <= tokens.length - 5; index++) {
        if (cachedReferencePhrases.has(tokens.slice(index, index + 5).join(" "))) return true;
      }
      return false;
    });
  }

  function repeatsOpeningPhrasing(lines, opening) {
    const openingTokens = poemContentTokens(opening);
    const continuationTokens = poemContentTokens(lines.join(" "));
    const openingLines = opening.split(/\r?\n/).map(poemContentTokens);
    if (lines.some((line) => {
      const lineTokens = poemContentTokens(line);
      return lineTokens.length >= 3 && openingLines.some((openingLine) =>
        openingLine.length === lineTokens.length &&
        openingLine.every((token, index) => token === lineTokens[index])
      );
    })) return true;

    const openingPhrases = new Set();
    for (let index = 0; index <= openingTokens.length - 6; index++) {
      openingPhrases.add(openingTokens.slice(index, index + 6).join(" "));
    }
    for (let index = 0; index <= continuationTokens.length - 6; index++) {
      if (openingPhrases.has(continuationTokens.slice(index, index + 6).join(" "))) return true;
    }

    const openingWords = new Set(openingTokens);
    const sharedWords = new Set(continuationTokens.filter((token) => openingWords.has(token)));
    return sharedWords.size >= 6 &&
      sharedWords.size / Math.max(1, new Set(continuationTokens).size) >= 0.7;
  }

  function poemReferenceNotes() {
    return poemRepository.map(({ title, author, moodTags }) => ({
      title,
      author,
      moodTags,
      craftNote: REFERENCE_CRAFT_NOTES[title.replace(/\s+\(Baseline\)$/i, "")] ?? "a distinct emotional register"
    }));
  }

  function poemLinesFromResponse(rawResponse, half) {
    const minLineCount = 4;
    const maxLineCount = 4;
    const text = rawResponse
      .replace(/^```(?:\w+)?\s*/i, "")
      .replace(/\s*```$/, "")
      .trimEnd();
    let lines = text.split(/\r?\n/)
      .map((line) => {
        const leadingSpaces = Math.min(line.match(/^ */)?.[0].length ?? 0, 6);
        const content = line.slice(leadingSpaces)
          .replace(/^(?:[-*]\s+|(?:line\s*)?\d+[.):]\s+)/i, "")
          .trim();
        return `${" ".repeat(leadingSpaces)}${content}`;
      })
      .filter((line) => line.trim() && !/^(?:opening|continuation|poem|first half|second half)\s*:?\s*$/i.test(line.trim()));

    if (lines.length === 1) {
      const sentences = lines[0].split(/(?<=[.!?])\s+/).filter(Boolean);
      if (sentences.length > 1) lines = sentences;
    }

    if (lines.length < minLineCount || lines.length > maxLineCount ||
        lines.some((line) =>
          !line ||
          line.length > 140 ||
          poemWordsFrom(line).length > MAX_POEM_WORDS_PER_LINE
        )) {
      throw new Error(`Poem ${half} did not contain exactly four concise lines`);
    }
    return lines;
  }

  async function requestPoemHalf(participant, half, opening, signal) {
    const isOpening = half === "opening";
    const poemEmotion = participant.poemEmotion ?? participant.emotion;
    const poemEmotionIntensity = participant.poemEmotionIntensity ?? participant.intensity;
    const prompt = [
      isOpening
        ? "Write exactly four original opening lines for the person in front of the camera."
        : "Continue the same poem with exactly four entirely new lines.",
      "Be daring and confident. Write as if you truly see the person: embody the emotion they are currently expressing, and make a sharp, human observation about what that emotion feels like in this moment.",
      "Do not default to landscapes, weather, or generic nature. Prefer the person's posture, gaze, breath, hands, room, objects, gestures, or an intimate action that reveals the emotion.",
      isOpening
        ? "Make line one establish a vivid, concrete scene; let line two complicate or deepen it; let line three add a turn; let line four leave a clear image, action, or question for the continuation."
        : `Continue from the exact moment after this opening: ${JSON.stringify(opening)}.`,
      isOpening
        ? "Leave a live thread that can be developed and resolved, not a finished conclusion; seed an image or word that could return changed."
        : "Treat the four opening lines as already printed. Let one key word or brief image echo as a refrain if it helps, then change its meaning. Do not repeat a whole line or paraphrase its actions; advance the scene with a new detail or consequence and a surprising, concrete emotional turn.",
      "Take formal risks when they feel earned: use incantatory repetition, anaphora, or a recurring visual symbol; let an image gather meaning instead of explaining it.",
      "Give the whole poem a distinct human observation and a quiet surprise. Prefer precise sensory detail, particular objects, and meaningful actions over generic inspiration or abstract moralizing.",
      "Make every line break meaningful in both halves. Keep each line as a complete poetic unit; do not split a phrase awkwardly or use a break only to fill the line count.",
      "Play deliberately with line architecture. Use zero leading spaces for a regular centered line. Use 1 to 6 leading spaces for a deliberate left indent, and vary the indentation to create tension, breath, or a visual turn.",
      "Use single-word lines when one word deserves isolated weight; use them sparingly and make the word emotionally decisive.",
      "Do not make every line the same length or indentation. Let a short or deeply indented line create a pause, a reveal, or a felt shift.",
      `The emotional direction is ${emotionName(poemEmotion).toLowerCase()} at intensity ${poemEmotionIntensity.toFixed(2)}: ${EMOTION_POEM_GUIDANCE[poemEmotion] ?? EMOTION_POEM_GUIDANCE.NEUTRAL}`,
      "Keep every image and the ending congruent with that direction. Before returning, remove obvious opposites (such as mourning imagery in a joyful poem or forced cheer in a sorrowful one). This guidance takes priority over any reference poem's mood.",
      `Reference poems and craft notes: ${JSON.stringify(poemReferenceNotes())}.`,
      "Choose one reference poem whose moodTags fit the current emotion and make one daring, unobtrusive allusion to its title, author, or central image. Make the reference feel integral to the person's current emotion, as in Pale Fire's recursive, self-aware turn.",
      "Do not quote, copy, paraphrase, or imitate a reference poem. An allusion must be brief, transformed, and unmistakably original.",
      "Return only exactly four concise original lines, one to seven words each, with no title or markdown.",
      `Expression observed when this poem began: ${emotionName(poemEmotion).toLowerCase()} (intensity ${poemEmotionIntensity.toFixed(2)}).`,
      `Rolling facial and hand cues: ${JSON.stringify(cueSummary(participant))}.`
    ].join(" ");

    let validationFailure = "";
    for (let attempt = 0; attempt < (isOpening ? 1 : 2); attempt++) {
      const attemptPrompt = attempt === 0
        ? prompt
        : `${prompt} The previous draft was rejected because ${validationFailure}. Write a fresh version that follows every constraint; a brief motif may return with changed meaning, but do not copy any full line or extended phrase.`;
      const response = await fetch("/api/ollama/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal,
        body: JSON.stringify({
          model: selectedModel ?? defaultModel,
          prompt: attemptPrompt,
          stream: false,
          keep_alive: "30m",
          options: { num_predict: isOpening ? 96 : 112, num_ctx: 1024, temperature: 0.82 }
        })
      });
      if (!response.ok) throw new Error(`Ollama returned ${response.status}`);
      const data = await response.json();
      try {
        if (typeof data.response !== "string") {
          throw new Error("the response did not contain poem text");
        }
        const lines = poemLinesFromResponse(data.response, half);
        if (referencePhraseOverlap(lines)) {
          throw new Error("it reused a phrase from a reference poem");
        }
        if (!isOpening && repeatsOpeningPhrasing(lines, opening)) {
          throw new Error("it repeated too much wording from the opening");
        }
        return lines;
      } catch (error) {
        if (isOpening || attempt > 0) throw error;
        validationFailure = error instanceof Error ? error.message : "it did not meet the poem constraints";
      }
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

  function recordCueSample(participant, categories, center, hands) {
    if (!(categories instanceof Map)) {
      categories = new Map(categories.map((category) => [category.categoryName, category.score]));
    }
    const openness = handOpenness(participant.hand?.landmarks) ?? 0;
    participant.smoothedHandOpenness += (openness - participant.smoothedHandOpenness) * 0.14;
    const distance = hands.length === 2
      ? Math.hypot(hands[0].center.x - hands[1].center.x, hands[0].center.y - hands[1].center.y)
      : 0;
    const now = performance.now();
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
      "Return signed numeric deltas for every required key and a fresh family choice from the pool.",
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
      const deltas = Object.fromEntries(keys.map((key) => [
        key,
        clamp(parsed.deltas[key], -TYPE_DELTA_LIMITS[key], TYPE_DELTA_LIMITS[key])
      ]));
      return {
        deltas,
        family: parsed.family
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
      family: nextFamily
    };
  }

  async function requestTypeRefinement(participant, signal) {
    if (!ollamaReady) return fallbackTypeRefinement(participant);
    const response = await fetch("/api/ollama/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        model: selectedModel ?? defaultModel,
        prompt: makeTypeRefinementPrompt(participant),
        format: typeRefinementSchema,
        stream: false,
        keep_alive: "30m",
        options: { num_predict: 160, num_ctx: 1024, temperature: 0.85 }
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
    } else if (["ANGER", "FRUSTRATED", "IRRITATED", "DISGUST"].includes(emo)) {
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
    if (participant.twoHandActive && !isGrabbedWord) {
      const stretch = participant.twoHandStretch;
      state.width = 25 + stretch * 126;
      state.scaleX = 0.72 + stretch * 0.63;
      state.scaleY = 1.35 - stretch * 0.55;
      state.tracking = -0.06 + stretch * 0.4;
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
      case "Space Grotesk":
        return `"wght" ${state.weight}`;
      default:
        return "normal";
    }
  }

  function applyTypeStateToWord(element, baseState, participant) {
    if (!baseState) return;
    const state = liveTypeState(baseState, participant, element);
    const isLightTypeface = state.weight < 360;
    if (isLightTypeface) {
      state.width = Math.max(state.width, 55);
      state.scaleX = Math.max(state.scaleX, 0.86);
      state.stroke = Math.max(state.stroke, 0.35);
    }
    const family = typefaceStacks[element.dataset.fixedFontFamily || state.family] || typefaceStacks["Roboto Flex"];
    const isEnergetic = ["HAPPY", "VERY_HAPPY", "SURPRISED"].includes(participant?.emotion);

    element.style.color = "#ffffff";
    element.style.fontFamily = family;
    element.style.fontStyle = state.slant < -3 ? "italic" : "normal";
    element.style.textTransform = isEnergetic && state.weight > 680 ? "uppercase" : "none";
    element.style.fontWeight = String(Math.round(state.weight));
    const poemLineStart = Number(element.dataset.poemLineStart || 0);
    const lineScale = participant?.poemLineScales.get(poemLineStart) ?? 1;
    element.style.fontSize = `${state.fontSize * (participant?.poemFontScale ?? 1) * lineScale}px`;
    element.style.fontStretch = `${state.width}%`;
    element.style.letterSpacing = `${state.tracking}em`;
    element.style.webkitTextStroke = `${state.stroke}px #ffffff`;
    element.style.fontVariationSettings = fontVariationString(state);
    element.style.setProperty("--type-scale-x", String(state.scaleX));
    element.style.setProperty("--type-scale-y", String(state.scaleY));
    element.style.setProperty("--word-skew", `${state.skew + state.slant * 0.35}deg`);
    const baseRotation = Number(element.dataset.baseRotation || 0);
    element.style.setProperty("--word-rotation", `${baseRotation + state.rotation}deg`);
  }

  function lineCentersForParticipant(participant) {
    const bounds = new Map();
    for (const item of participant.wordItems) {
      if (!Number.isFinite(item?.baseX) || !Number.isFinite(item?.baseWidth)) continue;
      const lineStart = Number(item.element.dataset.poemLineStart || 0);
      const lineBounds = bounds.get(lineStart) ?? {
        left: item.baseX,
        right: item.baseX + item.baseWidth
      };
      lineBounds.left = Math.min(lineBounds.left, item.baseX);
      lineBounds.right = Math.max(lineBounds.right, item.baseX + item.baseWidth);
      bounds.set(lineStart, lineBounds);
    }
    return new Map([...bounds].map(([lineStart, lineBounds]) => [
      lineStart,
      (lineBounds.left + lineBounds.right) / 2
    ]));
  }

  function stylePoemWord(item, participant, lineCenters) {
    applyTypeStateToWord(item.element, item.typeState, participant);
    if (!Number.isFinite(item.baseX) || !Number.isFinite(item.baseWidth)) return;

    const lineStart = Number(item.element.dataset.poemLineStart || 0);
    const lineCenter = lineCenters?.get(lineStart) ?? item.baseX + item.baseWidth / 2;
    const canStretch = participant.twoHandActive &&
      participant.wordGrab?.item !== item;
    const stretchFactor = canStretch
      ? (participant.twoHandStretch - 0.5) * 1.1
      : 0;
    const minShift = poemLeftMargin() - item.baseX;
    const maxShift = window.innerWidth - poemLeftMargin() - item.baseX - item.baseWidth;
    const stretchX = clamp((item.baseX + item.baseWidth / 2 - lineCenter) * stretchFactor, minShift, maxShift);
    item.element.style.setProperty("--stretch-x", `${stretchX}px`);
  }

  function styleAllPoemWords(participant) {
    const lineCenters = lineCentersForParticipant(participant);
    for (const item of participant.wordItems) {
      if (item?.element) stylePoemWord(item, participant, lineCenters);
    }
    participant.element.style.setProperty("--accent-hue", "0");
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
      participant.wordItems.slice(0, participant.wordCount)
        .filter((item) => item?.element?.isConnected && item.typeState)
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
      delete item.element.dataset.fixedFontFamily;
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
    let refinement = fallbackTypeRefinement(participant);
    if (USE_LLM_TYPOGRAPHY && ollamaReady) {
      const controller = new AbortController();
      participant.refinementController = controller;
      try {
        refinement = await requestTypeRefinement(participant, controller.signal);
      } catch (error) {
        if (error.name === "AbortError" || participant.generationId !== sessionId) return;
        refinement = fallbackTypeRefinement(participant);
      } finally {
        if (participant.refinementController === controller) {
          participant.refinementController = undefined;
        }
      }
    }
    participant.refinementInFlight = false;
    if (participant.generationId !== sessionId) return;

    const state = participant.currentTypeState;
    for (const [key, delta] of Object.entries(refinement.deltas)) {
      const range = TYPE_STATE_RANGES[key];
      if (range) state[key] = clamp(state[key] + delta, ...range);
    }
    const familyChanged = refinement.family && refinement.family !== state.family;
    if (familyChanged) state.family = refinement.family;

    participant.refinementStep += 1;
  }

  function boxesIntersect(a, b, margin = 26) {
    return !(
      a.right + margin < b.left ||
      a.left - margin > b.right ||
      a.bottom + margin < b.top ||
      a.top - margin > b.bottom
    );
  }

  function findNonOverlappingSlot(participant, reservedWidth, reservedHeight, actualWidth) {
    const leftMargin = poemLeftMargin();
    const rightLimit = window.innerWidth - leftMargin;
    const wordGap = poemWordGap();
    const cursor = participant.lineCursor;
    let candidateX = cursor.x;
    let candidateY = cursor.y;

    if (candidateX > leftMargin && candidateX + reservedWidth > rightLimit) {
      candidateX = leftMargin;
      candidateY += participant.poemLineHeight;
      participant.lineCursor.y = candidateY;
    }

    participant.placedBoxes.push({
      left: candidateX,
      top: candidateY,
      right: candidateX + reservedWidth,
      bottom: candidateY + reservedHeight
    });
    const cursorGap = participant.lineJustificationGap ?? wordGap;
    cursor.x = candidateX + actualWidth + cursorGap;
    cursor.y = candidateY;
    cursor.lineHeight = participant.poemLineHeight;
    return { x: candidateX, y: candidateY };
  }

  function preparePoemLine(participant, index) {
    if (!participant.poemLineIndents.has(index)) return;
    const indent = participant.poemLineIndents.get(index) ?? 0;
    if (indent === 0) {
      const lineScale = participant.poemLineScales.get(index) ?? 1;
      const nextLineStart = [...participant.poemLineScales.keys()]
        .find((start) => start > index) ?? participant.poemWords.length;
      const words = participant.poemWords.slice(index, nextLineStart);
      const leftMargin = poemLeftMargin();
      const rightLimit = window.innerWidth - leftMargin;
      const textWidth = poemLineTextWidth(words, participant, lineScale);
      if (words.length > 1) {
        participant.lineCursor.x = leftMargin;
        participant.lineJustificationGap = Math.max(
          poemWordGap(),
          (rightLimit - leftMargin - textWidth) / (words.length - 1)
        );
      } else {
        const centeredX = (window.innerWidth - textWidth) / 2;
        participant.lineCursor.x = clamp(centeredX, leftMargin, rightLimit - textWidth);
        participant.lineJustificationGap = undefined;
      }
    } else {
      const leftMargin = poemLeftMargin();
      const rightLimit = window.innerWidth - leftMargin;
      participant.lineCursor.x = clamp(
        leftMargin + indent * 28,
        leftMargin,
        rightLimit
      );
      participant.lineJustificationGap = undefined;
    }
    if (participant.poemLineStarts.has(index)) {
      participant.lineCursor.y += participant.poemLineHeight;
    }
  }

  function preparePoemWord(participant, index, isOpeningHalf = false) {
    const element = document.createElement("span");
    element.className = `typed-word${isOpeningHalf ? " is-opening-word" : ""}`;
    element.textContent = participant.poemWords[index];
    element.setAttribute("aria-label", participant.poemWords[index]);
    const lineStart = lineStartForWord(participant, index);
    const lineScale = participant.poemLineScales.get(lineStart) ?? 1;
    element.dataset.poemLineStart = String(lineStart);
    element.dataset.dragX = "0";
    element.dataset.dragY = "0";
    element.dataset.wordId = `word-${++nextWordId}`;
    element.dataset.baseRotation = isOpeningHalf || index === 0
      ? "0"
      : (Math.random() * 3 - 1.5).toFixed(2);

    const typeState = { ...participant.currentTypeState };
    if (index > 0 && !isOpeningHalf) {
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
    }
    const item = { id: element.dataset.wordId, element, typeState };
    participant.wordItems[index] = item;
    stylePoemWord(item, participant);

    preparePoemLine(participant, index);
    element.style.visibility = "hidden";
    element.style.animationPlayState = "paused";
    element.style.left = "0px";
    element.style.top = "0px";
    participant.contentElement.appendChild(element);

    const rect = element.getBoundingClientRect();
    const renderedFontSize = typeState.fontSize * participant.poemFontScale * lineScale;
    const rawWidth = Math.max(1, rect.width || element.textContent.length * renderedFontSize * 0.6);
    const rawHeight = Math.max(1, rect.height || renderedFontSize * 1.25);

    const maximumWordHeight =
      TYPE_STATE_RANGES.fontSize[1] *
      participant.poemFontScale *
      lineScale *
      TYPE_STATE_RANGES.scaleY[1] *
      1.15;
    const reservedWidth = Math.ceil(rawWidth * 1.2 + POEM_WORD_PADDING);
    const reservedHeight = Math.ceil(Math.max(rawHeight, maximumWordHeight) + POEM_WORD_PADDING);

    const slot = findNonOverlappingSlot(participant, reservedWidth, reservedHeight, rawWidth);
    element.style.left = `${Math.round(slot.x)}px`;
    element.style.top = `${Math.round(slot.y)}px`;
    item.baseX = slot.x;
    item.baseY = slot.y;
    item.baseWidth = rawWidth;
    stylePoemWord(item, participant, lineCentersForParticipant(participant));

    return item;
  }

  function revealPoemWord(participant, index, isOpeningHalf = false) {
    const item = preparePoemWord(participant, index, isOpeningHalf);
    item.element.style.animationPlayState = "running";
    item.element.style.visibility = "visible";
    participant.wordCount = index + 1;
  }

  function scheduleNextWord(participant, sessionId, immediate = false) {
    if (participant.wordCount === participant.openingWordCount && !participant.secondHalfStarted) {
      participant.secondHalfStarted = true;
      participant.timer = setTimeout(() => {
        if (participant.generationId !== sessionId || !participant.writing || isSessionFinished) return;
        participant.timer = undefined;
        const metrics = poemLayoutMetrics();
        participant.lineCursor.y = metrics.continuationTop;
        participant.lineCursor.x = poemLeftMargin();
        void beginSecondHalf(participant, sessionId);
      }, HALF_PAUSE_MS);
      return;
    }

    if (participant.wordCount >= participant.poemWordCount) {
      participant.writing = false;
      participant.timer = undefined;
      updateControls();
      return;
    }

    const intervalMin = participant.secondHalfStarted
      ? SECOND_HALF_INTERVAL_MIN_MS
      : WORD_INTERVAL_MIN_MS;
    const intervalMax = participant.secondHalfStarted
      ? SECOND_HALF_INTERVAL_MAX_MS
      : WORD_INTERVAL_MAX_MS;
    const delay = immediate ? 0 : intervalMin + Math.random() * (intervalMax - intervalMin);
    if (participant.cvFocusTimer) clearTimeout(participant.cvFocusTimer);
    participant.cvFocusTimer = undefined;
    const anticipationMs = 550;
    if (delay > anticipationMs) {
      participant.cvFocusTimer = setTimeout(() => {
        participant.cvFocusTimer = undefined;
        if (participant.generationId !== sessionId || !participant.writing || isSessionFinished ||
            participant.pendingWord || participant.wordCount >= participant.poemWordCount) return;
        const index = participant.wordCount;
        const item = preparePoemWord(participant, index, false);
        participant.pendingWord = { index, item };
        updateCvFocusBox(participant, item, anticipationMs);
      }, delay - anticipationMs);
    }
    participant.timer = setTimeout(async () => {
      if (participant.generationId !== sessionId || !participant.writing) return;
      if (participant.cvFocusTimer) clearTimeout(participant.cvFocusTimer);
      participant.cvFocusTimer = undefined;
      clearCvFocusBox();
      void refineTypography(participant, sessionId);
      const index = participant.wordCount;
      if (participant.pendingWord?.index === index) {
        participant.pendingWord.item.element.style.animationPlayState = "running";
        participant.pendingWord.item.element.style.visibility = "visible";
        participant.wordCount = index + 1;
        participant.pendingWord = undefined;
      } else {
        revealPoemWord(participant, index, false);
      }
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
    }
    if (participant.generationId !== sessionId) return;
    updateParticipantPoemLayout(participant);
    const openingText = openingLines.join("\n");
    const openingWordLines = openingLines.map(poemWordsFrom);
    const openingWords = [];
    participant.poemLineStarts.clear();
    participant.poemLineScales.clear();
    participant.poemLineIndents.clear();
    participant.currentTypeState.family = fallbackPoem.family;
    for (const [lineIndex, words] of openingWordLines.entries()) {
      const lineStart = openingWords.length;
      if (lineIndex > 0) participant.poemLineStarts.add(lineStart);
      participant.poemLineScales.set(
        lineStart,
        poemLineFontScale(words, participant, true, poemLineIndent(openingLines[lineIndex]))
      );
      participant.poemLineIndents.set(lineStart, poemLineIndent(openingLines[lineIndex]));
      openingWords.push(...words);
    }
    participant.openingWordCount = openingWords.length;
    participant.openingText = openingText;
    participant.fallbackContinuation = usedFallback
      ? fallbackPoem.continuation
      : fallbackContinuationForParticipant(participant).join("\n");
    participant.poemWords = openingWords;
    participant.poemWordCount = openingWords.length;
    openingWords.forEach((_, index) => revealPoemWord(participant, index, true));

    participant.continuationPromise = ollamaReady
      ? requestPoemHalfWithTimeout(participant, sessionId, "continuation", openingText)
      : Promise.resolve(participant.fallbackContinuation.split(/\r?\n/));
    scheduleNextWord(participant, sessionId);
  }

  async function beginSecondHalf(participant, sessionId) {
    let continuationLines;
    try {
      continuationLines = await participant.continuationPromise;
    } catch (error) {
      if (participant.generationId !== sessionId) return;
      console.error("Could not generate the poem continuation; using an original fallback:", error);
      continuationLines = participant.fallbackContinuation.split(/\r?\n/);
    }

    if (participant.generationId !== sessionId) return;
    if (continuationLines.length !== 4) {
      continuationLines = fallbackContinuationForParticipant(participant);
    }
    const metrics = poemLayoutMetrics();
    participant.poemLineHeight = Math.max(
      42,
      Math.floor((metrics.continuationBottom - metrics.continuationTop) / continuationLines.length)
    );
    participant.poemFontScale = Math.min(
      participant.poemFontScale,
      (participant.poemLineHeight - POEM_WORD_PADDING - 1) /
        (TYPE_STATE_RANGES.fontSize[1] * TYPE_STATE_RANGES.scaleY[1] * 1.15)
    );
    participant.lineCursor.y = metrics.continuationTop;
    participant.lineCursor.x = poemLeftMargin();
    const continuationWordLines = continuationLines.map(poemWordsFrom);
    if (continuationWordLines.some((words) => !words.length)) {
      throw new Error("Poem continuation did not contain any words");
    }
    let nextWordIndex = participant.poemWords.length;
    for (const [lineIndex, words] of continuationWordLines.entries()) {
      if (lineIndex > 0) participant.poemLineStarts.add(nextWordIndex);
      participant.poemLineScales.set(
        nextWordIndex,
        poemLineFontScale(words, participant, false, poemLineIndent(continuationLines[lineIndex]))
      );
      participant.poemLineIndents.set(nextWordIndex, poemLineIndent(continuationLines[lineIndex]));
      participant.poemWords.push(...words);
      nextWordIndex += words.length;
    }
    participant.poemWordCount = participant.poemWords.length;
    scheduleNextWord(participant, sessionId, true);
  }

  async function startWritingForParticipant(participant) {
    if (!modelsReady || !participant.hasFace || participant.poemStarted || isSessionFinished) return;
    participant.generationId += 1;
    participant.wordCount = 0;
    participant.wordItems = [];
    participant.placedBoxes = [];
    updateParticipantPoemLayout(participant);
    participant.poemWords = [];
    participant.poemWordCount = 0;
    participant.poemLineStarts = new Set();
    participant.poemLineScales.clear();
    participant.poemLineIndents.clear();
    participant.openingWordCount = 0;
    participant.secondHalfStarted = false;
    participant.poemEmotion = participant.emotion;
    participant.poemEmotionIntensity = participant.intensity;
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
    participant.poemStarted = true;
    participant.writing = true;
    participant.element.hidden = false;
    participant.contentElement.replaceChildren();
    participant.controller = new AbortController();

    void beginPoem(participant, participant.generationId);
    updateControls();
  }

  async function startWritingAll() {
    const targets = participants.filter((participant) =>
      participant.hasFace && !participant.poemStarted
    );
    if (!modelsReady || !targets.length || isStarting || isSessionFinished) return;
    isStarting = true;
    if (openingOverlay) openingOverlay.hidden = true;
    updateControls();
    try {
      for (const participant of targets) await startWritingForParticipant(participant);
    } finally {
      isStarting = false;
      updateControls();
    }
  }

  function clearAll() {
    isStarting = false;
    clearCvFocusBox();
    if (openingOverlay) openingOverlay.hidden = false;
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
    for (const hold of handHoldState) {
      hold.gesture = null;
      hold.startTime = 0;
      hold.lastSeenTime = 0;
      hold.pinchFrames = 0;
      hold.releaseFrames = 0;
      hold.triggered = false;
      hold.isPinching = false;
      hold.lastReleaseTime = 0;
    }
    doubleThumbStartTime = 0;
    doubleThumbLastSeenTime = 0;
    doubleThumbTriggered = false;
    doubleThumbLastCenters = [];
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

    const hasContent = participants.some((participant) =>
      participant.poemStarted || participant.wordCount > 0
    ) || keepsakes.length > 0;
    const distinctHands = hands.length === 2 &&
      Math.hypot(
        hands[0].center.x - hands[1].center.x,
        hands[0].center.y - hands[1].center.y
      ) > 0.08;
    const rawBothThumbsUp = hands.length === 2 &&
      hasContent &&
      distinctHands &&
      isThumbUpGesture(hands[0]) &&
      isThumbUpGesture(hands[1]);

    if (doubleThumbStartTime > 0 &&
        now - doubleThumbLastSeenTime > 450) {
      doubleThumbStartTime = 0;
      doubleThumbLastSeenTime = 0;
      doubleThumbTriggered = false;
      doubleThumbLastCenters = [];
    }

    if (rawBothThumbsUp) {
      doubleThumbLastSeenTime = now;
      if (doubleThumbStartTime === 0) {
        doubleThumbStartTime = now;
        doubleThumbTriggered = false;
      }
      doubleThumbLastCenters = hands.slice(0, 2).map((hand) => hand.center);
    }

    if (doubleThumbStartTime > 0 &&
        now - doubleThumbLastSeenTime <= 450) {
      for (let i = 0; i < 2; i++) {
        handHoldState[i].gesture = null;
        handHoldState[i].triggered = false;
        handHoldState[i].startTime = 0;
        handHoldState[i].lastSeenTime = 0;
      }
      const progress = Math.min(1, (now - doubleThumbStartTime) / JUDGE_HOLD_MS);

      for (let i = 0; i < 2; i++) {
        const cursor = handCursors[i];
        if (!cursor) continue;
        cursor.hidden = false;
        const center = doubleThumbLastCenters[i];
        if (center) {
          cursor.style.left = `${center.x * 100}%`;
          cursor.style.top = `${center.y * 100}%`;
        }
        const hue = 0;
        cursor.style.setProperty("--cursor-hue", String(hue));
        const ringFill = cursor.querySelector(".progress-ring-fill");
        if (ringFill) {
          ringFill.style.stroke = "#ffffff";
          ringFill.style.strokeDashoffset = RING_CIRCUMFERENCE * (1 - progress);
        }
      }

      if (progress >= 1 && !doubleThumbTriggered) {
        doubleThumbTriggered = true;
        void finishInteraction();
      }
      return;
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
        const hue = 0;
        cursor.style.setProperty("--cursor-hue", String(hue));
      }

      const ringFill = cursor?.querySelector(".progress-ring-fill");

      const openness = handOpenness(hand.landmarks) ?? 0;
      const thumbUp = isThumbUpGesture(hand);
      const isPalmOpen =
        !pinching &&
        !isClosedFist(hand.landmarks) &&
        !thumbUp &&
        (hand.gesture === "Open_Palm" || openness > 0.72);

      const effectiveGesture = pinching
        ? "Pinch"
        : isPalmOpen
          ? "Open_Palm"
          : thumbUp
            ? "Thumb_Up"
            : hand.gesture;

      if (pinching) {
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
          if (ringFill) ringFill.style.stroke = "hsl(0 0% 74%)";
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
    try {
      await Promise.allSettled(
        Object.keys(typefaceStacks).map((family) =>
          document.fonts.load('400 48px "' + family + '"')
        )
      );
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
        numHands: 2,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.45
      });

      modelsReady = true;
      updateControls();
      ollamaReady = await checkOllama();
      await startCamera();
    } catch (error) {
      if (openingStatus) openingStatus.textContent = `Tracking setup failed: ${error.message}`;
      console.error("Could not initialize face and hand tracking:", error);
    }
  }

  async function startCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30, max: 30 } },
        audio: false
      });
      video.srcObject = stream;
      video.addEventListener("loadeddata", predictWebcam, { once: true });
    } catch (error) {
      if (openingStatus) openingStatus.textContent = `Camera unavailable: ${error.message}`;
      console.error("Could not start the webcam:", error);
    }
  }

  function predictWebcam() {
    const nowInMs = performance.now();
    if (nowInMs - lastCvSyncAt >= 60) {
      lastCvSyncAt = nowInMs;
      syncCvFocusBoxPosition(nowInMs);
    }
    if (video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      let faces = [];

      if (nowInMs - lastFaceTrackingAt >= 180) {
        lastFaceTrackingAt = nowInMs;
        const faceResults = faceLandmarker.detectForVideo(video, nowInMs);
        faces = faceResults.faceLandmarks.slice(0, 1).map((landmarks, index) => ({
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
      }

      if (nowInMs - lastGestureTrackingAt >= 35) {
        lastGestureTrackingAt = nowInMs;
        const gestureResults = gestureRecognizer.recognizeForVideo(video, nowInMs);
        const detectedHands = matchHandsToFaces(gestureResults, faces.length
          ? faces
          : participants.filter((participant) => participant.trackCenter).map((participant) => ({
              participant,
              center: participant.trackCenter,
              landmarks: participant.landmarks,
              blendshapes: []
            })));
        const hasTwoHands = detectedHands.length === 2;
        const handDistance = hasTwoHands
          ? Math.hypot(
              detectedHands[0].center.x - detectedHands[1].center.x,
              detectedHands[0].center.y - detectedHands[1].center.y
            )
          : 0;
        const targetStretch = hasTwoHands
          ? clamp((handDistance - 0.18) / 0.55, 0, 1)
          : 0.5;
        for (const participant of participants) {
          if (!participant.poemStarted && participant.wordCount === 0) continue;
          participant.twoHandStretch +=
            (targetStretch - participant.twoHandStretch) * 0.28;
          participant.twoHandActive = hasTwoHands ||
            Math.abs(participant.twoHandStretch - 0.5) > 0.012;
          if (participant.wordCount > 0) {
            participant.lastHandStyleAt = nowInMs;
            styleAllPoemWords(participant);
          }
        }
        for (const face of faces) {
          recordCueSample(face.participant, face.blendshapes, face.center, detectedHands);
        }
        drawHandSkeletons(detectedHands);
        updateHandCursorAndGestures(detectedHands);
      }

      for (const participant of participants) {
        const hand = participant.hand;
        participant.hasHand = Boolean(hand);
        if (!participant.element.hidden && participant.wordCount > 0 &&
            nowInMs - participant.lastHandStyleAt >= 90) {
          participant.lastHandStyleAt = nowInMs;
          styleAllPoemWords(participant);
        }
      }
      if (nowInMs - lastCollisionTime >= 100) {
        lastCollisionTime = nowInMs;
        resolveWordMerges();
        resolveAllCollisions();
      }
      for (const participant of participants) participant.hand = undefined;
      updateLiveReadout();
      updateControls();
    }

    requestAnimationFrame(predictWebcam);
  }

  window.addEventListener("keydown", (event) => {
    if (event.code === "Space" && document.activeElement?.tagName !== "INPUT") {
      event.preventDefault();
      if (isSessionFinished) restartInteraction();
      else void startWritingAll();
    }
  });

  if (openingStartButton) openingStartButton.addEventListener("click", startWritingAll);
  if (finaleRestartButton) finaleRestartButton.addEventListener("click", restartInteraction);

  const logoImage = document.querySelector(".brand-logo img");
  if (logoImage) {
    if (logoImage.complete) updateHeaderHeight();
    logoImage.addEventListener("load", updateHeaderHeight);
  }
  window.addEventListener("resize", () => {
    updateHeaderHeight();
    reflowExistingWords();
  });

  setupAI();
}

initInstallation();