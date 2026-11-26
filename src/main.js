import { FaceLandmarker, GestureRecognizer, FilesetResolver } from "@mediapipe/tasks-vision";

const stage = document.getElementById("stage");
const video = document.getElementById("webcam");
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

const ARTWORK_MORPH_DELAY_MS = 1500;
const ARTWORK_TRANSITION_MS = 900;

// Hold durations (in ms)
const SUMMON_HOLD_MS = 4000;
const JUDGE_HOLD_MS = 1200;
const FLICKER_GRACE_MS = 350;

// Pinch hysteresis: tighter threshold to grab, wider threshold to release cleanly
const PINCH_GRAB_THRESHOLD = 0.048;
const PINCH_RELEASE_THRESHOLD = 0.074;
const PINCH_COOLDOWN_MS = 300;
const RING_CIRCUMFERENCE = 2 * Math.PI * 26;

const participants = Array.from(document.querySelectorAll(".face-text")).map((element, index) => ({
  index,
  element,
  artworkElement: element.querySelector(".font-artwork"),
  hasFace: false,
  hasHand: false,
  emotion: "CALM",
  intensity: 0,
  emotionScores: {},
  openness: 0.45,
  stretchX: 1, // Controlled by two-hand distance (4.1)
  landmarks: null,
  trackCenter: null,
  pos: { x: index === 0 ? 0.34 : 0.66, y: 0.44 },
  manuallyPlaced: false,
  isGrabbed: false,
  grabHandSlot: undefined,
  remixCount: 0,
  writing: false,
  completed: false,
  timer: undefined,
  artworkTransitionTimer: undefined,
  controller: undefined,
  generationId: 0,
  artworkReady: false,
  artworkEmotion: undefined,
  artworkIntensity: 0,
  error: undefined
}));

// Keepsake items stamped on screen (interactive & collidable!)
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
let lastCollisionTime = 0;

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

// 2) Whole-Face Multi-Zone Emotion Detection (Mouth + Cheeks + Nose + Eyes + Brows)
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

  // Composite whole-face emotion scores
  const rawScores = {
    // JOY: Duchenne smile (mouth corners + cheek lift)
    JOY: smile * 0.72 + cheekSquint * 0.38,

    // WOW: Wide eyes + open jaw + raised outer brows
    WOW: eyeWide * 0.45 + jawOpen * 0.4 + browOuterUp * 0.25,

    // ANGER: Requires lower-face tension (pressed lips / jaw thrust / sneer) combined with furrowed brow/squint
    ANGER: (browDown * 0.45 + eyeSquint * 0.2) * (0.4 + Math.min(1, (mouthPress + jawForward + noseSneer) * 1.4)),

    // DISGUST: Mid-face & upper lip (nose wrinkle + upper lip curl) — works even if eyebrows are hidden!
    DISGUST: noseSneer * 0.65 + mouthUpperUp * 0.45 + eyeSquint * 0.15,

    // FEAR: Wide eyes + horizontal lip stretch + inner brow raise
    FEAR: eyeWide * 0.45 + mouthStretch * 0.5 + browInnerUp * 0.3,

    // SAD: Drooping mouth corners + lower lip pull + inner brow raise (not triggered by brows alone)
    SAD: mouthFrown * 0.6 + mouthLowerDown * 0.25 + browInnerUp * 0.35,

    // FOCUS: Squinting eyes + mild brow furrow while mouth stays neutral/relaxed
    FOCUS: (eyeSquint * 0.55 + browDown * 0.4) * Math.max(0, 1 - (smile + mouthFrown + jawOpen) * 1.8)
  };

  // Smooth scores across frames so expressions feel natural and stable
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

  // 1) Only auto-follow head if the user has NEVER pinched & placed the text block
  if (!manuallyPlaced && !isGrabbed && landmarks) {
    const center = faceCenter(landmarks);
    const targetX = Math.max(0.18, Math.min(0.82, center.x));
    const targetY = Math.max(0.16, Math.min(0.82, center.y - 0.18));
    pos.x += (targetX - pos.x) * 0.22;
    pos.y += (targetY - pos.y) * 0.22;
  }

  const baseScale = (0.84 + intensity * 0.38) * (0.76 + openness * 0.56);
  const scaleX = baseScale * stretchX;
  const scaleY = baseScale;

  element.style.left = `${pos.x * 100}%`;
  element.style.top = `${pos.y * 100}%`;
  element.style.setProperty("--ink-contrast", (0.85 + openness * 0.55).toFixed(2));
  element.style.transform = `translate(-50%, -50%) scale(${scaleX.toFixed(3)}, ${scaleY.toFixed(3)})`;
  element.classList.toggle("is-grabbed", isGrabbed);

  const label = element.querySelector(".participant-label");
  const statusTag = isGrabbed
    ? " · MOVING"
    : participant.remixCount > 0
      ? ` · REMIX #${participant.remixCount}`
      : manuallyPlaced
        ? " · PINNED"
        : "";
  label.textContent = `P${participant.index + 1} · ${emotion}${statusTag}`;
}

function updateKeepsakeTransform(k) {
  k.element.style.left = `${k.pos.x * 100}%`;
  k.element.style.top = `${k.pos.y * 100}%`;
  k.element.style.transform = `translate(-50%, -50%) scale(${k.scale})`;
  k.element.classList.toggle("is-grabbed", k.isGrabbed);
}

// 3) Unified Collision & Conflict Engine (Two-Person OR Solo Active vs. Keepsake!)
function resolveAllCollisions() {
  const collidables = [];

  for (const p of participants) {
    if (!p.element.hidden && p.artworkReady) {
      collidables.push({
        type: "participant",
        ref: p,
        element: p.element,
        artworkElement: p.artworkElement,
        pos: p.pos,
        emotion: p.emotion,
        intensity: p.intensity,
        labelPrefix: `P${p.index + 1}`
      });
    }
  }

  for (const k of keepsakes) {
    collidables.push({
      type: "keepsake",
      ref: k,
      element: k.element,
      artworkElement: k.artworkElement,
      pos: k.pos,
      emotion: k.emotion,
      intensity: k.intensity,
      labelPrefix: k.labelPrefix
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

      if (overlapX > 16 && overlapY > 16) {
        // Repel both items smoothly apart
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
        if (now - lastCollisionTime > 950) {
          lastCollisionTime = now;
          a.element.classList.remove("is-colliding");
          b.element.classList.remove("is-colliding");
          void a.element.offsetWidth;
          a.element.classList.add("is-colliding");
          b.element.classList.add("is-colliding");

          const conflictTitle = a.type === "keepsake" || b.type === "keepsake"
            ? `💥 Artwork collision! ${a.emotion} met your past ${b.emotion}`
            : `💥 P1 & P2 collided! Blending ${a.emotion} × ${b.emotion}`;
          showToast(conflictTitle);
        }
      }
    }
  }
}

function stampKeepsake(participant) {
  if (!participant.artworkReady) {
    showToast("Wait for your font artwork before keeping it with 👍");
    return;
  }

  settleArtworkTransition(participant.artworkElement, participant);
  const clone = participant.element.cloneNode(true);
  clone.removeAttribute("id");
  clone.classList.remove("face-text", "is-grabbed", "is-colliding");
  clone.classList.add("keepsake-item");

  // Offset slightly so the next generated text doesn't immediately overlap
  const keptPos = {
    x: Math.max(0.16, Math.min(0.84, participant.pos.x)),
    y: Math.max(0.16, Math.min(0.84, participant.pos.y))
  };

  const label = clone.querySelector(".participant-label");
  if (label) label.textContent = `★ KEPT · P${participant.index + 1} (${participant.emotion})`;
  keepsakeLayer.appendChild(clone);

  const keepsakeObj = {
    element: clone,
    artworkElement: clone.querySelector(".font-artwork"),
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
  // Place next active text in a fresh spot so user can collide them if they want!
  participant.pos.x = keptPos.x < 0.5 ? 0.68 : 0.32;
  participant.pos.y = 0.36;
  participant.manuallyPlaced = false;
  showToast("👍 Font artwork kept! Hold ✋ for a new design, then collide them with 🤏!");
}

function remixParticipant(participant) {
  if (!participant.artworkReady && !participant.writing) {
    showToast("Nothing to remix yet — hold ✋ for 4s to summon a font!");
    return;
  }

  participant.remixCount += 1;
  participant.element.classList.add("is-discarding");
  showToast(`👎 Tough crowd! Remixing P${participant.index + 1} with new attitude…`);

  setTimeout(() => {
    participant.element.classList.remove("is-discarding");
    resetParticipantSession(participant, false);
    if (participant.hasFace) {
      void startWritingForParticipant(participant);
    }
  }, 520);
}

// 4.2) Double Thumbs Up: Complete Interaction & Show Finale Poster
function finishInteraction() {
  if (isSessionFinished) return;
  isSessionFinished = true;
  isPaused = true;

  for (const p of participants) {
    if (p.timer) clearTimeout(p.timer);
    p.timer = undefined;
    p.controller?.abort();
    p.writing = false;
    p.element.classList.remove("is-generating");
    p.isGrabbed = false;
  }
  for (const cursor of handCursors) cursor.hidden = true;

  stage.classList.add("is-finished");
  finaleOverlay.hidden = false;
  showToast("👍👍 Interaction finished! Your typographic poster is complete.");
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
  if (participant.artworkTransitionTimer) clearTimeout(participant.artworkTransitionTimer);
  participant.timer = undefined;
  participant.artworkTransitionTimer = undefined;
  participant.artworkElement.replaceChildren();
  participant.artworkElement.classList.remove("is-morphing");
  participant.artworkReady = false;
  participant.artworkDesign = undefined;
  participant.artworkEmotion = undefined;
  participant.artworkIntensity = 0;
  participant.writing = false;
  participant.completed = false;
  participant.error = undefined;
  participant.element.classList.remove("is-generating");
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
  writeButton.disabled = !modelsReady || !selectedModel || !canStart ||
    isPaused || isStarting || isSessionFinished;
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
    updateStatus(`Designing font artwork (${active} active)`, true);
    showToast("✨ Creating your type… Pinch 🤏 to move · 🙌 Width · 👍 Keep · 👍👍 Finish");
    return;
  }

  const completed = participants.filter((participant) => participant.completed).length;
  const failed = participants.find((participant) => participant.error);
  if (failed) {
    updateStatus(`P${failed.index + 1}: ${failed.error}`);
    return;
  }
  if (completed) {
    updateStatus("Font artwork ready · 👍 Keep · 👎 Remix · 👍👍 Finish", true);
    showToast("Font ready! 👍 Keep & layer · 👎 Remix · 👍👍 Finish");
  }
}

async function checkOllama() {
  const model = modelInput.value.trim();
  selectedModel = undefined;
  if (!model) {
    updateStatus("Enter a local model name in ⚙ Studio");
    updateControls();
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
      updateStatus(`Vision model "${model}" missing (installed: ${available})`);
      return false;
    }

    selectedModel = installedModel.name;
    const detailsResponse = await fetch("/api/ollama/api/show", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: selectedModel })
    });
    if (!detailsResponse.ok) throw new Error(`Ollama model details returned ${detailsResponse.status}`);
    const details = await detailsResponse.json();
    if (Array.isArray(details.capabilities) && !details.capabilities.includes("vision")) {
      const incapableModel = selectedModel;
      selectedModel = undefined;
      updateStatus(`"${incapableModel}" cannot read images · choose a vision model such as llava`);
      return false;
    }

    updateStatus(`Local vision model ready · ${selectedModel}`, true);
    return true;
  } catch (error) {
    selectedModel = undefined;
    updateStatus("Local Ollama unavailable · start Ollama and choose a vision model");
    console.error("Could not connect to the local Ollama vision model:", error);
    return false;
  } finally {
    updateControls();
  }
}

function buildArtworkPrompt(participant, mood) {
  const faceX = Math.round((participant.trackCenter?.x ?? 0.5) * 100);
  const previousArtwork = participant.artworkDesign
    ? `Keep continuity with the previous design: ${JSON.stringify(participant.artworkDesign)}. Evolve it subtly.`
    : "";
  const remixInstruction = participant.remixCount > 0
    ? `This is remix ${participant.remixCount}. Make a bold, playful new interpretation rather than repeating the previous design.`
    : "";
  return [
    "You are an imaginative type designer creating a distinctive font-art direction from the attached live camera frame.",
    `Focus on person ${participant.index + 1}, whose face is near ${faceX}% across the mirrored preview. Look at their visible expression and visible clothing: colors, silhouette, material and patterns. Do not identify them or infer sensitive personal traits. Expression is only a visual cue, not proof of inner feelings.`,
    `Their current visible expression is ${mood.emotion.toLowerCase()} (estimated intensity ${mood.intensity.toFixed(2)}).`,
    "Invent surprising visual associations from their outfit and expression. Make an exciting, highly expressive type design, not a basic font. Explore dramatic serif contrast, flared or slab serifs, blackletter, unusual glyphs, tilted baselines, tight or expansive tracking, layered outlines, and bold color. Make deliberate, coherent choices rather than applying every effect.",
    `Choose exactly one positive or neutral English word that fits the visual vibe. It must come from this safe word list; do not invent other words: ${safeFontWords.join(", ")}. Never use insults, profanity, slurs, sexual terms, or words judging the person.`,
    `Choose a short, safe artwork title from this list: ${safeDesignTitles.join(", ")}.`,
    `Choose a distinctive supporting glyph pair from: ${glyphSets.join(", ")}.`,
    "Return only a compact JSON font-design object. Choose serif style hairline, flared, slab, blackletter, or none; weight 400–900; angle -12 to 12 degrees; letterSpacing -12 to 24. Also set family, two hex colors, texture, safe direction title, safe word, glyph pair, and italic. No markdown.",
    remixInstruction,
    previousArtwork
  ].filter(Boolean).join(" ");
}

function captureCameraFrame() {
  if (!video.videoWidth || !video.videoHeight) {
    throw new Error("The camera frame is not ready yet");
  }
  const scale = Math.min(1, 512 / video.videoWidth);
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Could not prepare the local camera frame");
  context.translate(canvas.width, 0);
  context.scale(-1, 1);
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.68).split(",")[1];
}

const fontFamilies = {
  editorial: '"Bodoni Moda", "DM Serif Display", serif',
  gothic: '"UnifrakturCook", "DM Serif Display", serif',
  street: '"Bungee", "Space Grotesk", sans-serif',
  glitch: '"Rubik Glitch", "Climate Crisis", sans-serif',
  playful: '"Climate Crisis", "Space Grotesk", sans-serif',
  mono: '"IBM Plex Mono", monospace'
};
const serifFamilies = {
  hairline: '"Bodoni Moda", "DM Serif Display", serif',
  flared: '"DM Serif Display", "Bodoni Moda", serif',
  slab: '"Roboto Slab", "DM Serif Display", serif',
  blackletter: '"UnifrakturCook", "DM Serif Display", serif',
  none: undefined
};
const safeFontWords = [
  "Radiant", "Unbound", "Velvet", "Electric", "Bloom", "Orbit", "Brave", "Luminous",
  "Rebel", "Daring", "Golden", "Serene", "Magnetic", "Vivid", "Wonder", "Grace",
  "Dreamer", "Flourish", "Wildflower", "Resonance", "Maverick", "Curious", "Limitless",
  "Stellar", "Fearless", "Creative", "Bold", "Kind", "Free", "Glow", "Momentum"
];
const safeDesignTitles = [
  "Velvet Orbit", "Electric Bloom", "Golden Static", "Soft Thunder", "Moonlit Mosaic",
  "Neon Orchard", "Silver Current", "Wildflower Frequency", "Copper Daydream", "Prism Drift",
  "Quiet Voltage", "Frosted Velvet", "Lunar Current", "Sunlit Static", "Stellar Thread",
  "Amber Echo", "Satin Meteor", "Lucid Spark", "Astral Bloom", "Rose Quartz Rhythm",
  "Velvet Frequency", "Midnight Circuit"
];
const glyphSets = ["Æ Ø", "ß Æ", "Ж Ω", "Þ Ø", "Å Œ", "Ω Δ", "ƒ ø", "Œ æ"];
const artworkTextures = new Set(["clean", "distressed", "ornate", "electric", "etched"]);
const serifStyles = new Set(Object.keys(serifFamilies));
const svgNamespace = "http://www.w3.org/2000/svg";
const fontDesignFormat = {
  type: "object",
  properties: {
    family: { type: "string", enum: Object.keys(fontFamilies) },
    primary: { type: "string", pattern: "^#[0-9a-fA-F]{6}$" },
    accent: { type: "string", pattern: "^#[0-9a-fA-F]{6}$" },
    texture: { type: "string", enum: [...artworkTextures] },
    direction: { type: "string", enum: safeDesignTitles },
    word: { type: "string", enum: safeFontWords },
    glyphs: { type: "string", enum: glyphSets },
    serif: { type: "string", enum: [...serifStyles] },
    weight: { type: "integer", minimum: 400, maximum: 900 },
    angle: { type: "integer", minimum: -12, maximum: 12 },
    letterSpacing: { type: "integer", minimum: -12, maximum: 24 },
    italic: { type: "boolean" }
  },
  required: [
    "family", "primary", "accent", "texture", "direction", "word", "glyphs",
    "serif", "weight", "angle", "letterSpacing", "italic"
  ],
  additionalProperties: false
};

function parseFontDesign(responseText) {
  const start = responseText.indexOf("{");
  const end = responseText.lastIndexOf("}");
  if (start < 0 || end <= start) {
    throw new Error("The local model returned no JSON font design");
  }

  let design;
  try {
    design = JSON.parse(responseText.slice(start, end + 1));
  } catch {
    throw new Error("The local model returned invalid JSON for the font design");
  }

  if (!design || typeof design !== "object" || Array.isArray(design) ||
      !fontFamilies[design.family] ||
      !/^#[\da-f]{6}$/iu.test(design.primary) ||
      !/^#[\da-f]{6}$/iu.test(design.accent) ||
      !artworkTextures.has(design.texture) ||
      typeof design.word !== "string" ||
      !safeFontWords.some((word) => word.toLowerCase() === design.word.toLowerCase()) ||
      !glyphSets.includes(design.glyphs) ||
      !serifStyles.has(design.serif) ||
      typeof design.direction !== "string" ||
      !safeDesignTitles.some((title) => title.toLowerCase() === design.direction.toLowerCase()) ||
      !Number.isFinite(design.weight) ||
      !Number.isInteger(design.angle) ||
      !Number.isInteger(design.letterSpacing) ||
      typeof design.italic !== "boolean") {
    throw new Error("The local model returned an incomplete font design");
  }

  const direction = safeDesignTitles.find((title) =>
    title.toLowerCase() === design.direction.toLowerCase()
  );
  const word = safeFontWords.find((safeWord) =>
    safeWord.toLowerCase() === design.word.toLowerCase()
  );

  return {
    family: design.family,
    primary: design.primary,
    accent: design.accent,
    texture: design.texture,
    word,
    glyphs: design.glyphs,
    serif: design.serif,
    direction,
    weight: Math.max(400, Math.min(900, Math.round(design.weight))),
    angle: Math.max(-12, Math.min(12, design.angle)),
    letterSpacing: Math.max(-12, Math.min(24, design.letterSpacing)),
    italic: design.italic
  };
}

function createSvgElement(name, attributes = {}, text) {
  const element = document.createElementNS(svgNamespace, name);
  for (const [attribute, value] of Object.entries(attributes)) {
    element.setAttribute(attribute, String(value));
  }
  if (text !== undefined) element.textContent = text;
  return element;
}

function renderFontSpecimen(design) {
  const svg = createSvgElement("svg", {
    xmlns: svgNamespace,
    width: 900,
    height: 600,
    viewBox: "0 0 900 600"
  });
  const defs = createSvgElement("defs");
  const gradient = createSvgElement("linearGradient", { id: "ink", x1: "0", y1: "0", x2: "1", y2: "1" });
  gradient.append(
    createSvgElement("stop", { offset: "0%", "stop-color": design.primary }),
    createSvgElement("stop", { offset: "100%", "stop-color": design.accent })
  );
  defs.append(gradient);
  svg.append(defs);

  const family = serifFamilies[design.serif] ?? fontFamilies[design.family];
  const sharedText = {
    "text-anchor": "middle",
    "font-family": family,
    "font-weight": design.weight,
    "font-style": design.italic ? "italic" : "normal"
  };

  svg.append(
    createSvgElement("rect", {
      x: 38, y: 38, width: 824, height: 524, rx: design.texture === "ornate" ? 4 : 28,
      fill: "none", stroke: design.accent, "stroke-width": design.texture === "etched" ? 2 : 1,
      opacity: 0.72
    }),
    createSvgElement("circle", { cx: 450, cy: 272, r: 184, fill: "none", stroke: design.primary, "stroke-width": 1, opacity: 0.18 }),
    createSvgElement("path", {
      d: "M95 105h72 M733 495h72 M104 480l28-28 M768 120l28-28",
      fill: "none", stroke: design.accent, "stroke-width": 4, "stroke-linecap": "round", opacity: 0.8
    })
  );

  if (design.texture === "distressed" || design.texture === "electric") {
    svg.append(
      createSvgElement("path", {
        d: design.texture === "distressed"
          ? "M166 204l88-14 M618 336l106-19 M316 366l52-9"
          : "M178 306l34-24 18 10 27-35 M654 239l28-19 18 12 23-31",
        fill: "none", stroke: design.accent, "stroke-width": 5, "stroke-linecap": "square", opacity: 0.75
      })
    );
  } else if (design.texture === "ornate") {
    svg.append(
      createSvgElement("circle", { cx: 450, cy: 260, r: 202, fill: "none", stroke: design.accent, "stroke-width": 2, opacity: 0.5 }),
      createSvgElement("circle", { cx: 450, cy: 260, r: 212, fill: "none", stroke: design.primary, "stroke-width": 1, opacity: 0.35 })
    );
  } else if (design.texture === "etched") {
    for (let x = 170; x <= 730; x += 28) {
      svg.append(createSvgElement("line", {
        x1: x, y1: 500, x2: x + 12, y2: 488,
        stroke: design.accent, "stroke-width": 1, opacity: 0.45
      }));
    }
  }

  if (design.family === "glitch") {
    svg.append(
      createSvgElement("text", {
        ...sharedText, x: 442, y: 300, "font-size": 190,
        fill: design.accent, opacity: 0.7
      }, design.word.toUpperCase()),
      createSvgElement("text", {
        ...sharedText, x: 458, y: 300, "font-size": 190,
        fill: design.primary, opacity: 0.6
      }, design.word.toUpperCase())
    );
  }

  const wordAttributes = {
    ...sharedText,
    x: 450, y: 300, "font-size": design.word.length > 9 ? 145 : design.word.length > 6 ? 178 : 220,
    fill: "url(#ink)", stroke: design.texture === "etched" ? design.accent : "none",
    "stroke-width": design.texture === "etched" ? 2 : 0,
    "paint-order": "stroke fill", "letter-spacing": design.letterSpacing,
    textLength: 690, lengthAdjust: "spacingAndGlyphs"
  };
  if (design.angle) wordAttributes.transform = `rotate(${design.angle} 450 280)`;

  svg.append(
    createSvgElement("text", wordAttributes, design.word.toUpperCase()),
    createSvgElement("text", {
      ...sharedText, x: 450, y: 394, "font-size": 36,
      fill: design.accent, "letter-spacing": design.family === "mono" ? 5 : 2,
      textLength: 650, lengthAdjust: "spacingAndGlyphs"
    }, `Aa Bb  ·  ${design.glyphs}  ·  0123`),
    createSvgElement("line", {
      x1: 330, y1: 438, x2: 570, y2: 438,
      stroke: design.primary, "stroke-width": 2, opacity: 0.75
    }),
    createSvgElement("text", {
      x: 450, y: 486, "text-anchor": "middle",
      "font-family": '"Space Grotesk", sans-serif',
      "font-size": 19, "font-weight": 600,
      fill: design.accent, "letter-spacing": 4
    }, design.direction.toUpperCase())
  );

  return svg;
}

function settleArtworkTransition(artworkElement, participant) {
  const incoming = artworkElement.querySelector(".font-artwork-image.is-incoming");
  if (participant?.artworkTransitionTimer) clearTimeout(participant.artworkTransitionTimer);
  if (incoming) {
    for (const image of artworkElement.querySelectorAll(".font-artwork-image")) {
      if (image !== incoming) image.remove();
    }
    incoming.classList.remove("is-incoming");
    incoming.classList.add("is-current");
  }
  artworkElement.classList.remove("is-morphing");
  if (participant) participant.artworkTransitionTimer = undefined;
}

function showArtwork(participant, design, mood) {
  const artworkImage = renderFontSpecimen(design);
  artworkImage.classList.add("font-artwork-image");
  artworkImage.setAttribute("role", "img");
  artworkImage.setAttribute(
    "aria-label",
    `Original ${design.word} font specimen (${design.direction}), inspired by a ${mood.emotion.toLowerCase()} expression`
  );

  settleArtworkTransition(participant.artworkElement, participant);
  const current = participant.artworkElement.querySelector(".font-artwork-image");
  if (!current) {
    artworkImage.classList.add("is-current");
    participant.artworkElement.append(artworkImage);
  } else {
    artworkImage.classList.add("is-incoming");
    participant.artworkElement.append(artworkImage);
    requestAnimationFrame(() => participant.artworkElement.classList.add("is-morphing"));
    participant.artworkTransitionTimer = setTimeout(
      () => settleArtworkTransition(participant.artworkElement, participant),
      ARTWORK_TRANSITION_MS
    );
  }

  participant.artworkDesign = design;
  participant.artworkEmotion = mood.emotion;
  participant.artworkIntensity = mood.intensity;
  participant.artworkReady = true;
  participant.element.classList.remove("is-generating");
}

function queueArtworkMorph(participant) {
  if (!participant.artworkReady || isPaused || isSessionFinished) return;
  const changed = participant.emotion !== participant.artworkEmotion ||
    Math.abs(participant.intensity - participant.artworkIntensity) >= 0.24;
  if (!changed || participant.writing || participant.timer) return;

  participant.timer = setTimeout(() => {
    participant.timer = undefined;
    if (isPaused || isSessionFinished || participant.writing) return;
    const stillChanged = participant.emotion !== participant.artworkEmotion ||
      Math.abs(participant.intensity - participant.artworkIntensity) >= 0.24;
    if (!stillChanged) return;
    participant.writing = true;
    participant.error = undefined;
    participant.element.classList.add("is-generating");
    void generateArtwork(participant, participant.generationId);
    updateControls();
    updateSessionStatus();
  }, ARTWORK_MORPH_DELAY_MS);
}

async function generateArtwork(participant, sessionId) {
  const controller = new AbortController();
  participant.controller = controller;
  const mood = { emotion: participant.emotion, intensity: participant.intensity };
  try {
    const cameraImage = captureCameraFrame();
    const response = await fetch("/api/ollama/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        model: selectedModel ?? modelInput.value.trim(),
        prompt: buildArtworkPrompt(participant, mood),
        images: [cameraImage],
        format: fontDesignFormat,
        stream: false,
        options: {
          num_predict: 192,
          repeat_penalty: 1.15,
          temperature: 0.78
        }
      })
    });

    if (!response.ok) {
      throw new Error(`Ollama returned ${response.status}: ${await response.text()}`);
    }
    const payload = await response.json();
    if (payload.error) throw new Error(payload.error);
    if (participant.generationId !== sessionId) return;
    if (typeof payload.response !== "string") {
      throw new Error("Ollama returned no font design");
    }
    showArtwork(participant, parseFontDesign(payload.response), mood);
  } catch (error) {
    if (error.name !== "AbortError" && participant.generationId === sessionId) {
      participant.error = error.message || "Font image generation failed";
    }
  } finally {
    if (participant.controller === controller) participant.controller = undefined;
    if (participant.generationId === sessionId) {
      participant.writing = false;
      participant.completed = participant.artworkReady;
      participant.element.classList.remove("is-generating");
      updateControls();
      updateSessionStatus();
      if (!participant.error) queueArtworkMorph(participant);
    }
  }
}

async function startWritingForParticipant(participant) {
  if (!modelsReady || !participant.hasFace || participant.writing || isPaused || isSessionFinished) return;
  showToast(`Designing a font from P${participant.index + 1}'s vibe…`);
  if (!await checkOllama()) return;

  participant.generationId += 1;
  participant.error = undefined;
  participant.completed = false;
  participant.writing = true;
  participant.element.hidden = false;
  participant.element.classList.add("is-generating");
  void generateArtwork(participant, participant.generationId);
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
  showToast("Reading your look and designing custom fonts…");
  try {
    if (!await checkOllama()) return;
    for (const participant of targets) {
      participant.generationId += 1;
      participant.error = undefined;
      participant.completed = false;
      participant.writing = true;
      participant.element.hidden = false;
      participant.element.classList.add("is-generating");
      void generateArtwork(participant, participant.generationId);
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
      queueArtworkMorph(participant);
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
  showToast("Stage cleared · Hold ✋ for 4s to start");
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

  // Check for 4.2: Double Thumbs Up (both hands showing Thumb_Up simultaneously)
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

  // Check for 4.1: Two-hand horizontal spread (when 1 person uses both hands to widen/narrow text)
  const twoHandsInFrame = hands.length === 2 && detectedFaceCount <= 1;
  const anyHandPinching = hands.some((h, idx) => updatePinchState(h, idx, now));

  if (twoHandsInFrame && !anyHandPinching &&
      hands[0].gesture !== "Thumb_Up" && hands[0].gesture !== "Thumb_Down" &&
      hands[1].gesture !== "Thumb_Up" && hands[1].gesture !== "Thumb_Down") {
    const spanX = Math.abs(hands[0].center.x - hands[1].center.x);
    // Map horizontal span (0.12 -> 0.72) to stretchX (0.62 narrow -> 1.75 wide)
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
      // Ensure anything grabbed by this missing hand is released cleanly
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

    // 1 & 3) Pinch & Drag active text OR keepsake text (releases cleanly when fingers open!)
    if (pinching) {
      badge.textContent = "🤏";
      ringFill.style.strokeDashoffset = RING_CIRCUMFERENCE;
      hold.gesture = null;

      // Check if this hand slot is already holding a participant block or a keepsake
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
      // Cleanly drop whatever this hand was holding so it stays still where left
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
  vibeReadout.textContent = "Requesting webcam access…";
  updateStatus("Waiting for camera permission…", true);
  try {
    await startCamera();
    vibeReadout.textContent = "Camera connected · loading face and hand tracking…";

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
    updateStatus("Face and hand tracking ready · checking local vision model…", true);
    requestAnimationFrame(predictWebcam);
    void checkOllama();
  } catch (error) {
    for (const track of video.srcObject?.getTracks() ?? []) track.stop();
    video.srcObject = null;
    const message = error.message || "An unknown setup error occurred";
    vibeReadout.textContent = `Setup failed: ${message}`;
    updateStatus(`Camera/tracking setup failed: ${message}`);
    console.error("Could not initialize the camera and tracking:", error);
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Camera access requires HTTPS or localhost in a supported browser");
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user" },
      audio: false
    });
  } catch (error) {
    if (error.name === "NotAllowedError" || error.name === "PermissionDeniedError") {
      throw new Error("Camera permission was denied. Allow camera access in browser site settings, then reload");
    }
    if (error.name === "NotFoundError" || error.name === "DevicesNotFoundError") {
      throw new Error("No camera was found. Connect a camera and reload");
    }
    if (error.name === "NotReadableError" || error.name === "TrackStartError") {
      throw new Error("The camera is busy or unavailable. Close other apps using it and reload");
    }
    throw new Error(`Could not access the camera: ${error.message}`);
  }

  video.srcObject = stream;
  try {
    await video.play();
    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      await new Promise((resolve, reject) => {
        video.addEventListener("loadeddata", resolve, { once: true });
        video.addEventListener("error", () => reject(new Error("The camera stream could not be played")), { once: true });
      });
    }
  } catch (error) {
    for (const track of stream.getTracks()) track.stop();
    video.srcObject = null;
    throw error;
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
        participant.element.hidden = !participant.artworkReady && !participant.writing;
      }
    }

    const detectedHands = matchHandsToFaces(gestureResults, faces);
    updateHandCursorAndGestures(detectedHands, faces.length);

    for (const participant of participants) {
      const hand = participant.hand;
      participant.hasHand = Boolean(hand);
      // Only update openness if hand is NOT pinching and NOT using two-hand width stretch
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
      if (participant.hasFace) queueArtworkMorph(participant);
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