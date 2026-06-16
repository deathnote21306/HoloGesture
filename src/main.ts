import "./style.css";
import * as THREE from "three";
import {
  FilesetResolver,
  HandLandmarker,
  type NormalizedLandmark
} from "@mediapipe/tasks-vision";

const video = document.querySelector<HTMLVideoElement>("#webcam")!;
const canvas = document.querySelector<HTMLCanvasElement>("#three-canvas")!;
const effectWindow = document.querySelector<HTMLDivElement>("#effect-window")!;
const statusEl = document.querySelector<HTMLParagraphElement>("#status")!;
const clearBtn = document.querySelector<HTMLButtonElement>("#clear-btn")!;
const undoBtn = document.querySelector<HTMLButtonElement>("#undo-btn")!;

let handLandmarker: HandLandmarker;
let lastVideoTime = -1;

// Three.js scene setup
const scene = new THREE.Scene();

const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);
scene.add(ambientLight);

const pointLight = new THREE.PointLight(0x66ffcc, 1.8, 800);
pointLight.position.set(0, 200, 300);
scene.add(pointLight);

const camera = new THREE.OrthographicCamera(
  -window.innerWidth / 2,
  window.innerWidth / 2,
  window.innerHeight / 2,
  -window.innerHeight / 2,
  -1000,
  1000
);

camera.position.z = 10;

const renderer = new THREE.WebGLRenderer({
  canvas,
  alpha: true,
  antialias: true
});

renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);

const MIRROR_HAND_LABELS = true;
const STRUCTURE_SIZE = 440;
const FINGERTIP_Y_OFFSET = 8;
const FINGERTIP_X_OFFSET = 0;
const ARTIFACT_SMOOTHING_FACTOR = 0.28;
const CORE_SMOOTHING_FACTOR = 0.22;
const STRUCTURE_ROTATION_SPEED = 0.009;
const RIGHT_GRAB_PINCH_DISTANCE = 0.085;
const RIGHT_SCALE_MIN_DISTANCE = 0.04;
const RIGHT_SCALE_MAX_DISTANCE = 0.34;
const CORE_GRAB_RADIUS = 190;
const CORE_RETURN_RADIUS = 120;
const CORE_CUBE_SIZE = 118;
const MIN_INNER_CUBE_SCALE = 0.65;
const MAX_INNER_CUBE_SCALE = 2.2;
const CORE_HAND_Y_OFFSET = 18;
const PORTAL_OPEN_DISTANCE = 0.16;
const PORTAL_CLOSE_DISTANCE = 0.04;
const PORTAL_MIN_WIDTH = 130;
const PORTAL_MIN_HEIGHT = 28;
const PORTAL_PADDING = 28;
const PORTAL_SMOOTHING_FACTOR = 0.24;
const PORTAL_EFFECT_COUNT = 7;
const PORTAL_EFFECT_SWITCH_DISTANCE = 140;

type HandLabel = "Left" | "Right";
type HandLandmarks = NormalizedLandmark[];

type HypercubeArtifact = {
  group: THREE.Group;
};

type CubeCoreArtifact = {
  group: THREE.Group;
  orbitGroup: THREE.Group;
  texture: THREE.CanvasTexture;
};

let hypercubeArtifact: HypercubeArtifact | null = null;
let cubeCoreArtifact: CubeCoreArtifact | null = null;
let artifactPositionInitialized = false;
let corePositionInitialized = false;
let coreState: "inStructure" | "held" = "inStructure";
const targetCoreScale = new THREE.Vector3(1, 1, 1);
const targetCorePosition = new THREE.Vector3();
let portalActive = false;
let portalRectInitialized = false;
let portalEffectIndex = 0;
let portalMovementSinceEffectSwitch = 0;
const portalRect = {
  x: 0,
  y: 0,
  width: 0,
  height: 0
};
const previousPortalCenter = new THREE.Vector2();

type Stroke = {
  points: THREE.Vector3[];
  dots: THREE.Mesh[];
  line: THREE.Line;
  geometry: THREE.BufferGeometry;
};

let strokes: Stroke[] = [];
let currentStroke: Stroke | null = null;

let previousPoint: THREE.Vector3 | null = null;
const MIN_POINT_DISTANCE = 8;
const PINCH_THRESHOLD = 0.055;

function getDisplayedVideoRect(): DOMRect {
  const rect = video.getBoundingClientRect();
  const videoAspect = video.videoWidth / video.videoHeight;
  const elementAspect = rect.width / rect.height;

  if (!Number.isFinite(videoAspect) || video.videoWidth === 0 || video.videoHeight === 0) {
    return rect;
  }

  if (elementAspect > videoAspect) {
    const displayedWidth = rect.height * videoAspect;
    const left = rect.left + (rect.width - displayedWidth) / 2;

    return new DOMRect(left, rect.top, displayedWidth, rect.height);
  }

  const displayedHeight = rect.width / videoAspect;
  const top = rect.top + (rect.height - displayedHeight) / 2;

  return new DOMRect(rect.left, top, rect.width, displayedHeight);
}

function normalizedToScreenPoint(landmark: NormalizedLandmark): THREE.Vector3 {
  const videoRect = getDisplayedVideoRect();

  const pixelX = videoRect.left + (1 - landmark.x) * videoRect.width;
  const pixelY = videoRect.top + landmark.y * videoRect.height;

  const x = pixelX - window.innerWidth / 2;
  const y = window.innerHeight / 2 - pixelY;

  return new THREE.Vector3(x, y, 0);
}

function normalizedToPixelPoint(landmark: NormalizedLandmark): THREE.Vector2 {
  const videoRect = getDisplayedVideoRect();

  return new THREE.Vector2(
    videoRect.left + (1 - landmark.x) * videoRect.width,
    videoRect.top + landmark.y * videoRect.height
  );
}

function distance2D(a: NormalizedLandmark, b: NormalizedLandmark): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.sqrt(dx * dx + dy * dy);
}

function createStroke(): Stroke {
  const geometry = new THREE.BufferGeometry();

  const material = new THREE.LineBasicMaterial({
    color: 0xff0000
  });

  const line = new THREE.Line(geometry, material);

  line.position.z = 100;

  const stroke: Stroke = {
    points: [],
    dots: [],
    line,
    geometry
  };

  strokes.push(stroke);
  scene.add(line);

  return stroke;
}

function getCubeVertices(size: number): THREE.Vector3[] {
  const halfSize = size / 2;

  return [
    new THREE.Vector3(-halfSize, -halfSize, -halfSize),
    new THREE.Vector3(halfSize, -halfSize, -halfSize),
    new THREE.Vector3(halfSize, halfSize, -halfSize),
    new THREE.Vector3(-halfSize, halfSize, -halfSize),
    new THREE.Vector3(-halfSize, -halfSize, halfSize),
    new THREE.Vector3(halfSize, -halfSize, halfSize),
    new THREE.Vector3(halfSize, halfSize, halfSize),
    new THREE.Vector3(-halfSize, halfSize, halfSize)
  ];
}

function createCubeConnectorGeometry(cubeSizes: number[]): THREE.BufferGeometry {
  const vertices: number[] = [];

  for (let i = 0; i < cubeSizes.length - 1; i++) {
    const outerVertices = getCubeVertices(cubeSizes[i]);
    const innerVertices = getCubeVertices(cubeSizes[i + 1]);

    for (let vertexIndex = 0; vertexIndex < outerVertices.length; vertexIndex++) {
      const outer = outerVertices[vertexIndex];
      const inner = innerVertices[vertexIndex];

      vertices.push(outer.x, outer.y, outer.z, inner.x, inner.y, inner.z);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  return geometry;
}

function createVertexPointGeometry(cubeSizes: number[]): THREE.BufferGeometry {
  const vertices: number[] = [];

  for (const size of cubeSizes) {
    for (const vertex of getCubeVertices(size)) {
      vertices.push(vertex.x, vertex.y, vertex.z);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  return geometry;
}

function createHypercubeArtifact(): HypercubeArtifact {
  const group = new THREE.Group();

  const cubeSizes = [
    STRUCTURE_SIZE,
    STRUCTURE_SIZE * 0.72,
    STRUCTURE_SIZE * 0.48,
    STRUCTURE_SIZE * 0.28
  ];

  const edgeMaterial = new THREE.LineBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.58,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });

  for (let i = 0; i < cubeSizes.length; i++) {
    const size = cubeSizes[i];
    const boxGeometry = new THREE.BoxGeometry(size, size, size);
    const edgesGeometry = new THREE.EdgesGeometry(boxGeometry);
    const cubeEdges = new THREE.LineSegments(edgesGeometry, edgeMaterial);
    cubeEdges.rotation.set(i * 0.12, i * 0.18, i * 0.08);

    group.add(cubeEdges);
  }

  for (const echo of [
    { scale: 1.08, x: -20, y: 10, opacity: 0.18 },
    { scale: 0.92, x: 18, y: -12, opacity: 0.16 }
  ]) {
    const echoGeometry = new THREE.EdgesGeometry(
      new THREE.BoxGeometry(
        STRUCTURE_SIZE * echo.scale,
        STRUCTURE_SIZE * echo.scale,
        STRUCTURE_SIZE * echo.scale
      )
    );
    const echoMaterial = new THREE.LineBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: echo.opacity,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });
    const echoCube = new THREE.LineSegments(echoGeometry, echoMaterial);
    echoCube.position.set(echo.x, echo.y, 0);
    echoCube.rotation.set(0.04, -0.06, 0.02);
    group.add(echoCube);
  }

  const connectorMaterial = new THREE.LineBasicMaterial({
    color: 0xdff6ff,
    transparent: true,
    opacity: 0.42,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });

  const connectorLines = new THREE.LineSegments(
    createCubeConnectorGeometry(cubeSizes),
    connectorMaterial
  );
  group.add(connectorLines);

  const pointMaterial = new THREE.PointsMaterial({
    color: 0xffffff,
    size: 12,
    sizeAttenuation: false,
    transparent: true,
    opacity: 0.95,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });

  const vertexPoints = new THREE.Points(
    createVertexPointGeometry([cubeSizes[0], cubeSizes[2]]),
    pointMaterial
  );
  group.add(vertexPoints);

  group.visible = false;
  scene.add(group);

  return { group };
}

function createFrostTexture(): THREE.CanvasTexture {
  const textureSize = 192;
  const frostCanvas = document.createElement("canvas");
  frostCanvas.width = textureSize;
  frostCanvas.height = textureSize;

  const context = frostCanvas.getContext("2d")!;
  const gradient = context.createRadialGradient(
    textureSize * 0.44,
    textureSize * 0.38,
    textureSize * 0.04,
    textureSize * 0.5,
    textureSize * 0.5,
    textureSize * 0.72
  );
  gradient.addColorStop(0, "#ffffff");
  gradient.addColorStop(0.36, "#bff5ff");
  gradient.addColorStop(0.7, "#62c8ff");
  gradient.addColorStop(1, "#155dff");

  context.fillStyle = gradient;
  context.fillRect(0, 0, textureSize, textureSize);

  for (let i = 0; i < 420; i++) {
    const x = Math.random() * textureSize;
    const y = Math.random() * textureSize;
    const radius = 2 + Math.random() * 9;
    const alpha = 0.035 + Math.random() * 0.12;

    context.beginPath();
    context.fillStyle = `rgba(255, 255, 255, ${alpha})`;
    context.arc(x, y, radius, 0, Math.PI * 2);
    context.fill();
  }

  for (let i = 0; i < 34; i++) {
    context.strokeStyle = `rgba(215, 248, 255, ${0.08 + Math.random() * 0.16})`;
    context.lineWidth = 1 + Math.random() * 2;
    context.beginPath();
    context.moveTo(Math.random() * textureSize, Math.random() * textureSize);
    context.bezierCurveTo(
      Math.random() * textureSize,
      Math.random() * textureSize,
      Math.random() * textureSize,
      Math.random() * textureSize,
      Math.random() * textureSize,
      Math.random() * textureSize
    );
    context.stroke();
  }

  const texture = new THREE.CanvasTexture(frostCanvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  return texture;
}

function createFaceMarkGeometry(): THREE.BufferGeometry {
  const halfSize = CORE_CUBE_SIZE / 2 + 0.8;
  const markSize = CORE_CUBE_SIZE * 0.32;
  const vertices: number[] = [];

  const addLine = (start: THREE.Vector3, end: THREE.Vector3) => {
    vertices.push(start.x, start.y, start.z, end.x, end.y, end.z);
  };

  const addSquare = (z: number) => {
    addLine(new THREE.Vector3(-markSize, -markSize, z), new THREE.Vector3(markSize, -markSize, z));
    addLine(new THREE.Vector3(markSize, -markSize, z), new THREE.Vector3(markSize, markSize, z));
    addLine(new THREE.Vector3(markSize, markSize, z), new THREE.Vector3(-markSize, markSize, z));
    addLine(new THREE.Vector3(-markSize, markSize, z), new THREE.Vector3(-markSize, -markSize, z));
    addLine(new THREE.Vector3(-markSize, 0, z), new THREE.Vector3(markSize, 0, z));
    addLine(new THREE.Vector3(0, -markSize, z), new THREE.Vector3(0, markSize, z));
  };

  addSquare(halfSize);
  addSquare(-halfSize);

  const crackLength = CORE_CUBE_SIZE * 0.46;
  addLine(new THREE.Vector3(-crackLength, halfSize, -14), new THREE.Vector3(-8, halfSize, 6));
  addLine(new THREE.Vector3(-8, halfSize, 6), new THREE.Vector3(22, halfSize, 2));
  addLine(new THREE.Vector3(halfSize, -20, -12), new THREE.Vector3(halfSize, 4, 8));
  addLine(new THREE.Vector3(halfSize, 4, 8), new THREE.Vector3(halfSize, 26, -4));
  addLine(new THREE.Vector3(-18, -halfSize, -18), new THREE.Vector3(6, -halfSize, 4));
  addLine(new THREE.Vector3(6, -halfSize, 4), new THREE.Vector3(26, -halfSize, 18));

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  return geometry;
}

function createOrbitParticleGeometry(): THREE.BufferGeometry {
  const vertices: number[] = [];

  for (let i = 0; i < 34; i++) {
    const angle = i * 2.399963;
    const radius = CORE_CUBE_SIZE * (0.9 + (i % 5) * 0.08);
    const y = Math.sin(i * 1.71) * CORE_CUBE_SIZE * 0.45;

    vertices.push(Math.cos(angle) * radius, y, Math.sin(angle) * radius);
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  return geometry;
}

function createBlueCoreArtifact(): CubeCoreArtifact {
  const group = new THREE.Group();
  const frostTexture = createFrostTexture();

  const cubeGeometry = new THREE.BoxGeometry(
    CORE_CUBE_SIZE,
    CORE_CUBE_SIZE,
    CORE_CUBE_SIZE
  );

  const solidMaterial = new THREE.MeshStandardMaterial({
    color: 0x74d7ff,
    emissive: 0x2f8cff,
    emissiveIntensity: 1.9,
    map: frostTexture,
    emissiveMap: frostTexture,
    roughness: 0.18,
    metalness: 0.05,
    transparent: true,
    opacity: 0.92
  });

  const solidCube = new THREE.Mesh(cubeGeometry, solidMaterial);
  group.add(solidCube);

  const edgeGeometry = new THREE.EdgesGeometry(cubeGeometry);
  const edgeMaterial = new THREE.LineBasicMaterial({
    color: 0xe9fbff,
    transparent: true,
    opacity: 0.96,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });

  const edgeCube = new THREE.LineSegments(edgeGeometry, edgeMaterial);
  group.add(edgeCube);

  const markMaterial = new THREE.LineBasicMaterial({
    color: 0xd7f8ff,
    transparent: true,
    opacity: 0.78,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });
  group.add(new THREE.LineSegments(createFaceMarkGeometry(), markMaterial));

  for (const auraScale of [1.24, 1.55]) {
    const auraGeometry = new THREE.BoxGeometry(
      CORE_CUBE_SIZE * auraScale,
      CORE_CUBE_SIZE * auraScale,
      CORE_CUBE_SIZE * auraScale
    );

    const auraMaterial = new THREE.MeshBasicMaterial({
      color: 0x46baff,
      transparent: true,
      opacity: auraScale > 1.3 ? 0.09 : 0.2,
      wireframe: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });

    group.add(new THREE.Mesh(auraGeometry, auraMaterial));
  }

  const orbitGroup = new THREE.Group();
  const particleMaterial = new THREE.PointsMaterial({
    color: 0xb9f2ff,
    size: 5,
    sizeAttenuation: false,
    transparent: true,
    opacity: 0.88,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });
  orbitGroup.add(new THREE.Points(createOrbitParticleGeometry(), particleMaterial));
  group.add(orbitGroup);

  group.visible = false;
  scene.add(group);

  return { group, orbitGroup, texture: frostTexture };
}

function updateStrokeGeometry(stroke: Stroke) {
  stroke.geometry.setFromPoints(stroke.points);
  stroke.geometry.computeBoundingSphere();
}

function addPointToCurrentStroke(point: THREE.Vector3) {
  if (!currentStroke) {
    currentStroke = createStroke();
  }

  if (previousPoint && previousPoint.distanceTo(point) < MIN_POINT_DISTANCE) {
    return;
  }

  currentStroke.points.push(point);
  previousPoint = point.clone();

  updateStrokeGeometry(currentStroke);
}

function finishStroke() {
  if (currentStroke && currentStroke.points.length < 2) {
    scene.remove(currentStroke.line);
    currentStroke.geometry.dispose();

    for (const dot of currentStroke.dots) {
      scene.remove(dot);
      dot.geometry.dispose();

      if (Array.isArray(dot.material)) {
        dot.material.forEach((material) => material.dispose());
      } else {
        dot.material.dispose();
      }
    }

    strokes = strokes.filter((s) => s !== currentStroke);
  }

  currentStroke = null;
  previousPoint = null;
}

function clearCanvas() {
  for (const stroke of strokes) {
    scene.remove(stroke.line);
    stroke.geometry.dispose();

    for (const dot of stroke.dots) {
      scene.remove(dot);
      dot.geometry.dispose();

      if (Array.isArray(dot.material)) {
        dot.material.forEach((material) => material.dispose());
      } else {
        dot.material.dispose();
      }
    }
  }

  strokes = [];
  currentStroke = null;
  previousPoint = null;
}

function undoStroke() {
  const stroke = strokes.pop();

  if (!stroke) return;

  scene.remove(stroke.line);
  stroke.geometry.dispose();

  for (const dot of stroke.dots) {
    scene.remove(dot);
    dot.geometry.dispose();

    if (Array.isArray(dot.material)) {
      dot.material.forEach((material) => material.dispose());
    } else {
      dot.material.dispose();
    }
  }

  if (currentStroke === stroke) {
    currentStroke = null;
    previousPoint = null;
  }
}

async function setupCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      facingMode: "user"
    },
    audio: false
  });

  video.srcObject = stream;

  await new Promise<void>((resolve) => {
    video.onloadedmetadata = () => resolve();
  });

  await video.play();
}

async function setupHandLandmarker() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm"
  );

  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numHands: 2
  });
}

function getHandByLabel(results: any, label: HandLabel): HandLandmarks | null {
  const handedness = results.handednesses;

  if (!handedness || !results.landmarks) return null;

  const targetLabel = MIRROR_HAND_LABELS
    ? label === "Left"
      ? "Right"
      : "Left"
    : label;

  for (let i = 0; i < handedness.length; i++) {
    const handLabel = handedness[i][0]?.categoryName;

    if (handLabel === targetLabel) {
      return results.landmarks[i];
    }
  }

  return null;
}

function isIndexPointingUp(hand: HandLandmarks): boolean {
  const indexTip = hand[8];
  const indexBase = hand[5];
  const middleTip = hand[12];

  return indexTip.y < indexBase.y - 0.08 && indexTip.y < middleTip.y - 0.03;
}

function getPinchDistance(hand: HandLandmarks): number {
  return distance2D(hand[4], hand[8]);
}

function isThumbIndexPinching(hand: HandLandmarks): boolean {
  return getPinchDistance(hand) < RIGHT_GRAB_PINCH_DISTANCE;
}

function getRightPinchPoint(hand: HandLandmarks): THREE.Vector3 {
  const thumbPoint = normalizedToScreenPoint(hand[4]);
  const indexPoint = normalizedToScreenPoint(hand[8]);

  return thumbPoint.add(indexPoint).multiplyScalar(0.5);
}

function hasOpenThumbIndexFrame(hand: HandLandmarks): boolean {
  const indexExtended = hand[8].y < hand[6].y - 0.025;
  const middleClosed = hand[12].y > hand[10].y - 0.02;
  const ringClosed = hand[16].y > hand[14].y - 0.02;
  const pinkyClosed = hand[20].y > hand[18].y - 0.02;

  return (
    indexExtended &&
    middleClosed &&
    ringClosed &&
    pinkyClosed &&
    getPinchDistance(hand) > PORTAL_OPEN_DISTANCE
  );
}

function hasClosedThumbIndexFrame(hand: HandLandmarks): boolean {
  return getPinchDistance(hand) < PORTAL_CLOSE_DISTANCE;
}

function hideEffectWindow() {
  effectWindow.style.display = "none";
  portalActive = false;
  portalRectInitialized = false;
  portalMovementSinceEffectSwitch = 0;
}

function applyPortalEffectClass() {
  for (let effectIndex = 0; effectIndex < PORTAL_EFFECT_COUNT; effectIndex++) {
    effectWindow.classList.toggle(
      `effect-${effectIndex}`,
      effectIndex === portalEffectIndex
    );
  }
}

function updateEffectWindow(results: any): boolean {
  const leftHand = getHandByLabel(results, "Left");
  const rightHand = getHandByLabel(results, "Right");

  if (!leftHand || !rightHand) {
    hideEffectWindow();
    return false;
  }

  if (
    portalActive &&
    (hasClosedThumbIndexFrame(leftHand) || hasClosedThumbIndexFrame(rightHand))
  ) {
    hideEffectWindow();
    return false;
  }

  if (!portalActive) {
    portalActive = hasOpenThumbIndexFrame(leftHand) && hasOpenThumbIndexFrame(rightHand);
  }

  if (!portalActive) {
    hideEffectWindow();
    return false;
  }

  const framePoints = [
    normalizedToPixelPoint(leftHand[4]),
    normalizedToPixelPoint(leftHand[8]),
    normalizedToPixelPoint(rightHand[4]),
    normalizedToPixelPoint(rightHand[8])
  ];

  const minX = Math.min(...framePoints.map((point) => point.x)) - PORTAL_PADDING;
  const maxX = Math.max(...framePoints.map((point) => point.x)) + PORTAL_PADDING;
  const minY = Math.min(...framePoints.map((point) => point.y)) - PORTAL_PADDING;
  const maxY = Math.max(...framePoints.map((point) => point.y)) + PORTAL_PADDING;

  const targetRect = {
    x: THREE.MathUtils.clamp(minX, 0, window.innerWidth),
    y: THREE.MathUtils.clamp(minY, 0, window.innerHeight),
    width: Math.max(PORTAL_MIN_WIDTH, maxX - minX),
    height: Math.max(PORTAL_MIN_HEIGHT, maxY - minY)
  };

  targetRect.width = Math.min(targetRect.width, window.innerWidth - targetRect.x);
  targetRect.height = Math.min(targetRect.height, window.innerHeight - targetRect.y);

  const hadPortalRect = portalRectInitialized;

  if (!portalRectInitialized) {
    portalRect.x = targetRect.x;
    portalRect.y = targetRect.y;
    portalRect.width = targetRect.width;
    portalRect.height = targetRect.height;
    portalRectInitialized = true;
  } else {
    portalRect.x = THREE.MathUtils.lerp(portalRect.x, targetRect.x, PORTAL_SMOOTHING_FACTOR);
    portalRect.y = THREE.MathUtils.lerp(portalRect.y, targetRect.y, PORTAL_SMOOTHING_FACTOR);
    portalRect.width = THREE.MathUtils.lerp(
      portalRect.width,
      targetRect.width,
      PORTAL_SMOOTHING_FACTOR
    );
    portalRect.height = THREE.MathUtils.lerp(
      portalRect.height,
      targetRect.height,
      PORTAL_SMOOTHING_FACTOR
    );
  }

  effectWindow.style.display = "block";
  effectWindow.style.left = `${portalRect.x}px`;
  effectWindow.style.top = `${portalRect.y}px`;
  effectWindow.style.width = `${portalRect.width}px`;
  effectWindow.style.height = `${portalRect.height}px`;

  const portalCenter = new THREE.Vector2(
    portalRect.x + portalRect.width / 2,
    portalRect.y + portalRect.height / 2
  );

  if (hadPortalRect) {
    portalMovementSinceEffectSwitch += portalCenter.distanceTo(previousPortalCenter);
  }

  if (portalMovementSinceEffectSwitch > PORTAL_EFFECT_SWITCH_DISTANCE) {
    portalEffectIndex = (portalEffectIndex + 1) % PORTAL_EFFECT_COUNT;
    portalMovementSinceEffectSwitch = 0;
  }

  previousPortalCenter.copy(portalCenter);
  applyPortalEffectClass();
  effectWindow.style.setProperty(
    "--glitch-shift",
    `${Math.sin(performance.now() * 0.035) * 7}px`
  );

  return true;
}

function updateArtifactSystem(results: any, shouldSuppressArtifacts: boolean) {
  if (shouldSuppressArtifacts) {
    if (hypercubeArtifact) hypercubeArtifact.group.visible = false;
    if (cubeCoreArtifact) cubeCoreArtifact.group.visible = false;
    artifactPositionInitialized = false;
    corePositionInitialized = false;
    coreState = "inStructure";
    return;
  }

  const leftHand = getHandByLabel(results, "Left");
  const rightHand = getHandByLabel(results, "Right");

  if (!hypercubeArtifact) {
    hypercubeArtifact = createHypercubeArtifact();
  }

  if (!cubeCoreArtifact) {
    cubeCoreArtifact = createBlueCoreArtifact();
  }

  if (!leftHand || !isIndexPointingUp(leftHand)) {
    hypercubeArtifact.group.visible = false;
    cubeCoreArtifact.group.visible = false;
    artifactPositionInitialized = false;
    corePositionInitialized = false;
    coreState = "inStructure";
    return;
  }

  const leftIndexTip = leftHand[8];
  const fingertipPoint = normalizedToScreenPoint(leftIndexTip);
  const artifactCenter = fingertipPoint.clone();

  // Three.js positions this group from its center. The visible cube base is
  // STRUCTURE_SIZE / 2 below that center, so lifting the center by half the
  // structure height makes the bottom read as sitting on the fingertip.
  artifactCenter.x += FINGERTIP_X_OFFSET;
  artifactCenter.y += STRUCTURE_SIZE / 2 + FINGERTIP_Y_OFFSET;

  if (!artifactPositionInitialized) {
    hypercubeArtifact.group.position.copy(artifactCenter);
    artifactPositionInitialized = true;
  } else {
    hypercubeArtifact.group.position.lerp(
      artifactCenter,
      ARTIFACT_SMOOTHING_FACTOR
    );
  }

  hypercubeArtifact.group.visible = true;
  hypercubeArtifact.group.rotation.x += STRUCTURE_ROTATION_SPEED * 0.35;
  hypercubeArtifact.group.rotation.y += STRUCTURE_ROTATION_SPEED;
  hypercubeArtifact.group.rotation.z += STRUCTURE_ROTATION_SPEED * 0.12;

  targetCorePosition.copy(hypercubeArtifact.group.position);
  targetCoreScale.setScalar(MIN_INNER_CUBE_SCALE);

  if (rightHand) {
    const pinchPoint = getRightPinchPoint(rightHand);
    const pinchDistance = getPinchDistance(rightHand);
    const isPinching = isThumbIndexPinching(rightHand);
    const previousCoreState = coreState;

    if (
      coreState === "inStructure" &&
      isPinching &&
      pinchPoint.distanceTo(cubeCoreArtifact.group.position) < CORE_GRAB_RADIUS
    ) {
      coreState = "held";
    }

    if (
      previousCoreState === "held" &&
      pinchPoint.distanceTo(hypercubeArtifact.group.position) < CORE_RETURN_RADIUS
    ) {
      coreState = "inStructure";
    }

    if (coreState === "held") {
      pinchPoint.y += CORE_HAND_Y_OFFSET;
      targetCorePosition.copy(pinchPoint);

      const openAmount = THREE.MathUtils.clamp(
        (pinchDistance - RIGHT_SCALE_MIN_DISTANCE) /
          (RIGHT_SCALE_MAX_DISTANCE - RIGHT_SCALE_MIN_DISTANCE),
        0,
        1
      );
      const heldScale = THREE.MathUtils.mapLinear(
        openAmount,
        0,
        1,
        MIN_INNER_CUBE_SCALE,
        MAX_INNER_CUBE_SCALE
      );
      targetCoreScale.setScalar(heldScale);
    }
  } else if (coreState === "held") {
    coreState = "inStructure";
  }

  if (!corePositionInitialized) {
    cubeCoreArtifact.group.position.copy(targetCorePosition);
    corePositionInitialized = true;
  } else {
    cubeCoreArtifact.group.position.lerp(targetCorePosition, CORE_SMOOTHING_FACTOR);
  }

  cubeCoreArtifact.group.visible = true;
  cubeCoreArtifact.group.scale.lerp(targetCoreScale, CORE_SMOOTHING_FACTOR);
  cubeCoreArtifact.group.rotation.x -= STRUCTURE_ROTATION_SPEED * 0.5;
  cubeCoreArtifact.group.rotation.y += STRUCTURE_ROTATION_SPEED * 1.65;
  cubeCoreArtifact.group.rotation.z += STRUCTURE_ROTATION_SPEED * 0.2;
  cubeCoreArtifact.orbitGroup.rotation.y += STRUCTURE_ROTATION_SPEED * 3.4;
  cubeCoreArtifact.orbitGroup.rotation.x += STRUCTURE_ROTATION_SPEED * 1.8;
  cubeCoreArtifact.texture.offset.x += 0.0016;
  cubeCoreArtifact.texture.offset.y += 0.0009;
}

function predictFrame() {
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;

    const results = handLandmarker.detectForVideo(video, performance.now());
    const effectWindowIsActive = updateEffectWindow(results);
    updateArtifactSystem(results, effectWindowIsActive);
    const firstHand = results.landmarks?.[0];


    if (!firstHand) {
      statusEl.textContent = "No hand detected. Show your hand to the camera.";
      finishStroke();
    } else {
      const thumbTip = firstHand[4];
      const indexTip = firstHand[8];

      const pinchDistance = distance2D(thumbTip, indexTip);
      const isPinching = pinchDistance < PINCH_THRESHOLD;

      const point = normalizedToScreenPoint(indexTip);

      if (isPinching) {
        statusEl.textContent = "Drawing: pinch detected.";
        addPointToCurrentStroke(point);
      } else {
        statusEl.textContent = "Move your hand. Pinch thumb + index to draw.";
        finishStroke();
      }
    }
  }

  renderer.render(scene, camera);
  requestAnimationFrame(predictFrame);
}

function handleResize() {
  camera.left = -window.innerWidth / 2;
  camera.right = window.innerWidth / 2;
  camera.top = window.innerHeight / 2;
  camera.bottom = -window.innerHeight / 2;
  camera.updateProjectionMatrix();

  renderer.setSize(window.innerWidth, window.innerHeight);
}

async function main() {
  clearBtn.addEventListener("click", clearCanvas);
  undoBtn.addEventListener("click", undoStroke);
  window.addEventListener("resize", handleResize);

  await setupCamera();
  await setupHandLandmarker();

  statusEl.textContent = "Ready. Pinch thumb + index finger to draw.";
  predictFrame();
}

main().catch((error) => {
  console.error(error);
  statusEl.textContent = "Error loading app. Check console permissions.";
});
