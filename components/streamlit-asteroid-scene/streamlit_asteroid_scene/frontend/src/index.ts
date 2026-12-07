import * as THREE from "three";
import { mergeVertices } from "three/addons/utils/BufferGeometryUtils.js";
import type {
  FrontendRenderer,
  FrontendRendererArgs,
  FrontendState,
} from "@streamlit/component-v2-lib";
import "./style.css";

type VisualParameters = {
  diameter: number;
  velocity: number;
  brightness: number;
  distance: number;
};

type ReadoutValues = {
  diameter?: string;
  velocity?: string;
  magnitude?: string;
  distance?: string;
};

type SceneData = {
  component_height?: number;
  visualization_parameters?: Partial<VisualParameters>;
  readout_values?: ReadoutValues;
};

type SceneInstance = {
  animationFrame: number | null;
  asteroid: THREE.Mesh;
  asteroidMaterial: THREE.MeshStandardMaterial;
  camera: THREE.PerspectiveCamera;
  cleanup: () => void;
  current: VisualParameters;
  disposed: boolean;
  earth: THREE.Group;
  isNarrow: boolean;
  observer: ResizeObserver | null;
  reducedMotion: MediaQueryList;
  root: HTMLElement;
  scene: THREE.Scene;
  renderer: THREE.WebGLRenderer;
  target: VisualParameters;
  debris: THREE.Points;
};

type FallbackInstance = {
  cleanup: () => void;
};

const instances = new WeakMap<
  FrontendRendererArgs["parentElement"],
  SceneInstance
>();
const fallbackInstances = new WeakMap<
  FrontendRendererArgs["parentElement"],
  FallbackInstance
>();
const TAU = Math.PI * 2;
const DEFAULT_PARAMETERS: VisualParameters = {
  diameter: 0.5,
  velocity: 0.5,
  brightness: 0.5,
  distance: 0.5,
};
let nextSceneInstanceId = 1;

function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function makeRockTexture(seed: number, emissive = false): THREE.CanvasTexture {
  const width = 1024;
  const height = 512;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("Canvas 2D context is unavailable.");
  }

  const random = seededRandom(seed);
  const image = context.createImageData(width, height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const offset = (y * width + x) * 4;
      const grain = random();
      const broadVariation =
        Math.sin(x * 0.021 + Math.sin(y * 0.017)) * 0.5 +
        Math.sin(y * 0.043 + x * 0.008) * 0.25;
      if (emissive) {
        image.data[offset] = 4;
        image.data[offset + 1] = 2;
        image.data[offset + 2] = 2;
      } else {
        const stone = 55 + grain * 46 + broadVariation * 26;
        image.data[offset] = stone * 1.05;
        image.data[offset + 1] = stone * 0.92;
        image.data[offset + 2] = stone * 0.79;
      }
      image.data[offset + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);

  const craterCount = emissive ? 28 : 115;
  for (let index = 0; index < craterCount; index += 1) {
    const x = random() * width;
    const y = random() * height;
    const radius = emissive ? 8 + random() * 22 : 5 + random() * 28;
    const gradient = context.createRadialGradient(
      x - radius * 0.22,
      y - radius * 0.25,
      radius * 0.05,
      x,
      y,
      radius,
    );
    if (emissive) {
      gradient.addColorStop(0, "rgba(255, 104, 35, 0.8)");
      gradient.addColorStop(0.42, "rgba(199, 48, 21, 0.45)");
      gradient.addColorStop(1, "rgba(45, 9, 8, 0)");
    } else {
      gradient.addColorStop(0, "rgba(13, 14, 17, 0.8)");
      gradient.addColorStop(0.64, "rgba(30, 29, 29, 0.25)");
      gradient.addColorStop(0.82, "rgba(174, 143, 111, 0.22)");
      gradient.addColorStop(1, "rgba(18, 19, 21, 0)");
    }
    context.fillStyle = gradient;
    context.beginPath();
    context.arc(x, y, radius, 0, TAU);
    context.fill();
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.anisotropy = 4;
  return texture;
}

function makeAsteroidGeometry(): THREE.BufferGeometry {
  const geometry = mergeVertices(new THREE.IcosahedronGeometry(1.25, 5));
  const positions = geometry.attributes.position;
  const random = seededRandom(42);
  const craters = Array.from({ length: 34 }, () => {
    const z = random() * 2 - 1;
    const angle = random() * TAU;
    const horizontal = Math.sqrt(1 - z * z);
    return {
      direction: new THREE.Vector3(
        horizontal * Math.cos(angle),
        horizontal * Math.sin(angle),
        z,
      ),
      radius: 0.075 + random() * 0.14,
      depth: 0.018 + random() * 0.045,
    };
  });

  const direction = new THREE.Vector3();
  for (let index = 0; index < positions.count; index += 1) {
    direction.fromBufferAttribute(positions, index).normalize();
    const { x, y, z } = direction;
    const coarse =
      Math.sin(x * 8.2 + y * 4.7) * Math.sin(z * 7.4 - y * 3.1) * 0.045;
    const fine =
      Math.sin(x * 23.1 + z * 17.3) *
      Math.cos(y * 19.7 - x * 11.2) *
      0.018;
    let craterDisplacement = 0;
    for (const crater of craters) {
      const angle = Math.acos(
        THREE.MathUtils.clamp(direction.dot(crater.direction), -1, 1),
      );
      const normalizedDistance = angle / crater.radius;
      if (normalizedDistance < 1.35) {
        const bowl =
          -crater.depth * Math.exp(-(normalizedDistance ** 2) * 3.2);
        const rim =
          crater.depth *
          0.32 *
          Math.exp(-(((normalizedDistance - 0.9) / 0.18) ** 2));
        craterDisplacement += bowl + rim;
      }
    }
    const radius = 1 + coarse + fine + craterDisplacement;
    positions.setXYZ(index, x * radius, y * radius, z * radius);
  }

  geometry.computeVertexNormals();
  return geometry;
}

function makeEarthTexture(): THREE.CanvasTexture {
  const width = 1024;
  const height = 512;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("Canvas 2D context is unavailable.");
  }

  const random = seededRandom(2025);
  const ocean = context.createLinearGradient(0, 0, 0, height);
  ocean.addColorStop(0, "#102e58");
  ocean.addColorStop(0.5, "#145182");
  ocean.addColorStop(1, "#07182f");
  context.fillStyle = ocean;
  context.fillRect(0, 0, width, height);

  const continents = [
    [170, 145, 94, 58],
    [225, 238, 53, 94],
    [430, 135, 145, 62],
    [467, 219, 74, 102],
    [687, 139, 94, 61],
    [767, 245, 60, 53],
    [894, 172, 92, 63],
  ];
  for (const [centerX, centerY, radiusX, radiusY] of continents) {
    context.beginPath();
    for (let step = 0; step <= 64; step += 1) {
      const angle = (step / 64) * TAU;
      const wobble = 0.83 + random() * 0.3;
      const x = centerX + Math.cos(angle) * radiusX * wobble;
      const y = centerY + Math.sin(angle) * radiusY * wobble;
      if (step === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    }
    context.closePath();
    context.fillStyle = random() > 0.5 ? "#557a56" : "#7c7655";
    context.fill();
  }

  context.globalAlpha = 0.28;
  context.strokeStyle = "#d8e9f2";
  context.lineWidth = 3;
  for (let index = 0; index < 70; index += 1) {
    const x = random() * width;
    const y = random() * height;
    context.beginPath();
    context.moveTo(x, y);
    context.bezierCurveTo(
      x + random() * 70,
      y - 25,
      x + random() * 110,
      y + 26,
      x + random() * 150,
      y + (random() - 0.5) * 42,
    );
    context.stroke();
  }
  context.globalAlpha = 1;

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

function makeStars(): THREE.Points {
  const random = seededRandom(91);
  const positions = new Float32Array(1500 * 3);
  const sizes = new Float32Array(1500);
  const colors = new Float32Array(1500 * 3);
  for (let index = 0; index < 1500; index += 1) {
    positions[index * 3] = (random() - 0.5) * 25;
    positions[index * 3 + 1] = (random() - 0.5) * 14;
    positions[index * 3 + 2] = -7 - random() * 18;
    sizes[index] = 0.32 + random() * 0.72;
    const brightness = 0.42 + random() * 0.58;
    colors[index * 3] = brightness * 0.78;
    colors[index * 3 + 1] = brightness * 0.88;
    colors[index * 3 + 2] = brightness;
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("size", new THREE.BufferAttribute(sizes, 1));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  const material = new THREE.ShaderMaterial({
    uniforms: {},
    vertexShader: `
      attribute float size;
      attribute vec3 color;
      varying vec3 vColor;
      void main() {
        vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
        vColor = color;
        gl_PointSize = clamp(size * (115.0 / max(-viewPosition.z, 1.0)), 1.0, 3.8);
        gl_Position = projectionMatrix * viewPosition;
      }
    `,
    fragmentShader: `
      varying vec3 vColor;
      void main() {
        float distanceFromCenter = length(gl_PointCoord - vec2(0.5));
        float alpha = 1.0 - smoothstep(0.12, 0.5, distanceFromCenter);
        gl_FragColor = vec4(vColor, alpha * 0.82);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  return new THREE.Points(geometry, material);
}

function makeAtmosphere(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vViewPosition;
      void main() {
        vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vViewPosition = -viewPosition.xyz;
        gl_Position = projectionMatrix * viewPosition;
      }
    `,
    fragmentShader: `
      varying vec3 vNormal;
      varying vec3 vViewPosition;
      void main() {
        float rim = pow(1.0 - max(dot(normalize(vNormal), normalize(vViewPosition)), 0.0), 3.2);
        gl_FragColor = vec4(0.18, 0.55, 1.0, rim * 0.62);
      }
    `,
    side: THREE.BackSide,
    blending: THREE.AdditiveBlending,
    transparent: true,
    depthWrite: false,
  });
}

function makeDebris(): THREE.Points {
  const random = seededRandom(12);
  const positions = new Float32Array(125 * 3);
  for (let index = 0; index < 125; index += 1) {
    const progress = random();
    positions[index * 3] = -1.5 - progress * 3.3;
    positions[index * 3 + 1] = (random() - 0.5) * (0.18 + progress * 0.5);
    positions[index * 3 + 2] = (random() - 0.5) * 1.1;
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  const material = new THREE.PointsMaterial({
    color: 0xff7139,
    size: 0.065,
    transparent: true,
    opacity: 0.58,
    depthWrite: false,
  });
  return new THREE.Points(geometry, material);
}

function clampParameter(value: unknown, fallback: number): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return fallback;
  return THREE.MathUtils.clamp(value, 0, 1);
}

function readParameters(data: SceneData | undefined): VisualParameters {
  const raw = data?.visualization_parameters;
  return {
    diameter: clampParameter(raw?.diameter, DEFAULT_PARAMETERS.diameter),
    velocity: clampParameter(raw?.velocity, DEFAULT_PARAMETERS.velocity),
    brightness: clampParameter(raw?.brightness, DEFAULT_PARAMETERS.brightness),
    distance: clampParameter(raw?.distance, DEFAULT_PARAMETERS.distance),
  };
}

function updateReadout(
  parentElement: FrontendRendererArgs["parentElement"],
  values?: ReadoutValues,
): void {
  const panel = parentElement.querySelector<HTMLElement>(".scene-readout");
  if (!panel || !values) return;

  for (const key of ["diameter", "velocity", "magnitude", "distance"] as const) {
    const value = values[key];
    const output = panel.querySelector<HTMLElement>(`[data-readout="${key}"]`);
    if (output && typeof value === "string") output.textContent = value;
  }
  panel.hidden = false;
}

function visualScales(parameters: VisualParameters) {
  return {
    diameter: 0.78 + parameters.diameter * 0.44,
    movement: 0.6 + parameters.velocity * 1.2,
    trail: 0.2 + parameters.velocity * 0.68,
    brightness: 0.78 + parameters.brightness * 0.48,
  };
}

function recordVisualState(
  root: HTMLElement,
  parameters: VisualParameters,
  separation: number,
): void {
  const scales = visualScales(parameters);
  root.dataset.visualDiameterScale = scales.diameter.toFixed(3);
  root.dataset.visualMovementSpeed = scales.movement.toFixed(3);
  root.dataset.visualTrailIntensity = scales.trail.toFixed(3);
  root.dataset.visualBrightnessScale = scales.brightness.toFixed(3);
  root.dataset.visualSeparation = separation.toFixed(3);
}

function applyFallback(root: HTMLElement, parameters: VisualParameters): void {
  const scales = visualScales(parameters);
  root.style.setProperty("--asteroid-scale", scales.diameter.toFixed(3));
  root.style.setProperty("--asteroid-brightness", scales.brightness.toFixed(3));
  root.style.setProperty("--trail-intensity", scales.trail.toFixed(3));
  root.style.setProperty(
    "--trail-length",
    (0.65 + parameters.velocity * 1.05).toFixed(3),
  );
  root.style.setProperty(
    "--movement-duration",
    `${(6 / scales.movement).toFixed(2)}s`,
  );
  const asteroid = root.querySelector<HTMLElement>(".fallback-asteroid");
  if (asteroid) asteroid.style.left = `${42 - parameters.distance * 24}%`;
  recordVisualState(root, parameters, parameters.distance);
}

function applyVisualParameters(instance: SceneInstance): void {
  const scales = visualScales(instance.current);
  const separation = instance.isNarrow
    ? 1.75 + instance.current.distance * 1.1
    : 2.45 + instance.current.distance * 1.6;

  instance.asteroid.scale.setScalar(
    (instance.isNarrow ? 0.84 : 1) * scales.diameter,
  );
  instance.asteroid.position.x = instance.earth.position.x - separation;
  instance.debris.position.copy(instance.asteroid.position);
  instance.debris.scale.set(
    0.65 + instance.current.velocity * 0.95,
    0.75 + instance.current.velocity * 0.3,
    1,
  );
  if (instance.debris.material instanceof THREE.PointsMaterial) {
    instance.debris.material.opacity = scales.trail;
    instance.debris.material.size = 0.04 + instance.current.velocity * 0.045;
  }
  instance.asteroidMaterial.color.setScalar(scales.brightness);
  recordVisualState(instance.root, instance.current, separation);
}

function startAnimation(instance: SceneInstance): void {
  instance.root.dataset.animationMode = "animated";
  let previousTime = 0;
  const frame = (time: number) => {
    if (instance.disposed) return;
    if (instance.reducedMotion.matches) {
      instance.animationFrame = null;
      instance.root.dataset.animationMode = "reduced-motion";
      instance.current = { ...instance.target };
      applyVisualParameters(instance);
      instance.renderer.render(instance.scene, instance.camera);
      return;
    }

    instance.animationFrame = requestAnimationFrame(frame);
    if (time - previousTime < 32) return;
    const delta = Math.min((time - previousTime) / 1000, 0.08);
    previousTime = time;
    const transition = 1 - Math.exp(-delta * 4.2);
    for (const key of Object.keys(instance.current) as Array<
      keyof VisualParameters
    >) {
      instance.current[key] +=
        (instance.target[key] - instance.current[key]) * transition;
    }

    applyVisualParameters(instance);
    instance.asteroid.rotation.y +=
      delta * (0.025 + instance.current.velocity * 0.085);
    instance.asteroid.rotation.x += delta * 0.018;
    instance.asteroid.position.y = Math.sin(time * 0.00028) * 0.055;
    instance.debris.position.y = instance.asteroid.position.y;
    instance.renderer.render(instance.scene, instance.camera);
  };
  instance.animationFrame = requestAnimationFrame(frame);
}

function renderFallback(root: HTMLElement): void {
  root.classList.add("asteroid-scene--fallback");
  const fallback = root.querySelector<HTMLElement>(".scene-fallback");
  if (fallback) fallback.hidden = false;
}

const AsteroidScene: FrontendRenderer<FrontendState, SceneData> = ({
  data,
  parentElement,
}) => {
  const shell = parentElement.querySelector<HTMLElement>(
    ".asteroid-scene-shell",
  );
  if (!shell) throw new Error("Asteroid scene container was not found.");
  if (
    typeof data?.component_height === "number" &&
    Number.isFinite(data.component_height) &&
    data.component_height > 0
  ) {
    shell.style.height = `${data.component_height}px`;
  }

  const root = parentElement.querySelector<HTMLElement>(".asteroid-scene");
  if (!root) throw new Error("Asteroid scene root was not found.");

  const parameters = readParameters(data);
  updateReadout(parentElement, data?.readout_values);

  const previous = instances.get(parentElement);
  if (previous) {
    if (data?.visualization_parameters) previous.target = parameters;
    if (previous.reducedMotion.matches) {
      previous.current = { ...previous.target };
      applyVisualParameters(previous);
      previous.renderer.render(previous.scene, previous.camera);
    }
    return previous.cleanup;
  }

  const fallbackPrevious = fallbackInstances.get(parentElement);
  if (fallbackPrevious) {
    if (data?.visualization_parameters) applyFallback(root, parameters);
    return fallbackPrevious.cleanup;
  }

  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({
      alpha: false,
      antialias: true,
      powerPreference: "low-power",
    });
  } catch {
    renderFallback(root);
    if (data?.visualization_parameters) applyFallback(root, parameters);
    const fallbackInstance: FallbackInstance = {
      cleanup: () => {
        fallbackInstances.delete(parentElement);
        root.classList.remove("asteroid-scene--fallback");
        root.style.removeProperty("--asteroid-scale");
        root.style.removeProperty("--asteroid-brightness");
        root.style.removeProperty("--trail-intensity");
        root.style.removeProperty("--trail-length");
        root.style.removeProperty("--movement-duration");
      },
    };
    fallbackInstances.set(parentElement, fallbackInstance);
    return fallbackInstance.cleanup;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setClearColor(0x030711, 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.domElement.setAttribute("aria-hidden", "true");
  renderer.domElement.tabIndex = -1;
  root.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x030711);
  const camera = new THREE.PerspectiveCamera(39, 1, 0.1, 80);
  camera.position.set(0, 0, 8.2);
  scene.add(makeStars());

  scene.add(new THREE.HemisphereLight(0x829dc0, 0x17100d, 1.2));
  const keyLight = new THREE.DirectionalLight(0xffdfbd, 3.4);
  keyLight.position.set(-4, 5, 6);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(512, 512);
  scene.add(keyLight);
  const warmRim = new THREE.PointLight(0xff541d, 11, 9);
  warmRim.position.set(-3.2, -1.4, 1.2);
  scene.add(warmRim);
  const coolFill = new THREE.PointLight(0x528bd1, 2.4, 12);
  coolFill.position.set(4, 1.2, 2.5);
  scene.add(coolFill);

  const asteroidMaterial = new THREE.MeshStandardMaterial({
    map: makeRockTexture(37),
    bumpMap: makeRockTexture(48),
    bumpScale: 0.06,
    roughness: 0.96,
    metalness: 0.04,
    emissive: new THREE.Color(0x84240f),
    emissiveMap: makeRockTexture(74, true),
    emissiveIntensity: 0.46,
  });
  const asteroid = new THREE.Mesh(makeAsteroidGeometry(), asteroidMaterial);
  asteroid.position.set(-1.12, 0, 0);
  asteroid.rotation.set(0.28, 0.2, -0.12);
  asteroid.castShadow = true;
  scene.add(asteroid);

  const debris = makeDebris();
  debris.position.copy(asteroid.position);
  scene.add(debris);

  const earth = new THREE.Group();
  earth.position.set(2.42, -0.22, -4.1);
  const earthSurface = new THREE.Mesh(
    new THREE.SphereGeometry(1.78, 64, 48),
    new THREE.MeshStandardMaterial({
      map: makeEarthTexture(),
      roughness: 0.9,
      metalness: 0,
    }),
  );
  earthSurface.castShadow = true;
  earthSurface.receiveShadow = true;
  earthSurface.rotation.y = -0.5;
  earth.add(earthSurface);
  const atmosphere = new THREE.Mesh(
    new THREE.SphereGeometry(1.9, 64, 48),
    makeAtmosphere(),
  );
  earth.add(atmosphere);
  scene.add(earth);

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const initialParameters = data?.visualization_parameters
    ? parameters
    : DEFAULT_PARAMETERS;
  const instance: SceneInstance = {
    animationFrame: null,
    asteroid,
    asteroidMaterial,
    camera,
    cleanup: () => undefined,
    current: { ...initialParameters },
    disposed: false,
    earth,
    isNarrow: false,
    observer: null,
    reducedMotion,
    root,
    scene,
    renderer,
    target: { ...initialParameters },
    debris,
  };
  instances.set(parentElement, instance);
  root.dataset.sceneInstanceId = String(nextSceneInstanceId);
  nextSceneInstanceId += 1;

  const resize = () => {
    const bounds = root.getBoundingClientRect();
    const width = Math.max(bounds.width, 1);
    const height = Math.max(bounds.height, 1);
    instance.isNarrow = width < 620;
    camera.aspect = width / height;
    camera.position.z = instance.isNarrow ? 8.7 : 8.2;
    camera.updateProjectionMatrix();
    earth.position.set(
      instance.isNarrow ? 1.12 : 2.42,
      instance.isNarrow ? -0.52 : -0.22,
      -4.1,
    );
    earth.scale.setScalar(instance.isNarrow ? 0.74 : 1);
    renderer.setSize(width, height, false);
    applyVisualParameters(instance);
    if (reducedMotion.matches) renderer.render(scene, camera);
  };

  instance.observer = new ResizeObserver(resize);
  instance.observer.observe(root);
  resize();

  const handleMotionChange = () => {
    if (instance.animationFrame !== null) {
      cancelAnimationFrame(instance.animationFrame);
      instance.animationFrame = null;
    }
    if (reducedMotion.matches) {
      instance.root.dataset.animationMode = "reduced-motion";
      instance.current = { ...instance.target };
      applyVisualParameters(instance);
      renderer.render(scene, camera);
    } else {
      startAnimation(instance);
    }
  };
  reducedMotion.addEventListener("change", handleMotionChange);
  if (reducedMotion.matches) {
    root.dataset.animationMode = "reduced-motion";
    renderer.render(scene, camera);
  } else {
    startAnimation(instance);
  }

  const cleanup = () => {
    instance.disposed = true;
    if (instance.animationFrame !== null) {
      cancelAnimationFrame(instance.animationFrame);
    }
    instance.observer?.disconnect();
    reducedMotion.removeEventListener("change", handleMotionChange);
    scene.traverse((object) => {
      if (object instanceof THREE.Mesh || object instanceof THREE.Points) {
        object.geometry.dispose();
        const materials = Array.isArray(object.material)
          ? object.material
          : [object.material];
        for (const material of materials) {
          for (const value of Object.values(material)) {
            if (value instanceof THREE.Texture) value.dispose();
          }
          material.dispose();
        }
      }
    });
    renderer.renderLists.dispose();
    renderer.dispose();
    renderer.forceContextLoss();
    renderer.domElement.remove();
    root.removeAttribute("data-scene-instance-id");
    root.removeAttribute("data-animation-mode");
    instances.delete(parentElement);
  };
  instance.cleanup = cleanup;
  return cleanup;
};

export default AsteroidScene;
