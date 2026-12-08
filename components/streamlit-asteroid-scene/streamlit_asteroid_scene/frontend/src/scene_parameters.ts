import * as THREE from "three";

export type VisualParameters = {
  diameter: number;
  velocity: number;
  brightness: number;
  distance: number;
};

export type SceneParameterInstance = {
  asteroid: THREE.Mesh;
  asteroidMaterial: THREE.MeshStandardMaterial;
  current: VisualParameters;
  debris: THREE.Points;
  earth: THREE.Group;
  isNarrow: boolean;
  root: { dataset: { [key: string]: string | undefined } };
  target: VisualParameters;
};

export function visualScales(parameters: VisualParameters) {
  return {
    diameter: 0.64 + parameters.diameter * 0.74,
    movement: 0.6 + parameters.velocity * 1.2,
    trail: 0.22 + parameters.velocity * 0.63,
    brightness: 0.72 + parameters.brightness * 0.56,
  };
}

export function setSceneParameterTarget(
  instance: SceneParameterInstance,
  target: VisualParameters,
): void {
  instance.target = { ...target };
}

export function applyVisualParameters(instance: SceneParameterInstance): void {
  const scales = visualScales(instance.current);
  const separation = instance.isNarrow
    ? 1.75 + instance.current.distance * 1.1
    : 2.45 + instance.current.distance * 1.6;
  const rotationRate = 0.025 + instance.current.velocity * 0.11;
  const movementRate = 0.65 + instance.current.velocity * 1.35;

  instance.asteroid.scale.setScalar(
    (instance.isNarrow ? 0.84 : 1) * scales.diameter,
  );
  const narrowOffset = instance.isNarrow ? 0.25 : 0;
  instance.asteroid.position.x =
    instance.earth.position.x - separation + narrowOffset;
  instance.debris.position.copy(instance.asteroid.position);
  instance.debris.scale.set(
    0.55 + instance.current.velocity * 1.05,
    0.75 + instance.current.velocity * 0.3,
    1,
  );
  if (instance.debris.material instanceof THREE.PointsMaterial) {
    instance.debris.material.opacity = scales.trail;
    instance.debris.material.size = 0.035 + instance.current.velocity * 0.055;
  }
  instance.asteroidMaterial.color.setScalar(scales.brightness);
  instance.asteroidMaterial.emissiveIntensity =
    0.22 + instance.current.brightness * 0.22;
  instance.asteroid.userData.rotationRate = rotationRate;
  instance.asteroid.userData.movementRate = movementRate;

  const { dataset } = instance.root;
  dataset.visualDiameterScale = scales.diameter.toFixed(3);
  dataset.visualMovementSpeed = scales.movement.toFixed(3);
  dataset.visualTrailIntensity = scales.trail.toFixed(3);
  dataset.visualBrightnessScale = scales.brightness.toFixed(3);
  dataset.visualSeparation = separation.toFixed(3);
  dataset.asteroidScale = instance.asteroid.scale.x.toFixed(3);
  dataset.asteroidPositionX = instance.asteroid.position.x.toFixed(3);
  dataset.asteroidBrightness = instance.asteroidMaterial.color.r.toFixed(3);
  dataset.asteroidEmissiveIntensity =
    instance.asteroidMaterial.emissiveIntensity.toFixed(3);
  dataset.asteroidRotationRate = rotationRate.toFixed(3);
  dataset.asteroidMovementRate = movementRate.toFixed(3);
  if (instance.debris.material instanceof THREE.PointsMaterial) {
    dataset.trailOpacity = instance.debris.material.opacity.toFixed(3);
    dataset.trailSize = instance.debris.material.size.toFixed(3);
  }
}

export function transitionVisualParameters(
  instance: SceneParameterInstance,
  deltaSeconds: number,
): void {
  const progress = 1 - Math.exp(-deltaSeconds * 4.2);
  for (const key of Object.keys(instance.current) as Array<
    keyof VisualParameters
  >) {
    instance.current[key] +=
      (instance.target[key] - instance.current[key]) * progress;
  }
  applyVisualParameters(instance);
}
