import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";

import {
  applyVisualParameters,
  setSceneParameterTarget,
  transitionVisualParameters,
} from "../src/scene_parameters.ts";

function createSceneState() {
  const asteroidMaterial = new THREE.MeshStandardMaterial();
  const asteroid = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 1), asteroidMaterial);
  const earth = new THREE.Group();
  earth.position.x = 2.42;
  const debris = new THREE.Points(
    new THREE.BufferGeometry(),
    new THREE.PointsMaterial({ transparent: true }),
  );
  const parameters = {
    brightness: 0.5,
    diameter: 0.5,
    distance: 0.5,
    velocity: 0.5,
  };

  return {
    asteroid,
    asteroidMaterial,
    current: { ...parameters },
    debris,
    earth,
    isNarrow: false,
    root: { dataset: {} },
    target: { ...parameters },
  };
}

test("each input updates its intended Three.js properties", () => {
  const scene = createSceneState();

  applyVisualParameters(scene);
  const baseline = {
    brightness: scene.asteroidMaterial.color.r,
    positionX: scene.asteroid.position.x,
    scale: scene.asteroid.scale.x,
    trailOpacity: scene.debris.material.opacity,
    trailSize: scene.debris.material.size,
    rotationRate: scene.asteroid.userData.rotationRate,
  };

  scene.current.diameter = 1;
  applyVisualParameters(scene);
  assert.ok(scene.asteroid.scale.x > baseline.scale);

  scene.current.velocity = 1;
  applyVisualParameters(scene);
  assert.ok(scene.asteroid.userData.rotationRate > baseline.rotationRate);
  assert.ok(scene.asteroid.userData.movementRate > 0.65 + 0.5 * 1.35);
  assert.ok(scene.debris.material.opacity > baseline.trailOpacity);
  assert.ok(scene.debris.material.size > baseline.trailSize);

  scene.current.brightness = 1;
  applyVisualParameters(scene);
  assert.ok(scene.asteroidMaterial.color.r > baseline.brightness);
  assert.ok(scene.asteroidMaterial.emissiveIntensity > 0.33);

  scene.current.distance = 1;
  applyVisualParameters(scene);
  assert.ok(scene.asteroid.position.x < baseline.positionX);
  assert.equal(scene.root.dataset.asteroidPositionX, scene.asteroid.position.x.toFixed(3));
});

test("new targets interpolate on the same asteroid instance", () => {
  const scene = createSceneState();
  const asteroid = scene.asteroid;
  const initialScale = asteroid.scale.x;

  applyVisualParameters(scene);
  setSceneParameterTarget(scene, {
    brightness: 1,
    diameter: 1,
    distance: 1,
    velocity: 1,
  });
  transitionVisualParameters(scene, 0.08);

  assert.equal(scene.asteroid, asteroid);
  assert.ok(scene.current.diameter > 0.5 && scene.current.diameter < 1);
  assert.ok(scene.asteroid.scale.x > initialScale);
  assert.ok(scene.asteroid.scale.x < 1.38);
  assert.ok(scene.debris.material.opacity > 0.22);
  assert.ok(scene.asteroidMaterial.color.r > 0.72);
});
