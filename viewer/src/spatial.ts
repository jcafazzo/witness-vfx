import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { pose, type Cloud, type Clouds, type Row } from "./take";
type Sources = {
  clouds: Clouds;
  front?: HTMLImageElement;
  normal?: HTMLImageElement;
  rear?: HTMLImageElement;
  rgb?: HTMLImageElement;
};
export function spatial(canvas: HTMLCanvasElement, fusion = false) {
  const context = canvas.getContext("webgl2", { antialias: true });
  if (!context) {
    canvas.parentElement!.insertAdjacentHTML(
      "beforeend",
      "<small>WebGL 2 unavailable</small>",
    );
    return () => 0;
  }
  const renderer = new THREE.WebGLRenderer({ canvas, context }),
    scene = new THREE.Scene(),
    camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
  renderer.setClearColor(0x05080c);
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  camera.position.set(
    ...((fusion ? [2.6, 1.65, 2.9] : [0, 0, 3.1]) as [number, number, number]),
  );
  const controls = new OrbitControls(camera, canvas);
  controls.target.z = fusion ? -1 : 0;
  controls.enablePan = fusion;
  controls.update();
  const rig = new THREE.Group();
  scene.add(rig);
  function cloud(size: number) {
    const geometry = new THREE.BufferGeometry(),
      points = new THREE.Points(
        geometry,
        new THREE.PointsMaterial({
          size,
          vertexColors: true,
          sizeAttenuation: false,
        }),
      );
    points.frustumCulled = false;
    return points;
  }
  const face = cloud(fusion ? 0.8 : 1.1),
    room = cloud(0.8);
  rig.add(face);
  if (fusion) {
    scene.add(room, new THREE.AxesHelper(0.65));
    const grid = new THREE.GridHelper(10, 40, 0x395465, 0x192933);
    grid.position.y = -1;
    scene.add(grid);
    face.scale.setScalar(0.28);
    face.position.z = 0.68;
    const corners = [
      [-0.52, -0.33, -0.75],
      [0.52, -0.33, -0.75],
      [0.52, 0.33, -0.75],
      [-0.52, 0.33, -0.75],
    ];
    for (const [index, corner] of corners.entries()) {
      const geometry = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(),
        new THREE.Vector3(...corner),
        new THREE.Vector3(...corners[(index + 1) % 4]),
      ]);
      rig.add(
        new THREE.Line(
          geometry,
          new THREE.LineBasicMaterial({
            color: index === 2 ? 0xffffff : 0x45ff99,
          }),
        ),
      );
    }
  }
  const trail = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0x46ffbc }),
  );
  if (fusion) scene.add(trail);
  const scratch = document.createElement("canvas"),
    brush = scratch.getContext("2d", { willReadFrequently: true })!,
    ramp = [
      "#b800ed",
      "#ff1266",
      "#ff4920",
      "#ffa600",
      "#ffea64",
      "#fffceb",
    ].map((color) => new THREE.Color(color));
  let lastFront: unknown = null,
    lastRear: unknown = null,
    lastTrail: unknown;
  function upload(front: boolean, positions: number[], colors: number[]) {
    const geometry = (front ? face : room).geometry;
    geometry.dispose();
    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(positions, 3),
    );
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  }
  function heat(color: THREE.Color, distance: number) {
    const level = Math.min(4.999, Math.max(0, distance * 5));
    color
      .copy(ramp[Math.floor(level)])
      .lerp(ramp[Math.ceil(level)], level % 1);
  }
  /** Face points live in the rig when made from an image, in the world when scanned. */
  function placeFace(scanned: boolean) {
    face.material.size = scanned
      ? fusion
        ? 1.5
        : 3.4
      : fusion
        ? 0.8
        : 1.1;
    if (!fusion) return;
    (scanned ? scene : rig).add(face);
    face.scale.setScalar(scanned ? 1 : 0.28);
    face.position.z = scanned ? 0 : 0.68;
  }
  /** Scanned points in metres, in the Y-up world the poses use. */
  function scan(front: boolean, { positions, depth_norm, colors }: Cloud) {
    const points = positions.flat(),
      shades: number[] = [],
      color = new THREE.Color();
    for (let index = 0; index < positions.length; index++) {
      const distance = depth_norm?.[index] ?? 0.5,
        rgb = colors?.[index];
      if (front) heat(color, distance);
      else if (rgb)
        color.setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
      else color.setHSL(0.49 + distance * 0.18, 0.65, 0.55);
      shades.push(color.r, color.g, color.b);
    }
    if (front && !fusion) {
      // The subject faces the phone (-Z): turn them to the camera and fill the panel.
      const box = new THREE.Box3().setFromArray(points),
        center = box.getCenter(new THREE.Vector3()),
        size = 1.75 / (box.max.y - box.min.y || 1);
      for (let index = 0; index < points.length; index += 3) {
        points[index] = (center.x - points[index]) * size;
        points[index + 1] = (points[index + 1] - center.y) * size;
        points[index + 2] = (center.z - points[index + 2]) * size;
      }
    }
    upload(front, points, shades);
  }
  function populate(
    front: boolean,
    map?: HTMLImageElement,
    rgb?: HTMLImageElement,
  ) {
    const width = front ? 190 : 280,
      height = front ? 160 : 150;
    scratch.width = width;
    scratch.height = height;
    function pixels(image?: HTMLImageElement) {
      if (!image) return;
      brush.drawImage(image, 0, 0, width, height);
      return brush.getImageData(0, 0, width, height).data;
    }
    const depth = pixels(map),
      texture = pixels(rgb),
      positions: number[] = [],
      colors: number[] = [],
      color = new THREE.Color();
    for (let vertical = 0; vertical < height; vertical++)
      for (let horizontal = 0; horizontal < width; horizontal++) {
        const offset = (vertical * width + horizontal) * 4,
          across = (horizontal / width) * 2 - 1,
          up = 1 - (vertical / height) * 2;
        let distance = depth ? depth[offset] / 255 : 0;
        if (front) {
          const radius = (across / 0.54) ** 2 + ((up - 0.21) / 0.75) ** 2,
            gaussian = (center: number, spread: number) =>
              Math.exp(-((up - center) ** 2) / spread);
          if (!depth) {
            if (
              radius > 1 &&
              (up > 0 || Math.abs(across) > 0.26) &&
              up > -0.54 - 0.38 * across ** 2
            )
              continue;
            distance =
              radius <= 1
                ? 0.25 +
                  0.55 * Math.sqrt(1 - radius) +
                  0.19 *
                    Math.exp(-(across ** 2) / 0.015) *
                    gaussian(0.14, 0.035) -
                  0.15 *
                    Math.exp(-((Math.abs(across) - 0.2) ** 2) / 0.01) *
                    gaussian(0.32, 0.006) -
                  0.1 *
                    gaussian(-0.12, 0.001) *
                    Math.exp(-(across ** 2) / 0.025)
                : 0.38 - 0.35 * Math.abs(across);
          } else if (texture) {
            if (texture[offset] + texture[offset + 1] + texture[offset + 2] < 90)
              continue;
            distance = 0.55;
          } else if (!distance || !depth[offset + 3]) continue;
          positions.push(across, up, distance - 0.55);
          if (texture)
            color.setRGB(
              texture[offset] / 255,
              texture[offset + 1] / 255,
              texture[offset + 2] / 255,
              THREE.SRGBColorSpace,
            );
          else heat(color, distance);
        } else {
          const range = depth?.length
            ? 1 + distance * 3
            : Math.min(3.7, 1.8 / Math.abs(across), 1.65 / Math.abs(up));
          positions.push(across * range, up * range * 0.6, -range);
          if (texture)
            color.setRGB(
              texture[offset] / 255,
              texture[offset + 1] / 255,
              texture[offset + 2] / 255,
              THREE.SRGBColorSpace,
            );
          else color.setHSL(0.49 + distance * 0.18, 0.65, 0.55);
        }
        colors.push(color.r, color.g, color.b);
      }
    upload(front, positions, colors);
  }
  return (
    row: Row,
    demo: boolean,
    history: THREE.Vector3[],
    index: number,
    { clouds, front, normal, rear, rgb }: Sources,
  ) => {
    const faceScan = clouds.face?.positions?.length ? clouds.face : undefined,
      roomScan = clouds.room?.positions?.length ? clouds.room : undefined;
    const { position, rotation } = pose(row);
    rig.quaternion.copy(rotation);
    if (fusion) {
      rig.position.copy(position);
      if (lastTrail !== history) {
        trail.geometry.dispose();
        trail.geometry = new THREE.BufferGeometry().setFromPoints(history);
        lastTrail = history;
      }
      trail.geometry.setDrawRange(0, index + 1);
      room.visible = !!roomScan || !!rear || !!rgb;
      if (roomScan) {
        if (lastRear !== roomScan) scan(false, roomScan);
        lastRear = roomScan;
      } else if (lastRear !== (rear || rgb) || (!!rear && !!rgb)) {
        populate(false, rear, rgb);
        lastRear = rear || rgb;
      }
    } else rig.rotateY(-0.32);
    // A normal map alone has no depth, so it is drawn as a flat sheet in its own colours.
    const sheet = front ? undefined : normal,
      source = faceScan ?? front ?? sheet ?? demo;
    face.visible = !!source;
    if (lastFront !== source) {
      placeFace(!!faceScan);
      if (faceScan) scan(true, faceScan);
      else if (source) populate(true, front ?? sheet, sheet);
      lastFront = source;
    }
    const { clientWidth, clientHeight } = canvas;
    if (clientWidth && clientHeight) {
      if (
        camera.aspect !== clientWidth / clientHeight ||
        canvas.height !== Math.floor(clientHeight * renderer.getPixelRatio())
      ) {
        camera.aspect = clientWidth / clientHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(clientWidth, clientHeight, false);
      }
      renderer.render(scene, camera);
    }
    return [face, room].reduce(
      (total, points) =>
        total +
        (points.visible ? points.geometry.attributes.position?.count || 0 : 0),
      0,
    );
  };
}
