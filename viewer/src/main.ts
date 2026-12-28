import "./style.css";
import {
  take,
  folder,
  picked,
  dropped,
  scenes,
  keys,
  pose,
  vector,
} from "./take";
import { Euler, Vector3 } from "three";
import { spatial } from "./spatial";
const element = (id: string) => document.getElementById(id) as HTMLInputElement;
const colors = [
  "#46d8ff",
  "#fc68cd",
  "#49e6b0",
  "#ffb84e",
  "#48e8b1",
  "#f3f6fc",
  "#45dafa",
  "#b499ff",
  "#47e3b2",
  "#ffbe63",
];
const titles = [
  "FRONT RGB",
  "TRUEDEPTH",
  "REAR RGB",
  "REAR LIDAR",
  "3D FUSION - MESH",
  "A-CAM - FINAL",
  "IMU",
  "ATTITUDE",
  "SPATIAL AUDIO",
  "CAPTURE",
];
const extras = [
  '<button id="swap">Original ▾</button>',
  "THERMAL",
  "RGB",
  "DEPTH",
  "6-DOF",
  '<button id="compare">Relighting Compare</button>',
  "XYZ",
  "WXYZ",
  "48 KHZ　24-BIT",
  "",
];
element("app").innerHTML =
  `<header><strong><svg width="31" height="26" viewBox="0 0 32 26"><path d="M2 3l7 19 7-14 7 14 7-19" fill="none" stroke="#49dcff" stroke-width="3"/></svg>WITNESS - <span id="name"></span></strong><b id="source"></b><time id="tc"></time><b id="fps"></b><button id="play" aria-label="Pause">Ⅱ</button><input type="range" id="seek" min="0" aria-label="Timeline"><div id="system"></div><button id="load">↥　Load .witness Take</button><input id="files" type="file" webkitdirectory multiple hidden></header><nav>BACKGROUND SWAP ${scenes.map((scene, index) => `<button data-index="${index}">${scene}</button>`).join("")}<span id="status"></span></nav><main>${titles.map((title, index) => `<section style="--accent:${colors[index]}"><h2>${title}<small id="extra${index}">${extras[index]}</small></h2><article><canvas id="view${index}"></canvas>${["", '<canvas id="pip"></canvas><i></i>', "", '<footer>ACCEL 0 <progress id="peak" max="2"></progress> 1.0　2.0</footer>', '<footer id="points"></footer>', '<aside id="hud"></aside><input hidden id="split" type="range" aria-label="Raw versus relit"><footer id="focus"></footer>', '<div id="imu"></div>', '<div id="angles"></div><div id="quat"></div>', '<div id="meters"></div>', '<div id="bars"></div><div id="meta"></div>'][index]}</article></section>`).join("")}</main>`;
const canvas = (id: string) => element(id) as unknown as HTMLCanvasElement;
const thermal = spatial(canvas("view1")),
  fusion = spatial(canvas("view4"), true);
let current = take(),
  clock = 0,
  playing = true,
  scene = 1,
  swap = false,
  compare = false,
  peak = 0,
  history: Vector3[] = [],
  travel: number[] = [],
  manual = false;
const put = (id: string, text: string) => {
  if (element(id).textContent !== text) element(id).textContent = text;
};
const digits = (value: number, precision = 2) =>
  Number.isFinite(value) ? value.toFixed(precision) : "—";
function activate(next: typeof current) {
  current.dispose();
  current = next;
  clock = peak = 0;
  history = [];
  travel = [];
  put("name", current.meta.take_id || "LOCAL");
  put("source", current.simulated ? "DEMO" : "TAKE");
  put("fps", digits(current.fps) + " FPS");
  element("seek").max = String(current.count - 1);
  for (let frame = 0; frame < current.count; frame++) {
    const { position } = pose(current.at(frame));
    travel.push(
      frame ? travel[frame - 1] + position.distanceTo(history[frame - 1]) : 0,
    );
    history.push(position);
  }
  put("status", "");
}
activate(take());
fetch("./sample-take/viewer_pack.json")
  .then((response) => response.json())
  .then((pack) => {
    if (!manual) activate(take(pack));
  })
  .catch(() => {});
element("load").onclick = () => element("files").click();
async function open(files: Map<string, File> | Promise<Map<string, File>>) {
  manual = true;
  try {
    activate(await folder(await files));
  } catch {
    put("status", "Unable to read take");
  }
}
element("files").onchange = () => {
  const files = picked(element("files").files!);
  element("files").value = "";
  if (files.size) open(files);
};
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => {
  event.preventDefault();
  if (event.dataTransfer?.types.includes("Files"))
    open(dropped(event.dataTransfer.items));
});
element("play").onclick = () => {
  playing = !playing;
  put("play", playing ? "Ⅱ" : "▶");
  element("play").ariaLabel = playing ? "Pause" : "Play";
};
element("seek").oninput = () => {
  clock = +element("seek").value;
  peak = 0;
};
element("swap").onclick = () => {
  swap = !swap;
  put("swap", swap ? "Swapped ▾" : "Original ▾");
};
element("compare").onclick = () => {
  compare = !compare;
  element("split").hidden = !compare;
  element("compare").classList.toggle("active", compare);
};
document
  .querySelectorAll<HTMLButtonElement>("nav button")
  .forEach((button, index) => {
    button.onclick = () => {
      scene = index;
      document.querySelector("nav .active")?.classList.remove("active");
      button.classList.add("active");
    };
    if (index === scene) button.click();
  });
function draw(id: string) {
  const target = canvas(id);
  const width = target.clientWidth,
    height = target.clientHeight;
  if (target.width !== width * 2 || target.height !== height * 2) {
    target.width = width * 2;
    target.height = height * 2;
  }
  const brush = target.getContext("2d")!;
  brush.setTransform(2, 0, 0, 2, 0, 0);
  brush.clearRect(0, 0, width, height);
  return { brush, width, height };
}
const silhouette = new Path2D(
  "M0 196L56 165L61 151L57 132Q48 137 47 98C24 57 55 15 102 15Q141 14 156 67L157 80L149 101Q150 136 142 133L136 153L145 166L200 196V300H0Z",
);
/** Draws a frame, or returns false and keeps the last one while its images load. */
function render(frame: number) {
  const { at, read, simulated, image, capture, meta, fps, clouds } = current,
    row = at(frame),
    seconds = frame / fps,
    front =
      read(frame, "front_rgb", "front") ||
      (simulated ? image("front") : undefined),
    rear =
      read(frame, "rear_rgb", "rear") ||
      (simulated ? image("rear") : undefined),
    depth = read(frame, "truedepth", "front_depth"),
    normal = read(frame, "normal", "normals", "truedepth", "front_depth"),
    lidar = read(frame, "lidar_depth", "lidar", "depth", "rear_depth"),
    key = keys[scene],
    names = key === "alpha" ? ["alpha", "matte"] : [key],
    final = read(
      frame,
      ...names,
      ...names.map((name) => `composite_${name}`),
      `${key}_bg`,
    ),
    raw = read(frame, "acam_raw", "original", "acam", "raw") || front;
  if (current.stalled()) return false;
  const timebase = Math.round(fps),
    start = String(capture.timecode_start || "00:00:00:00")
      .split(/[:;]/)
      .map(Number),
    time =
      frame +
      (((start[0] * 60 + start[1]) * 60 + start[2]) * timebase + start[3]);
  put(
    "tc",
    [
      Math.floor(time / timebase / 3600) % 24,
      Math.floor(time / timebase / 60) % 60,
      Math.floor(time / timebase) % 60,
      time % timebase,
    ]
      .map((value) => String(value).padStart(2, "0"))
      .join(":"),
  );
  element("seek").value = String(frame);
  const accel = vector(row.accel),
    magnitude = Math.hypot(...accel);
  peak = Math.max(magnitude || 0, peak - 0.008);
  element("peak").value = String(peak);
  thermal(row, simulated, history, frame, { clouds, front: depth, normal });
  for (const id of ["view0", "view2", "view3", "view5", "pip"]) {
    const { brush, width, height } = draw(id);
    function cover(source?: HTMLImageElement) {
      if (!source) return;
      const scale = Math.max(width / source.width, height / source.height);
      brush.drawImage(
        source,
        (width - source.width * scale) / 2,
        (height - source.height * scale) * (simulated && source === front ? 0.21 : 0.5),
        source.width * scale,
        source.height * scale,
      );
    }
    if (id === "view2") cover(rear);
    else if (id === "pip")
      cover(
        normal || (canvas("view1") as any),
      );
    else if (id === "view3") {
      cover(lidar || rear);
      if (!lidar && rear && width && height) {
        const pixels = brush.getImageData(0, 0, width * 2, height * 2);
        for (let offset = 0; offset < pixels.data.length; offset += 4) {
          const level =
            pixels.data[offset] / 510 +
            Math.abs(offset / pixels.data.length - 0.42);
          pixels.data[offset] = 255 * (level * 3 - 1);
          pixels.data[offset + 1] = 255 * Math.sin(level * 3.14);
          pixels.data[offset + 2] = 255 * (2 - 3 * level);
        }
        brush.putImageData(pixels, 0, 0);
      }
    } else if (id === "view0" && !swap) cover(front);
    else {
      if (final) cover(final);
      else if (simulated) {
        if (scene !== 4)
          cover(image(["rear", "wood", "canyon", "space"][scene]));
        brush.save();
        const size = height / 220;
        brush.translate(
          width / 2 - 100 * size + 5 * Math.sin(seconds),
          height * 0.03,
        );
        brush.scale(size, size);
        brush.clip(silhouette);
        if (scene === 4) {
          brush.fillStyle = "white";
          brush.fillRect(0, 0, 200, 300);
        } else if (front) {
          brush.drawImage(front, 0, 0, 200, 300);
          const light = brush.createLinearGradient(25, 0, 185, 0);
          light.addColorStop(
            0,
            ["#a4efff66", "#ff942a99", "#ff803999", "#996affbb"][scene],
          );
          light.addColorStop(1, "#090f2055");
          brush.fillStyle = light;
          brush.fillRect(0, 0, 200, 300);
        }
        brush.restore();
      } else cover(raw);
      if (compare && id === "view5") {
        const boundary = (width * +element("split").value) / 100;
        brush.save();
        brush.beginPath();
        brush.rect(0, 0, boundary, height);
        brush.clip();
        cover(raw);
        brush.restore();
        brush.fillStyle = "white";
        brush.fillRect(boundary, 0, 1, height);
      }
    }
  }
  const count = fusion(row, simulated, history, frame, {
    clouds,
    front: depth,
    normal,
    rear: lidar,
    rgb: rear,
  });
  put(
    "points",
    `DIST. TRAVELLED  ${digits(travel[frame])} M     POINTS  ${count.toLocaleString()}`,
  );
  const info = { ...capture, ...row.capture };
  put(
    "hud",
    `ISO ${info.iso ?? "—"}　 f/${info.aperture_f ?? "—"}　 1/${info.shutter_denom ?? "—"}`,
  );
  put(
    "focus",
    `${digits(info.acam_fps)} FPS　 FOCUS ${info.focus_m ?? "—"} M ${compare ? "　 RAW │ NORMAL-RELIT" : ""}`,
  );
  put(
    "system",
    `MEM ${row.mem_mb ?? (simulated ? Math.round(842 + Math.sin(seconds) * 6) : "—")} MB　 CPU ${row.cpu_pct ?? (simulated ? Math.round(24 + 5 * Math.sin(seconds)) : "—")}%　 BAT ${info.battery_pct ?? "—"}%`,
  );
  const axes = ["#ff5967", "#48e699", "#479eff"];
  const plot = draw("view6");
  axes.forEach((color, axis) => {
    const { brush, width, height } = plot;
    brush.strokeStyle = color;
    brush.beginPath();
    for (let sample = 0; sample < 110; sample++) {
      const value = vector(
        at((frame + current.count * 110 + sample - 109) % current.count).gyro,
      )[axis];
      brush.lineTo((sample * width) / 109, height * (0.5 - value * 0.65));
    }
    brush.stroke();
  });
  element("imu").innerHTML = [
    "",
    "X",
    "Y",
    "Z",
    "GYRO (RAD/S)",
    ...vector(row.gyro).map((value) => digits(value)),
    "ACCEL (G)",
    ...accel.map((value) => digits(value)),
    "MAG (uT)",
    ...vector(row.mag).map((value) => digits(value, 1)),
  ]
    .map((value) => `<span>${value}</span>`)
    .join("");
  const { rotation } = pose(row),
    angles = new Euler().setFromQuaternion(rotation);
  put(
    "angles",
    ["ROLL", "PITCH", "YAW"]
      .map(
        (name, index) =>
          name +
          "  " +
          digits(([angles.z, angles.x, angles.y][index] * 180) / Math.PI, 1) +
          "°",
      )
      .join("\n"),
  );
  put(
    "quat",
    "QUATERNION\n" +
      [rotation.w, rotation.x, rotation.y, rotation.z]
        .map((value, index) => "WXYZ"[index] + " " + digits(value, 3))
        .join("  "),
  );
  const phone = draw("view7");
  phone.brush.translate(phone.width / 2, phone.height / 2);
  phone.brush.strokeStyle = colors[7];
  const corners = Array.from({ length: 8 }, (_, index) =>
    new Vector3(index & 1 ? 28 : -28, index & 2 ? 50 : -50, index & 4 ? 5 : -5)
      .applyQuaternion(rotation)
      .applyEuler(new Euler(0.6, 0.55, -0.35)),
  );
  corners.forEach((point, index) => {
    for (const bit of [1, 2, 4]) {
      const other = corners[index ^ bit];
      phone.brush.beginPath();
      phone.brush.moveTo(point.x, point.y);
      phone.brush.lineTo(other.x, other.y);
      phone.brush.stroke();
    }
  });
  const radar = draw("view8"),
    radius = Math.min(radar.width, radar.height) * 0.43,
    pen = radar.brush;
  pen.translate(radar.width / 2, radar.height / 2);
  pen.strokeStyle = "#225948";
  for (const scale of [0.33, 0.66, 1]) {
    pen.beginPath();
    pen.arc(0, 0, radius * scale, 0, Math.PI * 2);
    pen.stroke();
  }
  for (let tick = 0; tick < 12; tick++) {
    pen.rotate(Math.PI / 6);
    pen.beginPath();
    pen.moveTo(0, 0);
    pen.lineTo(0, -radius);
    pen.stroke();
  }
  pen.rotate(((row.azimuth || 0) * Math.PI) / 180);
  pen.fillStyle = "#43ffc250";
  pen.beginPath();
  pen.moveTo(0, 0);
  pen.arc(0, 0, radius, -1.9, -1.24);
  pen.fill();
  pen.fillStyle = "#56ffbf";
  pen.fillRect(-2, -radius * 0.8, 5, 5);
  element("meters").innerHTML = ["FRONT", "BACK", "L", "R"]
    .map((name, index) => {
      const level = row.audio_db?.[index];
      return `<div>${name}　${digits(level, 1)} dB<progress max="60" value="${60 + Number(level) || 0}"></progress></div>`;
    })
    .join("");
  element("bars").innerHTML = ["SHUTTER", "ISO", "WB", "FRONT", "REAR"]
    .map(
      (name, index) =>
        `<div>${name}<progress value="${[info.shutter_denom / 200, info.iso / 3200, info.wb_k / 8500, Number(!!front), Number(!!rear)][index] || 0}"></progress></div>`,
    )
    .join("");
  put(
    "meta",
    Object.entries({
      RES: info.resolution,
      FPS: fps,
      CODEC: info.codec,
      COLOR: info.color_space,
      TC: info.timecode_start,
      BITRATE: info.bitrate_mbps,
      DROPPED: info.dropped_frames,
      TEMP: info.temp_c,
      DISK: info.disk_free_gb,
      BATTERY: info.battery_pct,
      LENS: info.lens_mm,
      FOCUS: info.focus_m,
      EXPOSURE: info.exposure_ev,
      ZOOM: info.zoom,
      SLATE: meta.slate,
    })
      .map(([label, value]) => label + " " + (value ?? "—"))
      .join("\n"),
  );
  return true;
}
let previous = performance.now(),
  ready = true;
function animate(now: number) {
  requestAnimationFrame(animate);
  if (now - previous < 30) return;
  if (playing && ready)
    clock = (clock + ((now - previous) * current.fps) / 1000) % current.count;
  previous = now;
  ready = render(Math.floor(clock));
}
requestAnimationFrame(animate);
