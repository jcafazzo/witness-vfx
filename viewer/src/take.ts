import { Euler, Quaternion, Vector3, Matrix4 } from "three";
export type Row = Record<string, any>;
export type Cloud = {
  positions: number[][];
  depth_norm?: number[];
  colors?: number[][];
};
export type Clouds = { face?: Cloud; room?: Cloud };
export const scenes = [
  "Original Room",
  "Wooden Workshop",
  "Desert Canyon",
  "Space Nebula",
  "Alpha Matte",
];
export const keys = ["original", "workshop", "canyon", "nebula", "alpha"];
export const demo = {
  take_id: "C0066",
  slate: "001_A_01",
  duration_sec: 30,
  capture: {
    fps: 30,
    acam_fps: 24,
    resolution: "3840×2160",
    codec: "ProRes",
    color_space: "P3-D65",
    timecode_start: "01:00:00:00",
    bitrate_mbps: 422,
    dropped_frames: 0,
    temp_c: 36.4,
    disk_free_gb: 128,
    battery_pct: 86,
    lens_mm: 24,
    focus_m: 1.2,
    aperture_f: 1.8,
    shutter_denom: 50,
    iso: 1600,
    wb_k: 5400,
    zoom: 1,
  },
};
export function vector(value: any, fields = "xyz") {
  return Array.isArray(value)
    ? value
    : fields.split("").map((key) => value?.[key] ?? NaN);
}
export function pose(row: Row) {
  const data = row.pose ?? row;
  const matrix =
    data.T_world_from_iphone ??
    data.transform ??
    data.matrix ??
    (data.length === 16 ? data : null);
  const position = new Vector3(),
    rotation = new Quaternion();
  if (matrix?.length === 16) {
    const transform = new Matrix4().fromArray(matrix);
    if (matrix[3] || matrix[7] || matrix[11]) transform.transpose();
    transform.decompose(position, rotation, new Vector3());
  } else {
    const coords = vector(
      data.position ??
        data.translation ??
        data.p ??
        data.pos ??
        data.position_m,
    );
    if (coords.every(Number.isFinite)) position.fromArray(coords);
    const quat = vector(
      data.quaternion ?? data.q ?? data.quat ?? data.q_wxyz,
      "wxyz",
    );
    if (quat.every(Number.isFinite))
      rotation.set(quat[1], quat[2], quat[3], quat[0]).normalize();
    if (data.q_xyzw) rotation.fromArray(data.q_xyzw).normalize();
  }
  return { position, rotation };
}
/** Mic levels as [front, back, left, right] in dB; packs may store them as an object. */
function levels(audio: any) {
  if (!audio || typeof audio !== "object") return;
  const list = Array.isArray(audio)
    ? audio
    : [audio.front, audio.back, audio.left, audio.right];
  return [0, 1, 2, 3].map((channel) =>
    Number.isFinite(list[channel]) ? list[channel] : -60,
  );
}
function simulate(index: number) {
  const time = index / 30,
    wave = Math.sin,
    rotation = new Quaternion().setFromEuler(
      new Euler(
        0.1 * wave(time),
        0.29 * wave(time * 0.63),
        0.14 * wave(time * 0.8),
      ),
    );
  return {
    position: [
      0.65 * wave(time * 0.42),
      0.11 * wave(time),
      0.4 * wave(time * 0.8),
    ],
    quaternion: [rotation.w, rotation.x, rotation.y, rotation.z],
    gyro: [1, 2, 3].map(
      (axis) =>
        0.22 * wave(time * axis * 2 + axis) +
        0.06 * wave(time * 15 + axis) +
        0.027 * wave(index * axis),
    ),
    accel: [
      0.13 * wave(time * 4),
      0.96 + 0.1 * wave(time * 3),
      0.18 * wave(time),
    ],
    mag: [18 + wave(time), -32 + wave(time * 2), 42 + wave(time)],
    audio_db: [-15, -29, -21, -24].map(
      (level, channel) =>
        level + 6 * wave(time * 5 + channel) + 3 * wave(index * 0.8),
    ),
    azimuth: 64 * wave(time * 0.76),
  };
}
export function take(
  pack: Row = demo,
  files = new Map<string, File>(),
  manifest: Row = {},
  samples: Row[] = [],
  base = "",
) {
  const simulated = pack === demo,
    meta = { ...pack, ...pack.manifest, ...manifest },
    capture = meta.capture ?? {},
    fps = Number(capture.fps ?? meta.fps) || 30;
  const frames: Row[] = Array.isArray(pack.frames)
    ? pack.frames.map((frame: any) =>
        typeof frame === "string" ? { front: frame } : frame,
      )
    : [];
  const tracks: Record<string, string[]> = {};
  for (const path of files.keys()) {
    if (!/\.(jpg|jpeg|webp|png)$/i.test(path)) continue;
    if (/(^|\/)(calibration|ground_truth)\//i.test(path)) continue;
    const plate = /(^|\/)bg_([a-z]+)/i.exec(path);
    const key =
      (plate && plate[2].toLowerCase() + "_bg") ??
      keys.slice(1).find((name) => path.toLowerCase().includes(name)) ??
      [
        "normal",
        "lidar",
        "truedepth",
        "depth",
        "matte",
        "rear",
        "acam",
        "front",
      ].find((name) => path.toLowerCase().includes(name)) ??
      "front";
    (tracks[key] ??= []).push(path);
  }
  for (const list of Object.values(tracks))
    list.sort((left, right) =>
      left.localeCompare(right, "en", { numeric: true }),
    );
  const telemetry = samples.length
    ? samples
    : (pack.pose_imu ?? pack.telemetry ?? pack.samples ?? []);
  const count = Math.max(
    1,
    Math.round(
      Number(meta.frame_count) ||
        Number(meta.duration_sec) * fps ||
        frames.length ||
        Math.max(0, ...Object.values(tracks).map((list) => list.length)) ||
        telemetry.length ||
        1,
    ),
  );
  const at = (index: number) => {
    if (simulated) return simulate(index) as Row;
    const frame = frames[Math.floor((index * frames.length) / count)] ?? {},
      sample = telemetry[Math.floor((index * telemetry.length) / count)] ?? {};
    const own = { ...frame, ...frame.telemetry, ...frame.imu },
      other = { ...sample, ...sample.imu },
      row: Row = { ...own, ...other };
    const pick = (name: string, unit: string) =>
      own[name] ?? own[unit] ?? other[name] ?? other[unit];
    return {
      ...row,
      gyro: pick("gyro", "gyro_rad_s"),
      accel: pick("accel", "accel_g"),
      mag: pick("mag", "mag_ut"),
      audio_db: levels(row.audio_db),
      azimuth: row.azimuth ?? row.audio_db?.azimuth_deg ?? 0,
    } as Row;
  };
  const cache = new Map<string, HTMLImageElement>();
  let loading = false,
    late = false;
  // Pack paths are relative to viewer_pack.json, which may sit in a subfolder.
  function local(path: string) {
    path = path.replace(/^\.\//, "");
    return (
      files.get(base + path) ?? files.get(path) ?? files.get("frames/" + path)
    );
  }
  function image(path: string) {
    if (!path || typeof path !== "string") return;
    path = path.replace(/^\.\//, "");
    let item = cache.get(path);
    if (!item) {
      const file = local(path);
      if (files.size && !file) return;
      item = new Image();
      item.src = file
        ? URL.createObjectURL(file)
        : simulated
          ? "./demo/" + path + ".jpg"
          : "./sample-take/" + path;
      cache.set(path, item);
      if (cache.size > 320) {
        const first = cache.keys().next().value!;
        URL.revokeObjectURL(cache.get(first)!.src);
        cache.delete(first);
      }
    }
    if (!item.complete) loading = true;
    return item.naturalWidth ? item : undefined;
  }
  function read(index: number, ...names: string[]) {
    for (let ahead = 1; ahead <= 5; ahead++) lookup((index + ahead) % count, names);
    loading = false;
    const found = lookup(index, names);
    late ||= loading;
    return found;
  }
  function lookup(index: number, names: string[]) {
    const frame = frames[Math.floor((index * frames.length) / count)] ?? {};
    const usable = (path: unknown): path is string =>
      typeof path === "string" && (!files.size || !!local(path));
    // What the pack says about this frame wins over guesses from file names.
    for (const name of names)
      for (const group of [
        frame,
        frame.images,
        frame.paths,
        frame.composites,
        frame.composited,
      ])
        if (usable(group?.[name])) return image(group[name]);
    for (const name of names) {
      const list = tracks[name] ?? pack.frames?.[name] ?? pack[name],
        path = Array.isArray(list)
          ? list[Math.floor((index * list.length) / count)]
          : null;
      if (usable(path)) return image(path);
    }
  }
  return {
    at,
    meta,
    capture,
    simulated,
    clouds: { face: pack.face_cloud, room: pack.room_cloud } as Clouds,
    fps,
    count,
    image,
    read,
    /** True if an image read since the last call is still loading. */
    stalled() {
      const was = late;
      late = false;
      return was;
    },
    dispose() {
      for (const item of cache.values()) URL.revokeObjectURL(item.src);
    },
  };
}
/** Files from the folder picker, keyed by path inside the chosen folder. */
export function picked(list: FileList) {
  return new Map(
    Array.from(list, (file) => [
      file.webkitRelativePath.split("/").slice(1).join("/") || file.name,
      file,
    ]),
  );
}
/** Files from a drop, keyed the same way. Call it before any await in the drop handler. */
export async function dropped(items: DataTransferItemList) {
  const files = new Map<string, File>(),
    roots = Array.from(items, (item) => item.webkitGetAsEntry());
  async function walk(entry: FileSystemEntry, path: string): Promise<void> {
    if (entry.isFile) {
      files.set(
        path,
        await new Promise<File>((resolve, reject) =>
          (entry as FileSystemFileEntry).file(resolve, reject),
        ),
      );
      return;
    }
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    // readEntries returns at most 100 entries a call.
    for (;;) {
      const batch = await new Promise<FileSystemEntry[]>((resolve, reject) =>
        reader.readEntries(resolve, reject),
      );
      if (!batch.length) return;
      await Promise.all(
        batch.map((child) =>
          walk(child, path ? path + "/" + child.name : child.name),
        ),
      );
    }
  }
  for (const entry of roots)
    if (entry) await walk(entry, entry.isFile ? entry.name : "");
  return files;
}
export async function folder(files: Map<string, File>) {
  const json = async (name: string) =>
    JSON.parse((await files.get(name)?.text()) || "{}");
  const manifest = await json("manifest.json"),
    packPath =
      [
        manifest.files?.viewer_pack,
        "viewer_pack/viewer_pack.json",
        "viewer_pack.json",
      ].find((path) => files.has(path)) ?? "",
    pack = await json(packPath),
    lines = await files
      .get(manifest.files?.pose_imu ?? "pose_imu.jsonl")
      ?.text();
  if (
    !lines &&
    !Object.keys(manifest).length &&
    !Object.keys(pack).length &&
    ![...files.keys()].some((path) => /\.(jpg|jpeg|webp|png)$/i.test(path))
  )
    throw Error("No take data found");
  return take(
    pack,
    files,
    manifest,
    lines
      ?.split(/\r?\n/)
      .filter((line) => line.trim())
      .map((line) => JSON.parse(line)),
    packPath.slice(0, packPath.lastIndexOf("/") + 1),
  );
}
