// Types for reader.js.

/** The 36 tile codes, in the order the namer scores them: craks 1k–9k, bams 1b–9b, dots 1d–9d, winds N E W S,
 *  dragons R (red) G (green) O (white, "soap"), then F (flower) and J (joker). */
export declare const CODES: readonly string[];
export type Code = string;

/** A tile's box in the photo, in pixels, with the finder's score. */
export interface Box { x1: number; y1: number; x2: number; y2: number; s: number }

export interface Tile {
  b: Box;
  /** 37 probabilities: the 36 codes, then "not a tile". */
  p: Float32Array;
  /** Five fingerprints (5 × 1024 floats), one for each of the reader's five cuts of the tile. */
  e: Float32Array;
  /** The name it's sure enough of, or null for a blank the player should fill in. */
  code: Code | null;
  /** Its best guess, even when code is null. */
  guess: Code;
  rank: number;
  /** True when the name came from matching a tile the player's set memory already knows. */
  known?: boolean;
}

/** What the reader remembers of one set: fingerprints and their codes. Belongs to one model version. */
export interface Memory { f: Float32Array; y: number[] }

/** A kept tile picture: survives model updates, unlike Memory. Store picture however suits you (a JPEG Blob works). */
export interface Kept { code: Code; picture: HTMLCanvasElement | ImageBitmap | HTMLImageElement | OffscreenCanvas }

export type Photo = HTMLImageElement | HTMLCanvasElement | ImageBitmap;

export interface RackRead {
  /** The rack's tiles in order, the row facing the player last. */
  tiles: Tile[];
  /** The photo as read, after any leveling: pass it to snapshot() and cutout(). */
  im: HTMLCanvasElement;
  /** How sure the namer was on average. */
  sure: number;
  /** The rack looks like a set it hasn't been shown. */
  newSet: boolean;
  /** Share of tiles that matched the memory well. */
  alike: number;
  /** The memory is probably of another set. */
  other: boolean;
  second: boolean;
  deep: number;
  ms: number;
}

export interface SetRead {
  /** One of each tile, named by where it lies: craks, bams, dots, then N E W S R G O, then flowers and jokers below. */
  tiles: Tile[];
  im: HTMLCanvasElement;
  counts: number[];
  rows: number[];
  odd: number[];
  missing: number;
  extras: number;
  ms: number;
}

export interface Reader {
  CODES: readonly string[];
  version: string | null;
  /** Reads a rack. memory: what it has learned of this set, or null. again: take a second, closer look when tiles seem missing. */
  read(photo: Photo, memory?: Memory | null, again?: boolean): Promise<RackRead>;
  /** Reads a whole set laid out in rows, one of each tile. */
  readSet(photo: Photo): Promise<SetRead>;
  /** Adds checked tiles (each with a code) to a set's memory. memory may be null to start one. */
  learn(memory: Memory | null, tiles: Array<Pick<Tile, 'e'> & { code: Code | null }>): Memory;
  decide(tiles: Tile[], memory: Memory | null): Omit<RackRead, 'im' | 'second' | 'deep' | 'ms'>;
  /** A 120 × 160 picture of one tile, for showing. */
  picture(im: HTMLCanvasElement, b: Box, w?: number, h?: number): HTMLCanvasElement;
  /** A tile's picture with a little more edge, never more pixels than the photo had: what to send to help train. */
  cutout(im: HTMLCanvasElement, b: Box): HTMLCanvasElement;
  /** Small pictures of checked tiles, to keep beside the memory. */
  snapshot(im: HTMLCanvasElement, tiles: Tile[]): Kept[];
  /** The newest perKind pictures of each code (twice that for flowers and jokers). Default 4. */
  trim(pictures: Kept[], perKind?: number): Kept[];
  /** A set's memory rebuilt from kept pictures with the models loaded now: what to do after a model update. */
  relearn(pictures: Kept[]): Promise<Memory>;
}

export interface Models { finder: ArrayBuffer; namer: ArrayBuffer; version: string }

/** Fetches <base>manifest.json and both models, checking their checksums. cache: a Cache Storage name to keep them in,
 *  with the manifest, so they still load with no connection. */
export declare function loadModels(base: string | URL, options?: { cache?: string | null; fetch?: typeof fetch }): Promise<Models>;

/** ort: the onnxruntime-web module, configured by your app (ort.env.wasm.wasmPaths). */
export declare function createReader(options: { ort: unknown; finder: ArrayBuffer | Uint8Array; namer: ArrayBuffer | Uint8Array; version?: string | null }): Promise<Reader>;
