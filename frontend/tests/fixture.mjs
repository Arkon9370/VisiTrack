import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'

// A fictional face drawn with ellipses and deterministic texture. No biometric fixture is stored in Git.
export function makeVideo(path) {
  const width = 320, height = 240
  const frame = Buffer.alloc(width * height * 1.5, 128)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const face = ((x - 160) / 78) ** 2 + ((y - 116) / 97) ** 2 < 1
      const eye = [131, 189].some((center) => ((x - center) / 13) ** 2 + ((y - 96) / 8) ** 2 < 1)
      const mouth = ((x - 160) / 25) ** 2 + ((y - 151) / 6) ** 2 < 1
      const texture = ((x >> 2) ^ (y >> 2)) % 2 === 0 ? 15 : -15
      frame[y * width + x] = (face ? eye || mouth ? 68 : 162 : 108) + texture
    }
  }
  const prefix = Buffer.from(`YUV4MPEG2 W${width} H${height} F30:1 Ip A1:1 C420jpeg\n`)
  const frames = Array.from({ length: 4 }, () => [Buffer.from('FRAME\n'), frame]).flat()
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, Buffer.concat([prefix, ...frames]))
}
