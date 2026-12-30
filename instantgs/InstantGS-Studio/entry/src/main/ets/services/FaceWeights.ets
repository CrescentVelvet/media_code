import { faceDetector } from '@kit.CoreVisionKit'
import { image } from '@kit.ImageKit'
import { fileIo as fs } from '@kit.CoreFileKit'
import { put } from './StudioStore'

// Only selected training frames enter the detector. The coordinates are
// normalized on the very same square the pose frontend samples.
async function detectFrame(path: string, pixels: ArrayBuffer): Promise<string> {
  const file = fs.openSync(path, fs.OpenMode.READ_ONLY)
  try {
    if (fs.readSync(file.fd, pixels, { offset: 16 }) !== pixels.byteLength) {
      throw new Error('Short RGB frame')
    }
  } finally {
    fs.closeSync(file)
  }
  const map = await image.createPixelMap(pixels, {
    size: { width: 1008, height: 1008 },
    srcPixelFormat: image.PixelMapFormat.RGB_888,
    pixelFormat: image.PixelMapFormat.RGBA_8888
  })
  try {
    const faces = await faceDetector.detect({ pixelMap: map })
    let area = 0
    let region = '0 0 0 0'
    for (const face of faces) {
      const r = face.rect
      const size = r.width * r.height
      if (r.width < 44 || r.height < 44 || size > 1008 * 1008 * 0.42 || size <= area) { continue }
      region = [r.left, r.top, r.width, r.height].map((v: number) => (v / 1008).toFixed(6)).join(' ')
      area = size
    }
    return region
  } finally {
    await map.release()
  }
}

export async function prepareFaceWeights(work: string, out: string, frames: number[],
  cancelled: () => boolean): Promise<void> {
  const start = Date.now()
  let ready = false
  let errors = 0
  const rows: string[] = []
  try {
    ready = await faceDetector.init()
    if (!ready) { return }
    const pixels = new ArrayBuffer(1008 * 1008 * 3)
    for (const id of frames) {
      if (cancelled()) { return }
      const path = work + '/raw/raw_' + String(id).padStart(4, '0') + '.rgb'
      try {
        rows.push(await detectFrame(path, pixels))
      } catch (error) {
        if (errors++ === 0) { console.warn('Studio face frame unavailable: ' + String(error)) }
        rows.push('0 0 0 0')
        if (errors >= 3 && rows.length === errors) { break }
      }
    }
    if (rows.length === frames.length) {
      put(out + '/face_weights.txt', [frames.length, Date.now() - start, errors].join(' ') + '\n' + rows.join('\n'))
    }
  } catch (error) {
    console.warn('Studio face weights unavailable: ' + String(error))
  } finally {
    if (ready) {
      try { await faceDetector.release() } catch (error) { console.warn('Studio face release: ' + String(error)) }
    }
  }
}
