import { fileIo as fs, fileUri } from '@kit.CoreFileKit'

export class StudioItem {
  id: string = ''
  title: string = ''
  made: number = 0
  count: number = 0
  valid: number = 0
  span: number = -1
  lateral: number = -1
  duration: number = 0
  video: boolean = false
  samples: number = 0
  codecError: string = ''
  source: string = ''
  mode: number = 0
  steps: number = 0
  splats: number = 0
  refined: number = 0
  refinedSplats: number = 0
  peak: number = 0
  cameras: number = 0
  points: number = 0
  frontMs: number = 0
  preparedPoseMs: number = 0
  trainMs: number = 0
  loadMs: number = 0
  totalMs: number = 0
  firstFrameMs: number = 0
  sh: number = 0
  recipe: string = ''
  size: number = 0
}

export function pad(v: number): string {
  return v < 10 ? '0' + v : v.toString()
}

export function calendar(t: number): string {
  const date = new Date(t)
  return pad(date.getMonth() + 1) + ' 月 ' + pad(date.getDate()) + ' 日   ' +
    pad(date.getHours()) + ':' + pad(date.getMinutes())
}

export function seconds(ms: number): string {
  return (ms / 1000).toFixed(2) + ' 秒'
}

export function duration(ms: number): string {
  const sec = Math.max(0, Math.round(ms / 1000))
  return pad(Math.floor(sec / 60)) + ':' + pad(sec % 60)
}

export function fileSize(bytes: number): string {
  return bytes >= 1073741824 ? (bytes / 1073741824).toFixed(2) + ' GB' :
    (bytes / 1048576).toFixed(1) + ' MB'
}

export function modelCount(n: number): string {
  return n < 10000 ? String(n) : (n / 10000).toFixed(2) + ' 万'
}

export function present(path: string): boolean {
  try { return fs.accessSync(path) } catch (_) { return false }
}

function ensure(path: string): void {
  if (!present(path)) { fs.mkdirSync(path, true) }
}

export function put(path: string, body: string): void {
  const tmp = path + '.next'
  const file = fs.openSync(tmp, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.TRUNC)
  try {
    fs.writeSync(file.fd, body)
    fs.fsyncSync(file.fd)
  } finally {
    fs.closeSync(file)
  }
  fs.renameSync(tmp, path)
}

function bytesIn(path: string): number {
  let total = 0
  fs.listFileSync(path).forEach((name: string) => {
    const file = path + '/' + name
    const s = fs.statSync(file)
    if (s.isFile()) {
      total += s.size
    } else if (s.isDirectory() && name === 'raw') {
      total += bytesIn(file)
    }
  })
  return total
}

// Commit by atomically publishing record.json. Uncommitted capture directories
// are transient and never treated as a library item after a process restart.
export class StudioStore {
  root: string = ''
  videos: StudioItem[] = []
  models: StudioItem[] = []

  valid(id: string): boolean {
    return /^[tm][0-9]{13}$/.test(id)
  }

  folder(id: string): string {
    if (!this.root || !this.valid(id)) { throw new Error('无效的本地记录') }
    return this.root + '/' + id
  }

  uri(id: string, name: string): string {
    return this.valid(id) ? fileUri.getUriFromPath(this.folder(id) + '/' + name) : ''
  }

  start(filesDir: string): void {
    this.root = filesDir + '/igs_studio'
    ensure(this.root)
    this.read(true)
  }

  read(sweep: boolean = false): void {
    const videos: StudioItem[] = []
    const models: StudioItem[] = []
    const ids: string[] = fs.listFileSync(this.root)
    ids.sort().reverse()
    ids.forEach((id: string) => {
      if (!this.valid(id)) { return }
      const dir = this.folder(id)
      const index = dir + '/record.json'
      if (!present(index)) {
        if (sweep && present(dir + '/.transient')) {
          this.drop(id).catch(() => {})
        }
        return
      }
      try {
        const item = JSON.parse(fs.readTextSync(index)) as StudioItem
        if (item.id !== id || !item.made || !item.title) { return }
        if (id.startsWith('m')) {
          if (present(dir + '/scene.ply') && present(dir + '/cameras.json')) { models.push(item) }
        } else if (present(dir + '/ar_frames_meta.bin') && present(dir + '/raw')) {
          item.video = item.video && present(dir + '/preview.mp4')
          videos.push(item)
        }
      } catch (_) {
        // A corrupt record must never hide other captures.
      }
    })
    this.videos = videos
    this.models = models
  }

  create(model: boolean): StudioItem {
    const item = new StudioItem()
    item.made = Date.now()
    do {
      item.id = (model ? 'm' : 't') + String(item.made++)
    } while (present(this.folder(item.id)))
    item.made--
    const d = new Date(item.made)
    item.title = (model ? '场景 ' : '拍摄 ') + pad(d.getMonth() + 1) + pad(d.getDate()) +
      ' · ' + pad(d.getHours()) + pad(d.getMinutes()) + pad(d.getSeconds())
    const dir = this.folder(item.id)
    ensure(dir)
    put(dir + '/.transient', 'instantgs')
    return item
  }

  keep(item: StudioItem): void {
    const dir = this.folder(item.id)
    const mark = dir + '/.transient'
    item.size = bytesIn(dir)
    put(dir + '/record.json', JSON.stringify(item))
    if (present(mark)) {
      try { fs.unlinkSync(mark) } catch (_) {}
    }
  }

  stored(id: string): boolean {
    return this.valid(id) && present(this.folder(id) + '/record.json')
  }

  async drop(id: string, confirmed: boolean = false): Promise<void> {
    const dir = this.folder(id)
    if (!present(dir)) { return }
    if (!confirmed && (this.stored(id) || !present(dir + '/.transient'))) { return }
    // Only an ID validated above can become the direct child being removed.
    await fs.rmdir(dir)
  }

  copyCover(id: string, to: string): void {
    const source = this.folder(id) + '/cover.png'
    if (present(source)) { fs.copyFileSync(source, this.folder(to) + '/cover.png') }
  }
}
