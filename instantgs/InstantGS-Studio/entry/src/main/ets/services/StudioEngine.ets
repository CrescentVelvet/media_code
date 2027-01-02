import native from 'libentry.so'
import { fileIo as fs } from '@kit.CoreFileKit'
import { StudioItem, StudioStore, put } from './StudioStore'
import { prepareFaceWeights } from './FaceWeights'

export interface Reply {
  ok: boolean
  error?: string
}

export interface ArStatus {
  previewFramesRendered: number
  previewActive: boolean
  workerRunning: boolean
  sessionReady: boolean
  recording: boolean
  lastTrackingState: number
  lastArStatus: number
  storageError?: boolean
  hasWindowSurface: boolean
  savedCount: number
  validCount?: number
  span?: number
  lateral?: number
  enqueuedCount: number
  droppedBlur: number
  droppedPoseInvalid: number
  note?: string
}

export interface FrontProgress {
  progress: number
  stage: string
  detail: string
}

interface Clip extends Reply {
  count: number
  valid: number
  span: number
  lateral: number
  duration: number
  video: boolean
  codecError: string
  samples: number
}

interface Front extends Reply {
  numRegistered: number
  igsFrames?: number[]
}

interface Result extends Reply {
  highSide?: number
  numSplats: number
  peakLive: number
  steps: number
  vkSteps: number
  vkTrainComplete: boolean
  vkTrainFallback: boolean
  vkTrainOverflow: number
  numPosedViews: number
  landmarks: number
  shDegree: number
  vkTrainErr?: string
}

export interface ViewReply extends Reply {
  loadMs: number
  numCameras: number
  home: number
  geometry: number
}

export interface DrawStatus {
  interacting: boolean
  geometry: number
  shDegree: number
  firstSwapMs: number
  drawSplats: number
}

export function check(reply: Reply, warning: string): void {
  if (reply.ok !== true) { throw new Error(reply.error || warning) }
}

export const frameLimit: number = 120
export const minFrames: number = 12

export function preset(mode: number): string {
  // IDs 0 and 1 are persisted with existing models.
  return mode === 0 ? '快速' : mode === 2 ? '均衡' : '精细'
}

export function recipe(mode: number, elapsedMs: number, adaptiveFine: boolean = true,
  portraitFine: boolean = false, preferSpeed: boolean = false, detailFine: boolean = false, ultraFine: boolean = false, angularBudget: boolean = false): string {
  const base = '_WIDE_BOOST_ANISO_AXIS_SLIM_PYR_LIVE_ROT_LATE_CUT_MIP_PREVIEW_VKELL_FASTVK_REFILL' +
    '_OCC_SPARSE_GPUD_WARP_FUSE_TUNE_MERGE_MASK_PICK_LOCAL_ATOM_BANK_DUO_CHROMA_STEREO_STRETCH' +
    '_MORTON_SIBLING_WAVE2_LIGHT_SH3_GROUP_AFFINE_EMA95_GRID84_KEEP44_CELL_FLAT42' +
    (mode === 2 ? '' : '_RAMP') + '_CL06'
  // Leave headroom for exporting the PLY, committing the gallery entry,
  // disposing temporary frames, opening the model and drawing a first frame.
  const budget = Math.max(10, Math.min(91, Math.floor((9380 - elapsedMs) / 100)))
  // Retain the original pair plan and time budget. Geometry guards stay opt-in.
  const fixed = mode === 2 ? (preferSpeed ? 'QP320' : 'QP900') : 'QP1600'
  const training = mode === 0 ? (preferSpeed ? 'QP240' : 'QP480') + base + '_LIMIT_BUDGET' + budget :
    fixed + base + '_GROW'
  // Delay expansion in balanced mode with a power of 2.2. The final cap,
  // density event clock and SH schedule stay unchanged.
  // Keep TRACE off outside profiling runs and leave the timed preset unchanged.
  const fixedOptions = '_GPU02_GPU03_GPU04_GPU05_GPU06_VEC2_GPU07'
  const fine = mode === 1 ? '_BIG16' + (adaptiveFine ? '_AVIEW_ASCALE_AREL' : '') : ''
  const portrait = mode === 1 && portraitFine ? '_ROI20_ANG04' : ''
  // Both detail presets limit oversized splats even without face detection.
  const scale = ultraFine ? '_HD480_BIG19' : '_HD432'
  const detail = mode === 1 && detailFine ? scale + (portraitFine ? '' : '_ANG04') : ''
  const options = mode === 0 ? (preferSpeed ? fixedOptions + '_ANG04' : '') : fixedOptions
  // Spend the saved time on 71 full-resolution steps in the short preset.
  const balanced = mode === 2 ?
    '_PRIME_CV22_ANG04' + (preferSpeed ? '_Q42_H78' : '') + '_GPU10_GPU14_GPU30_GPU34_GPU38_GPU41_GPU42_GPU45_GPU47' : ''
  const budgetByView = mode === 2 && !preferSpeed && angularBudget ? '_VCOUNT' : ''
  return training + '_IM01_IM02' + options + fine + portrait + detail + balanced + budgetByView
}

// A prepared frontend owns exactly one native Input. Publish only after the
// encoder and pose workers have both drained, never across a change of clip.
interface Prepared {
  work: string
  count: number
  poses: Front
  ms: number
}
let prepared: Prepared | undefined = undefined

export function forgetPreview(): void {
  prepared = undefined
  native.forgetPreview()
}

async function estimate(work: string, count: number, schedule: string = ''): Promise<Front> {
  return JSON.parse(await native.runPoseFrontend('', work, Math.min(40, count), 10, 60,
    schedule.includes('_METAMEM') ? 'harris_stats' : schedule.includes('_POSEMEM') ? 'harris_prefix' : 'harris',
    false, 'ar_sfm', 'ar_prior_schur', false, 'none', false, false, true, 2)) as Front
}

// One clip, one optimizer. Never wait for the GPU in the camera callback.
export class CaptureTraining {
  private work: string
  private store: StudioStore
  private next: number = 0
  private detecting?: Promise<void>
  private publishing: boolean = false
  private stopping: boolean = false
  private releasing?: Promise<void>
  private disabled: boolean = false
  private update: Promise<void> = Promise.resolve()
  private sampleStart: number = 0
  private rendered: number = 0
  private slow: number = 0
  model?: StudioItem
  job?: Promise<string>
  // Start at 10 valid poses, prepare incoming views off the GPU thread,
  // then raise the under-visited share from 25% to 40% once all 40 arrive.
  // Top up projected totals below 14 (last 8 views) and 16 (last 16).
  // Only cull faint contributions in HD steps 1-80. The last 40
  // retain both original thresholds for the final sweeps and scoring.
  // The online schedule grows from 44k to 120k splats. Adjust the
  // curve once, at step 156, using capture cadence and measured step time.
  schedule: string = recipe(2, 0).replace('QP900', 'QP600').replace('_CV22', '_CV26') +
    '_ONLINE_REBASE_INJECT_VISIT25_ASYNCSEED_HEAD10_LAST40_CLEANBG_GPU80_DEBT14_COVER16_POSEMEM_METAMEM_BATCH02_XFER02_PACED_CADENCE_GATE09_TRCUT02'

  constructor(store: StudioStore, item: StudioItem, quick: boolean = false, refine: boolean = false,
    detail: boolean = false) {
    if (quick) {
      // Wait for 16 frames and skip the 24-frame replacement. Keep
      // the first geometry until the 32-frame solution is ready.
      this.schedule = recipe(2, 0).replace('QP900', 'QP240').replace('_GROW', '') +
        '_ONLINE_REBASE_INJECT_VISIT25_ASYNCSEED_HEAD16_LAST40_CLEANBG_GPU80_PLUS36_NOVEL_RETAIN_LAYERS_SYNCPOSE_SHIELD18_XFER02_FASTKEEP_ENDHD02_SEPARATE15_POSEMEM_METAMEM_FENCE02_PLYONCE_QUICKLIVE_RESV20'
    }
    if (!quick && detail) { this.schedule += '_BIG16_HD432' }
    if (!quick && !detail) { this.schedule += '_LATESPLIT_MIDCV44_SPLITSAFE_SOFTFRONT' }
    if (refine) {
      this.schedule += quick ? '_VIEWMORE' : '_VIEWMORE_IDLE240'
      if (!quick && !detail) { this.schedule += '_IDLEADAPT_IDLECOVER_IDLEHOLD_IDLEFIT_LOCALSAFE_DEPTHVOTE_IDLEANCHOR_RESTED01_RESTGAP12' }
    }
    this.store = store
    this.work = store.folder(item.id)
  }

  poll(saved: number, rendered: number): void {
    if (this.stopping || this.disabled) { return }
    const now = Date.now()
    const elapsed = now - this.sampleStart
    if (elapsed >= 800) {
      if (this.sampleStart > 0) {
        this.slow = (rendered - this.rendered) * 1000 < 25 * elapsed ? this.slow + 1 : 0
        if (this.slow >= 2) {
          this.disabled = true
          if (this.job) { native.cancelReconstruct() }
          return
        }
      }
      this.rendered = rendered
      this.sampleStart = now
    }
    if (!this.next) {
      this.next = this.schedule.includes('_HEAD16') ? 16 : this.schedule.includes('_HEAD10') ? 10 : 12
    }
    // Sample nine already closed RGB files. Do not await detection in poll,
    // pose publication, or the final pose handoff.
    if (!this.detecting && this.job && saved >= 25 && saved < 32 && this.schedule.includes('_SHIELD')) {
      this.detecting = prepareFaceWeights(this.work, this.work + '/rolling',
        [0, 3, 6, 9, 12, 15, 18, 21, 24], () => this.stopping || this.disabled)
    }
    if (this.publishing || saved < this.next || this.next > 36) { return }
    const count = this.next
    // Retry at 12 if the first 10 frames do not yield 10 valid poses.
    if (count === 10) { this.next = 12 }
    else if (count === 12) { this.next = 24 }
    else if (count < 32) { this.next = 32 }
    else { this.next = count === 32 && this.schedule.includes('_PLUS36') ? 36 : 41 }
    this.publishing = true
    this.update = this.publish(count).catch((e: Error) => {
      console.warn('Capture prefix skipped ' + e.message)
    }).finally(() => { this.publishing = false })
  }

  private async publish(count: number): Promise<void> {
    const poses = await estimate(this.work + '/rolling', count, this.schedule)
    if (this.stopping || this.disabled || !poses.ok || (poses.igsFrames?.length ?? 0) < 10) { return }
    if (!this.job) {
      if (!this.model) { this.model = this.store.create(true) }
      this.job = native.runInstantGS(this.work, this.store.folder(this.model.id), this.schedule)
      if (count === 10) { this.next = 24 }
    }
  }

  private async releaseLinks(): Promise<void> {
    if (this.detecting) { await this.detecting }
    const tmp = this.work + '/rolling'
    try {
      if (fs.accessSync(tmp)) { await fs.rmdir(tmp) }
    } catch (_) { console.warn('Could not release prefix links') }
  }

  async waitForLinks(): Promise<void> {
    if (this.releasing) { await this.releasing }
  }

  async seal(): Promise<boolean> {
    this.stopping = true
    await this.update
    // Final BA and encoding read the original clip, never /rolling.
    // Join cleanup before publishing the model or deleting the clip.
    if (!this.releasing) { this.releasing = this.releaseLinks() }
    if (!this.schedule.includes('_CLEANBG')) { await this.releasing }
    return !this.disabled && !!this.job && !!this.model
  }

  async discard(): Promise<void> {
    this.stopping = true
    if (this.job) { native.cancelReconstruct() }
    await this.seal()
    await this.waitForLinks()
    if (this.job) { await this.job.catch(() => '') }
    if (this.model) {
      if (this.schedule.includes('_VIEWMORE')) {
        const folder = this.store.folder(this.model.id)
        try { await native.runInstantGS(folder, folder, 'REFINE_RELEASE') } catch (_) {
          console.warn('Viewer training not retained')
        }
      }
      await this.store.drop(this.model.id)
    }
  }
}

async function speculate(work: string, count: number): Promise<Prepared | undefined> {
  if (count < minFrames) { return undefined }
  const start = Date.now()
  try {
    const poses = await estimate(work, count)
    if (poses.ok) { return { work, count, poses, ms: Date.now() - start } }
    console.warn('Studio preview poses unavailable: ' + poses.error)
  } catch (e) {
    console.warn('Studio preview poses failed: ' + String(e))
  }
  return undefined
}

export async function prepareClip(store: StudioStore, item: StudioItem): Promise<StudioItem> {
  forgetPreview()
  const job = speculate(store.folder(item.id), item.count)
  let done = false
  try {
    await encodePreview(store, item)
    done = true
  } finally {
    const ready = await job
    if (done && ready && ready.count === item.count && item.valid >= minFrames) {
      prepared = ready
    } else {
      forgetPreview()
    }
  }
  return item
}

async function encodePreview(store: StudioStore, item: StudioItem): Promise<void> {
  const data = JSON.parse(await native.prepareClip(store.folder(item.id))) as Clip
  check(data, '无法整理拍摄数据')
  item.count = data.count
  item.valid = data.valid
  item.span = data.span
  item.lateral = data.lateral
  item.duration = data.duration
  item.video = data.video
  item.samples = data.samples
  item.codecError = data.codecError
}

export async function reconstruct(store: StudioStore, take: StudioItem, mode: number,
  cancelled: () => boolean, stage: (part: number) => void, tapped: number,
  adaptiveFine: boolean = true, portraitFine: boolean = false, preferSpeed: boolean = false, detailFine: boolean = false, ultraFine: boolean = false, angularBudget: boolean = false,
  live?: CaptureTraining): Promise<StudioItem> {
  if (take.valid < minFrames) { throw new Error('有效画面不足，请慢慢绕着物体再拍一段') }
  const work = store.folder(take.id)
  const model = live?.model ?? store.create(true)
  const out = store.folder(model.id)
  try {
    model.title = take.title
    model.source = store.stored(take.id) ? take.id : ''
    model.mode = mode
    model.count = take.count
    const start = Date.now()
    stage(0)
    const cached = prepared
    prepared = undefined
    let poses: Front
    if (cached && cached.work === work && cached.count === take.count) {
      poses = cached.poses
      model.preparedPoseMs = cached.ms
    } else {
      poses = await estimate(work, take.count)
    }
    if (cancelled()) { throw new Error('已取消') }
    check(poses, '位姿估计失败，请对准有纹理的静物并横向移动手机')
    const posed = Date.now()
    model.frontMs = posed - start
    model.recipe = live?.schedule ?? recipe(mode, posed - tapped, adaptiveFine, portraitFine, preferSpeed, detailFine, ultraFine, angularBudget)
    stage(1)
    if (model.recipe.includes('_ROI') && poses.igsFrames?.length) {
      await prepareFaceWeights(work, out, poses.igsFrames, cancelled)
      if (cancelled()) { throw new Error('已取消') }
    }
    const report: string = await (live?.job ?? native.runInstantGS(work, out, model.recipe))
    const trained = Date.now()
    if (cancelled()) { throw new Error('已取消') }
    const result = JSON.parse(report) as Result
    check(result, '高斯训练失败')
    if (!result.vkTrainComplete || result.vkSteps !== result.steps || result.vkTrainFallback ||
        result.vkTrainOverflow || !result.numSplats) {
      throw new Error(result.vkTrainErr || '本机未完成 Vulkan 训练')
    }
    if (result.highSide === 336) {
      // Missing camera originals only affect target resolution. Keep the actual pool size.
      model.recipe = model.recipe.replace('_HD432', '').replace('_HD480', '')
    }
    model.trainMs = trained - posed
    model.totalMs = trained - start
    model.steps = result.steps
    model.splats = result.numSplats
    model.peak = result.peakLive
    model.cameras = result.numPosedViews
    model.sh = result.shDegree
    model.points = result.landmarks
    stage(2)
    put(out + '/training.json', report)
    store.copyCover(take.id, model.id)
    store.keep(model)
    return model
  } catch (error) {
    if (live) { await live.discard() } else { await store.drop(model.id) }
    throw new Error((error as Error).message || '未能完成重建')
  }
}
