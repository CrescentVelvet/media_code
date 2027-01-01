import { abilityAccessCtrl, common } from '@kit.AbilityKit'
import { display, window } from '@kit.ArkUI'
import native from 'libentry.so'
import { StudioItem, StudioStore, present, calendar, duration, fileSize, modelCount, seconds } from '../services/StudioStore'
import { ArStatus, DrawStatus, FrontProgress, Reply, ViewReply, check, frameLimit, minFrames, prepareClip,
  CaptureTraining, forgetPreview, preset, reconstruct } from '../services/StudioEngine'

const bg: string = '#10151B'
const card: string = '#1B232C'
const border: string = '#34404B'
const accent: string = '#98F3C9'
const ink: string = '#092319'
const primary: string = '#F3F7FA'
const secondary: string = '#A5B5C4'
const warn: string = '#FFC09E'

interface RefineReply extends Reply {
  steps: number
  points: number
  gpuMs: number
  a: number
  b: number
}

class CameraSurface extends XComponentController {
  private show: (id: string) => void
  private hide: (id: string) => void
  constructor(show: (id: string) => void, hide: (id: string) => void) {
    super()
    this.show = show
    this.hide = hide
  }
  onSurfaceCreated(surfaceId: string): void { this.show(surfaceId) }
  onSurfaceDestroyed(surfaceId: string): void { this.hide(surfaceId) }
}

@Entry
@Component
struct Index {
  @StorageProp('studioActive') @Watch('onActive') active: boolean = true
  @State page: string = 'home'
  @State tab: number = 0
  @State clips: StudioItem[] = []
  @State scenes: StudioItem[] = []
  @State take: StudioItem = new StudioItem()
  @State scene: StudioItem = new StudioItem()
  @State keep: boolean = false
  @State mode: number = 0
  @State adaptiveFine: boolean = true
  @State portraitFine: boolean = false
  @State detailFine: boolean = false
  @State ultraFine: boolean = false
  @State fastPreview: boolean = false
  @State shortBalanced: boolean = false
  @State angularBudget: boolean = false
  @State trainDuringCapture: boolean = false
  @State quickLive: boolean = false
  @State captureDetail: boolean = false
  @State viewMore: boolean = false
  @State refineNote: string = ''
  private live?: CaptureTraining
  @State busy: boolean = false
  @State message: string = ''
  @State frames: number = 0
  @State usableFrames: number = 0
  @State tracking: boolean = false
  @State ready: boolean = false
  @State record: boolean = false
  @State cameraLine: string = ''
  @State elapsed: number = 0
  @State step: number = 0
  @State percent: number = 0
  @State info: string = ''
  @State stopping: boolean = false
  @State playbackFailed: boolean = false
  @State loadTimeMs: number = 0
  @State viewCameras: number = 0
  @State renderedSH: number = -1
  private homePose: number = 0
  private runStarted: number = 0
  @State firstFrameMs: number = 0
  @State viewReady: boolean = false
  @State expanded: boolean = false
  @State pose: number = 0
  @State editing: boolean = false
  @State titleEdit: string = ''
  private store: StudioStore = new StudioStore()
  private timer: number = -1
  private began: number = 0
  private surface: string = ''
  private waitingSurface: string = ''
  private viewerSurfaceReady: boolean = false
  private ticket: number = 0
  private captured: boolean = false
  private leaving: boolean = false
  private video: VideoController = new VideoController()
  private camera: CameraSurface = new CameraSurface((id: string) => this.startPreview(id),
    (id: string) => this.surfaceGone(id))

  private context(): common.UIAbilityContext {
    return this.getUIContext().getHostContext() as common.UIAbilityContext
  }

  private toast(text: string): void {
    this.getUIContext().getPromptAction().showToast({ message: text, duration: 2400 })
  }

  private screen(on: boolean): void {
    try {
      const win = window.getLastWindow(this.context())
      win.then((w: window.Window) => {
        w.setWindowKeepScreenOn(on && this.active && this.page !== 'home').catch(() => {})
      }).catch(() => {})
    } catch (_) {}
  }

  aboutToAppear(): void {
    try {
      this.store.start(this.context().filesDir)
      this.refresh(false)
      if (this.clips.length && !this.scenes.length) { this.tab = 1 }
    } catch (_) { this.message = '本地资料库暂时无法打开，请检查可用空间。' }
    try {
      window.getLastWindow(this.context()).then((w: window.Window) => {
        w.setWindowLayoutFullScreen(false).catch(() => {})
        w.setWindowSystemBarProperties({ statusBarColor: bg, navigationBarColor: bg,
          statusBarContentColor: '#F3F7FA', navigationBarContentColor: '#F3F7FA' }).catch(() => {})
      }).catch(() => {})
    } catch (_) {}
  }

  aboutToDisappear(): void {
    this.live?.discard().catch(() => {})
    this.live = undefined
    forgetPreview()
    native.warmBalanced(false)
    this.ticket++
    this.stopClock()
    this.screen(false)
    if (this.page === 'viewer') { this.closeViewer() }
    if (this.page === 'train') {
      this.stopping = true
      native.cancelReconstruct()
      native.viewerSetTierCallback(null)
    }
    if (this.record) {
      this.record = false
      native.arCaptureStopRecordingAsync(true, true).catch(() => {})
    } else if (this.surface) {
      this.closePreview()
    }
  }

  private onActive(): void {
    if (!this.active) {
      this.screen(false)
      if (this.page === 'camera') {
        if (this.record) { this.finishRecording() } else { this.exitCamera() }
      } else if (this.page === 'viewer') {
        native.viewerSetPaused(true)
      } else if (this.page === 'review') {
        this.pauseVideo()
      }
    } else {
      if (this.page === 'camera' && this.waitingSurface) { this.startPreview(this.waitingSurface) }
      if (this.page === 'viewer') { native.viewerSetPaused(false) }
      if (this.page === 'train' || this.page === 'processing') { this.screen(true) }
    }
  }

  onBackPress(): boolean {
    if (this.page === 'home' && !this.busy) { return false }
    this.back()
    return true
  }

  private back(): void {
    if (this.editing) { this.editing = false; return }
    if (this.page === 'train') { this.cancelTraining(); return }
    if (this.busy) { this.toast('正在处理，请稍候'); return }
    if (this.page === 'camera') {
      if (this.record) { this.finishRecording() } else { this.exitCamera() }
      return
    }
    if (this.page === 'review' && !this.store.stored(this.take.id)) {
      if (this.take.count === 0) {
        this.discard()
        return
      }
      this.getUIContext().showAlertDialog({
        title: '退出这次拍摄？',
        message: '可以将视频和位姿保存在应用内，之后再重建。放弃后无法恢复。',
        primaryButton: { value: '保存素材', action: () => this.saveAndClose() },
        secondaryButton: { value: '放弃拍摄', fontColor: '#D44444', action: () => this.discard() }
      })
      return
    }
    if (this.page === 'viewer' && this.expanded) { this.expand(false); return }
    this.home()
  }

  private refresh(reload: boolean = true): void {
    if (reload) { this.store.read() }
    this.clips = this.store.videos.slice()
    this.scenes = this.store.models.slice()
  }

  private home(): void {
    forgetPreview()
    native.warmBalanced(false)
    if (this.page === 'viewer') { this.closeViewer() }
    this.pauseVideo()
    this.ticket++
    this.stopClock()
    this.busy = false
    this.editing = false
    this.expanded = false
    this.message = ''
    this.screen(false)
    this.page = 'home'
    this.refresh()
  }

  private stopClock(): void {
    if (this.timer >= 0) { clearInterval(this.timer); this.timer = -1 }
  }

  private async openCamera(): Promise<void> {
    if (this.busy) { return }
    this.busy = true
    this.message = ''
    try {
      const result = await abilityAccessCtrl.createAtManager().requestPermissionsFromUser(
        this.context(), ['ohos.permission.CAMERA'])
      if (result.authResults.length !== 1 || result.authResults[0] !== 0) {
        this.message = '拍摄需要相机权限。可在系统设置的应用权限中开启，已有素材仍能使用。'
        return
      }
      this.keep = false
      this.frames = 0
      this.usableFrames = 0
      this.elapsed = 0
      this.record = false
      this.ready = false
      this.tracking = false
      this.trainDuringCapture = false
      this.viewMore = false
      this.captureDetail = false
      this.cameraLine = '正在打开相机…'
      this.leaving = false
      this.page = 'camera'
      this.screen(true)
    } catch (_) {
      this.message = '无法申请相机权限，请在系统设置中检查。'
    } finally { this.busy = false }
  }

  private startPreview(id: string): void {
    if (this.page !== 'camera' || this.leaving || this.surface === id) { return }
    // Permission sheets can temporarily move the ability out of the foreground.
    if (!this.active) { this.waitingSurface = id; return }
    this.waitingSurface = ''
    try {
      const rot = display.getDefaultDisplaySync().rotation
      const answer = JSON.parse(native.arPreviewStart(id, rot, 1920, 1440)) as Reply
      check(answer, '相机暂时不可用')
      this.surface = id
      this.began = Date.now()
      this.stopClock()
      this.timer = setInterval(() => this.pollCamera(), 180)
    } catch (err) {
      this.message = '相机预览启动失败。' + this.reason(err as Error)
      this.cameraLine = '可返回后重新打开相机'
    }
  }

  private surfaceGone(id: string): void {
    if (this.waitingSurface === id) { this.waitingSurface = '' }
    if (id !== this.surface || !id || this.leaving || this.busy) { return }
    if (this.record) { this.finishRecording() } else { this.exitCamera() }
  }

  private async closePreview(): Promise<void> {
    this.stopClock()
    this.waitingSurface = ''
    const sid = this.surface
    this.surface = ''
    if (sid) {
      try { await native.arPreviewStopAsync(sid) } catch (_) {}
    }
    this.ready = false
    this.tracking = false
  }

  private async exitCamera(): Promise<void> {
    if (this.leaving) { return }
    this.leaving = true
    this.busy = true
    await this.closePreview()
    this.home()
  }

  private pollCamera(): void {
    if (this.busy || this.page !== 'camera') { return }
    try {
      const s = JSON.parse(native.arCaptureGetStatus()) as ArStatus
      this.ready = s.sessionReady && s.previewActive && s.hasWindowSurface
      this.tracking = this.ready && s.lastTrackingState === 0
      if (this.record) {
        this.frames = s.savedCount
        this.usableFrames = s.validCount ?? Math.max(0, this.frames - (s.droppedPoseInvalid || 0))
        this.elapsed = Date.now() - this.began
        this.live?.poll(this.usableFrames, s.previewFramesRendered)
        if (s.enqueuedCount >= (this.trainDuringCapture ? 40 : frameLimit) || this.elapsed >= 30000 ||
          (!s.recording && this.elapsed > 1000)) {
          this.finishRecording()
          return
        }
      }
      if (!s.workerRunning && !this.ready && Date.now() - this.began > 1000) {
        this.cameraLine = 'AR 会话未启动' + (s.lastArStatus ? '（' + s.lastArStatus + '）' : '')
        this.message = '请检查 AR Engine 服务、相机权限和占用情况，返回后重试。'
      } else if (!this.ready && Date.now() - this.began > 6000) {
        this.cameraLine = '相机未就绪，请检查 AR 支持和相机占用'
      } else if (!this.ready) {
        this.cameraLine = '正在打开相机…'
      } else if (!this.tracking) {
        this.cameraLine = '跟踪暂停，缓慢移回有纹理的区域'
      } else if (this.record && this.usableFrames >= minFrames && (s.lateral ?? 1) < 0.05) {
        this.cameraLine = '请慢慢向侧面移动，避免原地转动手机'
      } else {
        this.cameraLine = this.record ? '匀速横移，保持主体在框内' : '跟踪正常，可以开始拍摄'
      }
    } catch (_) { this.cameraLine = '正在等待相机状态' }
  }

  private async beginRecording(): Promise<void> {
    if (!this.tracking || this.busy || this.record) { return }
    this.busy = true
    this.message = ''
    let id = ''
    try {
      const task = this.store.create(false)
      id = task.id
      this.take = task
      const r = JSON.parse(native.arCaptureStartRecording(this.store.folder(id),
        this.trainDuringCapture ? 40 : frameLimit, this.trainDuringCapture ? 240 : 80, 'lanczos4', '', 'high', false)) as Reply
      check(r, '无法开始拍摄')
      if (this.trainDuringCapture) { this.live = new CaptureTraining(this.store, task, this.quickLive, this.viewMore, this.captureDetail) }
      this.record = true
      this.began = Date.now()
      native.warmBalanced(true)
      this.frames = 0
      this.usableFrames = 0
      this.elapsed = 0
    } catch (err) {
      if (id) { await this.store.drop(id).catch(() => {}) }
      this.message = this.reason(err as Error)
    } finally { this.busy = false }
  }

  private async finishRecording(): Promise<void> {
    if (!this.record || this.busy) { return }
    this.busy = true
    this.leaving = true
    this.record = false
    this.stopClock()
    const stoppedAt = Date.now()
    const live = this.live
    this.live = undefined
    this.cameraLine = '正在写入最后几帧…'
    try {
      // Stop accepting prefixes now. Their private links can be released
      // while the saver drains. Final BA must see both jobs complete.
      const closing = native.arCaptureStopRecordingAsync(false, true)
      const sealing = live?.seal().catch((e: Error) => {
        console.warn('Capture prefix cleanup failed ' + e.message)
        return false
      })
      let status = ''
      let sealed = false
      try {
        status = await closing
      } finally {
        if (sealing) { sealed = await sealing }
      }
      const st = JSON.parse(status) as ArStatus
      this.surface = ''
      this.frames = st.savedCount
      this.take.count = st.savedCount
      if (st.storageError && !this.frames) { throw new Error('未能保存画面，请清理手机存储空间。') }
      if (!this.frames) { throw new Error('没有录到可用画面，请等待跟踪正常后再拍摄。') }
      const resume = live && sealed && st.savedCount === 40 &&
        st.validCount === 40 && !st.storageError && this.active
      if (live && !resume) { await live.discard() }
      await this.review(this.take, true, live)
      if (live && resume) {
        if (this.active && this.page === 'review' && this.take.valid === 40 && !this.message) {
          this.mode = this.quickLive ? 0 : 2
          this.shortBalanced = false
          this.angularBudget = false
          this.busy = false
          await this.run(live, stoppedAt)
        } else { await live.discard() }
      } else if (live && !this.message) {
        this.message = '位姿不足或预览繁忙，已停止提前训练。可手动选择档位。'
      }
      if (st.storageError) { this.message = '存储写入中断，请检查可用空间。' + this.message }
    } catch (err) {
      if (live) { await live.discard().catch(() => {}) }
      await this.closePreview()
      if (this.take.id) { await this.store.drop(this.take.id).catch(() => {}) }
      this.home()
      this.message = this.reason(err as Error)
    } finally { this.busy = false; this.screen(false) }
  }

  private reason(e: Error): string {
    const msg = e.message || '操作失败，请重试。'
    if (/landmark|poses|registration|features|triangulat|AR pose/i.test(msg)) {
      return '有效位姿或特征点不足。请对准纹理清晰的静物，缓慢横向移动，保持相邻画面重叠。'
    }
    if (/ENOSPC|space left/.test(msg)) { return '可用空间不足，请清理手机存储后重试。' }
    return msg.replace(/\/data\/[^ ]+/g, '本机目录').slice(0, 180)
  }

  private pauseVideo(): void {
    try { this.video.pause() } catch (_) {}
  }

  private async review(item: StudioItem, fresh: boolean = false, live?: CaptureTraining): Promise<void> {
    if (this.page === 'viewer') { this.closeViewer() }
    this.stopClock()
    this.ticket++
    this.busy = true
    this.take = item
    this.captured = fresh
    this.keep = fresh ? this.keep : true
    this.playbackFailed = false
    this.video = new VideoController()
    this.message = ''
    this.expanded = false
    this.editing = false
    if (fresh) { this.mode = 0 }
    try {
      if (fresh || !item.video || item.samples !== item.count) {
        this.page = 'processing'
        this.screen(true)
        try {
          this.take = await prepareClip(this.store, item)
        } finally {
          if (live) { await live.waitForLinks() }
        }
        if (this.keep) { this.store.keep(item) }
      }
      this.page = 'review'
      if (item.valid < minFrames) {
        this.message = '需要至少 ' + minFrames + ' 帧有效位姿。可保留这段视频，再拍一段更长的素材。'
      } else if (item.lateral >= 0 && item.lateral < 0.05) {
        this.message = '横向移动偏小，模型可能缺少深度。可先试建，或绕着主体再拍一段。'
      } else if (!item.video) {
        this.message = '视频预览未生成（' + item.codecError + '），仍可用原始帧重建。'
      }
    } catch (err) {
      this.page = 'review'
      this.message = this.reason(err as Error)
    } finally {
      this.busy = false
      this.screen(false)
    }
  }

  private saveClip(): boolean {
    try {
      this.store.keep(this.take)
      this.keep = true
      this.captured = false
      this.refresh()
      this.tab = 1
      return true
    } catch (err) {
      this.message = '保存失败。' + this.reason(err as Error)
      return false
    }
  }

  private saveAndClose(): void {
    if (this.saveClip()) {
      this.home()
      this.toast('已保存到测试素材')
    }
  }

  private async discard(): Promise<void> {
    this.busy = true
    this.pauseVideo()
    try {
      await this.store.drop(this.take.id)
    } catch (_) {
      this.toast('临时帧将在下次启动时清理')
    }
    this.home()
  }

  private askDelete(item: StudioItem): void {
    const model = item.id.startsWith('m')
    this.getUIContext().showAlertDialog({
      title: model ? '删除这个模型？' : '删除这段测试素材？',
      message: model ? '将删除高斯模型、相机和训练记录。已保存的拍摄素材不受影响。' :
        '将删除视频、原始图像和位姿记录。已建好的模型仍可以查看。',
      primaryButton: { value: '取消', action: () => {} },
      secondaryButton: { value: '删除', fontColor: '#D44444', action: () => {
        this.store.drop(item.id, true).then(() => {
          this.refresh()
          this.toast('已从本机删除')
        }).catch(() => { this.toast('删除失败，请稍后再试') })
      } }
    })
  }

  private rename(): void {
    this.pauseVideo()
    const item = this.page === 'viewer' ? this.scene : this.take
    this.titleEdit = item.title
    this.editing = true
  }

  private confirmName(): void {
    const title = this.titleEdit.trim()
    if (!title) { this.toast('请输入名称'); return }
    const item = this.page === 'viewer' ? this.scene : this.take
    const old = item.title
    item.title = title
    try {
      if (this.store.stored(item.id)) { this.store.keep(item) }
      this.editing = false
    } catch (_) {
      item.title = old
      this.toast('未能保存名称')
    }
  }

  private async run(live?: CaptureTraining, stoppedAt: number = 0): Promise<void> {
    if (this.busy || this.take.valid < minFrames) { return }
    const tapped = stoppedAt || Date.now()
    if (this.keep && !this.store.stored(this.take.id) && !this.saveClip()) {
      if (live) { await live.discard() }
      return
    }
    this.pauseVideo()
    this.message = ''
    // Create the paused GL surface during training so cold shader setup
    // overlaps camera estimation. Reuse the same XComponent for the result.
    this.expanded = false
    this.viewReady = false
    native.viewerSetPaused(true)
    this.page = 'train'
    this.busy = true
    this.step = 0
    this.percent = 0
    this.info = ''
    if (this.mode !== 2 && !live) { native.warmBalanced(false) }
    this.stopping = false
    this.screen(true)
    const seq = ++this.ticket
    this.began = Date.now()
    this.elapsed = 0
    this.stopClock()
    this.timer = setInterval(() => {
      this.elapsed = Date.now() - this.began
      if (this.step === 0) {
        try {
          const p = JSON.parse(native.getFrontendProgress()) as FrontProgress
          this.percent = Math.max(0, Math.min(19, p.progress * 19))
        } catch (_) {}
      }
    }, 150)
    try {
      native.viewerSetTierCallback((tier: number, pct: number, label: string) => {
        if (this.ticket !== seq || this.page !== 'train' || this.stopping || this.step !== 1) { return }
        this.percent = Math.max(20, Math.min(99, 20 + pct * 0.79))
        this.info = label
      })
      const made = await reconstruct(this.store, this.take, this.mode,
        () => this.stopping || this.ticket !== seq, (part: number) => {
          this.step = part
          this.percent = part === 2 ? 99 : part * 20
        }, tapped, this.adaptiveFine, this.portraitFine,
        this.mode === 0 ? this.fastPreview : this.mode === 2 && this.shortBalanced, this.detailFine, this.ultraFine,
        this.angularBudget && this.take.valid >= 40, live)
      this.stopClock()
      this.percent = 100
      if (seq !== this.ticket) {
        if (made.recipe.includes('_VIEWMORE')) { await this.releaseTraining(this.store.folder(made.id)) }
        return
      }
      if (!this.store.stored(this.take.id)) {
        await this.store.drop(this.take.id).catch(() => {
          this.toast('临时帧将在下次启动时清理')
        })
      }
      this.refresh()
      this.tab = 0
      this.busy = false
      this.showModel(made, tapped)
    } catch (err) {
      if (this.ticket === seq) {
        this.stopClock()
        this.page = 'review'
        this.message = this.stopping ? '本次重建已取消，可调整设置后重试。' : this.reason(err as Error)
        this.stopping = false
        this.busy = false
      }
    } finally {
      native.warmBalanced(false)
      native.viewerSetTierCallback(null)
      this.screen(false)
    }
  }

  private cancelTraining(): void {
    if (this.stopping || this.step === 2) { return }
    this.getUIContext().showAlertDialog({
      title: '取消重建？',
      message: '停止后返回素材预览，仍可重新开始。',
      primaryButton: { value: '继续重建', action: () => {} },
      secondaryButton: { value: '停止', action: () => {
        if (this.page === 'train' && this.step < 2) {
          this.stopping = true
          native.cancelReconstruct()
        }
      } }
    })
  }

  private showModel(item: StudioItem, started: number = 0): void {
    const fromTraining = this.page === 'train'
    this.ticket++
    this.stopClock()
    this.refineNote = ''
    this.runStarted = started
    this.firstFrameMs = item.firstFrameMs || 0
    this.page = 'viewer'
    this.viewReady = false
    this.pose = 0
    this.expanded = false
    this.loadTimeMs = 0
    this.viewCameras = 0
    this.renderedSH = -1
    this.scene = item
    this.message = ''
    this.busy = false
    if (fromTraining && this.viewerSurfaceReady) { this.loadModel() }
  }

  private async releaseTraining(folder: string): Promise<void> {
    try { await native.runInstantGS(folder, folder, 'REFINE_RELEASE') } catch (_) {
      // If a step is in flight, its owning loop also releases in finally.
    }
  }

  private closeViewer(): void {
    native.viewerSetPaused(true)
    if (this.runStarted && this.scene.recipe?.includes('_VIEWMORE')) {
      this.releaseTraining(this.store.folder(this.scene.id))
    }
    this.runStarted = 0
  }

  private async refineIdle(seq: number, quiet: number): Promise<boolean> {
    let stationary = 0
    const since = Date.now()
    while (this.ticket === seq && this.page === 'viewer' && this.viewReady) {
      if (Date.now() - since > 60000) { throw new Error('查看暂停时间过长') }
      if (!this.active || (JSON.parse(native.viewerGetStats()) as DrawStatus).interacting) {
        stationary = 0
      } else {
        if (!stationary) { stationary = Date.now() }
        if (Date.now() - stationary >= quiet) { return true }
      }
      await new Promise<void>((resolve) => setTimeout(resolve, 65))
    }
    return false
  }

  private async refineModel(seq: number, folder: string): Promise<void> {
    // One resident Vulkan pair at a time. Never queue another pair behind a drag.
    this.refineNote = '静止时继续优化 · 拖动暂停'
    try {
      if (!await this.refineIdle(seq, 500)) { return }
      const endStep = this.scene.recipe?.includes('_IDLE240') ? 240 : 80
      for (let i = 1; i <= endStep; i++) {
        if (this.ticket !== seq || this.page !== 'viewer') { return }
        const state = JSON.parse(native.viewerGetStats()) as DrawStatus
        if ((!this.active || state.interacting) && !await this.refineIdle(seq, 500)) { return }
        const update = JSON.parse(await native.runInstantGS(folder, folder, 'REFINE_NEXT')) as RefineReply
        if (this.ticket !== seq) { return }
        check(update, '续训中断')
        if (update.steps !== i) { throw new Error('续训进度不匹配') }
        if (update.points > 0) {
          if (!await this.refineIdle(seq, 130)) { return }
          const path = folder + '/refine' + i + '.ply'
          const next = JSON.parse(await native.viewerLoadScene(path, folder + '/cameras.json',
            Math.max(120000, update.points))) as ViewReply
          check(next, '无法更新模型')
          const loading = Date.now()
          while (true) {
            if (Date.now() - loading > 60000) { throw new Error('等待新模型超时') }
            if (this.ticket !== seq || this.page !== 'viewer') { return }
            if (this.active) {
              const draw = JSON.parse(native.viewerGetStats()) as DrawStatus
              if (draw.geometry === next.geometry && draw.drawSplats > 0 && draw.shDegree === 3) { break }
              if (Date.now() - loading > 4000) { throw new Error('等待新模型超时') }
            }
            await new Promise<void>((resolve) => setTimeout(resolve, 32))
          }
          this.scene.refined = i
          this.scene.refinedSplats = update.points
          this.store.keep(this.scene)
          this.refineNote = '已优化 ' + i + ' 步' + (i < endStep ? ' · 拖动暂停' : ' · 已保存')
        }
        await new Promise<void>((resolve) => setTimeout(resolve, 16))
      }
    } catch (error) {
      if (this.ticket === seq) { this.refineNote = '优化已停止 · 已保留上次保存的模型' }
    } finally { await this.releaseTraining(folder) }
  }

  private async loadModel(): Promise<void> {
    if (this.page !== 'viewer' || this.viewReady || this.busy) { return }
    const seq = this.ticket
    this.busy = true
    const start = Date.now()
    try {
      const folder = this.store.folder(this.scene.id)
      native.viewerSetPaused(true)
      native.viewerSetSquareViewport(true)
      native.viewerSetViewConstraint(true)
      native.viewerSetRenderCap(1080)
      native.viewerSetDragFollowFinger(true)
      native.viewerSetRenderOptions(0, 1, 0.1, 0, 1, 0, false, true, 1)
      // Packed LGSC caches contain SH1 only. A positive cap requests the full
      // PLY on every load and covers the maximum size emitted by all modes.
      const latest = folder + '/refine' + this.scene.refined + '.ply'
      if (this.scene.refined && !present(latest)) {
        this.scene.refined = 0
        this.scene.refinedSplats = 0
      }
      const path = this.scene.refined ? latest : folder + '/scene.ply'
      const result = JSON.parse(await native.viewerLoadScene(path,
        folder + '/cameras.json', Math.max(120000, this.scene.splats))) as ViewReply
      if (this.ticket !== seq) { return }
      check(result, '打开模型失败，请检查高斯文件')
      native.viewerSetPaused(!this.active)
      this.viewReady = true
      this.loadTimeMs = result.loadMs || Date.now() - start
      this.viewCameras = result.numCameras || this.scene.cameras
      this.homePose = result.home
      this.pose = result.home
      // Report the degree actually used by the first draw of this scene.
      let checks = 0
      this.timer = setInterval(() => {
        if (this.ticket !== seq || this.page !== 'viewer' || !this.active) { return }
        try {
          const draw = JSON.parse(native.viewerGetStats()) as DrawStatus
          if (draw.geometry === result.geometry && draw.drawSplats > 0) {
            this.renderedSH = draw.shDegree
            this.stopClock()
            if (this.runStarted > 0 && draw.firstSwapMs > this.runStarted) {
              this.firstFrameMs = draw.firstSwapMs - this.runStarted
              this.scene.firstFrameMs = this.firstFrameMs
              this.scene.loadMs = this.loadTimeMs
              this.runStarted = 0
              try { this.store.keep(this.scene) } catch (_) { this.toast('模型已保存，未能更新计时信息') }
              if (this.scene.recipe?.includes('_VIEWMORE')) { this.refineModel(seq, folder) }
            }
            return
          }
        } catch (_) {}
        if (++checks >= 80) {
          this.stopClock()
          this.closeViewer()
          this.viewReady = false
          this.message = '未能显示高斯模型，可重新加载。'
        }
      }, 100)
    } catch (err) {
      if (this.ticket === seq) {
        this.closeViewer()
        this.message = this.reason(err as Error)
      }
    } finally { if (this.ticket === seq) { this.busy = false } }
  }

  private expand(full: boolean): void {
    native.viewerSetSquareViewport(!full)
    this.expanded = full
  }

  private shiftPose(delta: number): void {
    if (!this.viewReady) { return }
    const n = Math.max(1, this.viewCameras)
    this.pose = (this.pose + delta + n) % n
    native.viewerSetCameraPreset(this.pose)
  }

  private reshoot(): void {
    const item = this.clips.find((e: StudioItem) => e.id === this.scene.source)
    if (item) {
      this.mode = this.scene.mode
      this.ultraFine = this.scene.recipe?.includes('_HD480') ?? false
      this.detailFine = this.ultraFine || (this.scene.recipe?.includes('_HD432') ?? false)
      this.portraitFine = this.scene.recipe?.includes('_ROI20') ?? false
      this.fastPreview = this.scene.recipe?.startsWith('QP240_') ?? false
      this.shortBalanced = this.scene.recipe?.startsWith('QP320_') ?? false
      this.angularBudget = this.scene.recipe?.includes('_VCOUNT') ?? false
      if (this.mode === 1 && this.scene.recipe?.includes('_BIG16')) {
        this.adaptiveFine = this.scene.recipe.includes('_AVIEW')
      }
      this.review(item)
    } else {
      this.home()
      this.openCamera()
    }
  }

  @Builder
  heading() {
    Row({ space: 8 }) {
      Button('‹  返回').id('navBack').height(42).padding({ left: 0, right: 8 }).fontSize(16)
        .fontColor(primary).backgroundColor(Color.Transparent).onClick(() => this.back())
      Text(this.page === 'viewer' ? this.scene.title : this.take.title).layoutWeight(1)
        .textAlign(TextAlign.Center).fontSize(17).fontWeight(FontWeight.Medium)
        .fontColor(primary).maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
      if (!this.busy) {
        Button('命名').height(42).padding({ left: 18, right: 0 }).fontSize(15).fontColor(accent)
          .backgroundColor(Color.Transparent).onClick(() => this.rename())
      } else {
        Blank().width(60)
      }
    }.height(58).width('100%')
  }

  @Builder
  note() {
    if (this.message) {
      Text(this.message).fontSize(13).fontColor(warn).lineHeight(20).width('100%')
        .padding(13).backgroundColor('#302827').borderRadius(12)
    }
  }

  @Builder
  stat(label: string, value: string) {
    Column({ space: 4 }) {
      Text(value).fontSize(17).minFontSize(12).maxFontSize(17).fontWeight(FontWeight.Medium)
        .fontColor(primary).maxLines(1).height(24)
      Text(label).fontSize(12).fontColor(secondary)
    }.layoutWeight(1).alignItems(HorizontalAlign.Start)
  }

  @Builder
  recordRow(item: StudioItem, isModel: boolean) {
    Row({ space: 13 }) {
      Stack({ alignContent: Alignment.BottomEnd }) {
        Image(this.store.uri(item.id, 'cover.png')).width(86).height(86)
          .objectFit(ImageFit.Cover).backgroundColor(border).borderRadius(13)
        if (!isModel) {
          Text(duration(item.duration)).fontSize(11).fontColor(Color.White).padding({ left: 5, right: 5, top: 2, bottom: 2 })
            .backgroundColor('#BB000000').borderRadius(6).margin(5)
        }
      }
      Column({ space: 6 }) {
        Text(item.title).fontColor(primary).fontWeight(FontWeight.Medium).fontSize(17)
          .maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
        if (isModel) {
          Text(preset(item.mode) + '  ·  ' + modelCount(item.refinedSplats || item.splats) + '  ·  ' + seconds(item.firstFrameMs || item.totalMs))
            .fontSize(13).fontColor(accent).maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
        } else {
          Text(item.count + ' 帧   ·   ' + fileSize(item.size) + (item.video ? '   ·   MP4' : ''))
            .fontSize(13).fontColor(accent)
        }
        Text(calendar(item.made)).fontSize(12).fontColor(secondary)
      }.alignItems(HorizontalAlign.Start).layoutWeight(1)
      Button('···').width(38).height(48).padding(0).fontSize(20).fontColor(secondary)
        .backgroundColor(Color.Transparent).accessibilityText('管理' + item.title)
        .onClick(() => this.manage(item, isModel))
    }
    .id('entry_' + item.id).width('100%').padding({ left: 10, right: 4, top: 10, bottom: 10 }).borderRadius(20)
    .backgroundColor(card).onClick(() => this.openItem(item, isModel))
  }

  private openItem(item: StudioItem, model: boolean): void {
    if (this.busy) { return }
    if (model) { this.showModel(item) } else { this.mode = 0; this.review(item) }
  }

  private manage(item: StudioItem, model: boolean): void {
    this.getUIContext().showAlertDialog({
      title: item.title,
      message: (model ? '高斯场景' : '拍摄素材') + '   ·   ' + fileSize(item.size),
      primaryButton: { value: '打开', action: () => this.openItem(item, model) },
      secondaryButton: { value: '删除', fontColor: '#D44444', action: () => this.askDelete(item) }
    })
  }

  @Builder
  tabTitle(index: number, name: string) {
    Row({ space: 6 }) {
      Text(name).fontSize(18).fontWeight(this.tab === index ? FontWeight.Bold : FontWeight.Normal)
        .fontColor(this.tab === index ? primary : secondary)
      Text(String(index === 0 ? this.scenes.length : this.clips.length)).fontSize(12).fontWeight(FontWeight.Medium)
        .fontColor(this.tab === index ? accent : secondary).padding({ left: 7, right: 7, top: 2, bottom: 2 })
        .backgroundColor(this.tab === index ? '#1A3933' : card).borderRadius(7)
    }.id('tab' + index).height(44).onClick(() => { this.tab = index })
  }

  @Builder
  homePage() {
    Column({ space: 12 }) {
      Row({ space: 4 }) {
        Image($r('app.media.mark')).width(41).height(41).margin({ left: -7 })
        Text('InstantGS').fontSize(23).fontWeight(FontWeight.Bold).fontColor(primary)
        Blank()
        Row().width(6).height(6).borderRadius(3).backgroundColor(accent)
        Text('本机重建').fontSize(12).fontColor(secondary).margin({ left: 3 })
      }.width('100%').height(52)
      Stack({ alignContent: Alignment.End }) {
        CloudMark().width(172).height(168)
        Column({ space: 8 }) {
          Text('新建场景').fontSize(28).fontWeight(FontWeight.Bold).fontColor(primary)
          Text('环绕静物拍一段视频').fontSize(14).fontColor('#C1D9D9')
          Blank().height(6)
          Button('＋  开始拍摄').id('newCapture').width(142).height(46).padding(0)
            .fontColor(ink).fontSize(16).fontWeight(FontWeight.Medium).backgroundColor(accent)
            .enabled(!this.busy).onClick(() => { this.openCamera() })
        }.alignItems(HorizontalAlign.Start).width('100%').padding({ left: 21 })
      }.width('100%').height(173).clip(true).borderRadius(24)
        .linearGradient({ angle: 110, colors: [['#1D353B', 0], ['#142B2F', 0.6], ['#17272E', 1]] })
      this.note()
      Row({ space: 26 }) {
        this.tabTitle(0, '模型')
        this.tabTitle(1, '测试素材')
      }.width('100%').margin({ top: 4 })
      if ((this.tab === 0 && !this.scenes.length) || (this.tab === 1 && !this.clips.length)) {
        Column({ space: 14 }) {
          Text(this.tab === 0 ? '还没有高斯模型' : '还没有测试素材')
            .fontSize(18).fontWeight(FontWeight.Medium).fontColor(primary)
          Text(this.tab === 0 ? '拍摄完成后选择重建档位，生成的模型会保存在这里，随时可以旋转查看。' :
            '在拍摄或预览时开启「保留为测试素材」，即可回看视频，用同一段素材多次重建。')
            .width('92%').fontSize(14).fontColor(secondary).lineHeight(23).textAlign(TextAlign.Center)
          if (this.tab === 0 && this.clips.length > 0) {
            Button('从测试素材重建').fontSize(15).height(44).fontColor(accent).backgroundColor(card)
              .onClick(() => { this.tab = 1 })
          }
        }.width('100%').layoutWeight(1).justifyContent(FlexAlign.Center).padding({ left: 16, right: 16 })
      } else {
        List({ space: 12 }) {
          if (this.tab === 0) {
            ForEach(this.scenes, (item: StudioItem) => {
              ListItem() { this.recordRow(item, true) }
            }, (item: StudioItem) => item.id + item.title)
          } else {
            ForEach(this.clips, (item: StudioItem) => {
              ListItem() { this.recordRow(item, false) }
            }, (item: StudioItem) => item.id + item.title + String(item.video))
          }
        }.width('100%').layoutWeight(1).scrollBar(BarState.Off)
      }
      Text('仅保存在此设备上').fontSize(12).fontColor('#8193A3').margin({ bottom: 4 })
    }.width('100%').height('100%').padding({ left: 20, right: 20, top: 8, bottom: 14 })
  }

  @Builder
  saveSwitch() {
    Row({ space: 10 }) {
      Column({ space: 4 }) {
        Text('保留为测试素材').fontSize(16).fontWeight(FontWeight.Medium).fontColor(primary)
        Text(this.keep ? '保存视频和位姿等原始数据，每帧约 3 MB' : '重建成功后仅保留模型和封面')
          .fontSize(12).fontColor(secondary).lineHeight(18)
      }.layoutWeight(1).alignItems(HorizontalAlign.Start)
      Toggle({ type: ToggleType.Switch, isOn: this.keep }).id('keepVideo')
        .selectedColor('#33B48B').onChange((on: boolean) => { this.keep = on })
    }.width('100%').padding({ top: 10, bottom: 10 })
  }

  @Builder
  cameraPage() {
    Column({ space: 9 }) {
      Row() {
        Button(this.record ? '结束拍摄' : '‹  返回').height(42).fontSize(16).fontColor(primary).padding(0)
          .backgroundColor(Color.Transparent).enabled(!this.busy).onClick(() => this.back())
        Blank()
        Text(duration(this.elapsed)).fontSize(20).fontWeight(FontWeight.Medium)
          .fontColor(this.record ? '#FF978B' : primary)
        Blank()
        Text(this.frames + ' / ' + (this.trainDuringCapture ? 40 : frameLimit) + ' 帧').fontSize(13).fontColor(secondary)
      }.height(48).width('100%')
      Stack({ alignContent: Alignment.Bottom }) {
        XComponent({ type: XComponentType.SURFACE, controller: this.camera })
          .id('arPreview').width('100%').height('100%')
        Column() {
          Row({ space: 7 }) {
            Row().width(7).height(7).borderRadius(4).backgroundColor(this.tracking ? accent : warn)
            Text(this.cameraLine).fontColor(primary).fontSize(13).maxLines(2)
          }.backgroundColor('#C710151B').padding({ left: 13, right: 13, top: 9, bottom: 9 })
            .borderRadius(18).margin({ bottom: 16 })
        }.width('100%').hitTestBehavior(HitTestMode.None)
      }.width('100%').aspectRatio(1).backgroundColor(Color.Black).borderRadius(22).clip(true)
      Progress({ value: this.frames, total: this.trainDuringCapture ? 40 : frameLimit, type: ProgressType.Linear })
        .color(this.usableFrames >= minFrames ? accent : warn).backgroundColor(border).width('100%')
      this.note()
      Text(this.trainDuringCapture ? (this.captureDetail ?
        '高清 432² · 16 万点上限。约 10 秒拍满 40 帧，重建稍慢。' :
        '约 10 秒拍满 40 帧，请匀速环绕。提前结束可手动重建。') : this.usableFrames < minFrames ? '请缓慢绕着主体移动，至少采集 12 帧有效位姿。' :
        '已采集 ' + this.usableFrames + ' 帧有效位姿。建议采集 40 到 90 帧。')
        .fontSize(14).fontColor(secondary).width('100%').lineHeight(22)
      Row({ space: 6 }) {
        if (this.trainDuringCapture) {
          Button('快速 240 步').layoutWeight(1).height(36).fontSize(12).padding({ left: 3, right: 3 })
            .backgroundColor(this.quickLive ? '#207960' : '#303741')
            .onClick(() => { this.quickLive = true; this.captureDetail = false })
          Button('均衡 600 步').layoutWeight(1).height(36).fontSize(12).padding({ left: 3, right: 3 })
            .backgroundColor(!this.quickLive && !this.captureDetail ? '#207960' : '#303741')
            .onClick(() => { this.quickLive = false; this.captureDetail = false })
          Button('均衡高清').id('balancedCaptureHD').layoutWeight(1).height(36).fontSize(12).padding({ left: 3, right: 3 })
            .backgroundColor(this.captureDetail ? '#207960' : '#303741')
            .onClick(() => { this.quickLive = false; this.captureDetail = true })
        } else {
          Column({ space: 2 }) {
            Text('边拍边算 · 试验').fontSize(15).fontWeight(FontWeight.Medium).fontColor(primary)
            Text('拍满 40 帧自动重建，细节可能减少').fontSize(12).fontColor(secondary)
          }.layoutWeight(1).alignItems(HorizontalAlign.Start)
        }
        Toggle({ type: ToggleType.Switch, isOn: this.trainDuringCapture }).id('onlineBalanced')
          .accessibilityText('边拍边算').selectedColor('#33B48B')
          .onChange((on: boolean) => { this.trainDuringCapture = on })
      }.width('100%').enabled(!this.record && !this.busy)
      if (this.trainDuringCapture) {
        Row({ space: 5 }) {
          Text(this.quickLive ? '边看边优化 · 80 步' : '边看边优化 · 240 步').fontSize(13).fontColor(primary)
          Toggle({ type: ToggleType.Switch, isOn: this.viewMore }).id('viewMore').selectedColor('#33B48B')
            .enabled(!this.record && !this.busy).onChange((on: boolean) => { this.viewMore = on })
          Blank()
          Text('保留素材').fontSize(13).fontColor(primary)
          Toggle({ type: ToggleType.Switch, isOn: this.keep }).id('keepOnlineClip')
            .selectedColor('#33B48B').onChange((on: boolean) => { this.keep = on })
        }.width('100%').height(46)
      } else {
        this.saveSwitch()
      }
      Blank().layoutWeight(1)
      Stack() {
        Row().width(76).height(76).borderRadius(38)
          .border({ width: 3, color: this.record ? '#FF786D' : primary })
        Row().width(this.record ? 28 : 60).height(this.record ? 28 : 60)
          .backgroundColor(this.record ? '#FF786D' : this.tracking ? primary : border)
          .borderRadius(this.record ? 6 : 32)
      }.id('shutter').accessibilityText(this.record ? '结束拍摄' : '开始录制')
        .enabled(!this.busy && (this.tracking || this.record)).onClick(() => {
          if (this.record) { this.finishRecording() } else { this.beginRecording() }
        })
      Text(this.record ? '轻触结束' : '轻触开始').fontSize(13).fontColor(secondary)
    }.height('100%').width('100%').padding({ top: 5, bottom: 20, left: 18, right: 18 })
  }

  @Builder
  presetButton(index: number) {
    Column({ space: 3 }) {
      Row() {
        Text(preset(index)).fontSize(17).fontWeight(FontWeight.Medium).fontColor(this.mode === index ? accent : primary)
        Blank()
        Row().width(14).height(14).borderRadius(7)
          .backgroundColor(this.mode === index ? accent : Color.Transparent)
          .border({ width: 1.5, color: this.mode === index ? accent : secondary })
      }.width('100%')
      // Rounded tap-to-first-frame estimates from the 40-view K9050 portrait runs.
      // Read state inside the builder so all three cards update on a toggle.
      Text(index === 2 && this.angularBudget && !this.shortBalanced && this.take.valid >= 40 ?
        '约 16–20 秒' : '约 ' + String(index === 0 ? (this.fastPreview ? 6 : 10) :
        index === 2 ? (this.shortBalanced ? 8 : 20) :
        (this.adaptiveFine ? 51 : 47) + (this.portraitFine ? 3 : 0) + (this.detailFine ? (this.ultraFine ? 15 : 5) : 0)) + ' 秒')
        .id('estimate' + index).fontSize(16).fontWeight(FontWeight.Medium)
        .fontColor(this.mode === index ? accent : primary).maxLines(1)
      Text(index === 0 ? (this.fastPreview ? '最多 240 步' : '最多 480 步') :
        index === 2 ? (this.shortBalanced ? '320 步' : this.angularBudget && this.take.valid >= 40 ? '720–900 步' : '900 步') : '1,600 步')
        .fontSize(12).fontColor(secondary).maxLines(1)
      Text(index === 0 ? '高斯 ≤ 6.4 万点' : index === 2 ? '高斯 ≤ 12 万点' :
        this.detailFine && this.ultraFine ? '高斯 ≤ 19.2 万点' : '高斯 ≤ 16 万点')
        .fontSize(12).minFontSize(10).maxFontSize(12).fontColor(secondary).maxLines(1)
    }.id('mode' + index).alignItems(HorizontalAlign.Start).layoutWeight(1).height(104)
      .padding(10).borderRadius(16).border({ width: 1, color: this.mode === index ? accent : border })
      .backgroundColor(this.mode === index ? '#183531' : card).onClick(() => {
        this.mode = index
        if (index === 2) { native.warmBalanced(true) }
      })
  }

  @Builder
  reviewPage() {
    Column({ space: 10 }) {
      this.heading()
      Scroll() {
        Column({ space: 10 }) {
          if (this.take.video && !this.playbackFailed) {
            Video({ src: this.store.uri(this.take.id, 'preview.mp4'),
              previewUri: this.store.uri(this.take.id, 'cover.png'), controller: this.video })
              .id('previewVideo').controls(true).autoPlay(false).loop(false).muted(true).objectFit(ImageFit.Contain)
              .borderRadius(20).clip(true).width('100%').aspectRatio(1).backgroundColor(Color.Black)
              .onError(() => { this.playbackFailed = true; this.message = '视频暂时无法播放，仍可使用原始帧重建。' })
          } else {
            Image(this.store.uri(this.take.id, 'cover.png')).width('100%').aspectRatio(1).objectFit(ImageFit.Cover)
              .borderRadius(20).backgroundColor(card)
          }
          Row() {
            this.stat('时长', duration(this.take.duration))
            this.stat('采集画面', String(this.take.count) + ' 帧')
            this.stat('有效位姿', String(this.take.valid) + ' 帧')
          }.width('100%').padding({ left: 3, right: 3 })
          this.note()
          if (this.take.count > 0 && this.captured && !this.store.stored(this.take.id)) {
            this.saveSwitch()
          } else if (this.store.stored(this.take.id)) {
            Text('已保存到测试素材   ·   ' + fileSize(this.take.size)).width('100%').fontSize(13).fontColor(secondary)
          }
          Row() {
            Text('GPU 重建').fontSize(18).fontWeight(FontWeight.Bold).fontColor(primary)
            Blank()
            Text('预计首帧时间   ·   Vulkan / SH 3').fontColor(secondary).fontSize(12)
          }.width('100%')
          Row({ space: 10 }) {
            this.presetButton(0)
            this.presetButton(2)
            this.presetButton(1)
          }.width('100%')
          if (this.mode === 1) {
            Row({ space: 10 }) {
              Column({ space: 3 }) {
                Text('自适应训练').fontSize(15).fontWeight(FontWeight.Medium).fontColor(primary)
                Text(this.adaptiveFine ? '按各视角的收敛速度分配训练次数和高清步数' : '均匀训练各视角，最后 320 步用高清分辨率')
                  .fontSize(12).fontColor(secondary)
              }.layoutWeight(1).alignItems(HorizontalAlign.Start)
              Toggle({ type: ToggleType.Switch, isOn: this.adaptiveFine }).id('adaptiveFine')
                .selectedColor('#33B48B').onChange((on: boolean) => { this.adaptiveFine = on })
            }.width('100%')
            Row({ space: 10 }) {
              Column({ space: 3 }) {
                Text(this.ultraFine && this.detailFine ? '高清训练 · 480²' : '高清训练 · 432²').fontSize(15).fontWeight(FontWeight.Medium).fontColor(primary)
                Text('使用原始画面。缺少原图时用 336²。拍人像建议开启人像优化')
                  .fontSize(12).fontColor(secondary)
              }.layoutWeight(1).alignItems(HorizontalAlign.Start)
              Toggle({ type: ToggleType.Switch, isOn: this.detailFine }).id('detailFine')
                .selectedColor('#33B48B').onChange((on: boolean) => {
                  this.detailFine = on
                  if (!on) { this.ultraFine = false }
                })
            }.width('100%')
            if (this.detailFine) {
              Row({ space: 10 }) {
                Column({ space: 3 }) {
                  Text('增强细节 · 480²').fontSize(15).fontWeight(FontWeight.Medium).fontColor(primary)
                  Text('高斯上限增至 19.2 万点，比 432² 约多用 10 秒')
                    .fontSize(12).fontColor(secondary)
                }.layoutWeight(1).alignItems(HorizontalAlign.Start)
                Toggle({ type: ToggleType.Switch, isOn: this.ultraFine }).id('ultraFine')
                  .selectedColor('#33B48B').onChange((on: boolean) => { this.ultraFine = on })
              }.width('100%')
            }
            Row({ space: 10 }) {
              Column({ space: 3 }) {
                Text('人像优化').fontSize(15).fontWeight(FontWeight.Medium).fontColor(primary)
                Text('在本机检测人脸并加强细节，减轻大光斑遮挡，约多用 3 秒')
                  .fontSize(12).fontColor(secondary)
              }.layoutWeight(1).alignItems(HorizontalAlign.Start)
              Toggle({ type: ToggleType.Switch, isOn: this.portraitFine }).id('portraitFine')
                .selectedColor('#33B48B').onChange((on: boolean) => { this.portraitFine = on })
            }.width('100%')
          } else {
            Row({ space: 10 }) {
              Column({ space: 3 }) {
                Text('速度优先 · 试验').fontSize(15).fontWeight(FontWeight.Medium).fontColor(primary)
                Text(this.mode === 0 ? '最多 240 步，适合快速预览，细节会减少' : '缩短至 320 步，保留点数上限，细节会减少')
                  .fontSize(12).fontColor(secondary)
              }.layoutWeight(1).alignItems(HorizontalAlign.Start)
              if (this.mode === 0) {
                Toggle({ type: ToggleType.Switch, isOn: this.fastPreview }).id('fastPreview')
                  .selectedColor('#33B48B').onChange((on: boolean) => { this.fastPreview = on })
              } else {
                Toggle({ type: ToggleType.Switch, isOn: this.shortBalanced }).id('shortBalanced')
                  .selectedColor('#33B48B').onChange((on: boolean) => {
                    this.shortBalanced = on
                    if (on) { this.angularBudget = false }
                  })
              }
            }.width('100%')
            if (this.mode === 2 && this.take.valid >= 40) {
              Row({ space: 10 }) {
                Column({ space: 3 }) {
                  Text('按视角减步 · 试验').fontSize(15).fontWeight(FontWeight.Medium).fontColor(primary)
                  Text('保留全部训练视角，每隔 2° 估算步数。有效相机不足 40 个时用 900 步')
                    .fontSize(12).fontColor(secondary)
                }.layoutWeight(1).alignItems(HorizontalAlign.Start)
                Toggle({ type: ToggleType.Switch, isOn: this.angularBudget }).id('angularBudget')
                  .selectedColor('#33B48B').onChange((on: boolean) => {
                    this.angularBudget = on
                    if (on) { this.shortBalanced = false }
                  })
              }.width('100%')
            }
          }
        }.width('100%')
      }.layoutWeight(1).scrollBar(BarState.Off)
      Row({ space: 10 }) {
        if (this.take.count > 0 && !this.store.stored(this.take.id)) {
          Button('只保存素材').id('saveOnly').height(52).width('38%').backgroundColor(card)
            .fontColor(accent).fontSize(16).enabled(!this.busy).onClick(() => this.saveAndClose())
        }
        Button('开始重建').id('reconstruct').layoutWeight(1).height(52).fontSize(17).fontWeight(FontWeight.Medium)
          .backgroundColor(this.take.valid >= minFrames ? accent : '#263A39')
          .fontColor(this.take.valid >= minFrames ? ink : '#91A59D')
          .enabled(!this.busy && this.take.valid >= minFrames).onClick(() => { this.run() })
      }.width('100%')
    }.width('100%').height('100%').padding({ bottom: 18, left: 20, right: 20 })
  }

  @Builder
  stageLine(index: number, title: string, description: string) {
    Row({ space: 14 }) {
      Text(this.step > index ? '✓' : String(index + 1)).textAlign(TextAlign.Center).fontWeight(FontWeight.Medium)
        .fontSize(15).width(34).height(34).borderRadius(17)
        .backgroundColor(this.step === index ? accent : this.step > index ? '#1E3833' : border)
        .fontColor(this.step === index ? ink : this.step > index ? accent : secondary)
      Column({ space: 5 }) {
        Text(title).fontSize(17).fontWeight(FontWeight.Medium).fontColor(this.step >= index ? primary : secondary)
        Text(index === 1 && this.info ? this.info : description).fontSize(13).fontColor(secondary).maxLines(2)
      }.layoutWeight(1).alignItems(HorizontalAlign.Start)
    }.width('100%').height(64)
  }

  @Builder
  processingPage() {
    Column({ space: 17 }) {
      Blank().layoutWeight(1)
      if (this.page === 'processing') {
        LoadingProgress().width(48).height(48).color(accent)
        Text('正在整理素材').fontColor(primary).fontSize(23).fontWeight(FontWeight.Bold)
        Text('生成视频预览，保留原始画面与位姿').fontColor(secondary).fontSize(14)
      } else {
        Image(this.store.uri(this.take.id, 'cover.png')).width(106).height(106).borderRadius(22)
        Text(this.stopping ? '正在停止…' : '正在重建').fontColor(primary).fontSize(25).fontWeight(FontWeight.Bold)
        Text(this.take.title + '    ·    ' + preset(this.mode)).fontSize(15).fontColor(secondary)
          .maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
        Column({ space: 10 }) {
          Row() {
            Text(seconds(this.elapsed)).fontColor(primary).fontSize(16)
            Blank()
            Text(Math.floor(this.percent) + '%').fontColor(accent).fontSize(18).fontWeight(FontWeight.Bold)
          }.width('100%')
          Progress({ value: this.percent, total: 100, type: ProgressType.Linear })
            .width('100%').color(accent).backgroundColor(border).style({ strokeWidth: 6 })
          this.stageLine(0, '估计相机位姿', '匹配多视角特征，优化相机轨迹')
          this.stageLine(1, '优化高斯模型', '各向异性高斯与颜色拟合')
          this.stageLine(2, '打开场景', '写入模型和相机，准备交互查看')
        }.width('100%').padding(20).borderRadius(22).backgroundColor(card)
        Text('请保持应用在前台，完成后自动打开模型').fontSize(13).fontColor(secondary)
      }
      Blank().layoutWeight(1)
      if (this.page === 'train') {
        Button('取消重建').id('cancelRun').height(46).width('100%').fontColor(primary)
          .backgroundColor(card).enabled(!this.stopping && this.step < 2).onClick(() => this.cancelTraining())
      }
    }.padding({ left: 24, right: 24, top: 16, bottom: 20 }).width('100%').height('100%').backgroundColor(bg)
  }

  @Builder
  smallButton(text: string, action: () => void) {
    Button(text).height(44).layoutWeight(1).fontSize(14).padding(0).backgroundColor(card).fontColor(primary)
      .onClick(() => action())
  }

  @Builder
  viewerPage() {
    Column({ space: 9 }) {
      if (!this.expanded) {
        this.heading()
      } else {
        Row() {
          Text(this.scene.title).fontColor(primary).maxLines(1).layoutWeight(1).fontSize(18)
          Button('退出全屏').backgroundColor(card).fontColor(accent).onClick(() => { this.expand(false) })
        }.height(58).width('100%').padding({ left: 16, right: 12 })
      }
      Stack({ alignContent: Alignment.TopStart }) {
        XComponent({ id: 'gs_viewer_xcomponent', type: XComponentType.SURFACE, libraryname: 'entry' })
          .width('100%').height('100%').onLoad(() => {
            this.viewerSurfaceReady = true
            if (this.page === 'viewer') { this.loadModel() }
          }).onDestroy(() => { this.viewerSurfaceReady = false })
        if (!this.viewReady) {
          Column({ space: 16 }) {
            if (!this.message) {
              LoadingProgress().width(44).height(44).color(accent)
              Text('正在打开高斯场景').fontSize(16).fontColor(primary)
            } else {
              this.note()
              Button('重新加载').fontColor(accent).backgroundColor(card)
                .onClick(() => { this.message = ''; this.loadModel() })
            }
          }.height('100%').width('100%').padding(20).justifyContent(FlexAlign.Center).backgroundColor(bg)
        } else {
          Text(this.renderedSH < 0 ? '3D GS' : '3D GS   ·   SH ' + this.renderedSH)
            .fontSize(11).fontColor(primary)
            .padding({ left: 9, right: 9, top: 5, bottom: 5 }).backgroundColor('#990B1218')
            .borderRadius(9).margin(12).hitTestBehavior(HitTestMode.None)
        }
      }.width('100%').layoutWeight(this.expanded ? 1 : 0)
        .aspectRatio(this.expanded ? undefined : 1).borderRadius(this.expanded ? 0 : 18)
        .backgroundColor('#050709').clip(true)
      Row({ space: 7 }) {
        this.smallButton('上一视角', () => { this.shiftPose(-1) })
        this.smallButton('复位', () => { native.viewerResetCamera(true); this.pose = this.homePose })
        this.smallButton('下一视角', () => { this.shiftPose(1) })
        if (!this.expanded) {
          this.smallButton('全屏', () => { this.expand(true) })
        }
      }.width('100%').enabled(this.viewReady)
        .padding({ left: this.expanded ? 12 : 0, right: this.expanded ? 12 : 0 })
      Text(this.refineNote || '单指旋转    ·    双指缩放和平移').fontSize(12).fontColor(secondary)
      if (!this.expanded && this.page === 'viewer') {
        Scroll() {
          Column({ space: 10 }) {
            Row() {
              Text(preset(this.scene.mode) + '重建' + (this.scene.recipe?.includes('_AVIEW') ? ' · 自适应' : '') +
                (this.scene.recipe?.includes('_ROI20') ? ' · 人像' : ''))
                .fontSize(16).fontWeight(FontWeight.Bold).fontColor(primary)
              Blank()
              Text('GPU  ·  SH ' + this.scene.sh).fontSize(13).fontColor(accent)
            }.width('100%')
            Row() {
              this.stat('高斯数量', modelCount(this.scene.refinedSplats || this.scene.splats))
              this.stat('训练步数', String(this.scene.steps + (this.scene.refined || 0)))
              Column({ space: 4 }) {
                Text(seconds(this.firstFrameMs || this.scene.totalMs))
                  .fontSize(17).fontWeight(FontWeight.Medium).fontColor(primary).maxLines(1).height(24)
                Text(this.firstFrameMs ? '重建至首帧' : '重建用时').fontSize(12).fontColor(secondary)
              }.layoutWeight(1).alignItems(HorizontalAlign.Start)
            }.width('100%')
            Divider().color(border)
            Row() {
              this.stat('位姿估计', seconds(this.scene.frontMs))
              this.stat('训练与写入', seconds(this.scene.trainMs))
              Column({ space: 4 }) {
                Text(this.viewReady ? this.loadTimeMs.toFixed(1) + ' ms' : '…')
                  .fontSize(17).fontWeight(FontWeight.Medium).fontColor(primary).maxLines(1).height(24)
                Text('读取模型').fontSize(12).fontColor(secondary)
              }.layoutWeight(1).alignItems(HorizontalAlign.Start)
            }.width('100%')
            Text(this.scene.cameras + ' 个视角   ·   ' + this.scene.points + ' 个稀疏点   ·   峰值 ' +
              modelCount(this.scene.peak) + ' 高斯').fontColor(secondary).fontSize(12).width('100%')
          }.width('100%').backgroundColor(card).borderRadius(18).padding(14)
        }.layoutWeight(1).scrollBar(BarState.Auto)
        Button(this.store.stored(this.scene.source) ? '用原素材再次重建' : '再拍一个场景')
          .id('again').width('100%').height(52).fontSize(17).fontWeight(FontWeight.Medium)
          .backgroundColor(this.busy ? '#263A39' : accent).fontColor(this.busy ? '#91A59D' : ink)
          .enabled(!this.busy).onClick(() => { if (!this.busy) { this.reshoot() } })
      }
    }.width('100%').height('100%').padding({ left: this.expanded ? 0 : 18, right: this.expanded ? 0 : 18, bottom: 16 })
      .opacity(this.page === 'viewer' ? 1 : 0).enabled(this.page === 'viewer')
  }

  @Builder
  nameDialog() {
    Stack() {
      Row().width('100%').height('100%').backgroundColor('#A0000000')
        .onClick(() => { this.editing = false })
      Column({ space: 16 }) {
        Text('修改名称').fontSize(19).fontWeight(FontWeight.Bold).fontColor(primary).width('100%')
        TextInput({ text: this.titleEdit, placeholder: '输入名称' }).id('sceneName').height(48).backgroundColor(bg)
          .fontColor(primary).maxLength(30).onChange((v: string) => { this.titleEdit = v })
          .onSubmit(() => this.confirmName())
        Row({ space: 10 }) {
          Button('取消').layoutWeight(1).height(46).backgroundColor(border).fontColor(primary)
            .onClick(() => { this.editing = false })
          Button('保存').layoutWeight(1).height(46).backgroundColor(accent).fontColor(ink)
            .onClick(() => this.confirmName())
        }
      }.padding(22).width('88%').borderRadius(20).backgroundColor(card)
    }.width('100%').height('100%')
  }

  build() {
    Stack() {
      if (this.page === 'home') {
        this.homePage()
      } else if (this.page === 'camera') {
        this.cameraPage()
      } else if (this.page === 'review') {
        this.reviewPage()
      } else if (this.page === 'viewer' || this.page === 'train') {
        this.viewerPage()
        if (this.page === 'train') { this.processingPage() }
      } else {
        this.processingPage()
      }
      if (this.editing) { this.nameDialog() }
    }.width('100%').height('100%').backgroundColor(bg)
  }
}

@Component
struct CloudMark {
  private ctx: CanvasRenderingContext2D = new CanvasRenderingContext2D(new RenderingContextSettings(true))
  private draw(): void {
    const c = this.ctx
    const w = c.width
    const h = c.height
    c.clearRect(0, 0, w, h)
    for (let i = 0; i < 1600; i++) {
      const t = i * 2.399963
      const u = Math.PI * 2 * i / 1600
      const f = 0.55 + 0.24 * Math.cos(t) + 0.08 * Math.sin(3 * u)
      const x = Math.cos(u) * f
      const y = Math.sin(u) * f
      const z = 0.22 * Math.sin(t) + 0.17 * Math.sin(3 * u)
      const dx = 0.86 * x + 0.50 * y
      const dy = 0.30 * x - 0.55 * y + 0.76 * z
      c.fillStyle = z > 0.15 ? '#C7FFE0' : z > 0 ? '#84F4CD' : y > 0 ? '#67BABD' : '#61A6E6'
      c.globalAlpha = 0.42 + 0.7 * z + 0.2 * y
      c.beginPath()
      c.arc((0.53 + dx * 0.51) * w, (0.52 + dy * 0.62) * h, 0.85 + 1.15 * z + 0.22 * Math.cos(i), 0, 2 * Math.PI)
      c.fill()
    }
    c.globalAlpha = 1
  }
  build() {
    Canvas(this.ctx).width('100%').height('100%').onReady(() => { this.draw() })
  }
}
