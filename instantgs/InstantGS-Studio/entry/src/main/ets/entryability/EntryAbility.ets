import { UIAbility, ConfigurationConstant } from '@kit.AbilityKit';
import { window } from '@kit.ArkUI';

export default class EntryAbility extends UIAbility {
  onCreate(): void {
    this.context.getApplicationContext().setColorMode(ConfigurationConstant.ColorMode.COLOR_MODE_DARK)
    AppStorage.setOrCreate<boolean>('studioActive', true)
  }

  onWindowStageCreate(stage: window.WindowStage): void {
    stage.loadContent('pages/Index')
  }

  onForeground(): void {
    AppStorage.setOrCreate<boolean>('studioActive', true)
  }

  onBackground(): void {
    AppStorage.setOrCreate<boolean>('studioActive', false)
  }
}
