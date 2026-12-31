"""Apply capture ablations to the isolated harness after instrument_refine.py."""
from pathlib import Path
import sys

if len(sys.argv) != 2 and not (len(sys.argv) == 3 and sys.argv[2] == '--selected-only'):
    raise ValueError('Expected scratch project path and optionally --selected-only')
dest = Path(sys.argv[1]).resolve()
ets = dest / 'entry/src/main/ets/services'
cpp = dest / 'entry/src/main/cpp/runtime'
if (dest / '.git').exists() or 'studio_stream60' not in (ets / 'StudioStore.ets').read_text(encoding='utf8'):
    raise ValueError('Use the isolated replay project')


def patch(path, *pairs):
    s = path.read_text(encoding='utf8')
    for old, new in pairs:
        if s.count(old) != 1:
            raise ValueError(old)
        s = s.replace(old, new)
    path.write_text(s, encoding='utf8', newline='\n')


patch(ets / 'StudioEngine.ets',
      ("const planned = [spec.includes('_HEAD10') ? 10 : 12, 24, 32]",
       """const planned: number[] = spec.includes('_HEAD16') ? [16,32,36] :
    spec.includes('_HEAD20') ? [20,32,36] : spec.includes('_HEAD24') ?
    (spec.includes('_SKIP32') ? [24,36] : spec.includes('_PLUS36') ? [24,32,36] : [24,32]) :
    (spec.includes('_PLUS36') ? [10,24,32,36] : [spec.includes('_HEAD10') ? 10 : 12, 24, 32])"""))
if '--selected-only' in sys.argv:
    # Production frame thresholds, injection and the native step caps remain intact.
    sys.exit(0)

patch(ets / 'StudioEngine.ets',
      ("this.next = this.schedule.includes('_HEAD16')", """this.next = this.schedule.includes('_HEAD24') ? 24 :
        this.schedule.includes('_HEAD20') ? 20 : this.schedule.includes('_HEAD16')"""),
      ("else if (count < 32) { this.next = 32 }",
       "else if (count < 32) { this.next = this.schedule.includes('_SKIP32') ? 36 : 32 }"))
patch(cpp / 'rolling_capture.inl', ('count!=16 && count!=24', 'count!=16 && count!=20 && count!=24'))
patch(cpp / 'instantgs_mobile.cpp',
      ('(n<16?60:n<24?80:n<32?128:plus36 && n<36?150:lowSteps-reserveMid);',
       """(n<16?60:n<24?knob("_EARLY",110,90):n<32?(j.name.find("_SKIP32")!=std::string::npos?150:128):
                 plus36 && n<36?150:lowSteps-reserveMid);"""),
      ('streamLog,batch,injectLive)', 'streamLog,batch,injectLive,knob("_FILL",99,44))'))
patch(cpp / 'vk_igs/igs_online.inl',
      ('LiveBatch& batch,bool inject)', 'LiveBatch& batch,bool inject,int fill)'),
      ('44000*batch.fresh/now.size()', 'size_t(fill)*1000*batch.fresh/now.size()'))

patch(cpp / 'instantgs_mobile.cpp',
      ('quickLive && j.name.find("_NOVEL")!=std::string::npos);', '''quickLive && j.name.find("_NOVEL")!=std::string::npos,
                                        j.name.find("_FOOT")!=std::string::npos);'''))
patch(cpp / 'vk_igs/igs_online.inl',
      ('bool preRank,bool novel)', 'bool preRank,bool novel,bool foot)'),
      ('else if(novel)known', 'else if(novel || foot)known'),
      ('if(!novel)return;', 'if(!novel && !foot)return;'),
      ('g.score+=.45f*weight;', '''if(novel)g.score+=.45f*weight;
                if(foot) {
                    g.sigma*=1.f+.35f*weight;
                    g.alpha+=(1.f-g.alpha)*.32f*weight;
                }'''))
