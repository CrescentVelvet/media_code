"""Pin 600-step pose arrivals in an isolated replay build only."""
import hashlib
import json
from pathlib import Path
import sys


def instrument(scratch, source=None):
    main = scratch.resolve() / 'entry/src/main'
    if (scratch / '.git').exists() or 'studio_stream60' not in (main/'ets/services/StudioStore.ets').read_text(encoding='utf8'):
        raise ValueError('Use the isolated replay project')
    cpp = main / 'cpp/runtime/instantgs_mobile.cpp'
    code = cpp.read_text(encoding='utf8')
    edits = [
        ('    const int shield=quickLive?', '''    // 034 runs P and S in Stream114. The seeded shuffler, visibility
    // budget and final forecasts now see the identical sequence of n.
    const int fixed=knob("_FIX",8);
    if(fixed && (fixed<0 || !dumpPairs || !cover || n!=10 || pairSteps!=600 ||
                 j.name.find("_PACED")!=std::string::npos))
        return fail("Invalid deterministic replay");
    auto handoff=[&] {
        if(!fixed || n==40)return lowSteps;
        if(n==10)return fixed==1 || fixed==3?230:244;
        if(n==24)return fixed==1 || fixed==4?320:341;
        // Straddle the last three split events (396, 420, 444).
        if(fixed==6)return 395;
        if(fixed==7)return 410;
        if(fixed==8)return 419;
        return fixed==1 || fixed==5?389:420;
    };
    const int shield=quickLive?'''),
        ('                    finalQueued=final;', '''                    if(fixed && (count!=size_t(n==10?24:n==24?32:40) || final!=(count==40)))
                        return fail("Missing fixed pose prefix");
                    finalQueued=final;'''),
        ('if(building.valid() && (!locked ||', 'if(building.valid() && (!fixed || step==handoff()) && (!locked ||'),
        ('const int prefixEnd=locked?', 'const int prefixEnd=fixed?handoff():locked?'),
        ('            if (timed) {\n                const double remain=stopMs-',
         '''            if(fixed && !finalized)limit=std::min(limit,handoff()-step);
            if (timed) {
                const double remain=stopMs-''')]
    if source:
        # Use the same accepted schedule even when poses become available
        # earlier. This separates rebase timing from view redistribution.
        visits = bytes(json.loads(source.read_bytes())['visitPairs'])
        if hashlib.sha256(visits).hexdigest() != 'ec481c2de52cf5aa7030cf0b2282cb11925053ecdc02d77cc7a6027fcfd4b4a5':
            raise ValueError('Expected Stream114 S / Stream116 C')
        edits.extend([
            ('    const int fixed=knob("_FIX",8);', '''    const int fixed=knob("_FIX",8);
    const bool freeze=fixed && j.name.find("_FREEZE")!=std::string::npos;
    static constexpr uint8_t recorded[1200]={''' + ','.join(map(str, visits)) + '};'),
            ('                if(final && goal) {', '                if(final && goal && !freeze) {'),
            ('                    if(!adjusted.empty()) {', '''                    if(freeze) {
                        d.viewA=recorded[2*k];
                        d.viewB=recorded[2*k+1];
                        if(d.viewA>=n || d.viewB>=n || d.viewA==d.viewB)
                            return fail("Pair uses an unavailable view");
                        budget.assign(d.viewA,d.viewB,0);
                    } else if(!adjusted.empty()) {''')])
    for old, new in edits:
        if code.count(old) != 1:
            raise ValueError(old)
        code = code.replace(old, new)
    cpp.write_text(code, encoding='utf8', newline='\n')


if __name__ == '__main__':
    instrument(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv)>2 else None)
