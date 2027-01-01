// The plan must not depend on camera arrival times. Reproduce the original
// live generator with the three target cutovers and compare every pair.
#ifdef NDEBUG
#error "Run with assertions enabled"
#endif
#include "../../InstantGS-Studio/app_src/vk_igs/igs_visit_budget.h"
#include <cassert>
#include <numeric>
#include <cstdio>

int main() {
    using namespace loopgs::igs;
    struct Pair {int ia,ib;};
    std::vector<Pair> full;
    std::vector<int> seq(40);
    std::iota(seq.begin(),seq.end(),0);
    std::mt19937 finalRng(9050),rng(6060);
    for(int r=0;r<12;++r) {
        std::shuffle(seq.begin(),seq.end(),finalRng);
        for(int i=0;i<40;i+=2)full.push_back({seq[i],seq[i+1]});
    }
    const auto fixed=QuickPosePlan::build(full);
    assert(fixed.size()==240 && fixed==QuickPosePlan::build(full));
    std::vector<int> pool;
    std::vector<std::string> paths;
    VisitBudget reference;
    size_t cursor=0;
    for(int k=0;k<240;++k) {
        int n=k<80?16:k<120?32:k<168?36:40;
        if(n!=int(pool.size())) {
            if(k) {
                assert(QuickPosePlan::limit(int(pool.size()))==k);
                assert(QuickPosePlan::next(int(pool.size()))==n);
            }
            pool.resize(n);
            std::iota(pool.begin(),pool.end(),0);
            cursor=pool.size();
            while(int(paths.size())<n)paths.push_back("rgb/"+std::to_string(paths.size()));
            assert(reference.bind(paths,n));
        }
        uint32_t a=full[k].ia,b=full[k].ib;
        if(n<40) {
            if(cursor+2>pool.size()) {
                std::shuffle(pool.begin(),pool.end(),rng);
                cursor=0;
            }
            a=pool[cursor++];
            b=pool[cursor++];
        }
        reference.assign(a,b,n<40?25:k<192?40:0);
        assert(a==fixed[k][0] && b==fixed[k][1] && a!=b);
        if(k>=192)assert(int(a)==full[k].ia && int(b)==full[k].ib);
    }
    for(int i=0;i<40;++i)assert(reference.visits(i)>0);
    for(int count:{1,2,4}) {
        auto adjusted=fixed;
        int edits=QuickPosePlan::reinforceEnd(adjusted,count), diff=0;
        assert(edits>0 && edits<=count);
        for(int k=0;k<240;++k)for(int j=0;j<2;++j) {
            uint32_t target=adjusted[k][j];
            if(target==fixed[k][j])continue;
            assert(k>=192 && k<200 && target>=38 && target<40);
            assert(adjusted[k][1-j]!=target);
            for(int p:{k-1,k+1})assert(adjusted[p][0]!=target && adjusted[p][1]!=target);
            ++diff;
        }
        assert(diff==edits);
    }
    full.pop_back();
    assert(QuickPosePlan::build(full).empty());
    std::puts("Fixed 80/120/168, 240 pairs and final 48 intact");
}
