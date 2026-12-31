// Host-side scheduler checks. No Vulkan or camera API required.
#include "../../InstantGS-Studio/app_src/vk_igs/igs_visit_budget.h"
#include <cassert>
#include <numeric>

int main() {
    using loopgs::igs::VisitBudget;
    VisitBudget ids;
    assert(ids.bind({"rolling/a","rolling/b","rolling/c"},3));
    uint32_t a=0,b=2;
    ids.assign(a,b,0);
    assert(ids.bind({"clip/c","clip/d","clip/b","clip/a"},4));
    assert(ids.visits(0)==1 && ids.visits(1)==0 && ids.visits(2)==0 && ids.visits(3)==1);
    assert(!ids.bind({"first/a","second/a"},2));
    VisitBudget mid;
    assert(mid.bind({"a","b","c","d"},4));
    for(int k=0;k<8;++k) {
        a=0;b=1;
        mid.assign(a,b,0);
    }
    mid.assignMid(a,b);
    assert(a==0 && b>=2);
    assert(mid.bind({"d","b","c","a"},4));
    a=1; b=0;
    mid.assignMid(a,b);
    assert(a==1 && b==0 && mid.visits(1)==9);
    for(int rate:{0,25,50,75,99}) {
        VisitBudget budget;
        std::vector<std::string> paths;
        std::array<int,40> hist{};
        int n=0;
        std::array<int,40> high{};
        for(int k=0;k<600;++k) {
            int target=k<210?12:k<300?24:k<395?32:40;
            if(target!=n) {
                for(;n<target;++n)paths.push_back(std::to_string(n));
                assert(budget.bind(paths,n));
            }
            a=2*k%n; b=a+1;
            auto left=a,right=b;
            if(k>=480 && k<560)budget.assignHigh(a,b,std::min(rate,50));
            else budget.assign(a,b,k<480?rate:0);
            assert(a!=b && a<unsigned(n) && b<unsigned(n));
            if(!rate || k>=560)assert(a==left && b==right);
            if(rate==50 && k<480) {
                assert(a==left);
                for(int i=0;i<n;++i)if(i!=int(a))assert(hist[b]<=hist[i]);
            }
            hist[a]++; hist[b]++;
            if(k>=480) { high[a]++; high[b]++; }
        }
        for(int i=0;i<40;++i)assert(hist[i]==budget.visits(i) && high[i]>=4);
        assert(std::accumulate(hist.begin(),hist.end(),0)==1200);
    }
}
