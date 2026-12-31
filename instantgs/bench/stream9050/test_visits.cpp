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
    for(int rate:{0,25,50,75,99}) {
        VisitBudget budget;
        std::vector<std::string> paths;
        std::array<int,40> hist{};
        int n=0;
        for(int k=0;k<600;++k) {
            int target=k<210?12:k<300?24:k<395?32:40;
            if(target!=n) {
                for(;n<target;++n)paths.push_back(std::to_string(n));
                assert(budget.bind(paths,n));
            }
            a=2*k%n; b=a+1;
            auto left=a,right=b;
            budget.assign(a,b,k<480?rate:0);
            assert(a!=b && a<unsigned(n) && b<unsigned(n));
            if(!rate || k>=480)assert(a==left && b==right);
            if(rate==50 && k<480) {
                assert(a==left);
                for(int i=0;i<n;++i)if(i!=int(a))assert(hist[b]<=hist[i]);
            }
            hist[a]++; hist[b]++;
        }
        for(int i=0;i<40;++i)assert(hist[i]==budget.visits(i) && hist[i]>=6);
        assert(std::accumulate(hist.begin(),hist.end(),0)==1200);
    }
}
